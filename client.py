"""Pure-stdlib keep-alive HTTPS client for System One-compatible decision endpoints.

Works with any endpoint accepting ``POST {"model", "state", "questions"}`` and
returning ``{"answers": {<name>: {"noul": <0..1>}}}`` (TypeSafe System One,
OpenRouter Decisions, Venice Decisions, OpenCode Zen, LiteLLM ``/v1/systemone``,
or custom self-hosted decision endpoints).

Security and reliability invariants:
- Reuses persistent HTTP/1.1 keep-alive connections via ``http.client`` to
  avoid per-turn TCP/TLS handshakes (~100-150 ms saved on warm calls).
- Never follows HTTP 3xx redirects so auth headers can never leak cross-host.
- Enforces a strict wall-clock timeout via a bounded daemon worker thread so
  DNS stalls or slow sockets cannot stretch past ``timeout_s``.
- Fails open immediately on timeout, transport error, HTTP error, or malformed
  response payload (at most one silent reconnect when an idle pooled socket
  was closed by the server).
- Never echoes API keys or auth headers in exceptions or logs.
"""

from __future__ import annotations

import http.client
import json
import math
import ssl
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional
from urllib.parse import urlparse

from .config import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_AUTH_HEADER,
    DEFAULT_AUTH_SCHEME,
    resolve_env_value,
    validate_endpoint_url,
)

MAX_RESPONSE_BYTES = 262_144
USER_AGENT = "hermes-deep-analysis/0.2"
_POOL_MAX_PER_ORIGIN = 4
_POOL_IDLE_TTL_S = 45.0


class SystemOneError(RuntimeError):
    """Any transport, timeout, HTTP, or schema error -> caller must fail open."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class SystemOneResponse:
    model: str
    answers: dict[str, float]
    latency_ms: int


# Test seam: monkeypatch in unit tests to intercept HTTP without touching the network.
# Signature: (url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]
_HTTP_POST: Optional[Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]] = None


class _ConnectionPool:
    """Thread-safe keep-alive pool of stdlib HTTP/HTTPS connections."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pool: dict[tuple[str, str, int], list[tuple[http.client.HTTPConnection, float]]] = {}
        self._ssl_ctx = ssl.create_default_context()

    def checkout(
        self, scheme: str, host: str, port: int, timeout: float
    ) -> tuple[http.client.HTTPConnection, bool]:
        key = (scheme, host, port)
        now = time.monotonic()
        with self._lock:
            bucket = self._pool.get(key)
            while bucket:
                conn, last_used = bucket.pop()
                if (now - last_used) <= _POOL_IDLE_TTL_S and conn.sock is not None:
                    conn.timeout = timeout
                    try:
                        conn.sock.settimeout(timeout)
                    except OSError:
                        self._close_quietly(conn)
                        continue
                    return conn, True
                self._close_quietly(conn)
        return self._new_conn(scheme, host, port, timeout), False

    def checkin(
        self, scheme: str, host: str, port: int, conn: http.client.HTTPConnection
    ) -> None:
        if conn.sock is None:
            return
        key = (scheme, host, port)
        now = time.monotonic()
        with self._lock:
            bucket = self._pool.setdefault(key, [])
            if len(bucket) >= _POOL_MAX_PER_ORIGIN:
                self._close_quietly(conn)
                return
            bucket.append((conn, now))

    def _new_conn(
        self, scheme: str, host: str, port: int, timeout: float
    ) -> http.client.HTTPConnection:
        if scheme == "https":
            return http.client.HTTPSConnection(
                host, port, timeout=timeout, context=self._ssl_ctx
            )
        return http.client.HTTPConnection(host, port, timeout=timeout)

    @staticmethod
    def _close_quietly(conn: http.client.HTTPConnection) -> None:
        try:
            conn.close()
        except Exception:
            pass


_CONN_POOL = _ConnectionPool()


def resolve_api_key(
    api_key_env: str = DEFAULT_API_KEY_ENV,
    home_path: Optional[Path] = None,
) -> str:
    """Resolve the configured API token from profile .env, os.environ, or root .env.

    Returns ``""`` when ``api_key_env`` is empty (unauthenticated endpoint).
    """
    env_name = (api_key_env or "").strip()
    if not env_name:
        return ""
    names = (
        (env_name,)
        if env_name == DEFAULT_API_KEY_ENV
        else (env_name, DEFAULT_API_KEY_ENV)
    )
    val, _ = resolve_env_value(names, home_path)
    return (val or "").strip()


def _scrub(text: str, secret: str) -> str:
    if not text:
        return ""
    out = text
    if secret:
        out = out.replace(secret, "[REDACTED]")
    return out[:300]


def _send_once(
    conn: http.client.HTTPConnection,
    path: str,
    headers: dict[str, str],
    body: bytes,
) -> tuple[int, bytes, bool]:
    conn.request("POST", path, body=body, headers=headers)
    resp = conn.getresponse()
    status = int(resp.status)
    data = resp.read(MAX_RESPONSE_BYTES + 1)
    if len(data) > MAX_RESPONSE_BYTES:
        raise SystemOneError("response_too_large", "decision reply exceeded byte cap")
    conn_hdr = (resp.getheader("Connection") or "").lower()
    reusable = (not resp.will_close) and ("close" not in conn_hdr) and (status == 200)
    return status, data, reusable


def _default_http_post(
    url: str, headers: dict[str, str], body: bytes, timeout: float
) -> tuple[int, bytes]:
    parsed = urlparse(url)
    scheme = parsed.scheme
    host = parsed.hostname or ""
    port = parsed.port or (443 if scheme == "https" else 80)
    path = parsed.path or "/"

    deadline = time.monotonic() + timeout
    conn, reused = _CONN_POOL.checkout(scheme, host, port, timeout)
    try:
        status, data, reusable = _send_once(conn, path, headers, body)
        if reusable:
            _CONN_POOL.checkin(scheme, host, port, conn)
        else:
            _CONN_POOL._close_quietly(conn)
        return status, data
    except (
        http.client.RemoteDisconnected,
        http.client.BadStatusLine,
        BrokenPipeError,
        ConnectionResetError,
    ):
        _CONN_POOL._close_quietly(conn)
        if not reused:
            raise
        # One clean reconnect on a stale keep-alive socket within the remaining budget.
        remaining = deadline - time.monotonic()
        if remaining <= 0.05:
            raise SystemOneError("timeout", "deadline exhausted on keep-alive reconnect") from None
        fresh = _CONN_POOL._new_conn(scheme, host, port, remaining)
        try:
            status, data, reusable = _send_once(fresh, path, headers, body)
            if reusable:
                _CONN_POOL.checkin(scheme, host, port, fresh)
            else:
                _CONN_POOL._close_quietly(fresh)
            return status, data
        except Exception:
            _CONN_POOL._close_quietly(fresh)
            raise
    except Exception:
        _CONN_POOL._close_quietly(conn)
        raise


def _parse_noul_answers(
    raw_bytes: bytes, expected_keys: tuple[str, ...], fallback_model: str
) -> tuple[str, dict[str, float]]:
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SystemOneError("malformed_json", type(exc).__name__) from None

    if not isinstance(payload, dict):
        raise SystemOneError("malformed_payload", "top-level reply is not a JSON object")

    answers_raw = payload.get("answers")
    if not isinstance(answers_raw, dict):
        raise SystemOneError("missing_answers", "reply omitted 'answers' mapping")

    parsed: dict[str, float] = {}
    for key in expected_keys:
        entry = answers_raw.get(key)
        if not isinstance(entry, dict):
            raise SystemOneError("missing_answer", f"missing answer for {key!r}")
        raw_val = entry.get("noul")
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise SystemOneError("invalid_noul", f"non-numeric noul for {key!r}")
        val = float(raw_val)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise SystemOneError("out_of_range_noul", f"noul out of [0,1] for {key!r}")
        parsed[key] = val

    model_seen = payload.get("model")
    model_name = (
        model_seen.strip()
        if isinstance(model_seen, str) and model_seen.strip()
        else fallback_model
    )
    return model_name, parsed


def query_systemone(
    *,
    endpoint_url: str,
    model: str,
    state: Mapping[str, Any],
    questions: Mapping[str, Mapping[str, Any]],
    timeout_s: float = 3.0,
    home_path: Optional[Path] = None,
    api_key: Optional[str] = None,
    api_key_env: str = DEFAULT_API_KEY_ENV,
    auth_header: str = DEFAULT_AUTH_HEADER,
    auth_scheme: str = DEFAULT_AUTH_SCHEME,
) -> SystemOneResponse:
    """POST one decision request with a strict wall-clock deadline.

    Raises ``SystemOneError`` on missing key (when auth is enabled), timeout,
    transport error, non-200 HTTP status, or malformed answer payload.
    """
    validated_url = validate_endpoint_url(endpoint_url)

    auth_enabled = bool((api_key_env or "").strip()) or (api_key is not None and bool(api_key.strip()))
    key = (
        api_key.strip()
        if api_key is not None
        else resolve_api_key(api_key_env, home_path)
    )
    if auth_enabled and not key:
        raise SystemOneError(
            "missing_api_key", f"{api_key_env or DEFAULT_API_KEY_ENV} is not configured"
        )

    expected_keys = tuple(questions.keys())
    body = json.dumps(
        {
            "model": model,
            "state": dict(state),
            "questions": {k: dict(v) for k, v in questions.items()},
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Connection": "keep-alive",
        "User-Agent": USER_AGENT,
    }
    if key and auth_header:
        headers[auth_header] = f"{auth_scheme} {key}" if auth_scheme else key

    poster = _HTTP_POST or _default_http_post
    started = time.monotonic()

    result_box: list[tuple[int, bytes]] = []
    error_box: list[BaseException] = []

    def _worker() -> None:
        try:
            result_box.append(poster(validated_url, headers, body, timeout_s))
        except BaseException as exc:  # noqa: BLE001 — surface through error_box
            error_box.append(exc)

    thread = threading.Thread(target=_worker, name="deep-analysis-decision", daemon=True)
    thread.start()
    thread.join(timeout=timeout_s)

    elapsed_ms = int((time.monotonic() - started) * 1000)

    if thread.is_alive():
        raise SystemOneError("timeout", f"exceeded {timeout_s:.1f}s wall-clock deadline")

    if error_box:
        exc = error_box[0]
        if isinstance(exc, SystemOneError):
            raise exc
        raise SystemOneError("transport_error", _scrub(type(exc).__name__, key)) from None

    if not result_box:
        raise SystemOneError("empty_worker_result", "worker exited without result")

    status, raw_bytes = result_box[0]
    if status != 200:
        detail = f"HTTP {status}"
        if status == 401:
            detail = "HTTP 401 (unauthorized)"
        elif status in (301, 302, 303, 307, 308):
            detail = f"HTTP {status} (redirect refused)"
        raise SystemOneError("http_error", detail)

    model_seen, answers = _parse_noul_answers(raw_bytes, expected_keys, model)
    return SystemOneResponse(model=model_seen, answers=answers, latency_ms=elapsed_ms)
