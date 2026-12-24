"""Configuration loading and validation for the deep-analysis plugin.

Settings live under ``plugins.entries.deep-analysis.settings.*`` in each
profile's ``config.yaml`` and are read per-registration through ``ctx.get_config``
so multiplexed multi-profile gateways stay strictly isolated.

All connection settings are also configurable via ``.env`` / environment
variables (with zero vendor-specific hardcodes):
  - ``DEEP_ANALYSIS_ENDPOINT_URL``  — decision API URL (HTTPS, or http://localhost)
  - ``DEEP_ANALYSIS_API_KEY``       — API token (or select any env var via ``DEEP_ANALYSIS_API_KEY_ENV`` / ``api_key_env``)
  - ``DEEP_ANALYSIS_API_KEY_ENV``   — env var name holding the token (default ``DEEP_ANALYSIS_API_KEY``; ``none`` for unauthenticated)
  - ``DEEP_ANALYSIS_AUTH_HEADER``   — HTTP auth header name (default ``Authorization``)
  - ``DEEP_ANALYSIS_AUTH_SCHEME``   — token prefix (default ``Bearer``; empty for raw header value)
  - ``DEEP_ANALYSIS_MODEL``         — decision model id (default ``jev-latest``)
  - ``DEEP_ANALYSIS_TIMEOUT_S``     — hard wall-clock fail-open timeout in seconds (alias ``DEEP_ANALYSIS_TIMEOUT``)
  - ``DEEP_ANALYSIS_CONTEXT_MODE``  — conversation history sent to decision model: ``turn`` | ``recent`` (default) | ``full``

Precedence (highest first):
  1. Explicit ``config.yaml`` setting (e.g. set via ``/deep-analysis`` or profile config)
  2. Profile ``.env`` -> process ``os.environ`` -> root ``~/.hermes/.env`` (for named profiles)
  3. Built-in defaults
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse

DEFAULT_MODE = "inject"
VALID_MODES = frozenset({"inject", "log", "off"})

DEFAULT_CONTEXT_MODE = "recent"
VALID_CONTEXT_MODES = frozenset({"turn", "recent", "full"})

DEFAULT_DECISION_MODEL = "jev-latest"
DEFAULT_API_KEY_ENV = "DEEP_ANALYSIS_API_KEY"
DEFAULT_AUTH_HEADER = "Authorization"
DEFAULT_AUTH_SCHEME = "Bearer"
DEFAULT_TIMEOUT_S = 3.0
DEFAULT_NOTIFY_ON_INJECT = True
DEFAULT_MIN_SUBSTANTIVE_PROB = 0.55
DEFAULT_MAX_ASKING_USER_PROB = 0.60
DEFAULT_THOROUGHNESS_THRESHOLD = 0.50
DEFAULT_CONFIDENCE_THRESHOLD = 0.50
DEFAULT_MIN_RESPONSE_CHARS = 40
DEFAULT_CHALLENGE_PROMPT = "Are you sure? Did you check everything thoroughly?"

ENV_ENDPOINT_KEYS = ("DEEP_ANALYSIS_ENDPOINT_URL",)
ENV_MODEL_KEYS = ("DEEP_ANALYSIS_MODEL",)
ENV_TIMEOUT_KEYS = ("DEEP_ANALYSIS_TIMEOUT_S", "DEEP_ANALYSIS_TIMEOUT")
ENV_API_KEY_ENV_KEYS = ("DEEP_ANALYSIS_API_KEY_ENV",)
ENV_AUTH_HEADER_KEYS = ("DEEP_ANALYSIS_AUTH_HEADER",)
ENV_AUTH_SCHEME_KEYS = ("DEEP_ANALYSIS_AUTH_SCHEME",)
ENV_CONTEXT_MODE_KEYS = ("DEEP_ANALYSIS_CONTEXT_MODE",)
ENV_CHALLENGE_PROMPT_KEYS = ("DEEP_ANALYSIS_CHALLENGE_PROMPT",)

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MODEL_RE = re.compile(r"^[~A-Za-z0-9][A-Za-z0-9._:/~-]{0,127}$")
_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]{1,64}$")
_SCHEME_RE = re.compile(r"^[A-Za-z0-9._-]{0,32}$")
_UNSET = object()


@dataclass(frozen=True)
class DeepAnalysisConfig:
    mode: str = DEFAULT_MODE
    context_mode: str = DEFAULT_CONTEXT_MODE
    context_mode_source: str = "default"
    endpoint_url: str = ""
    endpoint_url_source: str = "unset"
    decision_model: str = DEFAULT_DECISION_MODEL
    decision_model_source: str = "default"
    api_key_env: str = DEFAULT_API_KEY_ENV
    api_key_env_source: str = "default"
    auth_header: str = DEFAULT_AUTH_HEADER
    auth_scheme: str = DEFAULT_AUTH_SCHEME
    timeout_s: float = DEFAULT_TIMEOUT_S
    timeout_s_source: str = "default"
    notify_on_inject: bool = DEFAULT_NOTIFY_ON_INJECT
    min_substantive_prob: float = DEFAULT_MIN_SUBSTANTIVE_PROB
    max_asking_user_prob: float = DEFAULT_MAX_ASKING_USER_PROB
    thoroughness_threshold: float = DEFAULT_THOROUGHNESS_THRESHOLD
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    min_response_chars: int = DEFAULT_MIN_RESPONSE_CHARS
    challenge_prompt: str = DEFAULT_CHALLENGE_PROMPT

    @property
    def resolved_endpoint(self) -> str:
        """Validate and return the configured decision endpoint URL."""
        raw = self.endpoint_url.strip()
        if not raw:
            raise ValueError(
                "endpoint_url is not configured (set DEEP_ANALYSIS_ENDPOINT_URL in .env "
                "or plugins.entries.deep-analysis.settings.endpoint_url in config.yaml)"
            )
        return validate_endpoint_url(raw)


def validate_endpoint_url(url: str) -> str:
    """Validate that *url* is a clean HTTPS decision endpoint (or http:// loopback)."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "http":
        if host not in _LOOPBACK_HOSTS:
            raise ValueError(
                f"endpoint_url must use https:// for non-loopback hosts (got http://{host!r})"
            )
    elif parsed.scheme != "https":
        raise ValueError(f"endpoint_url must use https:// (got {parsed.scheme!r})")
    if not host or parsed.username or parsed.password:
        raise ValueError("endpoint_url must have a plain hostname and no embedded userinfo")
    if parsed.query or parsed.fragment:
        raise ValueError("endpoint_url must not contain query parameters or fragments")
    if not parsed.path or parsed.path == "/":
        raise ValueError("endpoint_url must include an API path (e.g. /v1/systemone or /v1/decisions)")
    return cleaned


def _read_dotenv_keys(env_file: Path, names: tuple[str, ...]) -> Optional[str]:
    if not env_file.is_file():
        return None
    wanted = set(names)
    found: dict[str, str] = {}
    try:
        for raw_line in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            k, v = line.split("=", 1)
            key = k.strip()
            if key in wanted:
                val = v.strip()
                # Remove one matching pair only, so quotes inside a prompt survive.
                if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
                    val = val[1:-1]
                if val:
                    found[key] = val
    except OSError:
        return None
    for name in names:
        if name in found:
            return found[name]
    return None


def resolve_env_value(
    names: tuple[str, ...], home_path: Optional[Path]
) -> tuple[Optional[str], str]:
    """Resolve an env setting: profile .env -> os.environ -> shared root .env."""
    if home_path is not None:
        val = _read_dotenv_keys(home_path / ".env", names)
        if val is not None:
            return val, ".env"

    for name in names:
        raw = (os.environ.get(name) or "").strip()
        if raw:
            return raw, "env"

    if home_path is not None and home_path.parent.name == "profiles":
        root_env = home_path.parent.parent / ".env"
        val = _read_dotenv_keys(root_env, names)
        if val is not None:
            return val, "root .env"

    return None, "default"


def _read_raw_config(ctx: Any, key: str) -> Any:
    try:
        return ctx.get_config(key, _UNSET)
    except Exception:
        return _UNSET


def _read_str(ctx: Any, key: str, default: str) -> str:
    val = _read_raw_config(ctx, key)
    if val is _UNSET or not isinstance(val, str):
        return default
    return val.strip()


def _read_bool(ctx: Any, key: str, default: bool) -> bool:
    val = _read_raw_config(ctx, key)
    if val is _UNSET:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    return default


def _parse_bounded_float(raw: Any, lo: float, hi: float) -> Optional[float]:
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if val != val:  # NaN
        return None
    return max(lo, min(hi, val))


def _read_float(ctx: Any, key: str, default: float, lo: float, hi: float) -> float:
    raw = _read_raw_config(ctx, key)
    if raw is _UNSET:
        return default
    parsed = _parse_bounded_float(raw, lo, hi)
    return default if parsed is None else parsed


def _read_int(ctx: Any, key: str, default: int, lo: int, hi: int) -> int:
    raw = _read_raw_config(ctx, key)
    if raw is _UNSET:
        return default
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, val))


def _normalize_api_key_env(raw: str) -> Optional[str]:
    cleaned = raw.strip()
    if cleaned.lower() in ("", "none", "off"):
        return ""
    if _ENV_NAME_RE.match(cleaned):
        return cleaned
    return None


def load_config(ctx: Any, *, home_path: Optional[Path] = None) -> DeepAnalysisConfig:
    """Load current plugin settings from ``ctx`` and ``.env`` with safe bounds."""
    mode = _read_str(ctx, "mode", DEFAULT_MODE).lower()
    if mode not in VALID_MODES:
        mode = DEFAULT_MODE

    # Context mode (turn | recent | full): explicit config.yaml > .env/env > built-in default ("recent")
    raw_ctx_mode = _read_raw_config(ctx, "context_mode")
    context_mode = DEFAULT_CONTEXT_MODE
    context_mode_source = "default"
    if isinstance(raw_ctx_mode, str) and raw_ctx_mode.strip().lower() in VALID_CONTEXT_MODES:
        context_mode = raw_ctx_mode.strip().lower()
        context_mode_source = "config"
    else:
        env_ctx_mode, src = resolve_env_value(ENV_CONTEXT_MODE_KEYS, home_path)
        if env_ctx_mode and env_ctx_mode.lower() in VALID_CONTEXT_MODES:
            context_mode = env_ctx_mode.lower()
            context_mode_source = src

    # Endpoint URL: explicit config.yaml > .env/env > unset
    raw_endpoint = _read_raw_config(ctx, "endpoint_url")
    endpoint_url = ""
    endpoint_source = "unset"
    if isinstance(raw_endpoint, str) and raw_endpoint.strip():
        endpoint_url = raw_endpoint.strip()
        endpoint_source = "config"
    else:
        env_endpoint, src = resolve_env_value(ENV_ENDPOINT_KEYS, home_path)
        if env_endpoint:
            endpoint_url = env_endpoint
            endpoint_source = src

    # Decision model: explicit config.yaml > .env/env > built-in default
    raw_model = _read_raw_config(ctx, "decision_model")
    decision_model = DEFAULT_DECISION_MODEL
    model_source = "default"
    if isinstance(raw_model, str) and raw_model.strip() and _MODEL_RE.match(raw_model.strip()):
        decision_model = raw_model.strip()
        model_source = "config"
    else:
        env_model, src = resolve_env_value(ENV_MODEL_KEYS, home_path)
        if env_model and _MODEL_RE.match(env_model):
            decision_model = env_model
            model_source = src

    # API key env var selector: explicit config.yaml > .env/env > DEEP_ANALYSIS_API_KEY
    raw_key_env = _read_raw_config(ctx, "api_key_env")
    api_key_env = DEFAULT_API_KEY_ENV
    api_key_env_source = "default"
    if isinstance(raw_key_env, str):
        norm = _normalize_api_key_env(raw_key_env)
        if norm is not None:
            api_key_env = norm
            api_key_env_source = "config"
    else:
        env_key_var, src = resolve_env_value(ENV_API_KEY_ENV_KEYS, home_path)
        if env_key_var is not None:
            norm = _normalize_api_key_env(env_key_var)
            if norm is not None:
                api_key_env = norm
                api_key_env_source = src

    # Auth header & scheme: explicit config.yaml > .env/env > Authorization / Bearer
    auth_header = DEFAULT_AUTH_HEADER
    raw_header = _read_raw_config(ctx, "auth_header")
    if isinstance(raw_header, str) and _HEADER_NAME_RE.match(raw_header.strip()):
        auth_header = raw_header.strip()
    else:
        env_hdr, _ = resolve_env_value(ENV_AUTH_HEADER_KEYS, home_path)
        if env_hdr and _HEADER_NAME_RE.match(env_hdr):
            auth_header = env_hdr

    auth_scheme = DEFAULT_AUTH_SCHEME
    raw_scheme = _read_raw_config(ctx, "auth_scheme")
    if isinstance(raw_scheme, str) and _SCHEME_RE.match(raw_scheme.strip()):
        auth_scheme = raw_scheme.strip()
    else:
        env_sch, _ = resolve_env_value(ENV_AUTH_SCHEME_KEYS, home_path)
        if env_sch is not None:
            cleaned_sch = "" if env_sch.lower() in ("none", "raw") else env_sch
            if _SCHEME_RE.match(cleaned_sch):
                auth_scheme = cleaned_sch

    # Timeout: explicit config.yaml > .env/env > built-in default
    raw_timeout = _read_raw_config(ctx, "timeout_s")
    timeout_s = DEFAULT_TIMEOUT_S
    timeout_source = "default"
    parsed_cfg_timeout = (
        None if raw_timeout is _UNSET else _parse_bounded_float(raw_timeout, 0.5, 30.0)
    )
    if parsed_cfg_timeout is not None:
        timeout_s = parsed_cfg_timeout
        timeout_source = "config"
    else:
        env_timeout, src = resolve_env_value(ENV_TIMEOUT_KEYS, home_path)
        parsed_env_timeout = (
            None if env_timeout is None else _parse_bounded_float(env_timeout, 0.5, 30.0)
        )
        if parsed_env_timeout is not None:
            timeout_s = parsed_env_timeout
            timeout_source = src

    # Env only, never config.yaml: unset or blank means the built-in default.
    env_prompt, _ = resolve_env_value(ENV_CHALLENGE_PROMPT_KEYS, home_path)
    challenge_prompt = (env_prompt or "").strip() or DEFAULT_CHALLENGE_PROMPT

    return DeepAnalysisConfig(
        mode=mode,
        context_mode=context_mode,
        context_mode_source=context_mode_source,
        endpoint_url=endpoint_url,
        endpoint_url_source=endpoint_source,
        decision_model=decision_model,
        decision_model_source=model_source,
        api_key_env=api_key_env,
        api_key_env_source=api_key_env_source,
        auth_header=auth_header,
        auth_scheme=auth_scheme,
        timeout_s=timeout_s,
        timeout_s_source=timeout_source,
        notify_on_inject=_read_bool(ctx, "notify_on_inject", DEFAULT_NOTIFY_ON_INJECT),
        min_substantive_prob=_read_float(
            ctx, "min_substantive_prob", DEFAULT_MIN_SUBSTANTIVE_PROB, 0.0, 1.0
        ),
        max_asking_user_prob=_read_float(
            ctx, "max_asking_user_prob", DEFAULT_MAX_ASKING_USER_PROB, 0.0, 1.0
        ),
        thoroughness_threshold=_read_float(
            ctx, "thoroughness_threshold", DEFAULT_THOROUGHNESS_THRESHOLD, 0.0, 1.0
        ),
        confidence_threshold=_read_float(
            ctx, "confidence_threshold", DEFAULT_CONFIDENCE_THRESHOLD, 0.0, 1.0
        ),
        min_response_chars=_read_int(
            ctx, "min_response_chars", DEFAULT_MIN_RESPONSE_CHARS, 0, 10000
        ),
        challenge_prompt=challenge_prompt,
    )
