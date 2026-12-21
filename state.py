"""Per-profile loop-guard state, counters, and metadata-only JSONL decision log.

Each ``register(ctx)`` call constructs its own ``SessionTracker`` scoped to that
profile's home directory so multiplexed gateways never mix sessions or logs
across profiles.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from .judge import normalize_text

logger = logging.getLogger(__name__)

MAX_TRACKED_SESSIONS = 1024
FOLLOWUP_TTL_S = 600.0
RECENT_DECISIONS_CAP = 50
MAX_LOG_BYTES = 2 * 1024 * 1024  # 2 MiB rotation cap


@dataclass
class PendingChallenge:
    normalized_prompt: str
    injected_at: float


class SessionTracker:
    """Thread-safe loop guard and metadata ledger for one profile registration."""

    def __init__(self, home_path: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self._home_path = home_path
        self._pending: dict[str, PendingChallenge] = {}
        self._recent: deque[dict[str, Any]] = deque(maxlen=RECENT_DECISIONS_CAP)
        self._counts: dict[str, int] = {
            "evaluated": 0,
            "challenged": 0,
            "injected": 0,
            "shadow_logged": 0,
            "passed": 0,
            "skipped": 0,
            "loop_blocked": 0,
            "timeouts": 0,
            "errors": 0,
            "inject_failed": 0,
        }

    def mark_injected(self, session_id: str, prompt: str, *, now: Optional[float] = None) -> None:
        if not session_id:
            return
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._prune_locked(ts)
            self._pending[session_id] = PendingChallenge(
                normalized_prompt=normalize_text(prompt),
                injected_at=ts,
            )

    def clear_pending(self, session_id: str) -> None:
        if not session_id:
            return
        with self._lock:
            self._pending.pop(session_id, None)

    def check_and_consume_loop_guard(
        self,
        session_id: str,
        user_message: str,
        configured_prompt: str,
        *,
        now: Optional[float] = None,
    ) -> Optional[str]:
        """Return a non-empty skip reason if this turn must NOT be re-evaluated.

        Two independent layers:
        1. Per-session state set when we injected a challenge: the very next
           turn in that session is always consumed once (guaranteed no back-to-
           back loop even if the host rewrites or wraps the injected text).
        2. Restart-safe content check: if ``user_message`` matches the
           configured challenge prompt verbatim (normalized), block even if
           in-memory state was lost across a daemon restart.
        """
        ts = time.monotonic() if now is None else now
        norm_user = normalize_text(user_message)
        norm_cfg = normalize_text(configured_prompt)

        with self._lock:
            self._prune_locked(ts)
            pending = self._pending.pop(session_id, None) if session_id else None

        if pending is not None:
            if norm_user and norm_user == pending.normalized_prompt:
                self.bump("loop_blocked")
                return "loop_guard_injected_turn"
            if (ts - pending.injected_at) <= FOLLOWUP_TTL_S:
                self.bump("loop_blocked")
                return "loop_guard_pending_state"

        if norm_user and norm_cfg and norm_user == norm_cfg:
            self.bump("loop_blocked")
            return "loop_guard_prompt_match"

        return None

    def bump(self, counter: str, delta: int = 1) -> None:
        with self._lock:
            self._counts[counter] = self._counts.get(counter, 0) + delta

    def record_decision(
        self,
        *,
        session_id: str,
        platform: str,
        mode: str,
        model: str,
        verdict: str,
        reason: str,
        scores: Mapping[str, float],
        latency_ms: int,
        injected: bool,
    ) -> None:
        """Record a metadata-only decision entry (never prompt/response text)."""
        sid_hash = (
            hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:12]
            if session_id
            else ""
        )
        entry: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "session": sid_hash,
            "platform": platform or "",
            "mode": mode,
            "model": model,
            "verdict": verdict,
            "reason": reason,
            "scores": dict(scores),
            "latency_ms": int(latency_ms),
            "injected": bool(injected),
        }
        with self._lock:
            self._recent.append(entry)
        self._append_jsonl(entry)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counts": dict(self._counts),
                "pending_sessions": len(self._pending),
                "recent": list(self._recent)[-10:],
            }

    def _prune_locked(self, now: float) -> None:
        expired = [
            sid
            for sid, item in self._pending.items()
            if (now - item.injected_at) > FOLLOWUP_TTL_S
        ]
        for sid in expired:
            del self._pending[sid]
        while len(self._pending) > MAX_TRACKED_SESSIONS:
            oldest = next(iter(self._pending))
            del self._pending[oldest]

    def _log_path(self) -> Optional[Path]:
        if self._home_path is None:
            return None
        return self._home_path / "state" / "deep-analysis" / "decisions.jsonl"

    def _append_jsonl(self, entry: dict[str, Any]) -> None:
        path = self._log_path()
        if path is None:
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > MAX_LOG_BYTES:
                rotated = path.with_suffix(".jsonl.1")
                path.replace(rotated)
            line = (json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        except Exception:
            logger.debug("[deep-analysis] failed to write decision log", exc_info=True)
