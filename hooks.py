"""Lifecycle hooks and per-profile runtime for deep-analysis.

Each ``register(ctx)`` instantiates a dedicated ``DeepAnalysisRuntime(ctx)``
whose bound methods are registered as hooks so ``ctx``, config, and loop-guard
state are strictly isolated per profile under ``gateway.multiplex_profiles``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from .client import SystemOneError, query_systemone
from .config import DeepAnalysisConfig, load_config
from .judge import (
    SYSTEMONE_QUESTIONS,
    JudgeDecision,
    build_state_payload,
    decide_from_scores,
    is_trivial_user_message,
)
from .state import SessionTracker

logger = logging.getLogger(__name__)

_NON_INTERACTIVE_PLATFORMS = frozenset({"cron", "subagent", "mcp", "tool", "webhook"})
_NON_INTERACTIVE_SOURCES = frozenset({"cron", "tool", "subagent"})


def _safe_call(obj: Any, attr: str, default: Any = None) -> Any:
    fn = getattr(obj, attr, None)
    if not callable(fn):
        return default
    try:
        return fn()
    except Exception:
        return default


def _resolve_profile_home(ctx: Any) -> Optional[Path]:
    manager = getattr(ctx, "_manager", None)
    for attr in ("owner_home", "home_path"):
        val = getattr(manager, attr, None)
        if isinstance(val, Path):
            return val
        if isinstance(val, str) and val.strip():
            return Path(val)
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return None


def _current_bound_session_key() -> Optional[str]:
    try:
        from gateway.session_context import bound_session_key
        key = bound_session_key()
        return key if isinstance(key, str) and key.strip() else None
    except Exception:
        return None


def _make_redactor(ctx: Any) -> Optional[Callable[[str], str]]:
    fn = getattr(ctx, "redact_text", None)
    if not callable(fn):
        return None

    def _redact(text: str) -> str:
        return str(fn(text, force=True))

    return _redact


def _background_review_pending(review_signals: Any) -> bool:
    if not isinstance(review_signals, Mapping):
        return False
    if not review_signals.get("background_review_enabled"):
        return False
    return bool(
        review_signals.get("skill_review_due")
        or review_signals.get("memory_review_due")
    )


class DeepAnalysisRuntime:
    """Isolated runtime bound to one profile's ``PluginContext``."""

    def __init__(
        self,
        ctx: Any,
        *,
        home_path: Optional[Path] = None,
        session_key_getter: Optional[Callable[[], Optional[str]]] = None,
    ) -> None:
        self.ctx = ctx
        self.home_path = home_path if home_path is not None else _resolve_profile_home(ctx)
        self.tracker = SessionTracker(home_path=self.home_path)
        self._session_key_getter = session_key_getter or _current_bound_session_key

    def current_config(self) -> DeepAnalysisConfig:
        return load_config(self.ctx, home_path=self.home_path)

    def _skip_non_human_turn(self, platform: str) -> Optional[str]:
        plat = (platform or "").strip().lower()
        if plat in _NON_INTERACTIVE_PLATFORMS:
            return f"platform:{plat}"
        if _safe_call(self.ctx, "in_delegated_child", False):
            return "delegated_child"
        if _safe_call(self.ctx, "current_cron_execution", None) is not None:
            return "cron_execution"
        fork = _safe_call(self.ctx, "fork_origin", "")
        if isinstance(fork, str) and fork.strip():
            return f"fork:{fork.strip()}"
        origin = _safe_call(self.ctx, "turn_origin", None)
        if origin is not None:
            return f"turn_origin:{origin}"
        source = _safe_call(self.ctx, "session_source", "")
        if isinstance(source, str) and source.strip().lower() in _NON_INTERACTIVE_SOURCES:
            return f"session_source:{source.strip().lower()}"
        return None

    def on_post_llm_call(
        self,
        *,
        session_id: str = "",
        user_message: str = "",
        assistant_response: str = "",
        conversation_history: Optional[Sequence[Mapping[str, Any]]] = None,
        platform: str = "",
        review_signals: Any = None,
        **_kwargs: Any,
    ) -> None:
        """Evaluate a finished turn and inject a single challenge turn if warranted."""
        cfg = self.current_config()
        if cfg.mode == "off":
            return

        non_human = self._skip_non_human_turn(platform)
        if non_human is not None:
            logger.debug("[deep-analysis] skip non-human turn (%s)", non_human)
            return

        # Loop guard MUST run before trivial/short checks so a short reply to
        # our own challenge prompt still consumes pending state cleanly.
        loop_reason = self.tracker.check_and_consume_loop_guard(
            session_id, user_message, cfg.challenge_prompt
        )
        if loop_reason is not None:
            logger.debug(
                "[deep-analysis] loop guard blocked session=%s (%s)",
                session_id[:12], loop_reason,
            )
            self.tracker.record_decision(
                session_id=session_id,
                platform=platform,
                mode=cfg.mode,
                model=cfg.decision_model,
                verdict="skip",
                reason=loop_reason,
                scores={},
                latency_ms=0,
                injected=False,
            )
            return

        if is_trivial_user_message(user_message):
            self.tracker.bump("skipped")
            return

        response_text = (assistant_response or "").strip()
        if len(response_text) < cfg.min_response_chars:
            self.tracker.bump("skipped")
            return

        try:
            endpoint_url = cfg.resolved_endpoint
        except ValueError as exc:
            self.tracker.bump("errors")
            logger.warning("[deep-analysis] endpoint_url invalid or unset; failing open: %s", exc)
            return

        state_payload = build_state_payload(
            user_message=user_message,
            assistant_response=response_text,
            conversation_history=conversation_history,
            context_mode=cfg.context_mode,
            redactor=_make_redactor(self.ctx),
        )

        self.tracker.bump("evaluated")
        try:
            reply = query_systemone(
                endpoint_url=endpoint_url,
                model=cfg.decision_model,
                state=state_payload,
                questions=SYSTEMONE_QUESTIONS,
                timeout_s=cfg.timeout_s,
                home_path=self.home_path,
                api_key_env=cfg.api_key_env,
                auth_header=cfg.auth_header,
                auth_scheme=cfg.auth_scheme,
            )
        except SystemOneError as exc:
            if exc.code == "timeout":
                self.tracker.bump("timeouts")
            else:
                self.tracker.bump("errors")
            logger.info(
                "[deep-analysis] fail-open on %s (%s) session=%s",
                exc.code, exc.detail, session_id[:12],
            )
            self.tracker.record_decision(
                session_id=session_id,
                platform=platform,
                mode=cfg.mode,
                model=cfg.decision_model,
                verdict="fail_open",
                reason=f"{exc.code}: {exc.detail}" if exc.detail else exc.code,
                scores={},
                latency_ms=0,
                injected=False,
            )
            return
        except Exception as exc:
            self.tracker.bump("errors")
            logger.warning(
                "[deep-analysis] unexpected error (%s); failing open",
                type(exc).__name__, exc_info=True,
            )
            return

        decision: JudgeDecision = decide_from_scores(
            reply.answers,
            cfg,
            model=reply.model,
            latency_ms=reply.latency_ms,
        )

        injected = False
        if decision.verdict == "challenge":
            self.tracker.bump("challenged")
            if cfg.mode == "inject":
                injected = self._inject_challenge(
                    session_id,
                    cfg,
                    platform,
                    decision,
                    bg_review_due=_background_review_pending(review_signals),
                )
                if injected:
                    self.tracker.bump("injected")
                else:
                    self.tracker.bump("inject_failed")
            else:
                self.tracker.bump("shadow_logged")
                logger.info(
                    "[deep-analysis] shadow challenge (%s) scores=%s latency=%dms",
                    decision.reason, decision.scores, decision.latency_ms,
                )
        elif decision.verdict == "pass":
            self.tracker.bump("passed")
        else:
            self.tracker.bump("skipped")

        self.tracker.record_decision(
            session_id=session_id,
            platform=platform,
            mode=cfg.mode,
            model=decision.model or cfg.decision_model,
            verdict=decision.verdict,
            reason=decision.reason,
            scores=decision.scores,
            latency_ms=decision.latency_ms,
            injected=injected,
        )

    def _notify_queued(self, decision: JudgeDecision, *, bg_review_due: bool) -> None:
        post_fn = getattr(self.ctx, "post_message", None)
        if not callable(post_fn):
            return
        sc = decision.scores
        detail = f"thorough={sc.get('thorough', 0):.2f}, conf={sc.get('conf', 0):.2f}"
        if bg_review_due:
            text = (
                f"_[deep-analysis] Re-checking answer ({detail}) — follow-up queued "
                f"(starts after background review)._"
            )
        else:
            text = f"_[deep-analysis] Re-checking answer ({detail}) — follow-up queued._"
        try:
            post_fn(text)
        except Exception:
            logger.debug("[deep-analysis] post_message notice skipped", exc_info=True)

    def _inject_challenge(
        self,
        session_id: str,
        cfg: DeepAnalysisConfig,
        platform: str,
        decision: JudgeDecision,
        *,
        bg_review_due: bool = False,
    ) -> bool:
        """Mark loop guard BEFORE injection and roll back if injection is refused."""
        prompt = cfg.challenge_prompt
        self.tracker.mark_injected(session_id, prompt)
        session_key = self._session_key_getter()
        try:
            ok = bool(
                self.ctx.inject_message(
                    prompt,
                    role="user",
                    session_key=session_key,
                )
            )
        except Exception:
            self.tracker.clear_pending(session_id)
            logger.warning(
                "[deep-analysis] inject_message raised for session=%s platform=%s",
                session_id[:12], platform, exc_info=True,
            )
            return False

        if not ok:
            self.tracker.clear_pending(session_id)
            logger.warning(
                "[deep-analysis] inject_message returned False for session=%s platform=%s "
                "(check plugins.entries.deep-analysis.allow_gateway_injection: true)",
                session_id[:12], platform,
            )
            return False

        if cfg.notify_on_inject:
            self._notify_queued(decision, bg_review_due=bg_review_due)

        logger.info(
            "[deep-analysis] injected challenge turn for session=%s platform=%s bg_review_due=%s",
            session_id[:12], platform, bg_review_due,
        )
        return True

    def on_session_reset(self, *, session_id: str = "", **_kwargs: Any) -> None:
        self.tracker.clear_pending(session_id)

    def on_session_delete(self, *, session_id: str = "", **_kwargs: Any) -> None:
        self.tracker.clear_pending(session_id)
