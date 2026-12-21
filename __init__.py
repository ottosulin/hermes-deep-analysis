"""Deep-analysis plugin for Hermes Agent.

Evaluates finished substantive turns using any System One-compatible calibrated
decision model endpoint and injects a single follow-up challenge turn when the
answer appears unverified, hedged, or shallow.
"""

from __future__ import annotations

import logging

from .commands import make_command_handler
from .hooks import DeepAnalysisRuntime

logger = logging.getLogger(__name__)


def register(ctx) -> None:
    """Wire deep-analysis hooks and operator command for this profile."""
    runtime = DeepAnalysisRuntime(ctx)
    cfg = runtime.current_config()

    ctx.register_hook("post_llm_call", runtime.on_post_llm_call)
    ctx.register_hook("on_session_reset", runtime.on_session_reset)
    ctx.register_hook("on_session_delete", runtime.on_session_delete)

    ctx.register_command(
        name="deep-analysis",
        handler=make_command_handler(runtime),
        description="Inspect or toggle automated thoroughness checks (status|on|log|off|endpoint|model|threshold|timeout|test)",
        args_hint="[status|on|log|off|endpoint <url>|model <id>|threshold <0..1>|timeout <sec>|test]",
        busy_policy="dispatch",
    )

    logger.info(
        "[deep-analysis] loaded: mode=%s model=%s timeout=%.1fs",
        cfg.mode, cfg.decision_model, cfg.timeout_s,
    )
