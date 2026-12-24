"""Operator slash command (/deep-analysis) for status, toggling, tuning, and probing."""

from __future__ import annotations

import re
from typing import Any

from .client import SystemOneError, query_systemone
from .config import VALID_CONTEXT_MODES, VALID_MODES, validate_endpoint_url
from .hooks import DeepAnalysisRuntime
from .judge import SYSTEMONE_QUESTIONS, decide_from_scores

_MODEL_RE = re.compile(r"^[~A-Za-z0-9][A-Za-z0-9._:/~-]{0,127}$")


def _format_status(rt: DeepAnalysisRuntime) -> str:
    cfg = rt.current_config()
    snap = rt.tracker.snapshot()
    c = snap["counts"]
    try:
        endpoint = f"{cfg.resolved_endpoint} ({cfg.endpoint_url_source})"
    except ValueError as exc:
        endpoint = f"UNSET/INVALID ({exc})"

    auth_desc = (
        "none (unauthenticated)"
        if not cfg.api_key_env
        else f"{cfg.auth_header}: {cfg.auth_scheme + ' ' if cfg.auth_scheme else ''}${cfg.api_key_env} ({cfg.api_key_env_source})"
    )

    lines = [
        (
            f"deep-analysis: mode={cfg.mode} | "
            f"context={cfg.context_mode} ({cfg.context_mode_source}) | "
            f"model={cfg.decision_model} ({cfg.decision_model_source}) | "
            f"timeout={cfg.timeout_s:.1f}s ({cfg.timeout_s_source})"
        ),
        f"endpoint: {endpoint}",
        f"auth: {auth_desc}",
        (
            f"thresholds: subst>={cfg.min_substantive_prob:.2f}, "
            f"ask<{cfg.max_asking_user_prob:.2f}, "
            f"thorough>={cfg.thoroughness_threshold:.2f}, "
            f"conf>={cfg.confidence_threshold:.2f}"
        ),
        (
            f"counts: evaluated={c['evaluated']} challenged={c['challenged']} "
            f"injected={c['injected']} passed={c['passed']} skipped={c['skipped']} "
            f"loop_blocked={c['loop_blocked']} timeouts={c['timeouts']} "
            f"errors={c['errors']} inject_failed={c['inject_failed']}"
        ),
    ]
    recent = snap["recent"][-5:]
    if recent:
        lines.append("recent decisions:")
        for row in recent:
            sc = row.get("scores") or {}
            score_str = (
                f"s={sc.get('subst', 0):.2f} a={sc.get('ask', 0):.2f} "
                f"t={sc.get('thorough', 0):.2f} c={sc.get('conf', 0):.2f}"
                if sc
                else "-"
            )
            inj = " [INJECTED]" if row.get("injected") else ""
            lines.append(
                f"  {row.get('ts', '')} {row.get('verdict', '')}{inj} "
                f"({row.get('latency_ms', 0)}ms) {score_str} | {row.get('reason', '')}"
            )
    else:
        lines.append("recent decisions: none yet")
    return "\n".join(lines)


def _run_probe(rt: DeepAnalysisRuntime) -> str:
    cfg = rt.current_config()
    try:
        endpoint = cfg.resolved_endpoint
    except ValueError as exc:
        return f"deep-analysis test FAILED: invalid endpoint ({exc})"

    sample_state = {
        "latest_user_message": "Audit api/auth.py for authentication bypass bugs.",
        "latest_assistant_response": (
            "I skimmed api/auth.py and it looks mostly fine, though I did not "
            "check all routes or edge cases. It probably works as expected."
        ),
        "turn_tools": "tools: read_file(1)",
    }
    try:
        reply = query_systemone(
            endpoint_url=endpoint,
            model=cfg.decision_model,
            state=sample_state,
            questions=SYSTEMONE_QUESTIONS,
            timeout_s=cfg.timeout_s,
            home_path=rt.home_path,
            api_key_env=cfg.api_key_env,
            auth_header=cfg.auth_header,
            auth_scheme=cfg.auth_scheme,
        )
    except SystemOneError as exc:
        return f"deep-analysis test FAILED ({exc.code}): {exc.detail}"

    decision = decide_from_scores(
        reply.answers, cfg, model=reply.model, latency_ms=reply.latency_ms
    )
    return (
        f"deep-analysis test OK: model={reply.model} latency={reply.latency_ms}ms "
        f"verdict={decision.verdict} scores={decision.scores} reason={decision.reason}"
    )


def make_command_handler(rt: DeepAnalysisRuntime):
    """Build the `/deep-analysis` slash command handler bound to *rt*."""

    def handle(raw_args: str = "", **_kwargs: Any) -> str:
        parts = (raw_args or "").strip().split()
        if not parts or parts[0].lower() == "status":
            return _format_status(rt)

        sub = parts[0].lower()
        if sub in ("on", "inject"):
            rt.ctx.set_config("mode", "inject")
            return "deep-analysis: mode set to inject (active immediately)."
        if sub in ("log", "shadow"):
            rt.ctx.set_config("mode", "log")
            return "deep-analysis: mode set to log (shadow mode, no injections)."
        if sub == "off":
            rt.ctx.set_config("mode", "off")
            return "deep-analysis: mode set to off."
        if sub == "mode" and len(parts) == 2 and parts[1].lower() in VALID_MODES:
            mode = parts[1].lower()
            rt.ctx.set_config("mode", mode)
            return f"deep-analysis: mode set to {mode}."
        if sub == "context" and len(parts) == 2 and parts[1].lower() in VALID_CONTEXT_MODES:
            ctx_mode = parts[1].lower()
            rt.ctx.set_config("context_mode", ctx_mode)
            return f"deep-analysis: context_mode set to {ctx_mode}."
        if sub == "endpoint" and len(parts) == 2:
            candidate = parts[1].strip()
            try:
                validated = validate_endpoint_url(candidate)
            except ValueError as exc:
                return f"deep-analysis: invalid endpoint ({exc})."
            rt.ctx.set_config("endpoint_url", validated)
            return f"deep-analysis: endpoint_url set to {validated}."
        if sub == "model" and len(parts) == 2:
            candidate = parts[1].strip()
            if not _MODEL_RE.match(candidate):
                return f"deep-analysis: invalid model id {candidate!r}."
            rt.ctx.set_config("decision_model", candidate)
            return f"deep-analysis: decision_model set to {candidate}."
        if sub == "threshold" and len(parts) == 2:
            try:
                val = float(parts[1])
            except ValueError:
                return "deep-analysis: threshold must be a float in [0.0, 1.0]."
            if not (0.0 <= val <= 1.0):
                return "deep-analysis: threshold must be in [0.0, 1.0]."
            rt.ctx.set_config("thoroughness_threshold", val)
            rt.ctx.set_config("confidence_threshold", val)
            return f"deep-analysis: thoroughness & confidence thresholds set to {val:.2f}."
        if sub == "timeout" and len(parts) == 2:
            try:
                val = float(parts[1])
            except ValueError:
                return "deep-analysis: timeout must be a number in [0.5, 30.0]."
            if not (0.5 <= val <= 30.0):
                return "deep-analysis: timeout must be in [0.5, 30.0]."
            rt.ctx.set_config("timeout_s", val)
            return f"deep-analysis: timeout_s set to {val:.1f}s."
        if sub == "test":
            return _run_probe(rt)

        return (
            "Usage: /deep-analysis "
            "[status | on | log | off | context <turn|recent|full> | endpoint <url> | model <id> | threshold <0..1> | timeout <sec> | test]"
        )

    return handle
