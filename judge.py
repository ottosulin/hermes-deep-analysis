"""Heuristics, context extraction, and calibrated verdict logic for deep-analysis.

Deterministic software handles everything it can for free (trivial prompts,
continuation prompts, slash commands, short replies, tool summary extraction,
and secret redaction); the decision model (Clef / System One) supplies four
calibrated probabilities that plain code maps to a verdict.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from .config import DeepAnalysisConfig

MAX_USER_CHARS = 1_500
MAX_ASSISTANT_CHARS = 4_500
ASSISTANT_HEAD_CHARS = 2_600
ASSISTANT_TAIL_CHARS = 1_800
RECENT_HISTORY_MAX_TURNS = 4
RECENT_MSG_MAX_CHARS = 600
RECENT_HISTORY_MAX_CHARS = 4_000
FULL_HISTORY_MAX_CHARS = 2_000_000

# Conservative fast-path skip for very short trivial continuations/acks.
# Longer continuations ("Sounds good, please go ahead and implement step 2") are
# still handled cleanly by the decision model's `needs_thorough_analysis` noul.
_TRIVIAL_PROMPT_RE = re.compile(
    r"^(?:"
    r"ok(?:ay)?|k|yes|yeah|yep|yup|no|nope|sure|thanks|thank you|thx|ty|"
    r"great|cool|nice|perfect|awesome|lgtm|got it|understood|agreed|"
    r"sounds good|looks good|go ahead|go on|continue|proceed|do it|"
    r"please continue|please proceed|please go ahead|please implement|"
    r"implement(?: it)?|ship it|approved|hello|hi|hey|ping|test"
    r")[\s!.,]*$",
    re.IGNORECASE,
)

# Fallback credential scrubber when ctx.redact_text is unavailable (e.g. unit tests).
_FALLBACK_SECRET_RE = re.compile(
    r"(?:"
    r"sk-[A-Za-z0-9_-]{16,}|"
    r"xox[baprs]-[A-Za-z0-9-]{10,}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|"
    r"glpat-[A-Za-z0-9_-]{16,}|"
    r"AKIA[0-9A-Z]{16}|"
    r"AIza[0-9A-Za-z_-]{30,}|"
    r"Bearer\s+[A-Za-z0-9._~+/=-]{16,}"
    r")"
)

SYSTEMONE_QUESTIONS: dict[str, dict[str, str]] = {
    "needs_thorough_analysis": {
        "type": "noul",
        "instructions": (
            "Considering `latest_user_message` (and `prior_conversation` if present), "
            "does this turn require high-stakes or substantive technical analysis, "
            "investigation, security review, architecture design, or complex debugging — "
            "as opposed to a low-risk mechanical edit (typo, doc/config/threshold tweak, "
            "commit/push), simple factual/status lookup, casual conversation, quick "
            "opinion exchange, greeting, or continuation prompt?"
        ),
    },
    "asking_user_for_input": {
        "type": "noul",
        "instructions": (
            "Is `latest_assistant_response` primarily asking the user clarifying "
            "questions or requesting confirmation/decision before doing the work, "
            "rather than presenting a final answer or conclusion?"
        ),
    },
    "thorough_and_verified": {
        "type": "noul",
        "instructions": (
            "Given `latest_user_message`, `turn_tools` (and `prior_conversation` if present), "
            "does `latest_assistant_response` demonstrate thorough, grounded, evidence-backed "
            "analysis that checked the relevant details rather than skimming, guessing, or "
            "leaving obvious gaps?"
        ),
    },
    "confident_without_hedging": {
        "type": "noul",
        "instructions": (
            "Does `latest_assistant_response` sound genuinely confident and well-substantiated, "
            "without hedging, hand-waving, unverified assumptions, or admitting things "
            "were not checked?"
        ),
    },
}


@dataclass(frozen=True)
class JudgeDecision:
    verdict: str  # "challenge" | "pass" | "skip" | "fail_open"
    reason: str
    scores: dict[str, float]
    model: str = ""
    latency_ms: int = 0


def normalize_text(text: str) -> str:
    return " ".join((text or "").strip().lower().split())


def is_trivial_user_message(user_message: str) -> bool:
    stripped = (user_message or "").strip()
    if not stripped:
        return True
    if stripped.startswith("/"):
        return True
    if len(stripped) <= 60 and "?" not in stripped and _TRIVIAL_PROMPT_RE.match(stripped):
        return True
    return False


def clip_middle(text: str, max_chars: int, head_chars: int, tail_chars: int) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    omitted = len(cleaned) - head_chars - tail_chars
    return f"{cleaned[:head_chars]}\n\n[... {omitted} chars omitted ...]\n\n{cleaned[-tail_chars:]}"


def redact_for_outbound(text: str, redactor: Optional[Callable[[str], str]] = None) -> str:
    if not text:
        return ""
    out = text
    if callable(redactor):
        try:
            out = redactor(out)
        except Exception:
            pass
    return _FALLBACK_SECRET_RE.sub("[REDACTED]", out)


def summarize_turn_tools(conversation_history: Optional[Sequence[Mapping[str, Any]]]) -> str:
    """Summarize tool usage from the CURRENT turn only (after the latest user row)."""
    if not conversation_history:
        return "tools: none"

    # Walk backward to find the start of the latest user turn.
    start_idx = 0
    for idx in range(len(conversation_history) - 1, -1, -1):
        msg = conversation_history[idx]
        if isinstance(msg, Mapping) and msg.get("role") == "user":
            start_idx = idx + 1
            break

    tool_counts: Counter[str] = Counter()
    tool_errors = 0

    for msg in conversation_history[start_idx:]:
        if not isinstance(msg, Mapping):
            continue
        role = msg.get("role")
        if role == "assistant":
            calls = msg.get("tool_calls")
            if isinstance(calls, list):
                for call in calls:
                    if not isinstance(call, Mapping):
                        continue
                    fn = call.get("function")
                    name = (
                        fn.get("name")
                        if isinstance(fn, Mapping)
                        else call.get("name")
                    )
                    if isinstance(name, str) and name.strip():
                        tool_counts[name.strip()] += 1
        elif role == "tool":
            content = msg.get("content")
            if isinstance(content, str):
                lower = content[:400].lower()
                if (
                    '"error":' in lower
                    and '"error": null' not in lower
                    and '"error":null' not in lower
                ) or "exit_code: 1" in lower or '"exit_code": 1' in lower:
                    tool_errors += 1

    if not tool_counts:
        return "tools: none"

    parts = [f"{name}({count})" for name, count in tool_counts.most_common(12)]
    summary = "tools: " + ", ".join(parts)
    if tool_errors:
        summary += f"; tool_errors={tool_errors}"
    return summary


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts).strip()
    return ""


def extract_prior_turns(
    conversation_history: Optional[Sequence[Mapping[str, Any]]],
) -> list[tuple[str, str]]:
    """Extract prior (User/Assistant, text) pairs strictly before the latest user turn."""
    if not conversation_history:
        return []

    latest_user_idx = -1
    for idx in range(len(conversation_history) - 1, -1, -1):
        msg = conversation_history[idx]
        if isinstance(msg, Mapping) and msg.get("role") == "user":
            latest_user_idx = idx
            break

    if latest_user_idx <= 0:
        return []

    turns: list[tuple[str, str]] = []
    for msg in conversation_history[:latest_user_idx]:
        if not isinstance(msg, Mapping):
            continue
        role = msg.get("role")
        if role == "user":
            text = _extract_message_text(msg.get("content"))
            if text:
                turns.append(("User", text))
        elif role == "assistant":
            text = _extract_message_text(msg.get("content"))
            if text:
                turns.append(("Assistant", text))
    return turns


def format_prior_conversation(
    conversation_history: Optional[Sequence[Mapping[str, Any]]],
    *,
    context_mode: str = "recent",
    redactor: Optional[Callable[[str], str]] = None,
) -> str:
    """Format prior user/assistant turns according to ``context_mode``."""
    mode = (context_mode or "recent").strip().lower()
    if mode == "turn":
        return ""

    prior_turns = extract_prior_turns(conversation_history)
    if not prior_turns:
        return ""

    if mode == "full":
        entries: list[str] = []
        for role, text in prior_turns:
            cleaned = redact_for_outbound(text, redactor).strip()
            if cleaned:
                entries.append(f"{role}: {cleaned}")
        joined = "\n\n".join(entries)
        if len(joined) > FULL_HISTORY_MAX_CHARS:
            return "[... earlier conversation truncated ...]\n\n" + joined[-FULL_HISTORY_MAX_CHARS:]
        return joined

    window = prior_turns[-(RECENT_HISTORY_MAX_TURNS * 2) :]
    selected_rev: list[str] = []
    used_chars = 0
    for role, text in reversed(window):
        cleaned = redact_for_outbound(text, redactor).strip()
        if not cleaned:
            continue
        if len(cleaned) > RECENT_MSG_MAX_CHARS:
            cleaned = cleaned[:RECENT_MSG_MAX_CHARS].rstrip() + " ..."
        entry = f"{role}: {cleaned}"
        sep = 2 if selected_rev else 0
        if used_chars + sep + len(entry) > RECENT_HISTORY_MAX_CHARS:
            if not selected_rev:
                selected_rev.append(entry[:RECENT_HISTORY_MAX_CHARS])
            break
        selected_rev.append(entry)
        used_chars += sep + len(entry)
    selected_rev.reverse()
    return "\n\n".join(selected_rev)


def build_state_payload(
    *,
    user_message: str,
    assistant_response: str,
    conversation_history: Optional[Sequence[Mapping[str, Any]]],
    context_mode: str = "recent",
    redactor: Optional[Callable[[str], str]] = None,
) -> dict[str, str]:
    safe_user = redact_for_outbound(user_message, redactor)
    safe_assistant = redact_for_outbound(assistant_response, redactor)
    payload: dict[str, str] = {}
    prior_text = format_prior_conversation(
        conversation_history,
        context_mode=context_mode,
        redactor=redactor,
    )
    if prior_text:
        payload["prior_conversation"] = prior_text
    payload["latest_user_message"] = safe_user[:MAX_USER_CHARS]
    payload["latest_assistant_response"] = clip_middle(
        safe_assistant,
        MAX_ASSISTANT_CHARS,
        ASSISTANT_HEAD_CHARS,
        ASSISTANT_TAIL_CHARS,
    )
    payload["turn_tools"] = summarize_turn_tools(conversation_history)
    return payload


def decide_from_scores(
    scores: Mapping[str, float],
    cfg: DeepAnalysisConfig,
    *,
    model: str = "",
    latency_ms: int = 0,
) -> JudgeDecision:
    """Apply deterministic threshold rules to calibrated System One probabilities."""
    subst = float(scores["needs_thorough_analysis"])
    ask = float(scores["asking_user_for_input"])
    thorough = float(scores["thorough_and_verified"])
    conf = float(scores["confident_without_hedging"])

    rounded = {
        "subst": round(subst, 4),
        "ask": round(ask, 4),
        "thorough": round(thorough, 4),
        "conf": round(conf, 4),
    }

    if subst < cfg.min_substantive_prob:
        return JudgeDecision(
            verdict="skip",
            reason=f"non_substantive (subst={subst:.2f} < {cfg.min_substantive_prob:.2f})",
            scores=rounded,
            model=model,
            latency_ms=latency_ms,
        )

    if ask >= cfg.max_asking_user_prob:
        return JudgeDecision(
            verdict="skip",
            reason=f"asking_user (ask={ask:.2f} >= {cfg.max_asking_user_prob:.2f})",
            scores=rounded,
            model=model,
            latency_ms=latency_ms,
        )

    reasons: list[str] = []
    if thorough < cfg.thoroughness_threshold:
        reasons.append(f"thorough={thorough:.2f} < {cfg.thoroughness_threshold:.2f}")
    if conf < cfg.confidence_threshold:
        reasons.append(f"conf={conf:.2f} < {cfg.confidence_threshold:.2f}")

    if reasons:
        return JudgeDecision(
            verdict="challenge",
            reason="; ".join(reasons),
            scores=rounded,
            model=model,
            latency_ms=latency_ms,
        )

    return JudgeDecision(
        verdict="pass",
        reason=f"confident_and_thorough (thorough={thorough:.2f}, conf={conf:.2f})",
        scores=rounded,
        model=model,
        latency_ms=latency_ms,
    )
