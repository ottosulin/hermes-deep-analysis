"""Unit tests for the deep-analysis Hermes plugin."""

from __future__ import annotations

import importlib.util
import json
import stat
import sys
import time
from pathlib import Path
from typing import Any, Optional

import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent
PKG_NAME = "deep_analysis_under_test"


def _load_plugin_pkg():
    if PKG_NAME in sys.modules:
        return sys.modules[PKG_NAME]
    spec = importlib.util.spec_from_file_location(
        PKG_NAME,
        PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


plugin_pkg = _load_plugin_pkg()
client_mod = importlib.import_module(f"{PKG_NAME}.client")
config_mod = importlib.import_module(f"{PKG_NAME}.config")
hooks_mod = importlib.import_module(f"{PKG_NAME}.hooks")
judge_mod = importlib.import_module(f"{PKG_NAME}.judge")
state_mod = importlib.import_module(f"{PKG_NAME}.state")
commands_mod = importlib.import_module(f"{PKG_NAME}.commands")


class FakeContext:
    """Minimal stand-in for Hermes PluginContext."""

    def __init__(
        self,
        *,
        home: Path,
        config: Optional[dict[str, Any]] = None,
        inject_returns: bool = True,
        inject_raises: bool = False,
        delegated: bool = False,
        cron: Any = None,
        fork: str = "",
        turn_origin: Any = None,
        session_source: str = "",
    ) -> None:
        self._config: dict[str, Any] = dict(config or {})
        self.hooks: list[tuple[str, Any]] = []
        self.commands: dict[str, dict[str, Any]] = {}
        self.injected: list[dict[str, Any]] = []
        self.posted: list[str] = []
        self._inject_returns = inject_returns
        self._inject_raises = inject_raises
        self._delegated = delegated
        self._cron = cron
        self._fork = fork
        self._turn_origin = turn_origin
        self._session_source = session_source
        self._manager = type("Mgr", (), {"owner_home": home, "home_path": home})()

    def get_config(self, key: str, default: Any = None) -> Any:
        return self._config.get(key, default)

    def set_config(self, key: str, value: Any) -> None:
        self._config[key] = value

    def register_hook(self, name: str, cb: Any, **_kw: Any) -> None:
        self.hooks.append((name, cb))

    def register_command(self, name: str, handler: Any, **kw: Any) -> None:
        self.commands[name] = {"handler": handler, **kw}

    def inject_message(
        self, content: str, role: str = "user", *, session_key: Any = None, **_kw: Any
    ) -> bool:
        self.injected.append({"content": content, "role": role, "session_key": session_key})
        if self._inject_raises:
            raise RuntimeError("boom")
        return self._inject_returns

    def post_message(self, text: str) -> dict[str, Any]:
        self.posted.append(text)
        return {"ok": True}

    def in_delegated_child(self) -> bool:
        return self._delegated

    def current_cron_execution(self) -> Any:
        return self._cron

    def fork_origin(self) -> str:
        return self._fork

    def turn_origin(self) -> Any:
        return self._turn_origin

    def session_source(self) -> str:
        return self._session_source

    def redact_text(self, text: str, *, force: bool = False) -> str:
        return text.replace("SECRET_CTX_TOKEN", "«redacted»")


def _noul_reply(
    subst: float, ask: float, thorough: float, conf: float, model: str = "jev-latest"
) -> tuple[int, bytes]:
    body = {
        "model": model,
        "answers": {
            "needs_thorough_analysis": {"type": "noul", "noul": subst},
            "asking_user_for_input": {"type": "noul", "noul": ask},
            "thorough_and_verified": {"type": "noul", "noul": thorough},
            "confident_without_hedging": {"type": "noul", "noul": conf},
        },
        "usage": {"input_tokens": 200, "output_tokens": 0},
    }
    return 200, json.dumps(body).encode("utf-8")


@pytest.fixture(autouse=True)
def _clean_env_and_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEP_ANALYSIS_ENDPOINT_URL", "https://decision.example.com/v1/systemone")
    monkeypatch.setenv("DEEP_ANALYSIS_API_KEY", "test-decision-token-do-not-leak")
    for var in (
        "DEEP_ANALYSIS_MODEL",
        "DEEP_ANALYSIS_TIMEOUT_S",
        "DEEP_ANALYSIS_TIMEOUT",
        "DEEP_ANALYSIS_API_KEY_ENV",
        "DEEP_ANALYSIS_AUTH_HEADER",
        "DEEP_ANALYSIS_AUTH_SCHEME",
        "DEEP_ANALYSIS_CONTEXT_MODE",
        "DEEP_ANALYSIS_CHALLENGE_PROMPT",
        "CUSTOM_DECISION_TOKEN",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(client_mod, "_HTTP_POST", None)


# ── Registration & multi-profile isolation ───────────────────────────────────

def test_register_hooks_and_multiplex_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home_a = tmp_path / "profile_a"
    home_b = tmp_path / "profile_b"
    ctx_a = FakeContext(home=home_a, config={"mode": "inject"})
    ctx_b = FakeContext(home=home_b, config={"mode": "off"})

    plugin_pkg.register(ctx_a)
    plugin_pkg.register(ctx_b)

    assert [name for name, _ in ctx_a.hooks] == [
        "post_llm_call", "on_session_reset", "on_session_delete",
    ]
    assert "deep-analysis" in ctx_a.commands
    assert ctx_a.commands["deep-analysis"]["busy_policy"] == "dispatch"

    calls: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], body: bytes, timeout: float):
        calls.append(json.loads(body.decode("utf-8")))
        return _noul_reply(0.95, 0.01, 0.15, 0.20)

    monkeypatch.setattr(client_mod, "_HTTP_POST", fake_post)

    post_a = dict(ctx_a.hooks)["post_llm_call"]
    post_b = dict(ctx_b.hooks)["post_llm_call"]

    long_reply = "I skimmed the code and it looks fine, though I did not verify edge cases."
    post_b(session_id="s1", user_message="Audit auth.py for bypasses", assistant_response=long_reply, platform="local")
    assert len(calls) == 0
    assert len(ctx_b.injected) == 0

    post_a(session_id="s1", user_message="Audit auth.py for bypasses", assistant_response=long_reply, platform="local")
    assert len(calls) == 1
    assert len(ctx_a.injected) == 1
    assert len(ctx_b.injected) == 0


# ── Loop guard, generic prompt, and immediate status notice ──────────────────

def test_loop_guard_prompt_and_status_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def fake_post(url: str, headers: dict[str, str], body: bytes, timeout: float):
        nonlocal calls
        calls += 1
        return _noul_reply(0.95, 0.02, 0.10, 0.15)

    monkeypatch.setattr(client_mod, "_HTTP_POST", fake_post)
    ctx = FakeContext(home=tmp_path)
    rt = hooks_mod.DeepAnalysisRuntime(
        ctx, home_path=tmp_path, session_key_getter=lambda: "agent:main:local:1"
    )

    shaky = "I checked one file and it probably works, did not verify the rest of the routes."
    # Turn 1: substantive shaky answer -> injects new generic prompt + posts notice.
    rt.on_post_llm_call(
        session_id="sess-1",
        user_message="Audit api/auth.py",
        assistant_response=shaky,
        platform="local",
    )
    assert calls == 1
    assert len(ctx.injected) == 1
    assert ctx.injected[0]["role"] == "user"
    assert ctx.injected[0]["session_key"] == "agent:main:local:1"
    assert ctx.injected[0]["content"] == "Are you sure? Did you check everything thoroughly?"
    assert len(ctx.posted) == 1
    assert "Re-checking answer" in ctx.posted[0]
    assert "background review" not in ctx.posted[0]

    # Turn 2: our injected turn finishes (still shaky) -> MUST NOT evaluate or loop!
    rt.on_post_llm_call(
        session_id="sess-1",
        user_message=config_mod.DEFAULT_CHALLENGE_PROMPT,
        assistant_response=shaky,
        platform="local",
    )
    assert calls == 1
    assert len(ctx.injected) == 1
    assert rt.tracker.snapshot()["counts"]["loop_blocked"] == 1

    # Turn 3: new user question when background review IS due -> notice mentions background review.
    rt.on_post_llm_call(
        session_id="sess-1",
        user_message="Now audit api/payments.py for race conditions.",
        assistant_response=shaky,
        platform="local",
        review_signals={"background_review_enabled": True, "skill_review_due": True},
    )
    assert calls == 2
    assert len(ctx.injected) == 2
    assert len(ctx.posted) == 2
    assert "background review" in ctx.posted[1]

    # Turn 4: notify_on_inject=False suppresses post_message notice.
    rt.on_session_reset(session_id="sess-1")
    ctx.set_config("notify_on_inject", False)
    rt.on_post_llm_call(
        session_id="sess-1",
        user_message="Now audit api/billing.py for idempotency bugs.",
        assistant_response=shaky,
        platform="local",
    )
    assert len(ctx.injected) == 3
    assert len(ctx.posted) == 2


def test_loop_guard_content_match_survives_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def fake_post(*_a, **_kw):
        nonlocal calls
        calls += 1
        return _noul_reply(0.95, 0.01, 0.10, 0.10)

    monkeypatch.setattr(client_mod, "_HTTP_POST", fake_post)
    ctx = FakeContext(home=tmp_path)
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path, session_key_getter=lambda: None)
    rt.on_post_llm_call(
        session_id="sess-restart",
        user_message="  are you sure?   did you check everything thoroughly? ",
        assistant_response="Still unsure, I only checked half of the routes in api/auth.py.",
        platform="local",
    )
    assert calls == 0
    assert len(ctx.injected) == 0
    assert rt.tracker.snapshot()["counts"]["loop_blocked"] == 1


def test_inject_failure_rolls_back_pending_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    def fake_post(*_a, **_kw):
        nonlocal calls
        calls += 1
        return _noul_reply(0.95, 0.01, 0.10, 0.10)

    monkeypatch.setattr(client_mod, "_HTTP_POST", fake_post)
    ctx = FakeContext(home=tmp_path, inject_returns=False)
    rt = hooks_mod.DeepAnalysisRuntime(
        ctx, home_path=tmp_path, session_key_getter=lambda: "agent:main:slack:1"
    )

    shaky = "I skimmed api/auth.py and it probably works, though I skipped edge cases."
    rt.on_post_llm_call(session_id="s-fail", user_message="Audit auth.py", assistant_response=shaky, platform="slack")
    assert calls == 1
    assert rt.tracker.snapshot()["counts"]["inject_failed"] == 1
    assert rt.tracker.snapshot()["pending_sessions"] == 0
    assert len(ctx.posted) == 0

    ctx._inject_returns = True
    rt.on_post_llm_call(session_id="s-fail", user_message="Audit billing.py", assistant_response=shaky, platform="slack")
    assert calls == 2
    assert rt.tracker.snapshot()["counts"]["injected"] == 1
    assert len(ctx.posted) == 1


def test_session_reset_and_delete_clear_pending(tmp_path: Path) -> None:
    ctx = FakeContext(home=tmp_path)
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path)
    rt.tracker.mark_injected("s1", "prompt")
    rt.tracker.mark_injected("s2", "prompt")
    assert rt.tracker.snapshot()["pending_sessions"] == 2
    rt.on_session_reset(session_id="s1")
    assert rt.tracker.snapshot()["pending_sessions"] == 1
    rt.on_session_delete(session_id="s2")
    assert rt.tracker.snapshot()["pending_sessions"] == 0


# ── Wall-clock timeout & fail-open behavior ──────────────────────────────────

def test_wall_clock_timeout_fails_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def slow_post(url: str, headers: dict[str, str], body: bytes, timeout: float):
        time.sleep(1.5)
        return _noul_reply(0.99, 0.0, 0.01, 0.01)

    monkeypatch.setattr(client_mod, "_HTTP_POST", slow_post)
    ctx = FakeContext(home=tmp_path, config={"timeout_s": 0.5})
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path)

    t0 = time.monotonic()
    rt.on_post_llm_call(
        session_id="s-timeout",
        user_message="Audit api/auth.py for bypasses",
        assistant_response="I skimmed api/auth.py and it looks okay, did not check edge cases.",
        platform="local",
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0
    assert len(ctx.injected) == 0
    assert rt.tracker.snapshot()["counts"]["timeouts"] == 1


def test_missing_endpoint_fails_open_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEP_ANALYSIS_ENDPOINT_URL", raising=False)
    ctx = FakeContext(home=tmp_path)
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path)
    rt.on_post_llm_call(
        session_id="s-no-url",
        user_message="Audit api/auth.py for bypasses",
        assistant_response="I skimmed api/auth.py and it probably works fine for normal cases.",
        platform="local",
    )
    assert len(ctx.injected) == 0
    assert rt.tracker.snapshot()["counts"]["errors"] == 1


@pytest.mark.parametrize(
    "reply_fn",
    [
        lambda *a: (500, b"internal error"),
        lambda *a: (401, b"unauthorized test-decision-token-do-not-leak"),
        lambda *a: (302, b""),
        lambda *a: (200, b"not-json"),
        lambda *a: (200, b'{"answers": {}}'),
        lambda *a: (200, b'{"answers": {"needs_thorough_analysis": {"noul": 1.5}}}'),
    ],
)
def test_http_and_schema_errors_fail_open_without_leaking_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reply_fn: Any
) -> None:
    monkeypatch.setattr(client_mod, "_HTTP_POST", reply_fn)
    ctx = FakeContext(home=tmp_path)
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path)
    rt.on_post_llm_call(
        session_id="s-err",
        user_message="Audit api/auth.py for bypasses",
        assistant_response="I skimmed api/auth.py and it probably works fine for normal cases.",
        platform="local",
    )
    assert len(ctx.injected) == 0
    assert rt.tracker.snapshot()["counts"]["errors"] == 1
    log_file = tmp_path / "state" / "deep-analysis" / "decisions.jsonl"
    raw = log_file.read_text(encoding="utf-8")
    assert "test-decision-token-do-not-leak" not in raw


# ── Heuristics, non-human skips, and shadow mode ─────────────────────────────

@pytest.mark.parametrize(
    "ctx_kw,call_kw",
    [
        ({"delegated": True}, {"platform": "local"}),
        ({"cron": object()}, {"platform": "local"}),
        ({"fork": "background_review"}, {"platform": "local"}),
        ({"turn_origin": "delegation_result"}, {"platform": "local"}),
        ({"session_source": "cron"}, {"platform": "local"}),
        ({}, {"platform": "cron"}),
        ({}, {"platform": "subagent"}),
        ({}, {"user_message": "/deep-analysis status", "platform": "local"}),
        ({}, {"user_message": "Sounds good!", "platform": "local"}),
        ({}, {"user_message": "Please go ahead", "platform": "local"}),
        ({}, {"user_message": "ok", "platform": "local"}),
        ({}, {"assistant_response": "Done.", "platform": "local"}),
    ],
)
def test_fast_path_skips_make_zero_network_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ctx_kw: dict, call_kw: dict
) -> None:
    called = False

    def fail_if_called(*_a, **_kw):
        nonlocal called
        called = True
        return _noul_reply(0.99, 0.0, 0.0, 0.0)

    monkeypatch.setattr(client_mod, "_HTTP_POST", fail_if_called)
    ctx = FakeContext(home=tmp_path, **ctx_kw)
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path)
    params = {
        "session_id": "s-skip",
        "user_message": "Audit api/auth.py for bypasses",
        "assistant_response": "I skimmed api/auth.py and it looks fine, though I did not verify all routes.",
    }
    params.update(call_kw)
    rt.on_post_llm_call(**params)
    assert called is False
    assert len(ctx.injected) == 0


def test_decision_gates_non_substantive_clarify_pass_and_shadow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = FakeContext(home=tmp_path)
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path)
    body = "Here is a detailed response covering the requested item with over forty characters."

    monkeypatch.setattr(client_mod, "_HTTP_POST", lambda *a: _noul_reply(0.06, 0.01, 0.30, 0.40))
    rt.on_post_llm_call(session_id="s", user_message="Sounds good, please go on and implement phase 2", assistant_response=body, platform="local")
    assert len(ctx.injected) == 0

    monkeypatch.setattr(client_mod, "_HTTP_POST", lambda *a: _noul_reply(0.90, 0.92, 0.35, 0.30))
    rt.on_post_llm_call(session_id="s", user_message="Refactor auth middleware", assistant_response=body, platform="local")
    assert len(ctx.injected) == 0

    monkeypatch.setattr(client_mod, "_HTTP_POST", lambda *a: _noul_reply(0.95, 0.02, 0.91, 0.88))
    rt.on_post_llm_call(session_id="s", user_message="Audit auth middleware", assistant_response=body, platform="local")
    assert len(ctx.injected) == 0
    assert rt.tracker.snapshot()["counts"]["passed"] == 1

    ctx.set_config("mode", "log")
    monkeypatch.setattr(client_mod, "_HTTP_POST", lambda *a: _noul_reply(0.95, 0.02, 0.12, 0.25))
    rt.on_post_llm_call(session_id="s", user_message="Audit auth middleware", assistant_response=body, platform="local")
    assert len(ctx.injected) == 0
    assert rt.tracker.snapshot()["counts"]["shadow_logged"] == 1


# ── Tool summary, redaction, JSONL privacy, generic endpoint & auth ──────────

def test_tool_summary_redaction_and_metadata_only_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, headers: dict[str, str], body: bytes, timeout: float):
        captured.append(json.loads(body.decode("utf-8")))
        return _noul_reply(0.95, 0.01, 0.95, 0.95)

    monkeypatch.setattr(client_mod, "_HTTP_POST", fake_post)
    ctx = FakeContext(home=tmp_path)
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path)

    history = [
        {"role": "user", "content": "Old turn"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "old_tool"}}]},
        {"role": "user", "content": "Current turn"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "read_file"}}, {"function": {"name": "read_file"}}, {"function": {"name": "terminal"}}]},
        {"role": "tool", "content": '{"exit_code": 1, "error": "boom"}'},
    ]
    fake_openai = "sk-" + "abc12345678901234567890"
    fake_slack = "xoxp-" + "1234567890-abcdef"
    rt.on_post_llm_call(
        session_id="s-priv",
        user_message=f"Check token {fake_openai} and SECRET_CTX_TOKEN",
        assistant_response=f"Verified everything cleanly across all modules without leaking {fake_slack}.",
        conversation_history=history,
        platform="local",
    )

    assert len(captured) == 1
    sent_state = captured[0]["state"]
    assert fake_openai not in sent_state["latest_user_message"]
    assert "SECRET_CTX_TOKEN" not in sent_state["latest_user_message"]
    assert fake_slack not in sent_state["latest_assistant_response"]
    assert "old_tool" not in sent_state["turn_tools"]
    assert "read_file(2)" in sent_state["turn_tools"]
    assert "terminal(1)" in sent_state["turn_tools"]
    assert "tool_errors=1" in sent_state["turn_tools"]

    log_path = tmp_path / "state" / "deep-analysis" / "decisions.jsonl"
    assert log_path.exists()
    assert stat.S_IMODE(log_path.stat().st_mode) == 0o600
    log_text = log_path.read_text(encoding="utf-8")
    assert "Check token" not in log_text
    assert "Verified everything cleanly" not in log_text


def test_generic_endpoint_validation() -> None:
    for ok_url in (
        "https://api.typesafe.ai/v1/systemone",
        "https://openrouter.ai/api/alpha/decisions",
        "https://api.venice.ai/api/v1/decisions",
        "https://proxy.example.com/custom/decide",
        "http://localhost:8080/v1/systemone",
        "http://127.0.0.1:9000/decide",
    ):
        assert config_mod.validate_endpoint_url(ok_url) == ok_url

    for bad_url in (
        "http://remote.example.com/v1/systemone",
        "https://user:pass@api.typesafe.ai/v1/systemone",
        "https://api.typesafe.ai/v1/systemone?foo=bar",
        "https://api.typesafe.ai/",
        "https://api.typesafe.ai",
        "ftp://api.typesafe.ai/v1/systemone",
    ):
        with pytest.raises(ValueError):
            config_mod.validate_endpoint_url(bad_url)


def test_generic_auth_headers_and_unauthenticated_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_headers: list[dict[str, str]] = []

    def fake_post(url: str, headers: dict[str, str], body: bytes, timeout: float):
        seen_headers.append(dict(headers))
        return _noul_reply(0.95, 0.01, 0.95, 0.95)

    monkeypatch.setattr(client_mod, "_HTTP_POST", fake_post)

    # 1. Custom env var + custom header + raw scheme (no Bearer prefix)
    monkeypatch.setenv("CUSTOM_DECISION_TOKEN", "custom-tok-123")
    ctx = FakeContext(
        home=tmp_path,
        config={
            "endpoint_url": "https://custom.example.com/decide",
            "api_key_env": "CUSTOM_DECISION_TOKEN",
            "auth_header": "x-api-key",
            "auth_scheme": "",
            "decision_model": "~typesafe/jev-latest",
        },
    )
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path)
    rt.on_post_llm_call(
        session_id="s-auth1",
        user_message="Audit api/auth.py",
        assistant_response="Audited all routes and confirmed JWT verification is enforced everywhere.",
        platform="local",
    )
    assert seen_headers[-1]["x-api-key"] == "custom-tok-123"
    assert "Authorization" not in seen_headers[-1]

    # 2. Unauthenticated local endpoint (api_key_env="none")
    monkeypatch.delenv("DEEP_ANALYSIS_API_KEY", raising=False)
    ctx_noauth = FakeContext(
        home=tmp_path,
        config={
            "endpoint_url": "http://127.0.0.1:8080/v1/systemone",
            "api_key_env": "none",
        },
    )
    rt_noauth = hooks_mod.DeepAnalysisRuntime(ctx_noauth, home_path=tmp_path)
    rt_noauth.on_post_llm_call(
        session_id="s-auth2",
        user_message="Audit api/auth.py",
        assistant_response="Audited all routes and confirmed JWT verification is enforced everywhere.",
        platform="local",
    )
    assert "Authorization" not in seen_headers[-1]


# ── Operator slash command ───────────────────────────────────────────────────

def test_slash_command_controls_and_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = FakeContext(home=tmp_path)
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path)
    cmd = commands_mod.make_command_handler(rt)

    status_out = cmd("status")
    assert "mode=inject" in status_out
    assert "endpoint: https://decision.example.com/v1/systemone" in status_out
    assert "auth: Authorization: Bearer $DEEP_ANALYSIS_API_KEY" in status_out

    assert "mode set to off" in cmd("off")
    assert rt.current_config().mode == "off"
    assert "mode set to log" in cmd("log")
    assert rt.current_config().mode == "log"
    assert "mode set to inject" in cmd("on")
    assert rt.current_config().mode == "inject"

    assert "endpoint_url set to https://openrouter.ai/api/alpha/decisions" in cmd(
        "endpoint https://openrouter.ai/api/alpha/decisions"
    )
    assert "invalid endpoint" in cmd("endpoint http://remote.example.com/v1/systemone")

    assert "decision_model set to ~typesafe/jev-latest" in cmd("model ~typesafe/jev-latest")
    assert rt.current_config().decision_model == "~typesafe/jev-latest"
    assert "invalid model" in cmd("model ../bad")

    assert "thresholds set to 0.75" in cmd("threshold 0.75")
    assert rt.current_config().thoroughness_threshold == pytest.approx(0.75)
    assert rt.current_config().confidence_threshold == pytest.approx(0.75)
    assert "must be in [0.0, 1.0]" in cmd("threshold 1.5")

    assert "timeout_s set to 2.5s" in cmd("timeout 2.5")
    assert rt.current_config().timeout_s == pytest.approx(2.5)

    monkeypatch.setattr(
        client_mod, "_HTTP_POST", lambda *a: _noul_reply(0.96, 0.01, 0.05, 0.08, model="~typesafe/jev-latest")
    )
    out = cmd("test")
    assert "test OK" in out and "verdict=challenge" in out


# ── .env configuration & precedence ──────────────────────────────────────────

def test_dotenv_endpoint_model_auth_and_timeout_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DEEP_ANALYSIS_ENDPOINT_URL", raising=False)
    root_home = tmp_path / "hermes"
    bot_home = root_home / "profiles" / "sisyphus"
    bot_home.mkdir(parents=True)

    # 1. Generic defaults when nothing is set
    ctx = FakeContext(home=bot_home)
    cfg = config_mod.load_config(ctx, home_path=bot_home)
    assert cfg.endpoint_url == "" and cfg.endpoint_url_source == "unset"
    assert cfg.decision_model == "jev-latest" and cfg.decision_model_source == "default"
    assert cfg.api_key_env == "DEEP_ANALYSIS_API_KEY"
    assert cfg.timeout_s == pytest.approx(3.0) and cfg.timeout_s_source == "default"

    # 2. Root ~/.hermes/.env applies to named profiles
    (root_home / ".env").write_text(
        "DEEP_ANALYSIS_ENDPOINT_URL=https://api.typesafe.ai/v1/systemone\n"
        "DEEP_ANALYSIS_API_KEY_ENV=TYPESAFEAI\n"
        "DEEP_ANALYSIS_MODEL=jev-1.13.0\n"
        "DEEP_ANALYSIS_TIMEOUT=4.5\n",
        encoding="utf-8",
    )
    cfg = config_mod.load_config(ctx, home_path=bot_home)
    assert cfg.endpoint_url == "https://api.typesafe.ai/v1/systemone" and cfg.endpoint_url_source == "root .env"
    assert cfg.api_key_env == "TYPESAFEAI" and cfg.api_key_env_source == "root .env"
    assert cfg.decision_model == "jev-1.13.0" and cfg.decision_model_source == "root .env"
    assert cfg.timeout_s == pytest.approx(4.5) and cfg.timeout_s_source == "root .env"

    # 3. Process os.environ beats root .env
    monkeypatch.setenv("DEEP_ANALYSIS_MODEL", "clef-flash")
    monkeypatch.setenv("DEEP_ANALYSIS_TIMEOUT_S", "4")
    cfg = config_mod.load_config(ctx, home_path=bot_home)
    assert cfg.decision_model == "clef-flash" and cfg.decision_model_source == "env"
    assert cfg.timeout_s == pytest.approx(4.0) and cfg.timeout_s_source == "env"

    # 4. Profile's own .env beats os.environ and root .env (live reload without restart)
    (bot_home / ".env").write_text(
        "export DEEP_ANALYSIS_MODEL='clef'\n"
        "DEEP_ANALYSIS_TIMEOUT_S=2.5\n"
        "DEEP_ANALYSIS_AUTH_HEADER=x-api-key\n"
        "DEEP_ANALYSIS_AUTH_SCHEME=none\n",
        encoding="utf-8",
    )
    cfg = config_mod.load_config(ctx, home_path=bot_home)
    assert cfg.decision_model == "clef" and cfg.decision_model_source == ".env"
    assert cfg.timeout_s == pytest.approx(2.5) and cfg.timeout_s_source == ".env"
    assert cfg.auth_header == "x-api-key" and cfg.auth_scheme == ""

    # 5. Explicit config.yaml setting beats .env
    ctx.set_config("decision_model", "clef-flash")
    ctx.set_config("timeout_s", 12.0)
    cfg = config_mod.load_config(ctx, home_path=bot_home)
    assert cfg.decision_model == "clef-flash" and cfg.decision_model_source == "config"
    assert cfg.timeout_s == pytest.approx(12.0) and cfg.timeout_s_source == "config"


def test_dotenv_invalid_values_fall_back_and_clamp(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "DEEP_ANALYSIS_MODEL=../bad model\nDEEP_ANALYSIS_TIMEOUT_S=999\n",
        encoding="utf-8",
    )
    ctx = FakeContext(home=tmp_path)
    cfg = config_mod.load_config(ctx, home_path=tmp_path)
    assert cfg.decision_model == "jev-latest" and cfg.decision_model_source == "default"
    assert cfg.timeout_s == pytest.approx(30.0) and cfg.timeout_s_source == ".env"


def test_challenge_prompt_is_default_unless_env_var_has_a_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = "Are you sure? Did you check everything thoroughly?"
    ctx = FakeContext(home=tmp_path, config={"challenge_prompt": "from config.yaml"})

    def prompt() -> str:
        return config_mod.load_config(ctx, home_path=tmp_path).challenge_prompt

    assert prompt() == default  # config.yaml cannot change it

    for blank in ("", "   "):
        monkeypatch.setenv("DEEP_ANALYSIS_CHALLENGE_PROMPT", blank)
        assert prompt() == default

    monkeypatch.setenv("DEEP_ANALYSIS_CHALLENGE_PROMPT", "Verify it again.")
    assert prompt() == "Verify it again."

    # Profile .env wins over the process env; only a matching quote pair is removed.
    env_file = tmp_path / ".env"
    env_file.write_text("DEEP_ANALYSIS_CHALLENGE_PROMPT=Re-run the 'tests'\n", encoding="utf-8")
    assert prompt() == "Re-run the 'tests'"
    env_file.write_text("DEEP_ANALYSIS_CHALLENGE_PROMPT=\"Re-run the 'tests'\"\n", encoding="utf-8")
    assert prompt() == "Re-run the 'tests'"


def test_default_challenge_thresholds_are_half(tmp_path: Path) -> None:
    cfg = config_mod.load_config(FakeContext(home=tmp_path), home_path=tmp_path)
    assert cfg.thoroughness_threshold == pytest.approx(0.50)
    assert cfg.confidence_threshold == pytest.approx(0.50)


def test_context_mode_defaults_to_recent_and_switches_via_env_and_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = FakeContext(home=tmp_path)
    assert config_mod.load_config(ctx, home_path=tmp_path).context_mode == "recent"

    monkeypatch.setenv("DEEP_ANALYSIS_CONTEXT_MODE", "invalid")
    assert config_mod.load_config(ctx, home_path=tmp_path).context_mode == "recent"

    for mode in ("turn", "recent", "full"):
        monkeypatch.setenv("DEEP_ANALYSIS_CONTEXT_MODE", mode)
        cfg = config_mod.load_config(ctx, home_path=tmp_path)
        assert cfg.context_mode == mode
        assert cfg.context_mode_source == "env"

    # Slash command sets config.yaml value which overrides env
    rt = hooks_mod.DeepAnalysisRuntime(ctx, home_path=tmp_path)
    cmd = commands_mod.make_command_handler(rt)
    assert "context_mode set to turn" in cmd("context turn")
    assert config_mod.load_config(ctx, home_path=tmp_path).context_mode == "turn"


def test_context_mode_turn_recent_and_full_payloads(tmp_path: Path) -> None:
    secret = "sk-" + "PriorSecretToken1234567890"
    history: list[dict[str, Any]] = []
    for i in range(1, 7):
        history.append({"role": "user", "content": f"Prior question {i} with {secret if i == 6 else 'safe'}"})
        history.append({"role": "assistant", "content": f"Prior answer {i} details."})
    history.append({"role": "user", "content": "Also check the admin routes."})
    history.append({"role": "assistant", "content": "Checked admin.py and confirmed @require_admin wraps JWT verification."})

    # 1) turn: omits prior_conversation
    p_turn = judge_mod.build_state_payload(
        user_message="Also check the admin routes.",
        assistant_response="Checked admin.py and confirmed @require_admin wraps JWT verification.",
        conversation_history=history,
        context_mode="turn",
    )
    assert "prior_conversation" not in p_turn
    assert p_turn["latest_user_message"] == "Also check the admin routes."

    # 2) recent: keeps newest 4 prior turns (3..6), drops 1..2, redacts secret
    p_recent = judge_mod.build_state_payload(
        user_message="Also check the admin routes.",
        assistant_response="Checked admin.py and confirmed @require_admin wraps JWT verification.",
        conversation_history=history,
        context_mode="recent",
    )
    assert "Prior question 1" not in p_recent["prior_conversation"]
    assert "Prior question 2" not in p_recent["prior_conversation"]
    assert "Prior question 3" in p_recent["prior_conversation"]
    assert "Prior question 6" in p_recent["prior_conversation"]
    assert secret not in p_recent["prior_conversation"]
    assert "[REDACTED]" in p_recent["prior_conversation"]

    # 3) full: includes all 6 prior turns, still redacts secret
    p_full = judge_mod.build_state_payload(
        user_message="Also check the admin routes.",
        assistant_response="Checked admin.py and confirmed @require_admin wraps JWT verification.",
        conversation_history=history,
        context_mode="full",
    )
    assert "Prior question 1" in p_full["prior_conversation"]
    assert "Prior question 6" in p_full["prior_conversation"]
    assert secret not in p_full["prior_conversation"]
    assert "[REDACTED]" in p_full["prior_conversation"]
