# deep-analysis (Hermes Agent Plugin)

Automated thoroughness check at the end of substantive agent turns using any **System One-compatible calibrated decision model endpoint** (TypeSafe Jev, OpenRouter Decisions, Venice Decisions, OpenCode Zen, LiteLLM `/v1/systemone`, or self-hosted decision servers).

## Why

Agents often stop after a shallow or hedged answer that immediately improves when you reply *"Are you sure? Did you check everything thoroughly?"*. Rather than using a slow generative LLM judge that invents uncalibrated confidence scores, `deep-analysis` queries a fast calibrated decision model (`noul` probabilities in `[0, 1]`, typically 300-600 ms, 0 output tokens) and applies deterministic thresholds in plain Python.

## How it works

On `post_llm_call`:

1. **Fast deterministic skips (0 ms, 0 requests):**
   - Skips `mode: off`, delegated subagents, cron jobs, detached forks, internal turns (`turn_origin != None`), non-interactive platforms, slash commands, short continuation prompts (`"ok"`, `"sounds good"`, `"go ahead"`), and short replies.
   - **Two-layer loop guard:** tracks per-session pending state (always blocks the very next turn after an injection) plus a restart-safe normalized prompt match, guaranteeing at most **one** injected follow-up per user turn.
2. **Calibrated decision call (keep-alive HTTPS, hard wall-clock fail-open timeout):**
   - Sends redacted `user_message`, `assistant_response`, and a compact current-turn `turn_tools` summary with four `noul` questions:
     - `needs_thorough_analysis` (skips trivial lookups & longer continuations when `< 0.55`)
     - `asking_user_for_input` (skips clarifying-question replies when `>= 0.60`)
     - `thorough_and_verified` (challenges when `< 0.50`)
     - `confident_without_hedging` (challenges when `< 0.50`)
   - Fails open immediately on any timeout (default `3.0s`), network error, redirect, HTTP error, or malformed response.
3. **Follow-up injection + instant notice:**
   - Queues `"Are you sure? Did you check everything thoroughly?"` into the active session via `ctx.inject_message(...)`.
   - Posts a brief status line via `ctx.post_message(...)` so you immediately know a re-check was queued (and whether it is waiting for Hermes's automatic background skill/memory review).

## Installation

1. Copy or symlink this directory into `~/.hermes/plugins/deep-analysis`.
2. Enable the plugin and grant gateway injection (required for Desktop, TUI, Slack, and other gateway surfaces):

```bash
hermes plugins enable deep-analysis --no-allow-tool-override
hermes config set plugins.entries.deep-analysis.allow_gateway_injection true
```

3. Configure your decision endpoint, token, and model in `.env` (see `.env.example`) **or** in `config.yaml`.

## Configuration

Every connection setting works via `.env` (re-read live on each turn, no restart required) or `plugins.entries.deep-analysis.settings.*` in `config.yaml`.

**Precedence (highest first):** explicit `config.yaml` setting > profile `.env` > process `os.environ` > root `~/.hermes/.env` (for named profiles) > built-in defaults.

### Environment variables (`.env`)

| Variable | Default | Description |
|---|---|---|
| `DEEP_ANALYSIS_ENDPOINT_URL` | *(required)* | Decision API URL (`https://...`, or `http://localhost:...` for local servers) |
| `DEEP_ANALYSIS_API_KEY` | *(required unless `api_key_env=none`)* | API token sent to the endpoint |
| `DEEP_ANALYSIS_API_KEY_ENV` | `DEEP_ANALYSIS_API_KEY` | Name of an existing env var holding the token (e.g. `TYPESAFEAI`, `OPENROUTER_API_KEY`, `LITELLM_API_KEY`, or `none` for unauthenticated endpoints) |
| `DEEP_ANALYSIS_AUTH_HEADER` | `Authorization` | HTTP header name for the token |
| `DEEP_ANALYSIS_AUTH_SCHEME` | `Bearer` | Prefix before the token (`none` / `raw` / `""` sends the raw token) |
| `DEEP_ANALYSIS_MODEL` | `jev-latest` | Model id sent in the request payload |
| `DEEP_ANALYSIS_TIMEOUT_S` | `3.0` | Hard wall-clock fail-open timeout in seconds (alias `DEEP_ANALYSIS_TIMEOUT`, clamped to `0.5..30.0`) |

### Example endpoints

```dotenv
# TypeSafe System One
DEEP_ANALYSIS_ENDPOINT_URL=https://api.typesafe.ai/v1/systemone
DEEP_ANALYSIS_API_KEY=...
DEEP_ANALYSIS_MODEL=jev-latest

# OpenRouter Decisions API
DEEP_ANALYSIS_ENDPOINT_URL=https://openrouter.ai/api/alpha/decisions
DEEP_ANALYSIS_API_KEY_ENV=OPENROUTER_API_KEY
DEEP_ANALYSIS_MODEL=~typesafe/jev-latest

# Venice Decisions API
DEEP_ANALYSIS_ENDPOINT_URL=https://api.venice.ai/api/v1/decisions
DEEP_ANALYSIS_API_KEY=...
DEEP_ANALYSIS_MODEL=jev-latest

# OpenCode Zen
DEEP_ANALYSIS_ENDPOINT_URL=https://opencode.ai/zen/v1/systemone
DEEP_ANALYSIS_API_KEY=...
DEEP_ANALYSIS_MODEL=jev-1.13-free

# Self-hosted / LiteLLM proxy
DEEP_ANALYSIS_ENDPOINT_URL=https://your-litellm.example.com/v1/systemone
DEEP_ANALYSIS_API_KEY_ENV=LITELLM_API_KEY
DEEP_ANALYSIS_MODEL=clef
```

### `config.yaml` settings

```yaml
plugins:
  enabled:
    - deep-analysis
  entries:
    deep-analysis:
      allow_tool_override: false
      allow_gateway_injection: true
      settings:
        mode: inject                    # inject | log | off
        context_mode: recent            # turn | recent | full (or DEEP_ANALYSIS_CONTEXT_MODE)
        endpoint_url: https://api.typesafe.ai/v1/systemone
        api_key_env: DEEP_ANALYSIS_API_KEY
        auth_header: Authorization
        auth_scheme: Bearer
        decision_model: jev-latest
        timeout_s: 3.0
        notify_on_inject: true
        min_substantive_prob: 0.55
        max_asking_user_prob: 0.60
        thoroughness_threshold: 0.50
        confidence_threshold: 0.50
        min_response_chars: 40
```

### Custom challenge prompt

The injected text is `Are you sure? Did you check everything thoroughly?`. To change it, set a non-blank `DEEP_ANALYSIS_CHALLENGE_PROMPT` in `.env` or the process environment (same lookup order as the other variables: profile `.env`, environment, shared root `.env`). It is not a `config.yaml` setting.

```bash
DEEP_ANALYSIS_CHALLENGE_PROMPT="Verify your claims against the source before finishing."
```

## Slash command

```
/deep-analysis status
/deep-analysis on | log | off
/deep-analysis context <turn|recent|full>
/deep-analysis endpoint <https-url>
/deep-analysis model <model-id>
/deep-analysis threshold <0.0-1.0>
/deep-analysis timeout <seconds>
/deep-analysis test
```

## Privacy & security

- Pure Python stdlib (`http.client`, `ssl`, `json`, `threading`) — zero third-party packages.
- Refuses all HTTP 3xx redirects so tokens can never leak cross-host.
- Rejects cleartext `http://` for non-loopback hosts, embedded URL credentials, and query strings.
- Redacts prompts and responses via `ctx.redact_text(..., force=True)` plus regex secret scrubbing before outbound requests.
- Writes metadata-only decision logs (`0600`) to `<profile_home>/state/deep-analysis/decisions.jsonl` (scores, verdicts, latency — never prompt text, response text, or keys).

## Note on Hermes background reviews

Hermes wraps plugin-injected turns in `turn_waits_for_background_work`, so if an automatic background skill/memory review triggers on the exact turn being challenged, Hermes waits for that review to finish (or until you send a message) before executing the injected follow-up. When this happens, `deep-analysis` notes it in the immediate chat notice.

## Development & testing

```bash
pytest tests
```

## License

MIT — see [LICENSE](LICENSE).
