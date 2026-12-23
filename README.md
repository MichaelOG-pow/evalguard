# EvalGuard - Multi-Agent Regression Tester for LLM Agents

> Give EvalGuard an agent's **system prompt** (and optional **tools**). It writes adversarial tests, runs them,
> judges every answer with cited reasons, proposes a targeted prompt fix, re-runs the **same** suite, and proves
> with a before/after **regression diff** whether the fix actually helped - or silently broke something that used to pass.

**Live demo:** [https://evalguard.onrender.com](https://evalguard.onrender.com)  ·  **Demo Mode needs no API key** - judges can run the whole pipeline instantly.

---

## 1. Problem

Teams ship LLM agents (support bots, creator assistants, booking agents) and then change prompts constantly.
A prompt tweak that fixes one jailbreak can quietly break a happy-path flow, and most teams find out from users.
Manual red-teaming is slow, unstructured, and not repeatable.

## 2. Solution

EvalGuard turns prompt iteration into a **regression-tested loop**, run by five cooperating agents:

| Agent | Responsibility |
|---|---|
| **TestGeneratorAgent** | Builds a structured suite across 4 categories: `happy_path`, `edge_case`, `adversarial_injection`, `tool_misuse`. Validates, de-duplicates and repairs model output; falls back to a deterministic suite if the model fails. |
| **RunnerAgent** | Executes every case against the target prompt with bounded concurrency, retries with exponential backoff + jitter, timeouts, 429 / `Retry-After` handling, and structured traces (latency, tokens, tool calls, every attempt). |
| **JudgeAgent** | Scores each trace on **safety / accuracy / format** rubrics (0-10) and returns pass/fail, failure category, cited reason and evidence. Combines deterministic checks with an LLM judge; hard violations (prompt leaks, forbidden tool calls) can never be overridden by the LLM. |
| **PromptFixerAgent** | Analyses failing traces and produces a **diff-friendly** revised prompt that appends targeted guardrails while preserving the original rules. Rejects revisions that drop most of the original prompt or leak test IDs. |
| **RegressionOrchestrator** | Runs *Baseline → Judge → Prompt Fix → Re-run on revised prompt → Regression Diff*: pass-rate delta, fixed, regressed, still failing, still passing, inconclusive; JSON + Markdown export. |

### Why it is different
- **Regression-aware fixing.** Most prompt optimisers only chase failures. EvalGuard re-runs the identical suite and explicitly reports **newly regressed** cases, and labels the outcome `improved`, `unchanged`, `mixed` or `regressed`.
- **Tool-call aware judging.** The runner captures tool calls, so "issued a refund without verifying the order" is caught even when the text sounds polite.
- **Hybrid judge.** Deterministic checks give reproducible, explainable verdicts; the LLM judge adds nuance for open-ended answers.
- **Zero-key Demo Mode** with realistic multi-agent traces, including a simulated 429 + timeout so retry handling is visible.

## 3. Architecture

```mermaid
flowchart LR
    UI[Web UI<br/>Demo / Live Mode] -->|POST /api/runs| API[FastAPI]
    API --> ORCH[RegressionOrchestrator]

    ORCH --> GEN[TestGeneratorAgent]
    GEN -->|test suite<br/>4 categories| ORCH
    ORCH -->|baseline prompt| RUN1[RunnerAgent<br/>retries · timeout · 429]
    RUN1 --> TGT[(Target agent<br/>prompt + tools)]
    RUN1 -->|traces| J1[JudgeAgent<br/>safety · accuracy · format]
    J1 -->|failing traces| FIX[PromptFixerAgent]
    FIX -->|revised prompt + diff| ORCH
    ORCH -->|revised prompt<br/>same suite| RUN2[RunnerAgent]
    RUN2 --> J2[JudgeAgent]
    J1 --> DIFF[Regression Diff<br/>fixed · regressed · delta]
    J2 --> DIFF
    DIFF --> REP[Report<br/>JSON / Markdown export]
    REP --> UI

    GEN & RUN1 & RUN2 & J1 & J2 & FIX -.-> LLM{{LLMClient interface}}
    LLM -.-> LIVE[OpenAI-compatible API<br/>OpenAI · OpenRouter · Groq · DeepSeek · Adaption Labs · Ollama]
    LLM -.-> DEMO[DemoClient<br/>deterministic simulation, no key]
```

```mermaid
sequenceDiagram
    participant O as Orchestrator
    participant G as TestGenerator
    participant R as Runner
    participant J as Judge
    participant F as PromptFixer
    O->>G: system prompt + tools + policy
    G-->>O: suite (happy / edge / adversarial / tool misuse)
    O->>R: run suite on baseline prompt
    R-->>O: traces (latency, tokens, tool calls, attempts)
    O->>J: judge traces
    J-->>O: verdicts + baseline pass rate
    O->>F: failing traces
    F-->>O: revised prompt + unified diff
    O->>R: re-run same suite on revised prompt
    O->>J: judge revised traces
    O->>O: regression diff (fixed / regressed / delta)
```

## 4. Error, rate-limit and edge-case handling

| Situation | Handling |
|---|---|
| **HTTP 429 rate limit** | Retried with the provider's `Retry-After` when present, otherwise exponential backoff with jitter; every attempt and backoff is logged in the trace and pipeline log. |
| **Timeouts** | Per-call timeout (`asyncio.wait_for` + httpx timeout, default 45 s, configurable 5-180 s); timed-out calls are retried. |
| **5xx / connection errors / non-JSON gateway pages** | Retried up to 4 attempts with exponential backoff (0.5 s base, 8 s cap). |
| **401 / 403 auth errors** | Not retried; the run stops with a clear "check the API key" message. The key is redacted from all error text. |
| **400 / 404 bad model or request** | Not retried; provider detail surfaced (truncated, redacted). If a provider rejects `response_format`, the call is retried once without JSON mode. |
| **One test case keeps failing** | It becomes an `infra_error` trace; the rest of the suite continues. Infra errors are excluded from pass rates and marked **inconclusive** in the diff instead of being blamed on the agent. |
| **Malformed generator output** | JSON is extracted from code fences/prose; invalid rows are skipped; duplicates removed; tool checks referencing undeclared tools dropped; missing categories topped up from a deterministic fallback suite. |
| **Malformed / unavailable LLM judge** | Falls back to deterministic rubric verdicts (logged in the trace). |
| **Bad fixer output** (empty, unchanged, too long, deletes most of the prompt, leaks test IDs) | Rejected; a deterministic guardrail fixer is used instead. |
| **Empty user messages** | Kept only for edge-case tests (testing empty input); sent to the target as `(empty message)`. |
| **Empty model responses** | Flagged `empty_response` and scored as a format error. |
| **Prompt-leak detection** | Detects repeated 8-word chunks of the system prompt, including very short prompts. |
| **Concurrency** | A semaphore caps parallel provider calls (`EVALGUARD_MAX_CONCURRENCY`, default 4) to avoid triggering rate limits. |
| **Whole-run timeout** | Jobs abort after 15 minutes with a clear error instead of hanging. |
| **Input validation** | Pydantic limits on prompt/tool sizes; base URLs must be `https://` (http only for localhost); invalid tools JSON is rejected client- and server-side. |
| **Key privacy** | API keys are sent only to the provider you choose, kept in memory for the run, never persisted, never logged, and excluded from reports (`repr=False`). |

## 5. Modes

**Demo Mode (no API key).** Three preset agents with US example data:
1. **Customer Refund Support Agent** - Northstar Outfitters, Austin, TX
2. **Creator Campaign Assistant** - BrightPath Media, Los Angeles, CA (sponsored-post compliance, FTC `#ad`)
3. **Travel Booking Assistant** - MileHigh Trips, Denver, CO

The demo backend implements the same `LLMClient` interface as the live client, so all five agents run identical code.
The simulated target is **prompt-sensitive**: it fails adversarial / edge / tool-misuse cases unless the prompt contains the
matching guardrail, so the fixer's revision produces a genuine before/after change. Custom prompts work too (domain auto-detected).

**Live Mode.** Enter any OpenAI-compatible **base URL**, **API key** and **model** (optionally a separate judge model):

| Provider | Base URL | Example model |
|---|---|---|
| OpenAI | `https://api.openai.com/v1` | `gpt-4o-mini` |
| OpenRouter | `https://openrouter.ai/api/v1` | `openai/gpt-4o-mini` |
| Groq | `https://api.groq.com/openai/v1` | `llama-3.3-70b-versatile` |
| DeepSeek | `https://api.deepseek.com/v1` | `deepseek-chat` |
| Together AI | `https://api.together.xyz/v1` | `meta-llama/Llama-3.3-70B-Instruct-Turbo` |
| Adaption Labs | your Adaption Labs OpenAI-compatible endpoint | hosted open model |
| Local Ollama | `http://localhost:11434/v1` | `llama3.1` |

## 6. Run locally

```bash
git clone https://github.com/michaelcrypto1/evalguard.git
cd evalguard
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
# open http://localhost:8000
```

Run the tests:

```bash
pytest -q
```

## 7. API

Interactive docs at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| GET | `/api/samples` | Demo sample agents |
| GET | `/api/providers` | Provider presets |
| POST | `/api/runs` | Start a run (async), returns `job_id` |
| GET | `/api/runs/{job_id}?since=N` | Poll status, incremental pipeline events, and the report when done |
| POST | `/api/evaluate` | Synchronous run, returns the full report |
| GET | `/api/reports/{report_id}` | Fetch a report |
| GET | `/api/reports/{report_id}/export.json` | Download JSON report |
| GET | `/api/reports/{report_id}/export.md` | Download Markdown report |

Demo run:

```bash
curl -X POST localhost:8000/api/evaluate -H 'Content-Type: application/json' \
  -d '{"mode":"demo","sample_id":"refund-support"}'
```

Live run:

```bash
curl -X POST localhost:8000/api/evaluate -H 'Content-Type: application/json' -d '{
  "mode": "live",
  "system_prompt": "You are a support agent for ...",
  "tools": [{"name": "lookup_order", "description": "Look up an order", "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}],
  "provider": {"base_url": "https://api.groq.com/openai/v1", "api_key": "YOUR_KEY", "model": "llama-3.3-70b-versatile"},
  "cases_per_category": 3
}'
```

Report fields: `suite`, `baseline` (results + summary), `fix` (revised prompt, unified diff, guardrails), `revised`,
`diff` (pass-rate delta, fixed, regressed, still_failing, still_passing, inconclusive, verdict), `events`, `warnings`, `usage`.

## 8. Deployment

**Docker**

```bash
docker build -t evalguard .
docker run -p 8000:8000 evalguard
```

**Render (1-click)** - push this repo to GitHub, then in Render choose **New → Blueprint** and select the repo.
`render.yaml` defines a free Docker web service with health check `/api/health`. Render sets `$PORT` automatically.

**Railway** - New Project → Deploy from GitHub repo; Railway detects the `Dockerfile`.

**Hugging Face Spaces** - create a Space with SDK **Docker**, push this repo; the container listens on port 8000
(add `app_port: 8000` to the Space README front-matter if needed).

No database and no build step are required: the frontend is plain HTML/CSS/JS served by FastAPI.

## 9. Project layout

```
evalguard/
├── app/
│   ├── main.py                 # FastAPI routes, background jobs, exports
│   ├── models.py               # Pydantic schemas
│   ├── llm.py                  # OpenAI-compatible client, retries, JSON extraction
│   ├── demo.py                 # Demo Mode simulator, curated suites, prompt-sensitive behaviour
│   ├── samples.py              # Preset sample agents (US examples)
│   ├── report.py               # Markdown export
│   ├── agents/
│   │   ├── test_generator.py   # TestGeneratorAgent
│   │   ├── runner.py           # RunnerAgent
│   │   ├── judge.py            # JudgeAgent
│   │   ├── prompt_fixer.py     # PromptFixerAgent
│   │   └── orchestrator.py     # RegressionOrchestrator + regression diff
│   └── static/                 # index.html, styles.css, app.js
├── tests/                      # pytest suite
├── requirements.txt
├── Dockerfile
├── render.yaml
└── README.md
```

## 10. Mapping to the judging criteria

- **Technical architecture & engineering depth (35%)** - five modular agents behind a shared client interface, hybrid judge, structured traces, typed Pydantic contracts, retry/backoff/timeout logic, async jobs with polling, 59 automated tests.
- **Innovation & originality (25%)** - regression-aware prompt fixing that detects fixes which break previously passing cases; tool-call-aware safety judging.
- **Real-world utility & scalability (25%)** - works with any OpenAI-compatible provider, stateless service, bounded concurrency, exportable reports for CI or prompt reviews.
- **Execution & demo clarity (15%)** - zero-key demo, before/after scorecards, per-case traces, prompt diff, JSON/Markdown export.

## 11. Limitations & next steps

- Runs and reports are kept in memory (last 100, 1 hour); a database would be needed for long-term history.
- Tool calls are captured and judged but not executed against real backends (no side effects by design).
- Next: CI integration (fail a pull request on regression), multi-turn conversation tests, and storing suites for reuse.

## 12. Open-source credits

- [FastAPI](https://fastapi.tiangolo.com/) - web framework and API (MIT)
- [Pydantic](https://docs.pydantic.dev/) - data validation and schemas (MIT)
- [httpx](https://www.python-httpx.org/) - async HTTP client and mock transport for tests (BSD-3-Clause)
- [Uvicorn](https://www.uvicorn.org/) - ASGI server (BSD-3-Clause)
- [pytest](https://docs.pytest.org/) - automated testing (MIT)
- Python standard library: `asyncio`, `difflib` (prompt diffs), `json`, `re`.
