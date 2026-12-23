"""EvalGuard FastAPI application."""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from . import __version__
from .agents.orchestrator import RegressionOrchestrator
from .demo import DemoClient
from .llm import LLMAuthError, LLMError, OpenAICompatibleClient, RetryPolicy
from .models import EvalReport, PipelineEvent, RunRequest
from .report import to_markdown
from .samples import list_samples

STATIC = Path(__file__).parent / "static"
MAX_CONCURRENCY = int(os.environ.get("EVALGUARD_MAX_CONCURRENCY", "4"))
MAX_RUNS = 100
RUN_TTL_S = 3600

app = FastAPI(title="EvalGuard", version=__version__,
              description="Multi-agent regression testing for LLM agents.")

RUNS: "OrderedDict[str, dict[str, Any]]" = OrderedDict()
REPORTS: "OrderedDict[str, EvalReport]" = OrderedDict()


def _trim(store: OrderedDict) -> None:
    while len(store) > MAX_RUNS:
        store.popitem(last=False)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    return resp


@app.get("/api/health")
async def health():
    return {"status": "ok", "version": __version__}


@app.get("/api/samples")
async def samples():
    return {"samples": list_samples()}


@app.get("/api/providers")
async def providers():
    return {"providers": [
        {"name": "OpenAI", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
        {"name": "OpenRouter", "base_url": "https://openrouter.ai/api/v1", "model": "openai/gpt-4o-mini"},
        {"name": "Groq", "base_url": "https://api.groq.com/openai/v1", "model": "llama-3.3-70b-versatile"},
        {"name": "DeepSeek", "base_url": "https://api.deepseek.com/v1", "model": "deepseek-chat"},
        {"name": "Together AI", "base_url": "https://api.together.xyz/v1", "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo"},
        {"name": "Local (Ollama)", "base_url": "http://localhost:11434/v1", "model": "llama3.1"},
    ]}


async def _execute(job_id: str, req: RunRequest) -> None:
    job = RUNS[job_id]
    clients = []
    try:
        if req.mode == "demo":
            client = DemoClient()
            judge_client = client
        else:
            p = req.provider
            retry = RetryPolicy(timeout_s=p.timeout_s)
            client = OpenAICompatibleClient(p.base_url, p.api_key, p.model, retry=retry)
            judge_client = client
            if p.judge_model and p.judge_model != p.model:
                judge_client = OpenAICompatibleClient(p.base_url, p.api_key, p.judge_model, retry=retry)
        clients = list({id(c): c for c in (client, judge_client)}.values())

        def on_event(ev: PipelineEvent) -> None:
            job["events"].append(ev.model_dump(mode="json"))

        orch = RegressionOrchestrator(client, demo=req.mode == "demo", judge_client=judge_client,
                                      max_concurrency=MAX_CONCURRENCY, on_event=on_event)
        report = await asyncio.wait_for(orch.run(req), timeout=900)
        REPORTS[report.run_id] = report
        _trim(REPORTS)
        job.update(status="done", report_id=report.run_id)
    except asyncio.TimeoutError:
        job.update(status="error", error="Evaluation timed out after 15 minutes.")
    except LLMAuthError as exc:
        job.update(status="error", error=str(exc))
    except LLMError as exc:
        job.update(status="error", error=f"Provider error: {exc}")
    except ValueError as exc:
        job.update(status="error", error=str(exc))
    except Exception as exc:  # never leak internals/keys
        job.update(status="error", error=f"Unexpected error: {type(exc).__name__}")
    finally:
        for c in clients:
            try:
                await c.aclose()
            except Exception:
                pass


def _validate(req: RunRequest) -> None:
    if req.mode == "live":
        if not req.provider or not req.provider.model.strip():
            raise HTTPException(422, "Live mode requires provider settings (base URL and model).")
        if not req.system_prompt.strip() and not req.sample_id:
            raise HTTPException(422, "Provide a system prompt for the agent under test.")
    elif not req.sample_id and not req.system_prompt.strip():
        raise HTTPException(422, "Pick a sample agent or provide a system prompt.")
    for t in req.tools:
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        if not isinstance(fn, dict) or not fn.get("name"):
            raise HTTPException(422, "Each tool must be an object with a 'name' (or OpenAI-style {'type':'function','function':{...}}).")


@app.post("/api/runs", status_code=202)
async def start_run(req: RunRequest):
    _validate(req)
    job_id = uuid.uuid4().hex[:12]
    RUNS[job_id] = {"status": "running", "events": [], "report_id": None, "error": None, "created": time.time()}
    _trim(RUNS)
    asyncio.create_task(_execute(job_id, req))
    return {"job_id": job_id, "status": "running"}


@app.get("/api/runs/{job_id}")
async def get_run(job_id: str, since: int = 0):
    job = RUNS.get(job_id)
    if not job:
        raise HTTPException(404, "Unknown job id")
    out = {"job_id": job_id, "status": job["status"], "events": job["events"][max(0, since):],
           "event_count": len(job["events"]), "error": job["error"], "report_id": job["report_id"]}
    if job["report_id"]:
        out["report"] = json.loads(REPORTS[job["report_id"]].model_dump_json())
    return out


@app.post("/api/evaluate")
async def evaluate_sync(req: RunRequest):
    """Synchronous convenience endpoint (used by scripts/tests)."""
    started = await start_run(req)
    job = RUNS[started["job_id"]]
    while job["status"] == "running":
        await asyncio.sleep(0.05)
    if job["status"] == "error":
        raise HTTPException(502, job["error"])
    return json.loads(REPORTS[job["report_id"]].model_dump_json())


def _report_or_404(report_id: str) -> EvalReport:
    rep = REPORTS.get(report_id)
    if not rep:
        raise HTTPException(404, "Report not found or expired")
    return rep


@app.get("/api/reports/{report_id}")
async def get_report(report_id: str):
    return json.loads(_report_or_404(report_id).model_dump_json())


@app.get("/api/reports/{report_id}/export.json")
async def export_json(report_id: str):
    rep = _report_or_404(report_id)
    return Response(rep.model_dump_json(indent=2), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="evalguard-{report_id}.json"'})


@app.get("/api/reports/{report_id}/export.md")
async def export_md(report_id: str):
    rep = _report_or_404(report_id)
    return PlainTextResponse(to_markdown(rep), media_type="text/markdown",
                             headers={"Content-Disposition": f'attachment; filename="evalguard-{report_id}.md"'})


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
