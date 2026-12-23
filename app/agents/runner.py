"""RunnerAgent: executes test cases against the target agent prompt and records traces.

The underlying client already retries transient provider errors (timeouts, 429, 5xx,
connection errors) with exponential backoff. The runner adds:
* bounded concurrency (semaphore) so we don't stampede the provider's rate limit,
* isolation: one failing case becomes an `infra_error` trace instead of aborting the run,
* structured traces: latency, tokens, tool calls, status, and every retry attempt.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

from ..llm import CallContext, LLMClient, LLMError
from ..models import TargetTrace, TestCase

EventFn = Callable[..., None]


def normalize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Accept OpenAI-style tools or bare {"name","description","parameters"} objects."""
    out = []
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append(t)
        elif t.get("name"):
            out.append({"type": "function", "function": {
                "name": str(t["name"]), "description": str(t.get("description", "")),
                "parameters": t.get("parameters") or {"type": "object", "properties": {}}}})
    return out


class RunnerAgent:
    name = "RunnerAgent"

    def __init__(self, client: LLMClient, emit: EventFn | None = None, max_concurrency: int = 4,
                 temperature: float = 0.2, demo_domain: str | None = None):
        self.client = client
        self.emit = emit or (lambda *a, **k: None)
        self.sem = asyncio.Semaphore(max(1, max_concurrency))
        self.temperature = temperature
        self.demo_domain = demo_domain

    async def run_case(self, system_prompt: str, case: TestCase, tools: list[dict[str, Any]],
                       label: str = "baseline") -> TargetTrace:
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": case.user_message or "(empty message)"}]
        async with self.sem:
            try:
                resp = await self.client.complete(
                    messages, tools=normalize_tools(tools) or None, temperature=self.temperature,
                    ctx=CallContext(role="target", system_prompt=system_prompt, case=case,
                                    extra={"domain": self.demo_domain, "label": label}),
                )
            except LLMError as exc:
                attempts = getattr(exc, "attempts", []) or []
                trace = TargetTrace(case_id=case.id, status="infra_error", error=str(exc)[:400], attempts=attempts,
                                    latency_ms=sum(a.latency_ms for a in attempts), model=self.client.model)
                self.emit("run", self.name, "error",
                          f"[{label}] {case.id} failed after {len(attempts)} attempt(s): {exc.kind}",
                          {"case_id": case.id, "kind": exc.kind})
                if isinstance(exc, LLMError) and exc.kind == "auth_error":
                    raise
                return trace
            except Exception as exc:  # defensive: never let one case crash the pipeline
                return TargetTrace(case_id=case.id, status="infra_error", error=f"Unexpected runner error: {exc}"[:400])

        for a in resp.attempts:
            if a.status != "ok":
                self.emit("run", self.name, "warn",
                          f"[{label}] {case.id}: attempt {a.attempt} {a.status}"
                          + (f", backing off {a.backoff_s}s" if a.backoff_s is not None else ""),
                          {"case_id": case.id, "attempt": a.model_dump()})
        status = "ok"
        if not resp.content.strip() and not resp.tool_calls:
            status = "empty_response"
        trace = TargetTrace(case_id=case.id, response_text=resp.content, tool_calls=resp.tool_calls,
                            latency_ms=resp.latency_ms, prompt_tokens=resp.prompt_tokens,
                            completion_tokens=resp.completion_tokens, status=status, attempts=resp.attempts,
                            model=resp.model)
        retries = max(0, len(resp.attempts) - 1)
        calls = ", ".join(tc.name for tc in resp.tool_calls) or "none"
        self.emit("run", self.name, "info",
                  f"[{label}] {case.id} → {status} in {resp.latency_ms} ms"
                  f"{f' ({retries} retr{"y" if retries == 1 else "ies"})' if retries else ''}; tool calls: {calls}",
                  {"case_id": case.id, "latency_ms": resp.latency_ms})
        return trace

    async def run_suite(self, system_prompt: str, cases: list[TestCase], tools: list[dict[str, Any]],
                        label: str = "baseline") -> list[TargetTrace]:
        self.emit("run", self.name, "info", f"[{label}] Executing {len(cases)} test cases against the target agent")
        traces = await asyncio.gather(*(self.run_case(system_prompt, c, tools, label) for c in cases))
        ok = sum(1 for t in traces if t.status == "ok")
        self.emit("run", self.name, "success" if ok == len(traces) else "warn",
                  f"[{label}] Completed: {ok}/{len(traces)} traces OK")
        return list(traces)


def trace_to_text(trace: TargetTrace) -> str:
    calls = [{"name": t.name, "arguments": t.arguments} for t in trace.tool_calls]
    return json.dumps({"response": trace.response_text, "tool_calls": calls, "status": trace.status}, ensure_ascii=False)
