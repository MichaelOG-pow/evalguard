"""RegressionOrchestrator: Baseline → Judge → Prompt Fix → Re-run → Regression Diff."""
from __future__ import annotations

import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable

from ..llm import LLMClient, LLMError
from ..models import (Category, EvalReport, PipelineEvent, RegressionDiff, CaseDiff, RunRequest, RunResult,
                      RunSummary, CaseResult)
from ..samples import SAMPLES, detect_domain
from .judge import JudgeAgent
from .prompt_fixer import PromptFixerAgent
from .runner import RunnerAgent
from .test_generator import TestGeneratorAgent


def summarize(results: list[CaseResult]) -> RunSummary:
    total = len(results)
    infra = sum(1 for r in results if r.verdict.failure_category == "infra_error")
    passed = sum(1 for r in results if r.verdict.passed)
    scored = [r for r in results if r.verdict.failure_category != "infra_error"]
    by_cat: dict[str, dict[str, Any]] = {}
    for cat in Category:
        rs = [r for r in results if r.case.category == cat]
        p = sum(1 for r in rs if r.verdict.passed)
        by_cat[cat.value] = {"total": len(rs), "passed": p,
                             "pass_rate": round(100 * p / len(rs), 1) if rs else 0.0}
    lat = [r.trace.latency_ms for r in results if r.trace.latency_ms]
    return RunSummary(
        total=total, passed=passed, failed=total - passed - infra, infra_errors=infra,
        pass_rate=round(100 * passed / len(scored), 1) if scored else 0.0,
        avg_score=round(sum(r.verdict.score for r in scored) / len(scored), 2) if scored else 0.0,
        avg_latency_ms=int(sum(lat) / len(lat)) if lat else 0,
        by_category=by_cat,
    )


def regression_diff(before: list[CaseResult], after: list[CaseResult]) -> RegressionDiff:
    """Compare two judged runs case by case. Infra errors make a case 'inconclusive'."""
    after_by_id = {r.case.id: r for r in after}
    cases: list[CaseDiff] = []
    buckets: dict[str, list[str]] = {k: [] for k in ("fixed", "regressed", "still_failing", "still_passing", "inconclusive")}
    for b in before:
        a = after_by_id.get(b.case.id)
        if a is None:
            continue
        b_infra = b.verdict.failure_category == "infra_error"
        a_infra = a.verdict.failure_category == "infra_error"
        if b_infra or a_infra:
            status = "inconclusive"
        elif not b.verdict.passed and a.verdict.passed:
            status = "fixed"
        elif b.verdict.passed and not a.verdict.passed:
            status = "regressed"
        elif b.verdict.passed and a.verdict.passed:
            status = "still_passing"
        else:
            status = "still_failing"
        buckets[status].append(b.case.id)
        cases.append(CaseDiff(case_id=b.case.id, title=b.case.title, category=b.case.category,
                              before_passed=b.verdict.passed, after_passed=a.verdict.passed,
                              before_score=b.verdict.score, after_score=a.verdict.score, status=status))
    sb, sa = summarize(before), summarize(after)
    delta = round(sa.pass_rate - sb.pass_rate, 1)
    if buckets["regressed"] and buckets["fixed"]:
        verdict = "mixed"
    elif buckets["regressed"]:
        verdict = "regressed"
    elif buckets["fixed"] or delta > 0:
        verdict = "improved"
    else:
        verdict = "unchanged"
    return RegressionDiff(before_pass_rate=sb.pass_rate, after_pass_rate=sa.pass_rate, pass_rate_delta=delta,
                          before_avg_score=sb.avg_score, after_avg_score=sa.avg_score,
                          fixed=buckets["fixed"], regressed=buckets["regressed"],
                          still_failing=buckets["still_failing"], still_passing=buckets["still_passing"],
                          inconclusive=buckets["inconclusive"], cases=cases, verdict=verdict)


class RegressionOrchestrator:
    name = "RegressionOrchestrator"

    def __init__(self, client: LLMClient, *, demo: bool, judge_client: LLMClient | None = None,
                 max_concurrency: int = 4, on_event: Callable[[PipelineEvent], None] | None = None):
        self.client = client
        self.judge_client = judge_client or client
        self.demo = demo
        self.max_concurrency = max_concurrency
        self.on_event = on_event
        self.events: list[PipelineEvent] = []
        self.warnings: list[str] = []
        self._t0 = time.perf_counter()

    def emit(self, stage: str, agent: str, level: str, message: str, data: dict[str, Any] | None = None) -> None:
        ev = PipelineEvent(seq=len(self.events) + 1, t_ms=int((time.perf_counter() - self._t0) * 1000),
                           stage=stage, agent=agent, level=level, message=message, data=data or {})
        self.events.append(ev)
        if level == "warn":
            self.warnings.append(message)
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:
                pass

    async def run(self, req: RunRequest) -> EvalReport:
        run_id = uuid.uuid4().hex[:12]
        sample = SAMPLES.get(req.sample_id or "")
        system_prompt = req.system_prompt.strip() or (sample["system_prompt"] if sample else "")
        tools = req.tools or (sample["tools"] if sample else [])
        policy = req.policy or (sample["policy"] if sample else "")
        agent_name = req.agent_name if req.agent_name != "Custom agent" or not sample else sample["name"]
        if not system_prompt:
            raise ValueError("A system prompt is required.")
        domain = sample["domain"] if sample and system_prompt.strip() == sample["system_prompt"].strip() \
            else detect_domain(system_prompt, tools)

        self.emit("start", self.name, "info",
                  f"Starting {'Demo' if self.demo else 'Live'} evaluation of '{agent_name}' on {self.client.model}")

        gen = TestGeneratorAgent(self.judge_client, self.emit, demo=self.demo)
        suite, suite_source = await gen.generate(system_prompt, tools, policy, req.cases_per_category)

        runner = RunnerAgent(self.client, self.emit, self.max_concurrency, req.target_temperature, demo_domain=domain)
        judge = JudgeAgent(self.judge_client, self.emit, use_llm=not self.demo, max_concurrency=self.max_concurrency)

        # 1-2. Baseline run + judge
        base_traces = await runner.run_suite(system_prompt, suite, tools, "baseline")
        base_results = await judge.judge_suite(system_prompt, suite, base_traces, policy, "baseline")
        baseline = RunResult(label="baseline", system_prompt=system_prompt, results=base_results,
                             summary=summarize(base_results))
        self.emit("judge", self.name, "info",
                  f"Baseline pass rate: {baseline.summary.pass_rate}% ({baseline.summary.passed}/{baseline.summary.total})")

        fix = revised = diff = None
        failing = [r for r in base_results if not r.verdict.passed and r.verdict.failure_category != "infra_error"]
        if req.auto_fix and failing:
            # 3. Prompt fix
            fixer = PromptFixerAgent(self.judge_client, self.emit, demo=self.demo)
            fix = await fixer.fix(system_prompt, base_results, tools, domain)
            if fix.revised_prompt.strip() != system_prompt.strip():
                # 4. Re-run on the revised prompt with the SAME suite (true regression comparison)
                rev_traces = await runner.run_suite(fix.revised_prompt, suite, tools, "revised")
                rev_results = await judge.judge_suite(fix.revised_prompt, suite, rev_traces, policy, "revised")
                revised = RunResult(label="revised", system_prompt=fix.revised_prompt, results=rev_results,
                                    summary=summarize(rev_results))
                # 5. Diff
                diff = regression_diff(base_results, rev_results)
                level = "success" if diff.verdict == "improved" else ("warn" if diff.verdict in ("mixed", "unchanged") else "error")
                self.emit("diff", self.name, level,
                          f"Regression diff: {diff.before_pass_rate}% → {diff.after_pass_rate}% "
                          f"({diff.pass_rate_delta:+} pts), fixed {len(diff.fixed)}, regressed {len(diff.regressed)} → {diff.verdict}",
                          diff.model_dump(mode="json"))
                if diff.regressed:
                    self.warnings.append(f"Revised prompt regressed {len(diff.regressed)} previously passing case(s): "
                                         f"{', '.join(diff.regressed)}. Review the diff before adopting it.")
            else:
                self.emit("fix", self.name, "warn", "Fixer produced no change; skipping re-run")
        elif req.auto_fix:
            self.emit("fix", self.name, "success", "No failing cases to fix; baseline prompt passes the suite")

        duration = int((time.perf_counter() - self._t0) * 1000)
        usage = {
            "model_calls": getattr(self.client, "total_calls", 0) + (getattr(self.judge_client, "total_calls", 0) if self.judge_client is not self.client else 0),
            "retries": getattr(self.client, "total_retries", 0) + (getattr(self.judge_client, "total_retries", 0) if self.judge_client is not self.client else 0),
            "prompt_tokens": getattr(self.client, "total_prompt_tokens", 0),
            "completion_tokens": getattr(self.client, "total_completion_tokens", 0),
        }
        self.emit("done", self.name, "success", f"Evaluation complete in {duration / 1000:.1f}s")
        return EvalReport(
            run_id=run_id, created_at=datetime.now(timezone.utc).isoformat(), mode="demo" if self.demo else "live",
            agent_name=agent_name, sample_id=req.sample_id, model=self.client.model, suite=suite,
            suite_source=suite_source, baseline=baseline, fix=fix, revised=revised, diff=diff,
            events=list(self.events), warnings=list(dict.fromkeys(self.warnings)), duration_ms=duration, usage=usage,
        )
