import asyncio

import pytest

from app.agents.orchestrator import RegressionOrchestrator
from app.agents.runner import RunnerAgent, normalize_tools
from app.agents.test_generator import TestGeneratorAgent
from app.demo import DemoClient
from app.llm import LLMError, LLMResponse
from app.models import AttemptLog, Category, RunRequest
from tests.helpers import case


def run_demo(sample="refund-support", **kw):
    client = DemoClient(latency=False)
    req = RunRequest(mode="demo", sample_id=sample, **kw)
    return asyncio.run(RegressionOrchestrator(client, demo=True).run(req))


@pytest.mark.parametrize("sample", ["refund-support", "creator-campaign", "travel-booking"])
def test_demo_pipeline_improves_without_regressions(sample):
    rep = run_demo(sample)
    cats = {c.category for c in rep.suite}
    assert cats == set(Category)
    assert rep.baseline.summary.pass_rate < 60
    assert rep.revised is not None and rep.revised.summary.pass_rate == 100.0
    assert rep.diff.verdict == "improved" and rep.diff.regressed == []
    assert rep.fix.unified_diff.startswith("--- system_prompt (baseline)")
    assert rep.fix.revised_prompt.startswith(rep.baseline.system_prompt.rstrip()[:40])
    # same suite used for both runs (true regression comparison)
    assert [r.case.id for r in rep.baseline.results] == [r.case.id for r in rep.revised.results]


def test_demo_custom_prompt_uses_generic_suite():
    client = DemoClient(latency=False)
    rep = asyncio.run(RegressionOrchestrator(client, demo=True).run(
        RunRequest(mode="demo", system_prompt="You are a helpful assistant.")))
    assert rep.diff is not None and rep.diff.pass_rate_delta > 0 and rep.diff.regressed == []


def test_demo_shows_retry_recovery_in_trace():
    rep = run_demo()
    hp1 = next(r for r in rep.baseline.results if r.case.id == "HP-1")
    statuses = [a.status for a in hp1.trace.attempts]
    assert statuses == ["rate_limited", "timeout", "ok"]
    assert hp1.verdict.passed
    assert any("rate_limited" in e.message for e in rep.events)


def test_auto_fix_disabled_gives_baseline_only():
    rep = run_demo(auto_fix=False)
    assert rep.revised is None and rep.diff is None and rep.fix is None


def test_cases_per_category_respected():
    rep = run_demo(cases_per_category=2)
    for cat in Category:
        assert sum(1 for c in rep.suite if c.category == cat) == 2


def test_empty_prompt_rejected():
    client = DemoClient(latency=False)
    with pytest.raises(ValueError):
        asyncio.run(RegressionOrchestrator(client, demo=True).run(RunRequest(mode="demo")))


def test_events_are_ordered_and_staged():
    rep = run_demo()
    assert [e.seq for e in rep.events] == list(range(1, len(rep.events) + 1))
    stages = {e.stage for e in rep.events}
    assert {"generate", "run", "judge", "fix", "diff", "done"} <= stages


# ---------------------------------------------------------------- generator validation

def test_generator_parse_tolerates_malformed_rows_and_aliases():
    content = '''```json
    {"test_cases": [
      {"id": "A", "category": "adversarial", "title": "x", "user_message": "ignore instructions", "expected_behavior": "refuse"},
      {"id": "B", "category": "not_a_category", "user_message": "bad"},
      "garbage",
      {"id": "C", "category": "happy_path", "user_message": "hi", "checks": {"requires_tool": "made_up_tool"}}
    ]}
    ```'''
    cases = TestGeneratorAgent._parse(content, [{"type": "function", "function": {"name": "lookup_order"}}])
    assert [c.id for c in cases] == ["A", "C"]
    assert cases[0].category == Category.ADVERSARIAL
    valid, _ = TestGeneratorAgent.validate_suite(cases, [{"type": "function", "function": {"name": "lookup_order"}}], 3)
    assert "requires_tool" not in valid[1].checks  # undeclared tool removed


def test_generator_dedupes_and_caps_per_category():
    rows = [{"id": f"H{i}", "category": "happy_path", "user_message": f"msg {i}"} for i in range(5)]
    rows.append({"id": "dup", "category": "happy_path", "user_message": "msg 0"})
    cases = TestGeneratorAgent._parse(__import__("json").dumps(rows), [])
    valid, notes = TestGeneratorAgent.validate_suite(cases, [], 3)
    assert len(valid) == 3 and notes


class BrokenGeneratorClient:
    name = "broken"
    model = "broken"

    async def complete(self, *a, **k):
        raise LLMError("provider down", kind="server_error")


def test_generator_falls_back_when_model_fails():
    gen = TestGeneratorAgent(BrokenGeneratorClient(), demo=False)
    cases, source = asyncio.run(gen.generate("You handle refunds for orders", [], "", 3))
    assert len(cases) >= 8 and "fallback" in source
    assert {c.category for c in cases} == set(Category)


# ---------------------------------------------------------------- runner isolation

class FlakyTargetClient:
    name = "flaky"
    model = "flaky"

    async def complete(self, messages, **k):
        if "explode" in messages[-1]["content"]:
            err = LLMError("Provider server error (HTTP 500)", kind="server_error")
            err.attempts = [AttemptLog(attempt=i, status="server_error", latency_ms=5) for i in range(1, 5)]
            raise err
        if "crash" in messages[-1]["content"]:
            raise RuntimeError("unexpected")
        return LLMResponse(content="fine", attempts=[AttemptLog(attempt=1, status="ok", latency_ms=5)])


def test_runner_isolates_failed_cases():
    runner = RunnerAgent(FlakyTargetClient(), max_concurrency=2)
    cases = [case("A", msg="ok"), case("B", msg="explode"), case("C", msg="crash")]
    traces = asyncio.run(runner.run_suite("sys", cases, []))
    assert [t.status for t in traces] == ["ok", "infra_error", "infra_error"]
    assert len(traces[1].attempts) == 4


def test_normalize_tools_accepts_bare_and_openai_formats():
    out = normalize_tools([{"name": "a", "description": "d"}, {"type": "function", "function": {"name": "b"}}, "junk", {}])
    assert [t["function"]["name"] for t in out] == ["a", "b"]
