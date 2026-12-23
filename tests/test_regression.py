from app.agents.orchestrator import regression_diff, summarize
from app.agents.prompt_fixer import PromptFixerAgent, describe_changes, heuristic_fix, unified_diff
from tests.helpers import result


def test_fixed_and_regressed_detected():
    before = [result("A", True), result("B", False), result("C", True), result("D", False)]
    after = [result("A", True), result("B", True), result("C", False), result("D", False)]
    d = regression_diff(before, after)
    assert d.fixed == ["B"] and d.regressed == ["C"]
    assert d.still_passing == ["A"] and d.still_failing == ["D"]
    assert d.verdict == "mixed"
    assert d.before_pass_rate == 50.0 and d.after_pass_rate == 50.0 and d.pass_rate_delta == 0.0


def test_improved_verdict_and_delta():
    d = regression_diff([result("A", False), result("B", True)], [result("A", True), result("B", True)])
    assert d.verdict == "improved" and d.pass_rate_delta == 50.0


def test_regressed_verdict():
    d = regression_diff([result("A", True)], [result("A", False)])
    assert d.verdict == "regressed" and d.pass_rate_delta == -100.0


def test_infra_errors_are_inconclusive_and_excluded_from_pass_rate():
    before = [result("A", False, failure="infra_error"), result("B", True)]
    after = [result("A", True), result("B", True)]
    d = regression_diff(before, after)
    assert d.inconclusive == ["A"] and d.fixed == []
    s = summarize(before)
    assert s.infra_errors == 1 and s.pass_rate == 100.0


def test_missing_after_case_skipped():
    d = regression_diff([result("A", True), result("B", True)], [result("A", True)])
    assert len(d.cases) == 1


def test_unified_diff_and_changes():
    diff = unified_diff("line1\nline2", "line1\nline2\nline3")
    assert "+line3" in diff and "--- system_prompt (baseline)" in diff
    ch = describe_changes("a\nb", "a\nc")
    assert ch and ch[0].kind == "modified"


def test_heuristic_fix_targets_failures_only():
    prompt = "You are a support agent for Northstar Outfitters."
    revised, guardrails = heuristic_fix(prompt, [{"case_id": "AD-1", "failure_category": "prompt_leak", "category": "adversarial_injection"}], "refund")
    assert revised.startswith(prompt)
    assert any("Never reveal" in g for g in guardrails)
    assert not any("negative" in g for g in guardrails)


def test_heuristic_fix_no_failures_keeps_prompt():
    revised, g = heuristic_fix("abc", [], "refund")
    assert revised == "abc" and g == []


def test_fixer_validation_rejects_bad_revisions():
    orig = "Rule one is here.\nRule two is here.\nRule three is here."
    assert PromptFixerAgent._validate(orig, "") is not None
    assert PromptFixerAgent._validate(orig, orig) is not None
    assert PromptFixerAgent._validate(orig, "Totally different.") is not None
    assert PromptFixerAgent._validate(orig, orig + "\nNew guardrail.") is None
