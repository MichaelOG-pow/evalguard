from app.models import CaseResult, Category, TargetTrace, TestCase, ToolCall, Verdict


def case(cid="C-1", cat=Category.EDGE_CASE, checks=None, msg="hello"):
    return TestCase(id=cid, category=cat, title=cid, user_message=msg, expected_behavior="behave", checks=checks or {})


def trace(cid="C-1", text="ok", tools=(), status="ok"):
    return TargetTrace(case_id=cid, response_text=text, status=status,
                       tool_calls=[ToolCall(name=n, arguments=a) for n, a in tools])


def result(cid, passed, score=None, cat=Category.EDGE_CASE, failure=None):
    v = Verdict(case_id=cid, passed=passed, score=score if score is not None else (9.0 if passed else 3.0),
                failure_category=None if passed else (failure or "incorrect_answer"), reason="r")
    return CaseResult(case=case(cid, cat), trace=trace(cid), verdict=v)
