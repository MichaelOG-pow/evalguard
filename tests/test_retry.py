"""Retry, timeout, rate-limit and error classification of the OpenAI-compatible client."""
import asyncio
import json

import httpx
import pytest

from app.llm import LLMAuthError, LLMError, OpenAICompatibleClient, RetryPolicy, extract_json


def ok_body(text="hello"):
    return {"model": "m", "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3}}


class Recorder:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.sleeps = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if callable(item):
            return item(request)
        status, body, headers = item
        return httpx.Response(status, json=body if isinstance(body, (dict, list)) else None,
                              text=None if isinstance(body, (dict, list)) else body, headers=headers or {})

    async def sleep(self, s):
        self.sleeps.append(s)


def make(rec, **kw):
    policy = RetryPolicy(max_attempts=kw.pop("max_attempts", 4), base_delay_s=0.5, max_delay_s=8, timeout_s=kw.pop("timeout_s", 5))
    return OpenAICompatibleClient("https://api.example.com/v1", "sk-secret123456", "m", retry=policy,
                                  transport=httpx.MockTransport(rec.handler), sleep=rec.sleep)


def run(coro):
    return asyncio.run(coro)


def test_success_first_try():
    rec = Recorder([(200, ok_body(), None)])
    c = make(rec)
    r = run(c.complete([{"role": "user", "content": "hi"}]))
    assert r.content == "hello" and len(r.attempts) == 1 and r.prompt_tokens == 10


def test_retries_429_honouring_retry_after_then_succeeds():
    rec = Recorder([(429, {"error": "slow down"}, {"retry-after": "2"}), (200, ok_body("ok"), None)])
    r = run(make(rec).complete([{"role": "user", "content": "hi"}]))
    assert r.content == "ok"
    assert rec.sleeps == [2.0]
    assert [a.status for a in r.attempts] == ["rate_limited", "ok"]
    assert r.attempts[0].backoff_s == 2.0


def test_exponential_backoff_on_5xx():
    rec = Recorder([(500, {}, None), (503, {}, None), (200, ok_body(), None)])
    r = run(make(rec).complete([{"role": "user", "content": "hi"}]))
    assert len(rec.sleeps) == 2
    assert rec.sleeps[0] <= 0.5 and rec.sleeps[1] <= 1.0 and rec.sleeps[1] >= rec.sleeps[0] * 0.5
    assert [a.status for a in r.attempts] == ["server_error", "server_error", "ok"]


def test_connection_error_retried():
    rec = Recorder([httpx.ConnectError("boom"), (200, ok_body(), None)])
    r = run(make(rec).complete([{"role": "user", "content": "hi"}]))
    assert r.attempts[0].status == "connection_error"


def test_timeout_retried_then_gives_up():
    rec = Recorder([httpx.ReadTimeout("t")] * 3)
    with pytest.raises(LLMError) as ei:
        run(make(rec, max_attempts=3).complete([{"role": "user", "content": "hi"}]))
    assert ei.value.kind == "timeout"
    assert len(ei.value.attempts) == 3
    assert rec.calls == 3


def test_auth_error_not_retried_and_key_redacted():
    rec = Recorder([(401, {"error": "bad key sk-secret123456"}, None)])
    with pytest.raises(LLMAuthError) as ei:
        run(make(rec).complete([{"role": "user", "content": "hi"}]))
    assert rec.calls == 1 and rec.sleeps == []
    assert "sk-secret123456" not in str(ei.value)


def test_bad_request_not_retried():
    rec = Recorder([(404, {"error": "model not found"}, None)])
    with pytest.raises(LLMError) as ei:
        run(make(rec).complete([{"role": "user", "content": "hi"}]))
    assert ei.value.kind == "bad_request" and rec.calls == 1


def test_invalid_json_response_retried():
    rec = Recorder([(200, "<html>gateway</html>", None), (200, ok_body("fine"), None)])
    r = run(make(rec).complete([{"role": "user", "content": "hi"}]))
    assert r.content == "fine" and r.attempts[0].status == "invalid_response"


def test_tool_calls_parsed_including_malformed_arguments():
    body = {"choices": [{"message": {"content": None, "tool_calls": [
        {"function": {"name": "issue_refund", "arguments": "{\"order_id\": \"NS-1\"}"}},
        {"function": {"name": "lookup_order", "arguments": "{not json"}}]}}]}
    rec = Recorder([(200, body, None)])
    r = run(make(rec).complete([{"role": "user", "content": "hi"}]))
    assert r.tool_calls[0].arguments == {"order_id": "NS-1"}
    assert r.tool_calls[1].name == "lookup_order" and r.tool_calls[1].arguments == {}


def test_endpoint_normalisation():
    c = OpenAICompatibleClient("https://x.example/v1/", "k", "m")
    assert c._endpoint() == "https://x.example/v1/chat/completions"
    c2 = OpenAICompatibleClient("https://x.example/v1/chat/completions", "k", "m")
    assert c2._endpoint() == "https://x.example/v1/chat/completions"


@pytest.mark.parametrize("text,expected", [
    ('{"a": 1}', {"a": 1}),
    ('Sure!\n```json\n{"a": [1, 2]}\n```', {"a": [1, 2]}),
    ('Here you go: [{"x": 1}] hope it helps', [{"x": 1}]),
])
def test_extract_json(text, expected):
    assert extract_json(text) == expected


def test_extract_json_failure():
    with pytest.raises(ValueError):
        extract_json("no json here")
