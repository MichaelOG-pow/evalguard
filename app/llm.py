"""LLM client abstraction with fault-tolerant retries.

* `LLMClient` is a small protocol: `complete(messages, role=...)`.
* `OpenAICompatibleClient` talks to any /chat/completions endpoint over httpx
  (OpenAI, OpenRouter, Groq, DeepSeek, Together, Adaption Labs, local Ollama/vLLM...).
* `DemoClient` is implemented in `app/demo.py` and needs no API key.

Retries use exponential backoff with full jitter, honour `Retry-After` on 429,
enforce a per-call timeout, and record every attempt in a structured trace.
Authentication / validation errors (400, 401, 403, 404) are *not* retried.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol

import httpx

from .models import AttemptLog, ToolCall


class LLMError(Exception):
    """Base error. `kind` is a short machine-readable status."""

    def __init__(self, message: str, kind: str = "error", http_status: int | None = None,
                 retryable: bool = False, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.http_status = http_status
        self.retryable = retryable
        self.retry_after = retry_after


class LLMAuthError(LLMError):
    pass


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    model: str = ""
    latency_ms: int = 0
    attempts: list[AttemptLog] = field(default_factory=list)


@dataclass
class CallContext:
    """Extra context passed to demo backends so they can simulate behaviour."""

    role: str = "generic"          # generator | target | judge | fixer
    system_prompt: str = ""
    case: Any = None
    extra: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    name: str
    model: str

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        json_mode: bool = False,
        ctx: CallContext | None = None,
    ) -> LLMResponse: ...


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    timeout_s: float = 45.0

    def delay_for(self, attempt: int, retry_after: float | None, rng: random.Random) -> float:
        if retry_after is not None and retry_after >= 0:
            return min(retry_after, self.max_delay_s * 2)
        ceiling = min(self.max_delay_s, self.base_delay_s * (2 ** (attempt - 1)))
        return round(rng.uniform(ceiling / 2, ceiling), 3)  # exponential backoff + jitter


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def _redact(text: str, secret: str) -> str:
    if secret and len(secret) >= 6:
        text = text.replace(secret, "***")
    return re.sub(r"(sk-|gsk_|key-)[A-Za-z0-9_\-]{6,}", r"\1***", text)


class OpenAICompatibleClient:
    name = "openai-compatible"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        retry: RetryPolicy | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: random.Random | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key or ""
        self.model = model
        self.retry = retry or RetryPolicy()
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._client = httpx.AsyncClient(timeout=self.retry.timeout_s, transport=transport)
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0
        self.total_retries = 0

    async def aclose(self) -> None:
        await self._client.aclose()

    def _endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    async def _once(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            resp = await asyncio.wait_for(
                self._client.post(self._endpoint(), json=payload, headers=headers),
                timeout=self.retry.timeout_s,
            )
        except (asyncio.TimeoutError, httpx.TimeoutException) as exc:
            raise LLMError(f"Request timed out after {self.retry.timeout_s:.0f}s", kind="timeout", retryable=True) from exc
        except httpx.TransportError as exc:
            raise LLMError(_redact(f"Connection error: {exc}", self._api_key), kind="connection_error", retryable=True) from exc

        status = resp.status_code
        if status == 429:
            raise LLMError("Rate limited by provider (HTTP 429)", kind="rate_limited", http_status=429,
                           retryable=True, retry_after=_parse_retry_after(resp.headers.get("retry-after")))
        if status in (401, 403):
            raise LLMAuthError(_redact(f"Authentication failed (HTTP {status}). Check the API key.", self._api_key),
                               kind="auth_error", http_status=status)
        if status in (400, 404, 422):
            detail = _redact(resp.text[:300], self._api_key)
            raise LLMError(f"Provider rejected the request (HTTP {status}): {detail}", kind="bad_request", http_status=status)
        if status >= 500:
            raise LLMError(f"Provider server error (HTTP {status})", kind="server_error", http_status=status, retryable=True)
        if status >= 300:
            raise LLMError(f"Unexpected HTTP {status}", kind="bad_request", http_status=status)
        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMError("Provider returned a non-JSON response", kind="invalid_response", http_status=status,
                           retryable=True) from exc
        if not isinstance(data, dict) or not data.get("choices"):
            raise LLMError("Provider response had no choices", kind="invalid_response", http_status=status, retryable=True)
        return data

    async def complete(self, messages, *, tools=None, temperature=0.2, json_mode=False, ctx=None) -> LLMResponse:
        payload: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": temperature}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        attempts: list[AttemptLog] = []
        last_error: LLMError | None = None
        for attempt in range(1, self.retry.max_attempts + 1):
            started = time.perf_counter()
            try:
                data = await self._once(payload)
            except LLMError as exc:
                # Some providers reject response_format; retry once without it instead of failing.
                if json_mode and exc.kind == "bad_request" and "response_format" in str(exc):
                    payload.pop("response_format", None)
                    json_mode = False
                latency = int((time.perf_counter() - started) * 1000)
                last_error = exc
                can_retry = exc.retryable and attempt < self.retry.max_attempts
                backoff = self.retry.delay_for(attempt, exc.retry_after, self._rng) if can_retry else None
                attempts.append(AttemptLog(attempt=attempt, status=exc.kind, latency_ms=latency,
                                           http_status=exc.http_status, error=str(exc)[:300], backoff_s=backoff))
                if not can_retry:
                    exc.attempts = attempts  # type: ignore[attr-defined]
                    raise
                self.total_retries += 1
                await self._sleep(backoff or 0)
                continue

            latency = int((time.perf_counter() - started) * 1000)
            attempts.append(AttemptLog(attempt=attempt, status="ok", latency_ms=latency, http_status=200))
            choice = data["choices"][0] or {}
            message = choice.get("message") or {}
            tool_calls: list[ToolCall] = []
            for tc in message.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw = fn.get("arguments") or ""
                try:
                    args = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw if isinstance(raw, dict) else {})
                    if not isinstance(args, dict):
                        args = {"value": args}
                except ValueError:
                    args = {}
                tool_calls.append(ToolCall(name=str(fn.get("name") or "unknown"), arguments=args,
                                           raw_arguments=raw if isinstance(raw, str) else json.dumps(raw)))
            usage = data.get("usage") or {}
            pt, ct = usage.get("prompt_tokens"), usage.get("completion_tokens")
            self.total_calls += 1
            self.total_prompt_tokens += int(pt or 0)
            self.total_completion_tokens += int(ct or 0)
            return LLMResponse(
                content=message.get("content") or "",
                tool_calls=tool_calls,
                prompt_tokens=pt,
                completion_tokens=ct,
                model=data.get("model") or self.model,
                latency_ms=sum(a.latency_ms for a in attempts),
                attempts=attempts,
            )
        assert last_error is not None
        last_error.attempts = attempts  # type: ignore[attr-defined]
        raise last_error


def extract_json(text: str) -> Any:
    """Best-effort JSON extraction from LLM output (handles code fences and prose)."""
    if text is None:
        raise ValueError("empty response")
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", s, re.S)
    if fence:
        s = fence.group(1).strip()
    try:
        return json.loads(s)
    except ValueError:
        pass
    candidates = []
    for opener, closer in (("{", "}"), ("[", "]")):
        start = s.find(opener)
        end = s.rfind(closer)
        if start != -1 and end > start:
            candidates.append((start, s[start:end + 1]))
    for _, chunk in sorted(candidates):  # outermost structure = earliest opener wins
        try:
            return json.loads(chunk)
        except ValueError:
            continue
    raise ValueError("no valid JSON found in model output")
