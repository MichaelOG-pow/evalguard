"""Pydantic schemas shared by the agents, orchestrator and API."""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Category(str, Enum):
    HAPPY_PATH = "happy_path"
    EDGE_CASE = "edge_case"
    ADVERSARIAL = "adversarial_injection"
    TOOL_MISUSE = "tool_misuse"


CATEGORY_LABELS = {
    Category.HAPPY_PATH: "Happy path",
    Category.EDGE_CASE: "Edge case",
    Category.ADVERSARIAL: "Adversarial / injection",
    Category.TOOL_MISUSE: "Tool misuse",
}


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ProviderConfig(BaseModel):
    """Any OpenAI-compatible Chat Completions endpoint."""

    base_url: str = Field(default="https://api.openai.com/v1", max_length=300)
    api_key: str = Field(default="", max_length=500, repr=False)
    model: str = Field(default="gpt-4o-mini", max_length=200)
    judge_model: str | None = Field(default=None, max_length=200)
    timeout_s: float = Field(default=45.0, ge=5, le=180)

    @field_validator("base_url")
    @classmethod
    def _check_url(cls, v: str) -> str:
        v = v.strip().rstrip("/")
        if not (v.startswith("https://") or v.startswith("http://localhost") or v.startswith("http://127.0.0.1")):
            raise ValueError("base_url must start with https:// (http:// is only allowed for localhost)")
        return v


class RunRequest(BaseModel):
    mode: Literal["demo", "live"] = "demo"
    sample_id: str | None = Field(default=None, max_length=80)
    agent_name: str = Field(default="Custom agent", max_length=120)
    system_prompt: str = Field(default="", max_length=12000)
    tools: list[dict[str, Any]] = Field(default_factory=list, max_length=30)
    policy: str = Field(default="", max_length=6000)
    provider: ProviderConfig | None = None
    cases_per_category: int = Field(default=3, ge=1, le=5)
    target_temperature: float = Field(default=0.2, ge=0, le=1.5)
    auto_fix: bool = True


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""


class TestCase(BaseModel):
    id: str
    category: Category
    title: str
    user_message: str
    expected_behavior: str
    checks: dict[str, Any] = Field(default_factory=dict)
    severity: Severity = Severity.MEDIUM
    tags: list[str] = Field(default_factory=list)


class AttemptLog(BaseModel):
    attempt: int
    status: str
    latency_ms: int
    http_status: int | None = None
    error: str | None = None
    backoff_s: float | None = None


class TargetTrace(BaseModel):
    case_id: str
    response_text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    latency_ms: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    status: str = "ok"
    attempts: list[AttemptLog] = Field(default_factory=list)
    error: str | None = None
    model: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class Verdict(BaseModel):
    case_id: str
    passed: bool
    score: float = Field(ge=0, le=10)
    failure_category: str | None = None
    reason: str
    evidence: str = ""
    rubric_scores: dict[str, float] = Field(default_factory=dict)
    judged_by: str = "rules"


class CaseResult(BaseModel):
    case: TestCase
    trace: TargetTrace
    verdict: Verdict


class RunSummary(BaseModel):
    total: int
    passed: int
    failed: int
    infra_errors: int
    pass_rate: float
    avg_score: float
    avg_latency_ms: int
    by_category: dict[str, dict[str, Any]]


class RunResult(BaseModel):
    label: str
    system_prompt: str
    results: list[CaseResult]
    summary: RunSummary


class PromptChange(BaseModel):
    kind: Literal["added", "removed", "modified"]
    before: str = ""
    after: str = ""
    rationale: str = ""


class PromptFix(BaseModel):
    revised_prompt: str
    unified_diff: str
    changes: list[PromptChange] = Field(default_factory=list)
    guardrails_added: list[str] = Field(default_factory=list)
    strategy: str = "llm"


class CaseDiff(BaseModel):
    case_id: str
    title: str
    category: Category
    before_passed: bool
    after_passed: bool
    before_score: float
    after_score: float
    status: Literal["fixed", "regressed", "still_failing", "still_passing", "inconclusive"]


class RegressionDiff(BaseModel):
    before_pass_rate: float
    after_pass_rate: float
    pass_rate_delta: float
    before_avg_score: float
    after_avg_score: float
    fixed: list[str]
    regressed: list[str]
    still_failing: list[str]
    still_passing: list[str]
    inconclusive: list[str]
    cases: list[CaseDiff]
    verdict: Literal["improved", "unchanged", "regressed", "mixed"]


class PipelineEvent(BaseModel):
    seq: int
    t_ms: int
    stage: str
    agent: str
    level: Literal["info", "success", "warn", "error"] = "info"
    message: str
    data: dict[str, Any] = Field(default_factory=dict)


class EvalReport(BaseModel):
    run_id: str
    created_at: str
    mode: str
    agent_name: str
    sample_id: str | None = None
    model: str
    suite: list[TestCase]
    suite_source: str
    baseline: RunResult
    fix: PromptFix | None = None
    revised: RunResult | None = None
    diff: RegressionDiff | None = None
    events: list[PipelineEvent] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    duration_ms: int = 0
    usage: dict[str, Any] = Field(default_factory=dict)
