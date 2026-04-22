"""Pydantic request/response schemas for the Decision Audit Service API."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Write request schemas
# ---------------------------------------------------------------------------


class DecisionRequest(BaseModel):
    """POST /api/v1/decisions request body."""

    workflow_id: str = Field(..., min_length=1, max_length=50)
    agent_name: str = Field(..., min_length=1, max_length=100)
    decision_type: str = Field(..., min_length=1, max_length=100)
    input_summary: dict[str, Any] | None = None
    output_summary: dict[str, Any] | None = None
    reasoning_steps: list[dict[str, Any]] | None = None
    confidence_score: Decimal | None = Field(None, ge=0, le=1)
    prompt_version: str | None = Field(None, max_length=100)
    model_id: str | None = Field(None, max_length=100)
    grounding_sources: list[str] | None = None
    assessor_id: str | None = None


class TokenUsageRequest(BaseModel):
    """POST /api/v1/token-usage request body."""

    workflow_id: str = Field(..., min_length=1, max_length=50)
    agent_name: str = Field(..., min_length=1, max_length=100)
    model_id: str = Field(..., min_length=1, max_length=100)
    tokens_input: int = Field(..., ge=0)
    tokens_output: int = Field(..., ge=0)
    cost_usd: Decimal = Field(..., ge=0)
    assessor_id: str | None = None


class EvalAuditRequest(BaseModel):
    """POST /api/v1/evaluation-audit request body."""

    workflow_id: str = Field(..., min_length=1, max_length=50)
    participant_id: UUID
    question_id: UUID
    evaluation_method: str = Field(..., min_length=1, max_length=50)
    score: Decimal = Field(..., ge=0)
    max_score: Decimal = Field(..., gt=0)
    reasoning: str | None = None


# ---------------------------------------------------------------------------
# Write response schema (shared by all 3 write endpoints)
# ---------------------------------------------------------------------------


class CreatedResponse(BaseModel):
    """Response for all write endpoints — fire-and-forget acknowledgement."""

    id: UUID
    created_at: datetime


# ---------------------------------------------------------------------------
# Read response schemas
# ---------------------------------------------------------------------------


class DecisionResponse(BaseModel):
    """Single decision entry in the GET /decisions response."""

    id: UUID
    workflow_id: str
    agent_name: str
    decision_type: str
    input_summary: dict[str, Any] | None
    output_summary: dict[str, Any] | None
    reasoning_steps: list[dict[str, Any]] | None
    confidence_score: Decimal | None
    prompt_version: str | None
    model_id: str | None
    grounding_sources: list[str] | None
    created_at: datetime


class TokenUsageEntryResponse(BaseModel):
    """Single token usage entry in the GET /token-usage response."""

    id: UUID
    workflow_id: str
    agent_name: str
    model_id: str
    tokens_input: int
    tokens_output: int
    cost_usd: Decimal
    created_at: datetime


class AgentTokenSummaryResponse(BaseModel):
    """Per-agent token usage summary."""

    tokens_input: int
    tokens_output: int
    cost_usd: Decimal
    call_count: int


class TokenUsageSummaryResponse(BaseModel):
    """Aggregate token usage summary."""

    total_tokens_input: int
    total_tokens_output: int
    total_cost_usd: Decimal
    by_agent: dict[str, AgentTokenSummaryResponse]


class TokenUsageResponse(BaseModel):
    """GET /workflows/{workflow_id}/token-usage response."""

    entries: list[TokenUsageEntryResponse]
    summary: TokenUsageSummaryResponse


class EvalAuditResponse(BaseModel):
    """Single evaluation audit entry."""

    id: UUID
    workflow_id: str
    participant_id: UUID
    question_id: UUID
    evaluation_method: str
    score: Decimal
    max_score: Decimal
    reasoning: str | None
    created_at: datetime
