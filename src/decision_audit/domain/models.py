"""Domain models for the Decision Audit Service.

These are pure domain objects — no framework dependencies.
All 3 tables are append-only: INSERT only, never UPDATE or DELETE (Invariant #5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

# ---------------------------------------------------------------------------
# Write-side models (used when inserting new entries)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionEntry:
    """Data required to insert a new agent decision log entry."""

    workflow_id: str
    agent_name: str
    decision_type: str
    input_summary: dict[str, Any] | None = None
    output_summary: dict[str, Any] | None = None
    reasoning_steps: list[dict[str, Any]] | None = None
    confidence_score: Decimal | None = None
    prompt_version: str | None = None
    model_id: str | None = None
    grounding_sources: list[str] | None = None
    assessor_id: str | None = None


@dataclass(frozen=True)
class TokenUsageEntry:
    """Data required to insert a new token usage ledger entry."""

    workflow_id: str
    agent_name: str
    model_id: str
    tokens_input: int
    tokens_output: int
    cost_usd: Decimal
    assessor_id: str | None = None


@dataclass(frozen=True)
class EvalAuditEntry:
    """Data required to insert a new evaluation audit log entry."""

    workflow_id: str
    participant_id: UUID
    question_id: UUID
    evaluation_method: str
    score: Decimal
    max_score: Decimal
    reasoning: str | None = None


# ---------------------------------------------------------------------------
# Read-side models (returned from queries)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionRecord:
    """A persisted decision log entry with server-assigned id and timestamp."""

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


@dataclass(frozen=True)
class TokenUsageRecord:
    """A persisted token usage ledger entry with server-assigned id and timestamp."""

    id: UUID
    workflow_id: str
    agent_name: str
    model_id: str
    tokens_input: int
    tokens_output: int
    cost_usd: Decimal
    created_at: datetime


@dataclass(frozen=True)
class EvalAuditRecord:
    """A persisted evaluation audit log entry with server-assigned id and timestamp."""

    id: UUID
    workflow_id: str
    participant_id: UUID
    question_id: UUID
    evaluation_method: str
    score: Decimal
    max_score: Decimal
    reasoning: str | None
    created_at: datetime


# ---------------------------------------------------------------------------
# Aggregation models (computed summaries)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentTokenSummary:
    """Per-agent token usage summary."""

    tokens_input: int
    tokens_output: int
    cost_usd: Decimal
    call_count: int


@dataclass(frozen=True)
class TokenUsageSummary:
    """Aggregate token usage summary for a workflow."""

    total_tokens_input: int
    total_tokens_output: int
    total_cost_usd: Decimal
    by_agent: dict[str, AgentTokenSummary] = field(default_factory=dict)
