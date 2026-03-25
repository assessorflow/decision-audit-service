"""StubAuditStore — in-memory implementation of AuditStorePort.

Used for unit tests and local development without PostgreSQL.
Generates UUIDs and timestamps server-side to match the real adapter behaviour.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

from decision_audit.domain.models import (
    DecisionEntry,
    DecisionRecord,
    EvalAuditEntry,
    EvalAuditRecord,
    TokenUsageEntry,
    TokenUsageRecord,
)
from decision_audit.ports.audit_store import AuditStorePort


class StubAuditStore(AuditStorePort):
    """In-memory audit store backed by plain Python lists."""

    def __init__(self) -> None:
        self._decisions: list[DecisionRecord] = []
        self._token_usage: list[TokenUsageRecord] = []
        self._eval_audits: list[EvalAuditRecord] = []

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    async def insert_decision(self, entry: DecisionEntry) -> tuple[UUID, datetime]:
        record_id = uuid4()
        created_at = datetime.now(UTC)
        record = DecisionRecord(
            id=record_id,
            workflow_id=entry.workflow_id,
            agent_name=entry.agent_name,
            decision_type=entry.decision_type,
            input_summary=entry.input_summary,
            output_summary=entry.output_summary,
            reasoning_steps=entry.reasoning_steps,
            confidence_score=entry.confidence_score,
            prompt_version=entry.prompt_version,
            model_id=entry.model_id,
            grounding_sources=entry.grounding_sources,
            created_at=created_at,
        )
        self._decisions.append(record)
        return record_id, created_at

    async def insert_token_usage(self, entry: TokenUsageEntry) -> tuple[UUID, datetime]:
        record_id = uuid4()
        created_at = datetime.now(UTC)
        record = TokenUsageRecord(
            id=record_id,
            workflow_id=entry.workflow_id,
            agent_name=entry.agent_name,
            model_id=entry.model_id,
            tokens_input=entry.tokens_input,
            tokens_output=entry.tokens_output,
            cost_usd=entry.cost_usd,
            created_at=created_at,
        )
        self._token_usage.append(record)
        return record_id, created_at

    async def insert_evaluation_audit(self, entry: EvalAuditEntry) -> tuple[UUID, datetime]:
        record_id = uuid4()
        created_at = datetime.now(UTC)
        record = EvalAuditRecord(
            id=record_id,
            workflow_id=entry.workflow_id,
            participant_id=entry.participant_id,
            question_id=entry.question_id,
            evaluation_method=entry.evaluation_method,
            score=entry.score,
            max_score=entry.max_score,
            reasoning=entry.reasoning,
            created_at=created_at,
        )
        self._eval_audits.append(record)
        return record_id, created_at

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    async def get_decisions_by_workflow(self, workflow_id: str) -> list[DecisionRecord]:
        return sorted(
            [r for r in self._decisions if r.workflow_id == workflow_id],
            key=lambda r: r.created_at,
        )

    async def get_token_usage_by_workflow(self, workflow_id: str) -> list[TokenUsageRecord]:
        return sorted(
            [r for r in self._token_usage if r.workflow_id == workflow_id],
            key=lambda r: r.created_at,
        )

    async def get_evaluation_audits_by_workflow(self, workflow_id: str) -> list[EvalAuditRecord]:
        return sorted(
            [r for r in self._eval_audits if r.workflow_id == workflow_id],
            key=lambda r: r.created_at,
        )
