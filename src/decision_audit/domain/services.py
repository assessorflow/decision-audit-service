"""AuditService — core business logic for the Decision Audit Service.

Thin service layer that delegates persistence to the AuditStorePort and
computes read-side aggregations (token usage summary).
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from uuid import UUID

import structlog

from decision_audit.domain.models import (
    AgentTokenSummary,
    DecisionEntry,
    DecisionRecord,
    EvalAuditEntry,
    EvalAuditRecord,
    TokenUsageEntry,
    TokenUsageRecord,
    TokenUsageSummary,
)
from decision_audit.ports.audit_store import AuditStorePort

logger = structlog.get_logger(__name__)


class AuditService:
    """Core audit service — all reads and writes go through here."""

    def __init__(self, store: AuditStorePort) -> None:
        self._store = store

    # ------------------------------------------------------------------
    # Write operations (fire-and-forget)
    # ------------------------------------------------------------------

    async def log_decision(self, entry: DecisionEntry) -> tuple[UUID, datetime]:
        """Log an agent decision. Returns (id, created_at)."""
        result = await self._store.insert_decision(entry)
        logger.info(
            "decision_logged",
            workflow_id=entry.workflow_id,
            agent_name=entry.agent_name,
            decision_type=entry.decision_type,
            decision_id=str(result[0]),
        )
        return result

    async def log_token_usage(self, entry: TokenUsageEntry) -> tuple[UUID, datetime]:
        """Log LLM token usage. Returns (id, created_at)."""
        result = await self._store.insert_token_usage(entry)
        logger.info(
            "token_usage_logged",
            workflow_id=entry.workflow_id,
            agent_name=entry.agent_name,
            model_id=entry.model_id,
            tokens_input=entry.tokens_input,
            tokens_output=entry.tokens_output,
            usage_id=str(result[0]),
        )
        return result

    async def log_evaluation_audit(self, entry: EvalAuditEntry) -> tuple[UUID, datetime]:
        """Log an evaluation audit entry. Returns (id, created_at)."""
        result = await self._store.insert_evaluation_audit(entry)
        logger.info(
            "evaluation_audit_logged",
            workflow_id=entry.workflow_id,
            participant_id=str(entry.participant_id),
            question_id=str(entry.question_id),
            evaluation_method=entry.evaluation_method,
            audit_id=str(result[0]),
        )
        return result

    # ------------------------------------------------------------------
    # Read operations (for frontend agent trace UI)
    # ------------------------------------------------------------------

    async def get_decisions(self, workflow_id: str) -> list[DecisionRecord]:
        """Get all decisions for a workflow, ordered by created_at ASC."""
        records = await self._store.get_decisions_by_workflow(workflow_id)
        logger.info(
            "decisions_retrieved",
            workflow_id=workflow_id,
            count=len(records),
        )
        return records

    async def get_token_usage(
        self, workflow_id: str
    ) -> tuple[list[TokenUsageRecord], TokenUsageSummary]:
        """Get token usage entries and computed summary for a workflow."""
        records = await self._store.get_token_usage_by_workflow(workflow_id)
        summary = self._compute_summary(records)
        logger.info(
            "token_usage_retrieved",
            workflow_id=workflow_id,
            count=len(records),
            total_cost_usd=str(summary.total_cost_usd),
        )
        return records, summary

    # ------------------------------------------------------------------
    # Read operations (evaluation audit — for completeness)
    # ------------------------------------------------------------------

    async def get_evaluation_audits(self, workflow_id: str) -> list[EvalAuditRecord]:
        """Get all evaluation audit entries for a workflow, ordered by created_at ASC."""
        records = await self._store.get_evaluation_audits_by_workflow(workflow_id)
        logger.info(
            "evaluation_audits_retrieved",
            workflow_id=workflow_id,
            count=len(records),
        )
        return records

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_summary(records: list[TokenUsageRecord]) -> TokenUsageSummary:
        """Aggregate token usage records into a per-agent summary."""
        total_input = 0
        total_output = 0
        total_cost = Decimal("0")
        by_agent: dict[str, dict[str, int | Decimal]] = {}

        for record in records:
            total_input += record.tokens_input
            total_output += record.tokens_output
            total_cost += record.cost_usd

            if record.agent_name not in by_agent:
                by_agent[record.agent_name] = {
                    "tokens_input": 0,
                    "tokens_output": 0,
                    "cost_usd": Decimal("0"),
                    "call_count": 0,
                }

            agent = by_agent[record.agent_name]
            agent["tokens_input"] = int(agent["tokens_input"]) + record.tokens_input
            agent["tokens_output"] = int(agent["tokens_output"]) + record.tokens_output
            agent["cost_usd"] = Decimal(str(agent["cost_usd"])) + record.cost_usd
            agent["call_count"] = int(agent["call_count"]) + 1

        agent_summaries = {
            name: AgentTokenSummary(
                tokens_input=int(data["tokens_input"]),
                tokens_output=int(data["tokens_output"]),
                cost_usd=Decimal(str(data["cost_usd"])),
                call_count=int(data["call_count"]),
            )
            for name, data in by_agent.items()
        }

        return TokenUsageSummary(
            total_tokens_input=total_input,
            total_tokens_output=total_output,
            total_cost_usd=total_cost,
            by_agent=agent_summaries,
        )
