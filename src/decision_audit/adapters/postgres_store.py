"""PostgresAuditStore — asyncpg implementation of AuditStorePort.

Used for integration tests and production. Requires a running PostgreSQL
instance with the decision_audit database and tables already created
(via init-databases.sql / Flyway migrations).
"""

from __future__ import annotations

import json
from datetime import datetime
from uuid import UUID

import asyncpg

from decision_audit.domain.models import (
    DecisionEntry,
    DecisionRecord,
    EvalAuditEntry,
    EvalAuditRecord,
    TokenUsageEntry,
    TokenUsageRecord,
)
from decision_audit.ports.audit_store import AuditStorePort


class PostgresAuditStore(AuditStorePort):
    """PostgreSQL audit store backed by asyncpg."""

    def __init__(self, pool: asyncpg.Pool) -> None:  # type: ignore[type-arg]
        self._pool = pool

    @classmethod
    async def create(cls, database_url: str) -> PostgresAuditStore:
        """Factory method — creates a connection pool and returns the adapter."""
        pool = await asyncpg.create_pool(dsn=database_url, min_size=2, max_size=10)
        return cls(pool)

    async def close(self) -> None:
        """Close the connection pool."""
        await self._pool.close()

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    async def insert_decision(self, entry: DecisionEntry) -> tuple[UUID, datetime]:
        sql = """
            INSERT INTO agent_decision_log (
                workflow_id, agent_name, decision_type,
                input_summary, output_summary, reasoning_steps,
                confidence_score, prompt_version, model_id,
                grounding_sources, assessor_id
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            RETURNING id, created_at
        """
        row = await self._pool.fetchrow(
            sql,
            entry.workflow_id,
            entry.agent_name,
            entry.decision_type,
            json.dumps(entry.input_summary) if entry.input_summary is not None else None,
            json.dumps(entry.output_summary) if entry.output_summary is not None else None,
            json.dumps(entry.reasoning_steps) if entry.reasoning_steps is not None else None,
            entry.confidence_score,
            entry.prompt_version,
            entry.model_id,
            json.dumps(entry.grounding_sources) if entry.grounding_sources is not None else None,
            entry.assessor_id,
        )
        return row["id"], row["created_at"]  # type: ignore[index]

    async def insert_token_usage(self, entry: TokenUsageEntry) -> tuple[UUID, datetime]:
        sql = """
            INSERT INTO token_usage_ledger (
                workflow_id, agent_name, model_id,
                tokens_input, tokens_output, cost_usd, assessor_id
            ) VALUES ($1, $2, $3, $4, $5, $6, $7)
            RETURNING id, created_at
        """
        row = await self._pool.fetchrow(
            sql,
            entry.workflow_id,
            entry.agent_name,
            entry.model_id,
            entry.tokens_input,
            entry.tokens_output,
            entry.cost_usd,
            entry.assessor_id,
        )
        return row["id"], row["created_at"]  # type: ignore[index]

    async def insert_evaluation_audit(self, entry: EvalAuditEntry) -> tuple[UUID, datetime]:
        sql = """
            INSERT INTO evaluation_audit_log (
                workflow_id, participant_id, question_id,
                evaluation_method, score, max_score, reasoning
            ) VALUES ($1, $2, $3, $4, $5, $6, $7)
            RETURNING id, created_at
        """
        row = await self._pool.fetchrow(
            sql,
            entry.workflow_id,
            entry.participant_id,
            entry.question_id,
            entry.evaluation_method,
            entry.score,
            entry.max_score,
            entry.reasoning,
        )
        return row["id"], row["created_at"]  # type: ignore[index]

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    async def get_decisions_by_workflow(self, workflow_id: str) -> list[DecisionRecord]:
        sql = """
            SELECT id, workflow_id, agent_name, decision_type,
                   input_summary, output_summary, reasoning_steps,
                   confidence_score, prompt_version, model_id,
                   grounding_sources, created_at
            FROM agent_decision_log
            WHERE workflow_id = $1
            ORDER BY created_at ASC
        """
        rows = await self._pool.fetch(sql, workflow_id)
        return [
            DecisionRecord(
                id=row["id"],
                workflow_id=row["workflow_id"],
                agent_name=row["agent_name"],
                decision_type=row["decision_type"],
                input_summary=json.loads(row["input_summary"])
                if row["input_summary"] is not None
                else None,
                output_summary=json.loads(row["output_summary"])
                if row["output_summary"] is not None
                else None,
                reasoning_steps=json.loads(row["reasoning_steps"])
                if row["reasoning_steps"] is not None
                else None,
                confidence_score=row["confidence_score"],
                prompt_version=row["prompt_version"],
                model_id=row["model_id"],
                grounding_sources=json.loads(row["grounding_sources"])
                if row["grounding_sources"] is not None
                else None,
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def get_token_usage_by_workflow(self, workflow_id: str) -> list[TokenUsageRecord]:
        sql = """
            SELECT id, workflow_id, agent_name, model_id,
                   tokens_input, tokens_output, cost_usd, created_at
            FROM token_usage_ledger
            WHERE workflow_id = $1
            ORDER BY created_at ASC
        """
        rows = await self._pool.fetch(sql, workflow_id)
        return [
            TokenUsageRecord(
                id=row["id"],
                workflow_id=row["workflow_id"],
                agent_name=row["agent_name"],
                model_id=row["model_id"],
                tokens_input=row["tokens_input"],
                tokens_output=row["tokens_output"],
                cost_usd=row["cost_usd"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def get_evaluation_audits_by_workflow(self, workflow_id: str) -> list[EvalAuditRecord]:
        sql = """
            SELECT id, workflow_id, participant_id, question_id,
                   evaluation_method, score, max_score, reasoning, created_at
            FROM evaluation_audit_log
            WHERE workflow_id = $1
            ORDER BY created_at ASC
        """
        rows = await self._pool.fetch(sql, workflow_id)
        return [
            EvalAuditRecord(
                id=row["id"],
                workflow_id=row["workflow_id"],
                participant_id=row["participant_id"],
                question_id=row["question_id"],
                evaluation_method=row["evaluation_method"],
                score=row["score"],
                max_score=row["max_score"],
                reasoning=row["reasoning"],
                created_at=row["created_at"],
            )
            for row in rows
        ]
