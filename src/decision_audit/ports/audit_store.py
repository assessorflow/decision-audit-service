"""AuditStorePort — abstract interface for audit persistence.

Adapters implement this port to provide either in-memory (stub) or
PostgreSQL-backed persistence. Core domain logic depends only on this
interface (ADR-42 hexagonal boundary).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from uuid import UUID

from decision_audit.domain.models import (
    DecisionEntry,
    DecisionRecord,
    EvalAuditEntry,
    EvalAuditRecord,
    TokenUsageEntry,
    TokenUsageRecord,
)


class AuditStorePort(ABC):
    """Abstract port for audit log persistence."""

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    @abstractmethod
    async def insert_decision(self, entry: DecisionEntry) -> tuple[UUID, datetime]:
        """Insert a decision log entry. Returns (id, created_at)."""
        ...

    @abstractmethod
    async def insert_token_usage(self, entry: TokenUsageEntry) -> tuple[UUID, datetime]:
        """Insert a token usage entry. Returns (id, created_at)."""
        ...

    @abstractmethod
    async def insert_evaluation_audit(self, entry: EvalAuditEntry) -> tuple[UUID, datetime]:
        """Insert an evaluation audit entry. Returns (id, created_at)."""
        ...

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    @abstractmethod
    async def get_decisions_by_workflow(self, workflow_id: str) -> list[DecisionRecord]:
        """Get all decisions for a workflow, ordered by created_at ASC."""
        ...

    @abstractmethod
    async def get_token_usage_by_workflow(self, workflow_id: str) -> list[TokenUsageRecord]:
        """Get all token usage entries for a workflow, ordered by created_at ASC."""
        ...

    @abstractmethod
    async def get_evaluation_audits_by_workflow(self, workflow_id: str) -> list[EvalAuditRecord]:
        """Get all evaluation audit entries for a workflow, ordered by created_at ASC."""
        ...
