"""Pub/Sub subscriber handler for decision audit events (CR-DAP-001).

Consumes messages from 3 audit topics and persists them via AuditService:
    - assessorflow.audit.decision     → agent_decision_log
    - assessorflow.audit.token-usage  → token_usage_ledger
    - assessorflow.audit.evaluation   → evaluation_audit_log

Each handler receives the inner ``payload`` dict from the standard
Pub/Sub envelope (unwrapped by the PubSubAdapter subscriber).
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any
from uuid import UUID

import structlog

from decision_audit.domain.models import DecisionEntry, EvalAuditEntry, TokenUsageEntry
from decision_audit.domain.services import AuditService

logger = structlog.get_logger(__name__)


class AuditSubscriberHandler:
    """Handles incoming Pub/Sub audit events and persists via AuditService."""

    def __init__(self, service: AuditService) -> None:
        self._service = service

    async def handle_decision_event(
        self, payload: dict[str, Any], attributes: dict[str, str]
    ) -> None:
        """Handle a decision audit event from assessorflow.audit.decision."""
        entry = DecisionEntry(
            workflow_id=payload["workflow_id"],
            agent_name=payload["agent_name"],
            decision_type=payload["decision_type"],
            input_summary=payload.get("input_summary"),
            output_summary=payload.get("output_summary"),
            reasoning_steps=payload.get("reasoning_steps"),
            confidence_score=(
                Decimal(str(payload["confidence_score"]))
                if payload.get("confidence_score") is not None
                else None
            ),
            prompt_version=payload.get("prompt_version"),
            model_id=payload.get("model_id"),
            grounding_sources=payload.get("grounding_sources"),
            assessor_id=payload.get("assessor_id"),
        )
        record_id, created_at = await self._service.log_decision(entry)
        logger.info(
            "audit_decision_ingested",
            workflow_id=entry.workflow_id,
            agent_name=entry.agent_name,
            decision_id=str(record_id),
        )

    async def handle_token_usage_event(
        self, payload: dict[str, Any], attributes: dict[str, str]
    ) -> None:
        """Handle a token usage event from assessorflow.audit.token-usage."""
        entry = TokenUsageEntry(
            workflow_id=payload["workflow_id"],
            agent_name=payload["agent_name"],
            model_id=payload["model_id"],
            tokens_input=payload["tokens_input"],
            tokens_output=payload["tokens_output"],
            cost_usd=Decimal(str(payload["cost_usd"])),
            assessor_id=payload.get("assessor_id"),
        )
        record_id, created_at = await self._service.log_token_usage(entry)
        logger.info(
            "audit_token_usage_ingested",
            workflow_id=entry.workflow_id,
            agent_name=entry.agent_name,
            usage_id=str(record_id),
        )

    async def handle_evaluation_event(
        self, payload: dict[str, Any], attributes: dict[str, str]
    ) -> None:
        """Handle an evaluation audit event from assessorflow.audit.evaluation."""
        entry = EvalAuditEntry(
            workflow_id=payload["workflow_id"],
            participant_id=UUID(payload["participant_id"]),
            question_id=UUID(payload["question_id"]),
            evaluation_method=payload["evaluation_method"],
            score=Decimal(str(payload["score"])),
            max_score=Decimal(str(payload["max_score"])),
            reasoning=payload.get("reasoning"),
        )
        record_id, created_at = await self._service.log_evaluation_audit(entry)
        logger.info(
            "audit_evaluation_ingested",
            workflow_id=entry.workflow_id,
            participant_id=str(entry.participant_id),
            audit_id=str(record_id),
        )
