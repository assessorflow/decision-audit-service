"""Write routes — fire-and-forget POST endpoints for audit logging.

All 3 tables are append-only: INSERT only, never UPDATE or DELETE (Invariant #5).
"""

from __future__ import annotations

from fastapi import APIRouter, Request, status

from decision_audit.api.schemas import (
    CreatedResponse,
    DecisionRequest,
    EvalAuditRequest,
    TokenUsageRequest,
)
from decision_audit.domain.models import DecisionEntry, EvalAuditEntry, TokenUsageEntry
from decision_audit.domain.services import AuditService

router = APIRouter(prefix="/api/v1", tags=["write"])


def _get_service(request: Request) -> AuditService:
    """Retrieve the AuditService from app state."""
    return request.app.state.audit_service  # type: ignore[no-any-return]


@router.post("/decisions", response_model=CreatedResponse, status_code=status.HTTP_201_CREATED)
async def log_decision(body: DecisionRequest, request: Request) -> CreatedResponse:
    """Log an agent decision — fire-and-forget."""
    service = _get_service(request)
    entry = DecisionEntry(
        workflow_id=body.workflow_id,
        agent_name=body.agent_name,
        decision_type=body.decision_type,
        input_summary=body.input_summary,
        output_summary=body.output_summary,
        reasoning_steps=body.reasoning_steps,
        confidence_score=body.confidence_score,
        prompt_version=body.prompt_version,
        model_id=body.model_id,
        grounding_sources=body.grounding_sources,
        assessor_id=body.assessor_id,
    )
    record_id, created_at = await service.log_decision(entry)
    return CreatedResponse(id=record_id, created_at=created_at)


@router.post("/token-usage", response_model=CreatedResponse, status_code=status.HTTP_201_CREATED)
async def log_token_usage(body: TokenUsageRequest, request: Request) -> CreatedResponse:
    """Log LLM token usage — fire-and-forget."""
    service = _get_service(request)
    entry = TokenUsageEntry(
        workflow_id=body.workflow_id,
        agent_name=body.agent_name,
        model_id=body.model_id,
        tokens_input=body.tokens_input,
        tokens_output=body.tokens_output,
        cost_usd=body.cost_usd,
        assessor_id=body.assessor_id,
    )
    record_id, created_at = await service.log_token_usage(entry)
    return CreatedResponse(id=record_id, created_at=created_at)


@router.post(
    "/evaluation-audit", response_model=CreatedResponse, status_code=status.HTTP_201_CREATED
)
async def log_evaluation_audit(body: EvalAuditRequest, request: Request) -> CreatedResponse:
    """Log an evaluation audit entry — fire-and-forget."""
    service = _get_service(request)
    entry = EvalAuditEntry(
        workflow_id=body.workflow_id,
        participant_id=body.participant_id,
        question_id=body.question_id,
        evaluation_method=body.evaluation_method,
        score=body.score,
        max_score=body.max_score,
        reasoning=body.reasoning,
    )
    record_id, created_at = await service.log_evaluation_audit(entry)
    return CreatedResponse(id=record_id, created_at=created_at)
