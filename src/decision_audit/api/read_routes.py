"""Read routes — GET endpoints for the frontend agent trace UI.

These endpoints serve the agent_trace.html mockup, providing workflow-level
views of decisions and token usage (with per-agent summary).
"""

from __future__ import annotations

from fastapi import APIRouter, Request

from decision_audit.api.schemas import (
    AgentTokenSummaryResponse,
    DecisionResponse,
    TokenUsageEntryResponse,
    TokenUsageResponse,
    TokenUsageSummaryResponse,
)
from decision_audit.domain.services import AuditService

router = APIRouter(prefix="/api/v1/workflows", tags=["read"])


def _get_service(request: Request) -> AuditService:
    """Retrieve the AuditService from app state."""
    return request.app.state.audit_service  # type: ignore[no-any-return]


@router.get("/{workflow_id}/decisions", response_model=list[DecisionResponse])
async def get_decisions(workflow_id: str, request: Request) -> list[DecisionResponse]:
    """Get all decisions for a workflow, ordered by created_at ASC."""
    service = _get_service(request)
    records = await service.get_decisions(workflow_id)
    return [
        DecisionResponse(
            id=r.id,
            workflow_id=r.workflow_id,
            agent_name=r.agent_name,
            decision_type=r.decision_type,
            input_summary=r.input_summary,
            output_summary=r.output_summary,
            reasoning_steps=r.reasoning_steps,
            confidence_score=r.confidence_score,
            prompt_version=r.prompt_version,
            model_id=r.model_id,
            grounding_sources=r.grounding_sources,
            created_at=r.created_at,
        )
        for r in records
    ]


@router.get("/{workflow_id}/token-usage", response_model=TokenUsageResponse)
async def get_token_usage(workflow_id: str, request: Request) -> TokenUsageResponse:
    """Get token usage entries and computed per-agent summary for a workflow."""
    service = _get_service(request)
    records, summary = await service.get_token_usage(workflow_id)

    entries = [
        TokenUsageEntryResponse(
            id=r.id,
            workflow_id=r.workflow_id,
            agent_name=r.agent_name,
            model_id=r.model_id,
            tokens_input=r.tokens_input,
            tokens_output=r.tokens_output,
            cost_usd=r.cost_usd,
            created_at=r.created_at,
        )
        for r in records
    ]

    summary_response = TokenUsageSummaryResponse(
        total_tokens_input=summary.total_tokens_input,
        total_tokens_output=summary.total_tokens_output,
        total_cost_usd=summary.total_cost_usd,
        by_agent={
            name: AgentTokenSummaryResponse(
                tokens_input=agent.tokens_input,
                tokens_output=agent.tokens_output,
                cost_usd=agent.cost_usd,
                call_count=agent.call_count,
            )
            for name, agent in summary.by_agent.items()
        },
    )

    return TokenUsageResponse(entries=entries, summary=summary_response)
