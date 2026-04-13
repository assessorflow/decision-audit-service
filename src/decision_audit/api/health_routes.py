"""Health check routes for the Decision Audit Service.

Standard Kubernetes health endpoints for liveness and readiness probes.
"""

from __future__ import annotations

from fastapi import APIRouter, Request, status
from pydantic import BaseModel

from decision_audit.domain.services import AuditService

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Health check response model."""

    status: str
    version: str = "0.1.0"


class ReadyResponse(BaseModel):
    """Readiness check response model."""

    status: str
    checks: dict[str, bool] | None = None


def _get_service(request: Request) -> AuditService:
    """Retrieve the AuditService from app state."""
    return request.app.state.audit_service  # type: ignore[no-any-return]


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """Liveness probe - returns 200 if the process is running."""
    return HealthResponse(status="healthy")


@router.get("/ready", response_model=ReadyResponse)
async def readiness_check(request: Request) -> ReadyResponse:
    """Readiness probe - returns 200 if the service is ready to accept traffic."""
    service = _get_service(request)
    checks: dict[str, bool] = {
        "audit_service": service is not None,
    }
    return ReadyResponse(status="ready", checks=checks)
