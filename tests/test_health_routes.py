"""Tests for health/readiness probe routes (api/health_routes.py).

These routes are not wired into the main app factory (the top-level
create_app() defines its own inline /health and /ready handlers), but the
module ships as a separate APIRouter that can be mounted into any FastAPI
app.  These tests mount it directly to drive line coverage of the module.
"""

from __future__ import annotations

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from decision_audit.adapters.stub_store import StubAuditStore
from decision_audit.api.health_routes import (
    HealthResponse,
    ReadyResponse,
)
from decision_audit.api.health_routes import (
    router as health_router,
)
from decision_audit.domain.services import AuditService


def _make_app_with_health_router(service: AuditService | None) -> FastAPI:
    """Create a minimal FastAPI app that only mounts the health_routes router."""
    app = FastAPI()
    app.include_router(health_router)
    # The readiness endpoint reads state.audit_service from request.app.state.
    app.state.audit_service = service
    return app


# ---------------------------------------------------------------------------
# Pydantic response models
# ---------------------------------------------------------------------------


class TestHealthResponseModels:
    """Direct construction of the response models (pydantic coverage)."""

    def test_health_response_defaults(self) -> None:
        resp = HealthResponse(status="healthy")
        assert resp.status == "healthy"
        assert resp.version == "0.1.0"

    def test_health_response_custom_version(self) -> None:
        resp = HealthResponse(status="healthy", version="9.9.9")
        assert resp.version == "9.9.9"

    def test_ready_response_defaults(self) -> None:
        resp = ReadyResponse(status="ready")
        assert resp.status == "ready"
        assert resp.checks is None

    def test_ready_response_with_checks(self) -> None:
        resp = ReadyResponse(status="ready", checks={"db": True, "queue": False})
        assert resp.checks == {"db": True, "queue": False}


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


class TestHealthEndpoint:
    """Tests for GET /health (liveness probe)."""

    async def test_health_endpoint_returns_200(self) -> None:
        service = AuditService(StubAuditStore())
        app = _make_app_with_health_router(service)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/health")
        assert resp.status_code == 200

    async def test_health_endpoint_returns_healthy_status(self) -> None:
        service = AuditService(StubAuditStore())
        app = _make_app_with_health_router(service)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/health")
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["version"] == "0.1.0"


# ---------------------------------------------------------------------------
# /ready
# ---------------------------------------------------------------------------


class TestReadyEndpoint:
    """Tests for GET /ready (readiness probe)."""

    async def test_ready_endpoint_returns_200_when_service_present(self) -> None:
        service = AuditService(StubAuditStore())
        app = _make_app_with_health_router(service)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/ready")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ready"
        assert data["checks"] == {"audit_service": True}

    async def test_ready_endpoint_reports_audit_service_false_when_missing(self) -> None:
        """When app.state.audit_service is None, the check reports False."""
        app = _make_app_with_health_router(None)
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            resp = await c.get("/ready")
        assert resp.status_code == 200
        data = resp.json()
        assert data["checks"] == {"audit_service": False}
