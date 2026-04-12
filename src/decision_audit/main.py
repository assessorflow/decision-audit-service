"""FastAPI application entry point for the Decision Audit Service (L-11).

Wires up the hexagonal architecture: config -> adapter -> service -> routes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import structlog
from fastapi import FastAPI

from decision_audit.adapters.stub_store import StubAuditStore
from decision_audit.api.read_routes import router as read_router
from decision_audit.api.write_routes import router as write_router
from decision_audit.config import AuditAdapter, Settings, get_settings
from decision_audit.domain.services import AuditService
from decision_audit.ports.audit_store import AuditStorePort

logger = structlog.get_logger(__name__)


async def _create_store(adapter_type: AuditAdapter, database_url: str) -> AuditStorePort:
    """Create the appropriate audit store adapter based on configuration."""
    if adapter_type == AuditAdapter.POSTGRES:
        from decision_audit.adapters.postgres_store import PostgresAuditStore

        logger.info("audit_store_init", adapter="postgres", database_url=database_url)
        return await PostgresAuditStore.create(database_url)

    logger.info("audit_store_init", adapter="stub")
    return StubAuditStore()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan — initialise and tear down the audit store."""
    settings = get_settings()

    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(structlog, settings.log_level.upper(), 20)
        ),
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
    )

    store = await _create_store(settings.audit_adapter, settings.database_url)
    service = AuditService(store)
    app.state.audit_service = service

    # CR-DAP-001: Optionally start Pub/Sub subscribers for audit event ingestion
    pubsub_adapter = None
    if settings.pubsub_ingest:
        pubsub_adapter = await _start_pubsub_ingest(service, settings)

    logger.info(
        "decision_audit_service_started",
        adapter=settings.audit_adapter.value,
        pubsub_ingest=settings.pubsub_ingest,
    )
    yield

    # Teardown: close Pub/Sub subscriptions
    if pubsub_adapter is not None:
        await pubsub_adapter.close()
        logger.info("pubsub_subscriptions_closed")

    # Teardown: close Postgres pool if applicable
    from decision_audit.adapters.postgres_store import PostgresAuditStore

    if isinstance(store, PostgresAuditStore):
        await store.close()
        logger.info("postgres_pool_closed")

    logger.info("decision_audit_service_stopped")


async def _start_pubsub_ingest(service: AuditService, settings: Settings) -> Any:
    """Start Pub/Sub subscribers for the 3 audit topics (CR-DAP-001)."""
    from af_shared.adapters.real.pubsub_adapter import PubSubAdapter
    from af_shared.contracts.audit_events import (
        SUB_AUDIT_DECISION,
        SUB_AUDIT_EVALUATION,
        SUB_AUDIT_TOKEN_USAGE,
    )

    from decision_audit.subscribers.audit_subscriber import AuditSubscriberHandler

    handler = AuditSubscriberHandler(service)
    adapter = PubSubAdapter(
        project_id=settings.pubsub_project_id,
        emulator_host=settings.pubsub_emulator_host,
    )

    await adapter.subscribe(SUB_AUDIT_DECISION, handler.handle_decision_event)
    await adapter.subscribe(SUB_AUDIT_TOKEN_USAGE, handler.handle_token_usage_event)
    await adapter.subscribe(SUB_AUDIT_EVALUATION, handler.handle_evaluation_event)

    logger.info(
        "pubsub_audit_ingest_started",
        subscriptions=[SUB_AUDIT_DECISION, SUB_AUDIT_TOKEN_USAGE, SUB_AUDIT_EVALUATION],
    )
    return adapter


def create_app() -> FastAPI:
    """Factory function — creates and configures the FastAPI application."""
    app = FastAPI(
        title="Decision Audit Service",
        description="Append-only audit logging for AssessorFlow agents (L-11)",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(write_router)
    app.include_router(read_router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        """Liveness probe endpoint for K8s."""
        return {"status": "healthy"}

    @app.get("/ready")
    async def ready() -> dict[str, str]:
        """Readiness probe endpoint for K8s."""
        return {"status": "ready"}

    return app


# Module-level app instance for uvicorn
app = create_app()
