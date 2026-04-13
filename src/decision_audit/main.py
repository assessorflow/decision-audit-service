"""FastAPI application entry point for the Decision Audit Service (L-11).

Wires up the hexagonal architecture: config -> adapter -> service -> routes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

import structlog
from fastapi import FastAPI

from decision_audit.adapters.stub_store import StubAuditStore
from decision_audit.api.health_routes import router as health_router
from decision_audit.api.read_routes import router as read_router
from decision_audit.api.write_routes import router as write_router
from decision_audit.config import AuditAdapter, get_settings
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
            logging.getLevelName(settings.log_level)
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

    logger.info("decision_audit_service_started", adapter=settings.audit_adapter.value)
    yield

    # Teardown: close Postgres pool if applicable
    from decision_audit.adapters.postgres_store import PostgresAuditStore

    if isinstance(store, PostgresAuditStore):
        await store.close()
        logger.info("postgres_pool_closed")

    logger.info("decision_audit_service_stopped")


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
    app.include_router(health_router)
    return app


# Module-level app instance for uvicorn
app = create_app()
