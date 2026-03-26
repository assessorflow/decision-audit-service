"""Configuration for the Decision Audit Service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import StrEnum


class AuditAdapter(StrEnum):
    """Supported audit store adapters."""

    STUB = "stub"
    POSTGRES = "postgres"


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    audit_adapter: AuditAdapter
    database_url: str
    log_level: str

    # Pub/Sub ingest (CR-DAP-001): when True, the service subscribes to
    # 3 audit topics in addition to serving REST write endpoints.
    pubsub_ingest: bool
    pubsub_project_id: str
    pubsub_emulator_host: str


def get_settings() -> Settings:
    """Create a Settings instance from the current environment."""
    adapter_raw = os.getenv("AUDIT_ADAPTER", "stub").lower()
    try:
        adapter = AuditAdapter(adapter_raw)
    except ValueError:
        adapter = AuditAdapter.STUB

    return Settings(
        audit_adapter=adapter,
        database_url=os.getenv("DATABASE_URL", "postgresql://localhost:5432/decision_audit"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        pubsub_ingest=os.getenv("PUBSUB_INGEST", "false").lower() == "true",
        pubsub_project_id=os.getenv("PUBSUB_PROJECT_ID", "assessorflow-local"),
        pubsub_emulator_host=os.getenv("PUBSUB_EMULATOR_HOST", "localhost:18085"),
    )
