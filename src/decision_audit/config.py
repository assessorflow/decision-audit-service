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
    )
