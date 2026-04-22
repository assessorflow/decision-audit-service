"""Tests for main.py (app factory + lifespan) and config.py (env parsing).

The lifespan path is exercised end-to-end through FastAPI's LifespanManager
using the default stub adapter (no Postgres, no Pub/Sub).  The Postgres
branch of ``_create_store`` is exercised in isolation with asyncpg patched
so the connection pool is never actually opened.
"""

from __future__ import annotations

import importlib
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from decision_audit.adapters.stub_store import StubAuditStore
from decision_audit.config import AuditAdapter, get_settings
from decision_audit.domain.services import AuditService
from decision_audit.main import _create_store, create_app

# ---------------------------------------------------------------------------
# config.get_settings
# ---------------------------------------------------------------------------


class TestGetSettings:
    """Environment-driven Settings construction."""

    def test_defaults_when_env_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for key in [
            "AUDIT_ADAPTER",
            "DATABASE_URL",
            "LOG_LEVEL",
            "PUBSUB_INGEST",
            "PUBSUB_PROJECT_ID",
            "PUBSUB_EMULATOR_HOST",
        ]:
            monkeypatch.delenv(key, raising=False)

        settings = get_settings()
        assert settings.audit_adapter == AuditAdapter.STUB
        assert settings.database_url == "postgresql://localhost:5432/decision_audit"
        assert settings.log_level == "INFO"
        assert settings.pubsub_ingest is False
        assert settings.pubsub_project_id == "assessorflow-local"
        assert settings.pubsub_emulator_host == ""

    def test_postgres_adapter_from_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AUDIT_ADAPTER", "postgres")
        monkeypatch.setenv("DATABASE_URL", "postgresql://host:5432/db")
        settings = get_settings()
        assert settings.audit_adapter == AuditAdapter.POSTGRES
        assert settings.database_url == "postgresql://host:5432/db"

    def test_invalid_adapter_falls_back_to_stub(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """AUDIT_ADAPTER=bogus must silently fall back to the stub adapter."""
        monkeypatch.setenv("AUDIT_ADAPTER", "this-is-not-valid")
        settings = get_settings()
        assert settings.audit_adapter == AuditAdapter.STUB

    def test_pubsub_ingest_true_parses_to_bool(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PUBSUB_INGEST", "TRUE")
        monkeypatch.setenv("PUBSUB_PROJECT_ID", "my-proj")
        monkeypatch.setenv("PUBSUB_EMULATOR_HOST", "localhost:8085")
        settings = get_settings()
        assert settings.pubsub_ingest is True
        assert settings.pubsub_project_id == "my-proj"
        assert settings.pubsub_emulator_host == "localhost:8085"

    def test_adapter_enum_case_insensitive(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AUDIT_ADAPTER", "POSTGRES")
        settings = get_settings()
        assert settings.audit_adapter == AuditAdapter.POSTGRES


# ---------------------------------------------------------------------------
# main._create_store
# ---------------------------------------------------------------------------


class TestCreateStore:
    """Both branches of the adapter factory."""

    async def test_create_store_stub_branch(self) -> None:
        store = await _create_store(AuditAdapter.STUB, "unused")
        assert isinstance(store, StubAuditStore)

    async def test_create_store_postgres_branch(self) -> None:
        """The Postgres branch is driven with asyncpg.create_pool patched."""
        fake_pool = AsyncMock()
        with patch(
            "decision_audit.adapters.postgres_store.asyncpg.create_pool",
            new=AsyncMock(return_value=fake_pool),
        ):
            from decision_audit.adapters.postgres_store import PostgresAuditStore

            store = await _create_store(
                AuditAdapter.POSTGRES, "postgresql://unit:5432/db"
            )
            assert isinstance(store, PostgresAuditStore)


# ---------------------------------------------------------------------------
# create_app + lifespan
# ---------------------------------------------------------------------------


class TestCreateApp:
    """End-to-end app factory + lifespan coverage.

    httpx.ASGITransport bypasses ASGI lifespan events, so the lifespan
    coroutine is exercised directly via its ``__aenter__`` / ``__aexit__``
    hooks.  The HTTP surface (routes) is validated separately with
    AsyncClient + ASGITransport.
    """

    async def test_app_startup_initialises_audit_service(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Full lifespan: service wired, /health + /ready return 200."""
        monkeypatch.setenv("AUDIT_ADAPTER", "stub")
        monkeypatch.setenv("PUBSUB_INGEST", "false")

        app = create_app()
        # Drive the lifespan context directly — httpx won't do it for us.
        async with app.router.lifespan_context(app):
            assert isinstance(
                app.state.audit_service, AuditService  # type: ignore[arg-type]
            )

            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                resp_health = await client.get("/health")
                resp_ready = await client.get("/ready")
            assert resp_health.status_code == 200
            assert resp_ready.status_code == 200
            assert resp_health.json() == {"status": "healthy"}
            assert resp_ready.json() == {"status": "ready"}

    async def test_app_lifespan_closes_postgres_pool_on_shutdown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """POSTGRES path: on shutdown the pool.close() is awaited."""
        monkeypatch.setenv("AUDIT_ADAPTER", "postgres")
        monkeypatch.setenv("PUBSUB_INGEST", "false")
        monkeypatch.setenv("DATABASE_URL", "postgresql://unit:5432/db")

        fake_pool = AsyncMock()
        fake_pool.close = AsyncMock(return_value=None)

        with patch(
            "decision_audit.adapters.postgres_store.asyncpg.create_pool",
            new=AsyncMock(return_value=fake_pool),
        ):
            app = create_app()
            async with app.router.lifespan_context(app):
                # Inside the context the pool is open.
                assert app.state.audit_service is not None
            # After exit the lifespan teardown has awaited close.
            fake_pool.close.assert_awaited()

    async def test_app_lifespan_with_pubsub_ingest(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """PUBSUB_INGEST=true path: _start_pubsub_ingest is invoked + closed."""
        monkeypatch.setenv("AUDIT_ADAPTER", "stub")
        monkeypatch.setenv("PUBSUB_INGEST", "true")

        fake_pubsub_adapter = AsyncMock()
        fake_pubsub_adapter.close = AsyncMock(return_value=None)

        with patch(
            "decision_audit.main._start_pubsub_ingest",
            new=AsyncMock(return_value=fake_pubsub_adapter),
        ) as start_mock:
            app = create_app()
            async with app.router.lifespan_context(app):
                pass

        start_mock.assert_awaited_once()
        fake_pubsub_adapter.close.assert_awaited()

    async def test_start_pubsub_ingest_wires_subscriptions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Drive _start_pubsub_ingest with fake af_shared modules.

        The real ``af_shared`` package isn't installable in this repo, so we
        inject lightweight stub modules into sys.modules for the duration of
        the test.  This covers lines 87-110 of main.py.
        """
        import sys
        import types

        fake_pubsub_adapter = AsyncMock()
        fake_pubsub_adapter.subscribe = AsyncMock(return_value=None)

        class FakePubSubAdapter:  # noqa: D401 — test stub
            def __init__(self, project_id: str, emulator_host: str) -> None:
                self.project_id = project_id
                self.emulator_host = emulator_host
                self.subscribe = fake_pubsub_adapter.subscribe

        # Build the stub module tree: af_shared.adapters.real.pubsub_adapter
        af_shared_mod = types.ModuleType("af_shared")
        adapters_mod = types.ModuleType("af_shared.adapters")
        real_mod = types.ModuleType("af_shared.adapters.real")
        pubsub_adapter_mod = types.ModuleType("af_shared.adapters.real.pubsub_adapter")
        pubsub_adapter_mod.PubSubAdapter = FakePubSubAdapter  # type: ignore[attr-defined]

        contracts_mod = types.ModuleType("af_shared.contracts")
        audit_events_mod = types.ModuleType("af_shared.contracts.audit_events")
        audit_events_mod.SUB_AUDIT_DECISION = "sub-decision"  # type: ignore[attr-defined]
        audit_events_mod.SUB_AUDIT_TOKEN_USAGE = "sub-token"  # type: ignore[attr-defined]
        audit_events_mod.SUB_AUDIT_EVALUATION = "sub-eval"  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "af_shared", af_shared_mod)
        monkeypatch.setitem(sys.modules, "af_shared.adapters", adapters_mod)
        monkeypatch.setitem(sys.modules, "af_shared.adapters.real", real_mod)
        monkeypatch.setitem(
            sys.modules, "af_shared.adapters.real.pubsub_adapter", pubsub_adapter_mod
        )
        monkeypatch.setitem(sys.modules, "af_shared.contracts", contracts_mod)
        monkeypatch.setitem(
            sys.modules, "af_shared.contracts.audit_events", audit_events_mod
        )

        from decision_audit.config import Settings
        from decision_audit.main import _start_pubsub_ingest

        settings = Settings(
            audit_adapter=AuditAdapter.STUB,
            database_url="",
            log_level="INFO",
            pubsub_ingest=True,
            pubsub_project_id="proj-test",
            pubsub_emulator_host="localhost:8085",
        )
        service = AuditService(StubAuditStore())
        adapter = await _start_pubsub_ingest(service, settings)
        assert isinstance(adapter, FakePubSubAdapter)
        # 3 topics are subscribed to.
        assert fake_pubsub_adapter.subscribe.await_count == 3

    async def test_app_has_inline_health_endpoints(self) -> None:
        """create_app defines its own inline /health and /ready handlers."""
        app = create_app()
        async with app.router.lifespan_context(app):
            transport = ASGITransport(app=app)
            async with AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                resp_h = await client.get("/health")
                resp_r = await client.get("/ready")
        assert resp_h.json() == {"status": "healthy"}
        assert resp_r.json() == {"status": "ready"}


# ---------------------------------------------------------------------------
# Module import smoke: module-level `app` instance exists.
# ---------------------------------------------------------------------------


def test_module_level_app_instance_exists() -> None:
    """main.app is created at import time and is a FastAPI instance."""
    from fastapi import FastAPI

    import decision_audit.main as main_module

    assert isinstance(main_module.app, FastAPI)
    # Force re-import for coverage (defensive — no side effects on stub path).
    importlib.reload(main_module)
    assert isinstance(main_module.app, FastAPI)
