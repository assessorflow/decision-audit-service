"""Unit tests for PostgresAuditStore (adapters/postgres_store.py).

These tests stub asyncpg.Pool behaviour with AsyncMock so the adapter can
be exercised without a live PostgreSQL server.  They assert both the SQL
argument wiring (positional args passed to fetchrow/fetch) and the
row-to-record mapping on the read path.

The `create` classmethod is covered by patching asyncpg.create_pool.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from decision_audit.adapters.postgres_store import PostgresAuditStore
from decision_audit.domain.models import (
    DecisionEntry,
    EvalAuditEntry,
    TokenUsageEntry,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_pool_mock(
    fetchrow_returns: dict | list | None = None,
    fetch_returns: list | None = None,
) -> AsyncMock:
    """Build an AsyncMock that mimics the subset of asyncpg.Pool we use."""
    pool = AsyncMock()
    pool.fetchrow = AsyncMock(return_value=fetchrow_returns)
    pool.fetch = AsyncMock(return_value=fetch_returns or [])
    pool.close = AsyncMock(return_value=None)
    return pool


# ---------------------------------------------------------------------------
# create / close
# ---------------------------------------------------------------------------


class TestCreateAndClose:
    """Factory method and teardown path."""

    async def test_create_invokes_asyncpg_create_pool_and_wraps_result(self) -> None:
        fake_pool = _make_pool_mock()
        with patch(
            "decision_audit.adapters.postgres_store.asyncpg.create_pool",
            new=AsyncMock(return_value=fake_pool),
        ) as create_pool_mock:
            store = await PostgresAuditStore.create(
                "postgresql://unit-test:5432/decision_audit"
            )

        create_pool_mock.assert_awaited_once()
        kwargs = create_pool_mock.await_args.kwargs
        assert kwargs["dsn"] == "postgresql://unit-test:5432/decision_audit"
        assert kwargs["min_size"] == 2
        assert kwargs["max_size"] == 10
        assert isinstance(store, PostgresAuditStore)

    async def test_close_closes_underlying_pool(self) -> None:
        pool = _make_pool_mock()
        store = PostgresAuditStore(pool)
        await store.close()
        pool.close.assert_awaited_once()


# ---------------------------------------------------------------------------
# insert_decision
# ---------------------------------------------------------------------------


class TestInsertDecision:
    """Covers JSON serialisation branches + None pass-through + assessor_id."""

    async def _invoke(self, entry: DecisionEntry) -> tuple:
        returned_id = uuid4()
        returned_at = datetime.now(UTC)
        pool = _make_pool_mock(
            fetchrow_returns={"id": returned_id, "created_at": returned_at}
        )
        store = PostgresAuditStore(pool)
        rid, created = await store.insert_decision(entry)
        return pool, rid, created, returned_id, returned_at

    async def test_insert_decision_passes_all_fields_as_json(self) -> None:
        entry = DecisionEntry(
            workflow_id="wf-pg-001",
            agent_name="validator-agent",
            decision_type="content_validation",
            input_summary={"file_count": 3},
            output_summary={"status": "PROCEED"},
            reasoning_steps=[{"step": 1, "action": "blur check"}],
            confidence_score=Decimal("0.91"),
            prompt_version="v1",
            model_id="gemini-2.0-flash",
            grounding_sources=["chunk_1"],
            assessor_id="11111111-2222-3333-4444-555555555555",
        )
        pool, rid, created, ret_id, ret_at = await self._invoke(entry)

        assert rid == ret_id
        assert created == ret_at

        pool.fetchrow.assert_awaited_once()
        # The SQL is the first positional arg; the bound params follow.
        sql, *args = pool.fetchrow.await_args.args
        assert "INSERT INTO agent_decision_log" in sql
        assert args[0] == "wf-pg-001"
        assert args[1] == "validator-agent"
        assert args[2] == "content_validation"
        assert json.loads(args[3]) == {"file_count": 3}
        assert json.loads(args[4]) == {"status": "PROCEED"}
        assert json.loads(args[5]) == [{"step": 1, "action": "blur check"}]
        assert args[6] == Decimal("0.91")
        assert args[7] == "v1"
        assert args[8] == "gemini-2.0-flash"
        assert json.loads(args[9]) == ["chunk_1"]
        assert args[10] == "11111111-2222-3333-4444-555555555555"

    async def test_insert_decision_nullable_json_fields_pass_none(self) -> None:
        """The None branch on each JSON-serialised field is exercised."""
        entry = DecisionEntry(
            workflow_id="wf-pg-002",
            agent_name="classifier",
            decision_type="topic_extraction",
            input_summary=None,
            output_summary=None,
            reasoning_steps=None,
            confidence_score=None,
            prompt_version=None,
            model_id=None,
            grounding_sources=None,
            assessor_id=None,
        )
        pool, *_ = await self._invoke(entry)
        _, *args = pool.fetchrow.await_args.args
        # All JSON-serialised fields must be None (not the string "null").
        assert args[3] is None  # input_summary
        assert args[4] is None  # output_summary
        assert args[5] is None  # reasoning_steps
        assert args[6] is None  # confidence_score
        assert args[9] is None  # grounding_sources
        assert args[10] is None  # assessor_id


# ---------------------------------------------------------------------------
# insert_token_usage
# ---------------------------------------------------------------------------


class TestInsertTokenUsage:
    async def test_insert_token_usage_passes_all_fields(self) -> None:
        returned_id = uuid4()
        returned_at = datetime.now(UTC)
        pool = _make_pool_mock(
            fetchrow_returns={"id": returned_id, "created_at": returned_at}
        )
        store = PostgresAuditStore(pool)

        entry = TokenUsageEntry(
            workflow_id="wf-pg-010",
            agent_name="qa-gen",
            model_id="gemini-2.5-pro",
            tokens_input=1000,
            tokens_output=500,
            cost_usd=Decimal("0.0095"),
            assessor_id="aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
        )
        rid, created = await store.insert_token_usage(entry)

        assert rid == returned_id
        assert created == returned_at

        sql, *args = pool.fetchrow.await_args.args
        assert "INSERT INTO token_usage_ledger" in sql
        assert args[0] == "wf-pg-010"
        assert args[1] == "qa-gen"
        assert args[2] == "gemini-2.5-pro"
        assert args[3] == 1000
        assert args[4] == 500
        assert args[5] == Decimal("0.0095")
        assert args[6] == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


# ---------------------------------------------------------------------------
# insert_evaluation_audit
# ---------------------------------------------------------------------------


class TestInsertEvaluationAudit:
    async def test_insert_eval_audit_passes_all_fields(self) -> None:
        returned_id = uuid4()
        returned_at = datetime.now(UTC)
        pool = _make_pool_mock(
            fetchrow_returns={"id": returned_id, "created_at": returned_at}
        )
        store = PostgresAuditStore(pool)

        participant_uuid = uuid4()
        question_uuid = uuid4()
        entry = EvalAuditEntry(
            workflow_id="wf-pg-020",
            participant_id=participant_uuid,
            question_id=question_uuid,
            evaluation_method="deterministic",
            score=Decimal("8.5"),
            max_score=Decimal("10.0"),
            reasoning="Good answer",
        )
        rid, created = await store.insert_evaluation_audit(entry)

        assert rid == returned_id
        assert created == returned_at

        sql, *args = pool.fetchrow.await_args.args
        assert "INSERT INTO evaluation_audit_log" in sql
        assert args[0] == "wf-pg-020"
        assert args[1] == participant_uuid
        assert args[2] == question_uuid
        assert args[3] == "deterministic"
        assert args[4] == Decimal("8.5")
        assert args[5] == Decimal("10.0")
        assert args[6] == "Good answer"


# ---------------------------------------------------------------------------
# get_decisions_by_workflow
# ---------------------------------------------------------------------------


class TestGetDecisionsByWorkflow:
    """Row-to-record mapping, covers JSON-parse branches + None branches."""

    async def test_get_decisions_parses_json_fields(self) -> None:
        record_id = uuid4()
        created_at = datetime.now(UTC)
        row = {
            "id": record_id,
            "workflow_id": "wf-pg-100",
            "agent_name": "validator",
            "decision_type": "content_validation",
            "input_summary": json.dumps({"file_count": 2}),
            "output_summary": json.dumps({"status": "PROCEED"}),
            "reasoning_steps": json.dumps([{"step": 1}]),
            "confidence_score": Decimal("0.90"),
            "prompt_version": "v1",
            "model_id": "gemini-2.0-flash",
            "grounding_sources": json.dumps(["chunk_1"]),
            "created_at": created_at,
        }
        pool = _make_pool_mock(fetch_returns=[row])
        store = PostgresAuditStore(pool)

        records = await store.get_decisions_by_workflow("wf-pg-100")

        assert len(records) == 1
        rec = records[0]
        assert rec.id == record_id
        assert rec.workflow_id == "wf-pg-100"
        assert rec.input_summary == {"file_count": 2}
        assert rec.output_summary == {"status": "PROCEED"}
        assert rec.reasoning_steps == [{"step": 1}]
        assert rec.grounding_sources == ["chunk_1"]
        assert rec.confidence_score == Decimal("0.90")
        assert rec.created_at == created_at

        sql, workflow_id = pool.fetch.await_args.args
        assert "FROM agent_decision_log" in sql
        assert workflow_id == "wf-pg-100"

    async def test_get_decisions_handles_null_json_fields(self) -> None:
        """All None-branches on JSON parsing fire when columns are NULL."""
        row = {
            "id": uuid4(),
            "workflow_id": "wf-pg-101",
            "agent_name": "classifier",
            "decision_type": "topic",
            "input_summary": None,
            "output_summary": None,
            "reasoning_steps": None,
            "confidence_score": None,
            "prompt_version": None,
            "model_id": None,
            "grounding_sources": None,
            "created_at": datetime.now(UTC),
        }
        pool = _make_pool_mock(fetch_returns=[row])
        store = PostgresAuditStore(pool)

        records = await store.get_decisions_by_workflow("wf-pg-101")
        assert len(records) == 1
        rec = records[0]
        assert rec.input_summary is None
        assert rec.output_summary is None
        assert rec.reasoning_steps is None
        assert rec.grounding_sources is None
        assert rec.confidence_score is None

    async def test_get_decisions_empty_result(self) -> None:
        pool = _make_pool_mock(fetch_returns=[])
        store = PostgresAuditStore(pool)
        records = await store.get_decisions_by_workflow("wf-missing")
        assert records == []


# ---------------------------------------------------------------------------
# get_token_usage_by_workflow
# ---------------------------------------------------------------------------


class TestGetTokenUsageByWorkflow:
    async def test_get_token_usage_maps_rows(self) -> None:
        row_id = uuid4()
        created_at = datetime.now(UTC)
        row = {
            "id": row_id,
            "workflow_id": "wf-pg-200",
            "agent_name": "qa-gen",
            "model_id": "gemini-2.5-pro",
            "tokens_input": 1000,
            "tokens_output": 500,
            "cost_usd": Decimal("0.0095"),
            "created_at": created_at,
        }
        pool = _make_pool_mock(fetch_returns=[row])
        store = PostgresAuditStore(pool)

        records = await store.get_token_usage_by_workflow("wf-pg-200")

        assert len(records) == 1
        rec = records[0]
        assert rec.id == row_id
        assert rec.tokens_input == 1000
        assert rec.tokens_output == 500
        assert rec.cost_usd == Decimal("0.0095")

        sql, workflow_id = pool.fetch.await_args.args
        assert "FROM token_usage_ledger" in sql
        assert workflow_id == "wf-pg-200"

    async def test_get_token_usage_empty_result(self) -> None:
        pool = _make_pool_mock(fetch_returns=[])
        store = PostgresAuditStore(pool)
        records = await store.get_token_usage_by_workflow("nope")
        assert records == []


# ---------------------------------------------------------------------------
# get_evaluation_audits_by_workflow
# ---------------------------------------------------------------------------


class TestGetEvaluationAuditsByWorkflow:
    async def test_get_eval_audits_maps_rows(self) -> None:
        row_id = uuid4()
        participant = uuid4()
        question = uuid4()
        created_at = datetime.now(UTC)
        row = {
            "id": row_id,
            "workflow_id": "wf-pg-300",
            "participant_id": participant,
            "question_id": question,
            "evaluation_method": "deterministic",
            "score": Decimal("8.5"),
            "max_score": Decimal("10.0"),
            "reasoning": "Good answer",
            "created_at": created_at,
        }
        pool = _make_pool_mock(fetch_returns=[row])
        store = PostgresAuditStore(pool)

        records = await store.get_evaluation_audits_by_workflow("wf-pg-300")

        assert len(records) == 1
        rec = records[0]
        assert rec.id == row_id
        assert rec.participant_id == participant
        assert rec.question_id == question
        assert rec.score == Decimal("8.5")
        assert rec.max_score == Decimal("10.0")
        assert rec.reasoning == "Good answer"

        sql, workflow_id = pool.fetch.await_args.args
        assert "FROM evaluation_audit_log" in sql
        assert workflow_id == "wf-pg-300"

    async def test_get_eval_audits_empty_result(self) -> None:
        pool = _make_pool_mock(fetch_returns=[])
        store = PostgresAuditStore(pool)
        records = await store.get_evaluation_audits_by_workflow("nope")
        assert records == []


# ---------------------------------------------------------------------------
# Guard against accidental pytest collection surprises
# ---------------------------------------------------------------------------

pytestmark = pytest.mark.asyncio
