"""Tests for StubAuditStore — in-memory adapter."""

from __future__ import annotations

from decimal import Decimal
from uuid import UUID, uuid4

from decision_audit.adapters.stub_store import StubAuditStore
from decision_audit.domain.models import DecisionEntry, EvalAuditEntry, TokenUsageEntry


class TestStubInsertDecision:
    """Tests for StubAuditStore.insert_decision."""

    async def test_insert_decision_returns_uuid_and_datetime(
        self, stub_store: StubAuditStore
    ) -> None:
        entry = DecisionEntry(
            workflow_id="wf-stub-001",
            agent_name="test-agent",
            decision_type="test",
        )
        record_id, created_at = await stub_store.insert_decision(entry)
        assert isinstance(record_id, UUID)
        assert created_at is not None

    async def test_insert_decision_generates_unique_ids(
        self, stub_store: StubAuditStore
    ) -> None:
        entry = DecisionEntry(
            workflow_id="wf-stub-002",
            agent_name="test-agent",
            decision_type="test",
        )
        id1, _ = await stub_store.insert_decision(entry)
        id2, _ = await stub_store.insert_decision(entry)
        assert id1 != id2

    async def test_insert_decision_preserves_all_fields(
        self, stub_store: StubAuditStore
    ) -> None:
        entry = DecisionEntry(
            workflow_id="wf-stub-003",
            agent_name="validator-agent",
            decision_type="content_validation",
            input_summary={"files": 2},
            output_summary={"status": "PROCEED"},
            reasoning_steps=[{"step": 1, "action": "check"}],
            confidence_score=Decimal("0.99"),
            prompt_version="validator/safety@v1",
            model_id="gemini-2.0-flash",
            grounding_sources=["chunk_1"],
        )
        await stub_store.insert_decision(entry)

        records = await stub_store.get_decisions_by_workflow("wf-stub-003")
        assert len(records) == 1
        r = records[0]
        assert r.workflow_id == "wf-stub-003"
        assert r.agent_name == "validator-agent"
        assert r.input_summary == {"files": 2}
        assert r.output_summary == {"status": "PROCEED"}
        assert r.reasoning_steps == [{"step": 1, "action": "check"}]
        assert r.confidence_score == Decimal("0.99")
        assert r.prompt_version == "validator/safety@v1"
        assert r.model_id == "gemini-2.0-flash"
        assert r.grounding_sources == ["chunk_1"]


class TestStubInsertTokenUsage:
    """Tests for StubAuditStore.insert_token_usage."""

    async def test_insert_token_usage_returns_uuid_and_datetime(
        self, stub_store: StubAuditStore
    ) -> None:
        entry = TokenUsageEntry(
            workflow_id="wf-stub-010",
            agent_name="test-agent",
            model_id="gemini-2.5-pro",
            tokens_input=100,
            tokens_output=50,
            cost_usd=Decimal("0.001"),
        )
        record_id, created_at = await stub_store.insert_token_usage(entry)
        assert isinstance(record_id, UUID)
        assert created_at is not None

    async def test_insert_token_usage_preserves_all_fields(
        self, stub_store: StubAuditStore
    ) -> None:
        entry = TokenUsageEntry(
            workflow_id="wf-stub-011",
            agent_name="qa-gen-agent",
            model_id="gemini-2.5-pro",
            tokens_input=1500,
            tokens_output=700,
            cost_usd=Decimal("0.012"),
        )
        await stub_store.insert_token_usage(entry)

        records = await stub_store.get_token_usage_by_workflow("wf-stub-011")
        assert len(records) == 1
        r = records[0]
        assert r.tokens_input == 1500
        assert r.tokens_output == 700
        assert r.cost_usd == Decimal("0.012")


class TestStubInsertEvalAudit:
    """Tests for StubAuditStore.insert_evaluation_audit."""

    async def test_insert_eval_audit_returns_uuid_and_datetime(
        self, stub_store: StubAuditStore
    ) -> None:
        entry = EvalAuditEntry(
            workflow_id="wf-stub-020",
            participant_id=uuid4(),
            question_id=uuid4(),
            evaluation_method="deterministic",
            score=Decimal("10.0"),
            max_score=Decimal("10.0"),
        )
        record_id, created_at = await stub_store.insert_evaluation_audit(entry)
        assert isinstance(record_id, UUID)
        assert created_at is not None

    async def test_insert_eval_audit_preserves_reasoning(
        self, stub_store: StubAuditStore
    ) -> None:
        p_id = uuid4()
        q_id = uuid4()
        entry = EvalAuditEntry(
            workflow_id="wf-stub-021",
            participant_id=p_id,
            question_id=q_id,
            evaluation_method="llm_grading",
            score=Decimal("7.5"),
            max_score=Decimal("10.0"),
            reasoning="Partial credit — missed secondary policy reference",
        )
        await stub_store.insert_evaluation_audit(entry)

        records = await stub_store.get_evaluation_audits_by_workflow("wf-stub-021")
        assert len(records) == 1
        r = records[0]
        assert r.participant_id == p_id
        assert r.question_id == q_id
        assert r.evaluation_method == "llm_grading"
        assert r.score == Decimal("7.5")
        assert r.reasoning == "Partial credit — missed secondary policy reference"


class TestStubWorkflowIsolation:
    """Tests that stub store correctly filters by workflow_id."""

    async def test_decisions_isolated_by_workflow(
        self, stub_store: StubAuditStore
    ) -> None:
        for wf in ["wf-a", "wf-b", "wf-a"]:
            await stub_store.insert_decision(
                DecisionEntry(workflow_id=wf, agent_name="agent", decision_type="test")
            )

        assert len(await stub_store.get_decisions_by_workflow("wf-a")) == 2
        assert len(await stub_store.get_decisions_by_workflow("wf-b")) == 1
        assert len(await stub_store.get_decisions_by_workflow("wf-c")) == 0

    async def test_token_usage_isolated_by_workflow(
        self, stub_store: StubAuditStore
    ) -> None:
        for wf in ["wf-x", "wf-y"]:
            await stub_store.insert_token_usage(
                TokenUsageEntry(
                    workflow_id=wf,
                    agent_name="agent",
                    model_id="model",
                    tokens_input=100,
                    tokens_output=50,
                    cost_usd=Decimal("0.001"),
                )
            )

        assert len(await stub_store.get_token_usage_by_workflow("wf-x")) == 1
        assert len(await stub_store.get_token_usage_by_workflow("wf-y")) == 1
        assert len(await stub_store.get_token_usage_by_workflow("wf-z")) == 0

    async def test_eval_audits_isolated_by_workflow(
        self, stub_store: StubAuditStore
    ) -> None:
        for wf in ["wf-m", "wf-n", "wf-m"]:
            await stub_store.insert_evaluation_audit(
                EvalAuditEntry(
                    workflow_id=wf,
                    participant_id=uuid4(),
                    question_id=uuid4(),
                    evaluation_method="deterministic",
                    score=Decimal("10"),
                    max_score=Decimal("10"),
                )
            )

        assert len(await stub_store.get_evaluation_audits_by_workflow("wf-m")) == 2
        assert len(await stub_store.get_evaluation_audits_by_workflow("wf-n")) == 1


class TestStubOrdering:
    """Tests that results are ordered by created_at ASC."""

    async def test_decisions_ordered_by_created_at(
        self, stub_store: StubAuditStore
    ) -> None:
        for i in range(5):
            await stub_store.insert_decision(
                DecisionEntry(
                    workflow_id="wf-order",
                    agent_name=f"agent-{i}",
                    decision_type="test",
                )
            )
        records = await stub_store.get_decisions_by_workflow("wf-order")
        timestamps = [r.created_at for r in records]
        assert timestamps == sorted(timestamps)

    async def test_token_usage_ordered_by_created_at(
        self, stub_store: StubAuditStore
    ) -> None:
        for i in range(5):
            await stub_store.insert_token_usage(
                TokenUsageEntry(
                    workflow_id="wf-order",
                    agent_name=f"agent-{i}",
                    model_id="model",
                    tokens_input=100 * (i + 1),
                    tokens_output=50 * (i + 1),
                    cost_usd=Decimal("0.001"),
                )
            )
        records = await stub_store.get_token_usage_by_workflow("wf-order")
        timestamps = [r.created_at for r in records]
        assert timestamps == sorted(timestamps)
