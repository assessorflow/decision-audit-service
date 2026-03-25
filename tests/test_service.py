"""Tests for AuditService domain logic — especially the summary computation."""

from __future__ import annotations

from decimal import Decimal
from uuid import uuid4

from decision_audit.domain.models import (
    DecisionEntry,
    EvalAuditEntry,
    TokenUsageEntry,
    TokenUsageRecord,
)
from decision_audit.domain.services import AuditService


class TestAuditServiceLogDecision:
    """Tests for AuditService.log_decision."""

    async def test_log_decision_returns_uuid_and_timestamp(
        self, audit_service: AuditService
    ) -> None:
        entry = DecisionEntry(
            workflow_id="wf-svc-001",
            agent_name="classifier-agent",
            decision_type="sufficiency_check",
        )
        record_id, created_at = await audit_service.log_decision(entry)
        assert record_id is not None
        assert created_at is not None

    async def test_log_decision_persists_entry(self, audit_service: AuditService) -> None:
        entry = DecisionEntry(
            workflow_id="wf-svc-002",
            agent_name="classifier-agent",
            decision_type="topic_extraction",
            confidence_score=Decimal("0.88"),
            model_id="gemini-2.0-flash",
        )
        await audit_service.log_decision(entry)

        records = await audit_service.get_decisions("wf-svc-002")
        assert len(records) == 1
        assert records[0].agent_name == "classifier-agent"
        assert records[0].confidence_score == Decimal("0.88")

    async def test_log_decision_with_all_optional_fields(
        self, audit_service: AuditService
    ) -> None:
        entry = DecisionEntry(
            workflow_id="wf-svc-003",
            agent_name="validator-agent",
            decision_type="content_validation",
            input_summary={"file_count": 2},
            output_summary={"terminal_signal": {"status": "PROCEED"}},
            reasoning_steps=[{"step": 1, "action": "blur check passed"}],
            confidence_score=Decimal("0.95"),
            prompt_version="validator/safety@v1",
            model_id="gemini-2.0-flash",
            grounding_sources=["chunk_1", "chunk_2"],
        )
        record_id, _ = await audit_service.log_decision(entry)
        assert record_id is not None

        records = await audit_service.get_decisions("wf-svc-003")
        assert records[0].grounding_sources == ["chunk_1", "chunk_2"]
        assert records[0].reasoning_steps == [{"step": 1, "action": "blur check passed"}]


class TestAuditServiceLogTokenUsage:
    """Tests for AuditService.log_token_usage."""

    async def test_log_token_usage_returns_uuid_and_timestamp(
        self, audit_service: AuditService
    ) -> None:
        entry = TokenUsageEntry(
            workflow_id="wf-svc-010",
            agent_name="qa-gen-agent",
            model_id="gemini-2.5-pro",
            tokens_input=1000,
            tokens_output=500,
            cost_usd=Decimal("0.005"),
        )
        record_id, created_at = await audit_service.log_token_usage(entry)
        assert record_id is not None
        assert created_at is not None

    async def test_log_token_usage_persists_entry(
        self, audit_service: AuditService
    ) -> None:
        entry = TokenUsageEntry(
            workflow_id="wf-svc-011",
            agent_name="qa-gen-agent",
            model_id="gemini-2.5-pro",
            tokens_input=2000,
            tokens_output=1000,
            cost_usd=Decimal("0.015"),
        )
        await audit_service.log_token_usage(entry)

        records, summary = await audit_service.get_token_usage("wf-svc-011")
        assert len(records) == 1
        assert records[0].tokens_input == 2000
        assert records[0].cost_usd == Decimal("0.015")


class TestAuditServiceLogEvalAudit:
    """Tests for AuditService.log_evaluation_audit."""

    async def test_log_eval_audit_returns_uuid_and_timestamp(
        self, audit_service: AuditService
    ) -> None:
        entry = EvalAuditEntry(
            workflow_id="wf-svc-020",
            participant_id=uuid4(),
            question_id=uuid4(),
            evaluation_method="deterministic",
            score=Decimal("8.5"),
            max_score=Decimal("10.0"),
        )
        record_id, created_at = await audit_service.log_evaluation_audit(entry)
        assert record_id is not None
        assert created_at is not None

    async def test_log_eval_audit_with_reasoning(
        self, audit_service: AuditService
    ) -> None:
        entry = EvalAuditEntry(
            workflow_id="wf-svc-021",
            participant_id=uuid4(),
            question_id=uuid4(),
            evaluation_method="llm_grading",
            score=Decimal("7.0"),
            max_score=Decimal("10.0"),
            reasoning="Good understanding but missed key policy reference",
        )
        record_id, _ = await audit_service.log_evaluation_audit(entry)
        assert record_id is not None

        records = await audit_service.get_evaluation_audits("wf-svc-021")
        assert len(records) == 1
        assert records[0].reasoning == "Good understanding but missed key policy reference"


class TestComputeSummary:
    """Tests for AuditService._compute_summary (static method)."""

    def test_compute_summary_empty_records(self) -> None:
        summary = AuditService._compute_summary([])
        assert summary.total_tokens_input == 0
        assert summary.total_tokens_output == 0
        assert summary.total_cost_usd == Decimal("0")
        assert summary.by_agent == {}

    def test_compute_summary_single_record(self) -> None:
        from datetime import UTC, datetime

        records = [
            TokenUsageRecord(
                id=uuid4(),
                workflow_id="wf-test",
                agent_name="validator-agent",
                model_id="gemini-2.0-flash",
                tokens_input=500,
                tokens_output=200,
                cost_usd=Decimal("0.001"),
                created_at=datetime.now(UTC),
            )
        ]
        summary = AuditService._compute_summary(records)
        assert summary.total_tokens_input == 500
        assert summary.total_tokens_output == 200
        assert summary.total_cost_usd == Decimal("0.001")
        assert len(summary.by_agent) == 1
        agent = summary.by_agent["validator-agent"]
        assert agent.call_count == 1
        assert agent.tokens_input == 500

    def test_compute_summary_multiple_agents_multiple_calls(self) -> None:
        from datetime import UTC, datetime

        records = [
            TokenUsageRecord(
                id=uuid4(),
                workflow_id="wf-test",
                agent_name="validator-agent",
                model_id="gemini-2.0-flash",
                tokens_input=500,
                tokens_output=200,
                cost_usd=Decimal("0.001"),
                created_at=datetime.now(UTC),
            ),
            TokenUsageRecord(
                id=uuid4(),
                workflow_id="wf-test",
                agent_name="qa-gen-agent",
                model_id="gemini-2.5-pro",
                tokens_input=1200,
                tokens_output=800,
                cost_usd=Decimal("0.0095"),
                created_at=datetime.now(UTC),
            ),
            TokenUsageRecord(
                id=uuid4(),
                workflow_id="wf-test",
                agent_name="qa-gen-agent",
                model_id="gemini-2.5-pro",
                tokens_input=1000,
                tokens_output=600,
                cost_usd=Decimal("0.008"),
                created_at=datetime.now(UTC),
            ),
        ]
        summary = AuditService._compute_summary(records)

        assert summary.total_tokens_input == 2700
        assert summary.total_tokens_output == 1600
        assert summary.total_cost_usd == Decimal("0.0185")

        assert len(summary.by_agent) == 2

        validator = summary.by_agent["validator-agent"]
        assert validator.call_count == 1
        assert validator.tokens_input == 500
        assert validator.tokens_output == 200
        assert validator.cost_usd == Decimal("0.001")

        qa_gen = summary.by_agent["qa-gen-agent"]
        assert qa_gen.call_count == 2
        assert qa_gen.tokens_input == 2200
        assert qa_gen.tokens_output == 1400
        assert qa_gen.cost_usd == Decimal("0.0175")


class TestAuditServiceGetDecisions:
    """Tests for AuditService.get_decisions (read path)."""

    async def test_get_decisions_empty(self, audit_service: AuditService) -> None:
        records = await audit_service.get_decisions("wf-nonexistent")
        assert records == []

    async def test_get_decisions_workflow_isolation(
        self, audit_service: AuditService
    ) -> None:
        """Decisions from different workflows do not leak."""
        entry_a = DecisionEntry(
            workflow_id="wf-a",
            agent_name="agent-a",
            decision_type="type-a",
        )
        entry_b = DecisionEntry(
            workflow_id="wf-b",
            agent_name="agent-b",
            decision_type="type-b",
        )
        await audit_service.log_decision(entry_a)
        await audit_service.log_decision(entry_b)

        records_a = await audit_service.get_decisions("wf-a")
        assert len(records_a) == 1
        assert records_a[0].agent_name == "agent-a"

        records_b = await audit_service.get_decisions("wf-b")
        assert len(records_b) == 1
        assert records_b[0].agent_name == "agent-b"


class TestAuditServiceGetTokenUsage:
    """Tests for AuditService.get_token_usage (read path with summary)."""

    async def test_get_token_usage_empty(self, audit_service: AuditService) -> None:
        records, summary = await audit_service.get_token_usage("wf-nonexistent")
        assert records == []
        assert summary.total_tokens_input == 0
        assert summary.by_agent == {}

    async def test_get_token_usage_returns_records_and_summary(
        self, audit_service: AuditService
    ) -> None:
        entry = TokenUsageEntry(
            workflow_id="wf-tu-001",
            agent_name="evaluator-agent",
            model_id="gemini-2.0-flash",
            tokens_input=300,
            tokens_output=150,
            cost_usd=Decimal("0.0005"),
        )
        await audit_service.log_token_usage(entry)

        records, summary = await audit_service.get_token_usage("wf-tu-001")
        assert len(records) == 1
        assert summary.total_tokens_input == 300
        assert summary.by_agent["evaluator-agent"].call_count == 1
