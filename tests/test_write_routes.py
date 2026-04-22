"""Tests for the write (POST) endpoints — fire-and-forget audit logging."""

from __future__ import annotations

from uuid import UUID, uuid4

from httpx import AsyncClient

from tests.conftest import (
    SAMPLE_DECISION_PAYLOAD,
    SAMPLE_EVAL_AUDIT_PAYLOAD,
    SAMPLE_TOKEN_USAGE_PAYLOAD,
)

# ---------------------------------------------------------------------------
# POST /api/v1/decisions
# ---------------------------------------------------------------------------


class TestLogDecision:
    """Tests for POST /api/v1/decisions."""

    async def test_log_decision_returns_201(self, client: AsyncClient) -> None:
        resp = await client.post("/api/v1/decisions", json=SAMPLE_DECISION_PAYLOAD)
        assert resp.status_code == 201

    async def test_log_decision_returns_id_and_created_at(self, client: AsyncClient) -> None:
        resp = await client.post("/api/v1/decisions", json=SAMPLE_DECISION_PAYLOAD)
        data = resp.json()
        assert "id" in data
        assert "created_at" in data
        # id must be a valid UUID
        UUID(data["id"])

    async def test_log_decision_minimal_payload(self, client: AsyncClient) -> None:
        """Only required fields — all optional fields omitted."""
        payload = {
            "workflow_id": "wf-minimal",
            "agent_name": "test-agent",
            "decision_type": "test_decision",
        }
        resp = await client.post("/api/v1/decisions", json=payload)
        assert resp.status_code == 201

    async def test_log_decision_missing_required_field_returns_422(
        self, client: AsyncClient
    ) -> None:
        payload = {"agent_name": "test-agent", "decision_type": "test"}
        resp = await client.post("/api/v1/decisions", json=payload)
        assert resp.status_code == 422

    async def test_log_decision_empty_workflow_id_returns_422(
        self, client: AsyncClient
    ) -> None:
        payload = {
            "workflow_id": "",
            "agent_name": "test-agent",
            "decision_type": "test",
        }
        resp = await client.post("/api/v1/decisions", json=payload)
        assert resp.status_code == 422

    async def test_log_decision_confidence_score_out_of_range_returns_422(
        self, client: AsyncClient
    ) -> None:
        payload = {
            "workflow_id": "wf-test",
            "agent_name": "test-agent",
            "decision_type": "test",
            "confidence_score": "1.5",
        }
        resp = await client.post("/api/v1/decisions", json=payload)
        assert resp.status_code == 422

    async def test_log_multiple_decisions_get_unique_ids(self, client: AsyncClient) -> None:
        resp1 = await client.post("/api/v1/decisions", json=SAMPLE_DECISION_PAYLOAD)
        resp2 = await client.post("/api/v1/decisions", json=SAMPLE_DECISION_PAYLOAD)
        assert resp1.json()["id"] != resp2.json()["id"]


# ---------------------------------------------------------------------------
# POST /api/v1/token-usage
# ---------------------------------------------------------------------------


class TestLogTokenUsage:
    """Tests for POST /api/v1/token-usage."""

    async def test_log_token_usage_returns_201(self, client: AsyncClient) -> None:
        resp = await client.post("/api/v1/token-usage", json=SAMPLE_TOKEN_USAGE_PAYLOAD)
        assert resp.status_code == 201

    async def test_log_token_usage_returns_id_and_created_at(self, client: AsyncClient) -> None:
        resp = await client.post("/api/v1/token-usage", json=SAMPLE_TOKEN_USAGE_PAYLOAD)
        data = resp.json()
        assert "id" in data
        assert "created_at" in data
        UUID(data["id"])

    async def test_log_token_usage_missing_required_field_returns_422(
        self, client: AsyncClient
    ) -> None:
        payload = {
            "workflow_id": "wf-test",
            "agent_name": "test-agent",
            # missing model_id, tokens_input, tokens_output, cost_usd
        }
        resp = await client.post("/api/v1/token-usage", json=payload)
        assert resp.status_code == 422

    async def test_log_token_usage_negative_tokens_returns_422(
        self, client: AsyncClient
    ) -> None:
        payload = {
            "workflow_id": "wf-test",
            "agent_name": "test-agent",
            "model_id": "gemini-2.5-pro",
            "tokens_input": -1,
            "tokens_output": 100,
            "cost_usd": "0.001",
        }
        resp = await client.post("/api/v1/token-usage", json=payload)
        assert resp.status_code == 422

    async def test_log_token_usage_negative_cost_returns_422(
        self, client: AsyncClient
    ) -> None:
        payload = {
            "workflow_id": "wf-test",
            "agent_name": "test-agent",
            "model_id": "gemini-2.5-pro",
            "tokens_input": 100,
            "tokens_output": 100,
            "cost_usd": "-0.001",
        }
        resp = await client.post("/api/v1/token-usage", json=payload)
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# POST /api/v1/evaluation-audit
# ---------------------------------------------------------------------------


class TestLogEvaluationAudit:
    """Tests for POST /api/v1/evaluation-audit."""

    async def test_log_eval_audit_returns_201(self, client: AsyncClient) -> None:
        resp = await client.post("/api/v1/evaluation-audit", json=SAMPLE_EVAL_AUDIT_PAYLOAD)
        assert resp.status_code == 201

    async def test_log_eval_audit_returns_id_and_created_at(self, client: AsyncClient) -> None:
        resp = await client.post("/api/v1/evaluation-audit", json=SAMPLE_EVAL_AUDIT_PAYLOAD)
        data = resp.json()
        assert "id" in data
        assert "created_at" in data
        UUID(data["id"])

    async def test_log_eval_audit_with_reasoning(self, client: AsyncClient) -> None:
        payload = {
            **SAMPLE_EVAL_AUDIT_PAYLOAD,
            "reasoning": "Answer demonstrates strong understanding of topic",
        }
        resp = await client.post("/api/v1/evaluation-audit", json=payload)
        assert resp.status_code == 201

    async def test_log_eval_audit_missing_required_field_returns_422(
        self, client: AsyncClient
    ) -> None:
        payload = {
            "workflow_id": "wf-test",
            "participant_id": str(uuid4()),
            # missing question_id, evaluation_method, score, max_score
        }
        resp = await client.post("/api/v1/evaluation-audit", json=payload)
        assert resp.status_code == 422

    async def test_log_eval_audit_invalid_uuid_returns_422(
        self, client: AsyncClient
    ) -> None:
        payload = {
            "workflow_id": "wf-test",
            "participant_id": "not-a-uuid",
            "question_id": str(uuid4()),
            "evaluation_method": "deterministic",
            "score": "5.0",
            "max_score": "10.0",
        }
        resp = await client.post("/api/v1/evaluation-audit", json=payload)
        assert resp.status_code == 422

    async def test_log_eval_audit_zero_max_score_returns_422(
        self, client: AsyncClient
    ) -> None:
        payload = {
            "workflow_id": "wf-test",
            "participant_id": str(uuid4()),
            "question_id": str(uuid4()),
            "evaluation_method": "deterministic",
            "score": "0",
            "max_score": "0",
        }
        resp = await client.post("/api/v1/evaluation-audit", json=payload)
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# V Phase 1b: assessor_id threading through the REST write path
# ---------------------------------------------------------------------------


class TestAssessorIdThreading:
    """Covers REST ingress parity with the Pub/Sub subscriber for assessor_id."""

    async def test_post_decisions_threads_assessor_id_from_request(
        self, client: AsyncClient
    ) -> None:
        """V Phase 1b: assessor_id on POST /decisions body reaches DecisionEntry."""
        service = client._transport.app.state.audit_service  # type: ignore[union-attr]
        captured: list = []
        original = service.log_decision

        async def spy_log_decision(entry):
            captured.append(entry)
            return await original(entry)

        service.log_decision = spy_log_decision  # type: ignore[method-assign]

        assessor_uuid = "11111111-2222-3333-4444-555555555555"
        payload = {**SAMPLE_DECISION_PAYLOAD, "assessor_id": assessor_uuid}

        resp = await client.post("/api/v1/decisions", json=payload)
        assert resp.status_code == 201
        assert len(captured) == 1
        assert captured[0].assessor_id == assessor_uuid

    async def test_post_decisions_allows_null_assessor_id(
        self, client: AsyncClient
    ) -> None:
        """V Phase 1b: omitting assessor_id defaults to None without error."""
        service = client._transport.app.state.audit_service  # type: ignore[union-attr]
        captured: list = []
        original = service.log_decision

        async def spy_log_decision(entry):
            captured.append(entry)
            return await original(entry)

        service.log_decision = spy_log_decision  # type: ignore[method-assign]

        # SAMPLE_DECISION_PAYLOAD has no assessor_id
        resp = await client.post("/api/v1/decisions", json=SAMPLE_DECISION_PAYLOAD)
        assert resp.status_code == 201
        assert len(captured) == 1
        assert captured[0].assessor_id is None

    async def test_post_token_usage_threads_assessor_id_from_request(
        self, client: AsyncClient
    ) -> None:
        """V Phase 1b: assessor_id on POST /token-usage body reaches TokenUsageEntry."""
        service = client._transport.app.state.audit_service  # type: ignore[union-attr]
        captured: list = []
        original = service.log_token_usage

        async def spy_log_token_usage(entry):
            captured.append(entry)
            return await original(entry)

        service.log_token_usage = spy_log_token_usage  # type: ignore[method-assign]

        assessor_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
        payload = {**SAMPLE_TOKEN_USAGE_PAYLOAD, "assessor_id": assessor_uuid}

        resp = await client.post("/api/v1/token-usage", json=payload)
        assert resp.status_code == 201
        assert len(captured) == 1
        assert captured[0].assessor_id == assessor_uuid

    async def test_post_token_usage_allows_null_assessor_id(
        self, client: AsyncClient
    ) -> None:
        """V Phase 1b: omitting assessor_id defaults to None without error."""
        service = client._transport.app.state.audit_service  # type: ignore[union-attr]
        captured: list = []
        original = service.log_token_usage

        async def spy_log_token_usage(entry):
            captured.append(entry)
            return await original(entry)

        service.log_token_usage = spy_log_token_usage  # type: ignore[method-assign]

        # SAMPLE_TOKEN_USAGE_PAYLOAD has no assessor_id
        resp = await client.post("/api/v1/token-usage", json=SAMPLE_TOKEN_USAGE_PAYLOAD)
        assert resp.status_code == 201
        assert len(captured) == 1
        assert captured[0].assessor_id is None
