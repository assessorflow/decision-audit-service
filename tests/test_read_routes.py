"""Tests for the read (GET) endpoints — workflow queries for agent trace UI."""

from __future__ import annotations

from decimal import Decimal

from httpx import AsyncClient

from tests.conftest import (
    SAMPLE_DECISION_PAYLOAD,
    SAMPLE_TOKEN_USAGE_PAYLOAD,
    SAMPLE_WORKFLOW_ID,
)

# ---------------------------------------------------------------------------
# GET /api/v1/workflows/{workflow_id}/decisions
# ---------------------------------------------------------------------------


class TestGetDecisions:
    """Tests for GET /api/v1/workflows/{workflow_id}/decisions."""

    async def test_get_decisions_empty_workflow_returns_empty_list(
        self, client: AsyncClient
    ) -> None:
        resp = await client.get(f"/api/v1/workflows/{SAMPLE_WORKFLOW_ID}/decisions")
        assert resp.status_code == 200
        assert resp.json() == []

    async def test_get_decisions_returns_inserted_decision(self, client: AsyncClient) -> None:
        # Insert a decision first
        await client.post("/api/v1/decisions", json=SAMPLE_DECISION_PAYLOAD)

        resp = await client.get(f"/api/v1/workflows/{SAMPLE_WORKFLOW_ID}/decisions")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data) == 1
        assert data[0]["agent_name"] == "validator-agent"
        assert data[0]["decision_type"] == "content_validation"
        assert data[0]["workflow_id"] == SAMPLE_WORKFLOW_ID

    async def test_get_decisions_includes_all_fields(self, client: AsyncClient) -> None:
        await client.post("/api/v1/decisions", json=SAMPLE_DECISION_PAYLOAD)

        resp = await client.get(f"/api/v1/workflows/{SAMPLE_WORKFLOW_ID}/decisions")
        entry = resp.json()[0]

        assert entry["input_summary"] == {"file_count": 3, "total_size_kb": 1200}
        assert entry["output_summary"]["terminal_signal"]["status"] == "PROCEED"
        assert len(entry["reasoning_steps"]) == 3
        assert entry["confidence_score"] == "0.95"
        assert entry["prompt_version"] == "validator/content_safety@v1"
        assert entry["model_id"] == "gemini-2.0-flash"
        assert entry["grounding_sources"] == ["chunk_101", "chunk_205"]
        assert entry["id"] is not None
        assert entry["created_at"] is not None

    async def test_get_decisions_ordered_by_created_at(self, client: AsyncClient) -> None:
        # Insert multiple decisions
        for i in range(3):
            payload = {
                **SAMPLE_DECISION_PAYLOAD,
                "agent_name": f"agent-{i}",
            }
            await client.post("/api/v1/decisions", json=payload)

        resp = await client.get(f"/api/v1/workflows/{SAMPLE_WORKFLOW_ID}/decisions")
        data = resp.json()
        assert len(data) == 3

        # Verify chronological order
        timestamps = [entry["created_at"] for entry in data]
        assert timestamps == sorted(timestamps)

    async def test_get_decisions_filters_by_workflow_id(self, client: AsyncClient) -> None:
        # Insert into two different workflows
        await client.post("/api/v1/decisions", json=SAMPLE_DECISION_PAYLOAD)
        other_payload = {**SAMPLE_DECISION_PAYLOAD, "workflow_id": "wf-other-999"}
        await client.post("/api/v1/decisions", json=other_payload)

        resp = await client.get(f"/api/v1/workflows/{SAMPLE_WORKFLOW_ID}/decisions")
        data = resp.json()
        assert len(data) == 1
        assert data[0]["workflow_id"] == SAMPLE_WORKFLOW_ID

    async def test_get_decisions_nonexistent_workflow_returns_empty(
        self, client: AsyncClient
    ) -> None:
        resp = await client.get("/api/v1/workflows/wf-does-not-exist/decisions")
        assert resp.status_code == 200
        assert resp.json() == []


# ---------------------------------------------------------------------------
# GET /api/v1/workflows/{workflow_id}/token-usage
# ---------------------------------------------------------------------------


class TestGetTokenUsage:
    """Tests for GET /api/v1/workflows/{workflow_id}/token-usage."""

    async def test_get_token_usage_empty_workflow(self, client: AsyncClient) -> None:
        resp = await client.get(f"/api/v1/workflows/{SAMPLE_WORKFLOW_ID}/token-usage")
        assert resp.status_code == 200
        data = resp.json()
        assert data["entries"] == []
        assert data["summary"]["total_tokens_input"] == 0
        assert data["summary"]["total_tokens_output"] == 0
        assert data["summary"]["total_cost_usd"] == "0"
        assert data["summary"]["by_agent"] == {}

    async def test_get_token_usage_single_entry(self, client: AsyncClient) -> None:
        await client.post("/api/v1/token-usage", json=SAMPLE_TOKEN_USAGE_PAYLOAD)

        resp = await client.get(f"/api/v1/workflows/{SAMPLE_WORKFLOW_ID}/token-usage")
        data = resp.json()

        assert len(data["entries"]) == 1
        entry = data["entries"][0]
        assert entry["agent_name"] == "qa-generation-agent"
        assert entry["tokens_input"] == 1200
        assert entry["tokens_output"] == 800
        assert entry["cost_usd"] == "0.0095"

    async def test_get_token_usage_summary_single_agent(self, client: AsyncClient) -> None:
        await client.post("/api/v1/token-usage", json=SAMPLE_TOKEN_USAGE_PAYLOAD)

        resp = await client.get(f"/api/v1/workflows/{SAMPLE_WORKFLOW_ID}/token-usage")
        summary = resp.json()["summary"]

        assert summary["total_tokens_input"] == 1200
        assert summary["total_tokens_output"] == 800
        assert summary["total_cost_usd"] == "0.0095"
        assert "qa-generation-agent" in summary["by_agent"]
        agent = summary["by_agent"]["qa-generation-agent"]
        assert agent["tokens_input"] == 1200
        assert agent["tokens_output"] == 800
        assert agent["cost_usd"] == "0.0095"
        assert agent["call_count"] == 1

    async def test_get_token_usage_summary_multiple_agents(self, client: AsyncClient) -> None:
        # Agent 1: two calls
        await client.post("/api/v1/token-usage", json=SAMPLE_TOKEN_USAGE_PAYLOAD)
        await client.post("/api/v1/token-usage", json=SAMPLE_TOKEN_USAGE_PAYLOAD)

        # Agent 2: one call
        validator_payload = {
            "workflow_id": SAMPLE_WORKFLOW_ID,
            "agent_name": "validator-agent",
            "model_id": "gemini-2.0-flash",
            "tokens_input": 500,
            "tokens_output": 200,
            "cost_usd": "0.001",
        }
        await client.post("/api/v1/token-usage", json=validator_payload)

        resp = await client.get(f"/api/v1/workflows/{SAMPLE_WORKFLOW_ID}/token-usage")
        data = resp.json()

        assert len(data["entries"]) == 3

        summary = data["summary"]
        assert summary["total_tokens_input"] == 2900  # 1200 + 1200 + 500
        assert summary["total_tokens_output"] == 1800  # 800 + 800 + 200
        # 0.0095 + 0.0095 + 0.001 = 0.0200
        assert Decimal(summary["total_cost_usd"]) == Decimal("0.0200")

        qa_agent = summary["by_agent"]["qa-generation-agent"]
        assert qa_agent["call_count"] == 2
        assert qa_agent["tokens_input"] == 2400
        assert qa_agent["tokens_output"] == 1600

        val_agent = summary["by_agent"]["validator-agent"]
        assert val_agent["call_count"] == 1
        assert val_agent["tokens_input"] == 500
        assert val_agent["tokens_output"] == 200

    async def test_get_token_usage_filters_by_workflow_id(self, client: AsyncClient) -> None:
        await client.post("/api/v1/token-usage", json=SAMPLE_TOKEN_USAGE_PAYLOAD)
        other_payload = {**SAMPLE_TOKEN_USAGE_PAYLOAD, "workflow_id": "wf-other-999"}
        await client.post("/api/v1/token-usage", json=other_payload)

        resp = await client.get(f"/api/v1/workflows/{SAMPLE_WORKFLOW_ID}/token-usage")
        data = resp.json()
        assert len(data["entries"]) == 1

    async def test_get_token_usage_nonexistent_workflow(self, client: AsyncClient) -> None:
        resp = await client.get("/api/v1/workflows/wf-does-not-exist/token-usage")
        assert resp.status_code == 200
        data = resp.json()
        assert data["entries"] == []
        assert data["summary"]["total_tokens_input"] == 0
