"""RED tests for Decision Audit Pub/Sub subscriber (AF-109, Phase 3).

Tests the consumer side: Decision Audit Service subscribes to 3 audit
topics and persists events to PostgreSQL via AuditStorePort.

AC Coverage Map:
    AC-4  → test_decision_event_persisted, test_token_event_persisted, test_eval_event_persisted
    AC-8  → test_round_trip_decision_event
"""

from __future__ import annotations

import json
from decimal import Decimal
from uuid import uuid4

import pytest

from decision_audit.adapters.stub_store import StubAuditStore
from decision_audit.domain.services import AuditService


# ---------------------------------------------------------------------------
# Sample Pub/Sub payloads (inner "payload" of the standard envelope)
# ---------------------------------------------------------------------------

SAMPLE_DECISION_PAYLOAD = {
    "workflow_id": "WF-SUB-001",
    "agent_name": "validator-agent",
    "decision_type": "content_validation",
    "input_summary": {"file_count": 2},
    "output_summary": {"terminal_signal": {"status": "PROCEED"}},
    "reasoning_steps": [{"step": 1, "action": "MRC check passed"}],
    "confidence_score": 0.95,
    "prompt_version": "validator/content_safety@v1",
    "model_id": "gemini-2.0-flash",
    "grounding_sources": ["chunk_001"],
}

SAMPLE_TOKEN_PAYLOAD = {
    "workflow_id": "WF-SUB-001",
    "agent_name": "qa-generation-agent",
    "model_id": "gemini-2.5-pro",
    "tokens_input": 1200,
    "tokens_output": 800,
    "cost_usd": 0.0095,
}

SAMPLE_EVAL_PAYLOAD = {
    "workflow_id": "WF-SUB-001",
    "participant_id": str(uuid4()),
    "question_id": str(uuid4()),
    "evaluation_method": "deterministic",
    "score": 10.0,
    "max_score": 10.0,
    "reasoning": None,
}


# ---------------------------------------------------------------------------
# AC-4: Subscribe + persist — decision events
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_decision_event_persisted(stub_store: StubAuditStore) -> None:
    """AC-4: Decision audit event from Pub/Sub is persisted to agent_decision_log."""
    from decision_audit.subscribers.audit_subscriber import AuditSubscriberHandler

    service = AuditService(stub_store)
    handler = AuditSubscriberHandler(service)

    await handler.handle_decision_event(SAMPLE_DECISION_PAYLOAD, {})

    records = await stub_store.get_decisions_by_workflow("WF-SUB-001")
    assert len(records) == 1
    assert records[0].agent_name == "validator-agent"
    assert records[0].decision_type == "content_validation"
    assert records[0].prompt_version == "validator/content_safety@v1"


# ---------------------------------------------------------------------------
# AC-4: Subscribe + persist — token usage events
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_token_event_persisted(stub_store: StubAuditStore) -> None:
    """AC-4: Token usage event from Pub/Sub is persisted to token_usage_ledger."""
    from decision_audit.subscribers.audit_subscriber import AuditSubscriberHandler

    service = AuditService(stub_store)
    handler = AuditSubscriberHandler(service)

    await handler.handle_token_usage_event(SAMPLE_TOKEN_PAYLOAD, {})

    records = await stub_store.get_token_usage_by_workflow("WF-SUB-001")
    assert len(records) == 1
    assert records[0].agent_name == "qa-generation-agent"
    assert records[0].model_id == "gemini-2.5-pro"
    assert records[0].tokens_input == 1200
    assert records[0].tokens_output == 800


# ---------------------------------------------------------------------------
# AC-4: Subscribe + persist — evaluation audit events
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_eval_event_persisted(stub_store: StubAuditStore) -> None:
    """AC-4: Evaluation audit event from Pub/Sub is persisted to evaluation_audit_log."""
    from decision_audit.subscribers.audit_subscriber import AuditSubscriberHandler

    service = AuditService(stub_store)
    handler = AuditSubscriberHandler(service)

    await handler.handle_evaluation_event(SAMPLE_EVAL_PAYLOAD, {})

    records = await stub_store.get_evaluation_audits_by_workflow("WF-SUB-001")
    assert len(records) == 1
    assert records[0].evaluation_method == "deterministic"
    assert records[0].score == Decimal("10.0")


# ---------------------------------------------------------------------------
# AC-8: Round-trip — publish → subscribe → persist → read via REST
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_round_trip_decision_event(
    stub_store: StubAuditStore,
    client,  # AsyncClient from conftest
) -> None:
    """AC-8: Full round-trip — event arrives via subscriber, readable via GET endpoint."""
    from decision_audit.subscribers.audit_subscriber import AuditSubscriberHandler

    service = AuditService(stub_store)
    # Override the client's app state service with our test service
    client._transport._app.state.audit_service = service  # type: ignore[union-attr]

    handler = AuditSubscriberHandler(service)
    await handler.handle_decision_event(SAMPLE_DECISION_PAYLOAD, {})

    # Now read via REST endpoint
    response = await client.get(f"/api/v1/workflows/WF-SUB-001/decisions")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["agent_name"] == "validator-agent"
    assert data[0]["decision_type"] == "content_validation"


# ---------------------------------------------------------------------------
# AC-4: Malformed payload handling
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_malformed_payload_raises_validation_error(stub_store: StubAuditStore) -> None:
    """AC-4 edge: Malformed payload raises ValueError (subscriber DLQs the message)."""
    from decision_audit.subscribers.audit_subscriber import AuditSubscriberHandler

    service = AuditService(stub_store)
    handler = AuditSubscriberHandler(service)

    with pytest.raises((ValueError, KeyError)):
        await handler.handle_decision_event({"bad": "data"}, {})
