"""Shared test fixtures for the Decision Audit Service."""

from __future__ import annotations

from uuid import uuid4

import pytest
from httpx import ASGITransport, AsyncClient

from decision_audit.adapters.stub_store import StubAuditStore
from decision_audit.domain.services import AuditService
from decision_audit.main import create_app


@pytest.fixture
def stub_store() -> StubAuditStore:
    """Create a fresh in-memory stub store."""
    return StubAuditStore()


@pytest.fixture
def audit_service(stub_store: StubAuditStore) -> AuditService:
    """Create an AuditService backed by the stub store."""
    return AuditService(stub_store)


@pytest.fixture
async def client(stub_store: StubAuditStore) -> AsyncClient:
    """Create an async HTTP test client with the stub store injected."""
    app = create_app()
    # Override the lifespan-created service with our test service
    app.state.audit_service = AuditService(stub_store)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ---------------------------------------------------------------------------
# Sample data helpers
# ---------------------------------------------------------------------------

SAMPLE_WORKFLOW_ID = "wf-test-001"

SAMPLE_DECISION_PAYLOAD = {
    "workflow_id": SAMPLE_WORKFLOW_ID,
    "agent_name": "validator-agent",
    "decision_type": "content_validation",
    "input_summary": {"file_count": 3, "total_size_kb": 1200},
    "output_summary": {
        "terminal_signal": {"status": "PROCEED", "reason_code": "VALIDATION_PASSED"}
    },
    "reasoning_steps": [
        {"step": 1, "action": "MRC blur check: readiness=true, confidence=0.92"},
        {"step": 2, "action": "OCR extracted 2,340 tokens"},
        {"step": 3, "action": "Content safety: no harmful content"},
    ],
    "confidence_score": "0.95",
    "prompt_version": "validator/content_safety@v1",
    "model_id": "gemini-2.0-flash",
    "grounding_sources": ["chunk_101", "chunk_205"],
}

SAMPLE_TOKEN_USAGE_PAYLOAD = {
    "workflow_id": SAMPLE_WORKFLOW_ID,
    "agent_name": "qa-generation-agent",
    "model_id": "gemini-2.5-pro",
    "tokens_input": 1200,
    "tokens_output": 800,
    "cost_usd": "0.0095",
}

SAMPLE_EVAL_AUDIT_PAYLOAD = {
    "workflow_id": SAMPLE_WORKFLOW_ID,
    "participant_id": str(uuid4()),
    "question_id": str(uuid4()),
    "evaluation_method": "deterministic",
    "score": "10.0",
    "max_score": "10.0",
    "reasoning": None,
}
