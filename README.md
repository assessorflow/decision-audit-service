# Decision Audit Service (L-11)

Append-only audit logging for AssessorFlow agents. Provides fire-and-forget write endpoints for agent decisions, token usage, and evaluation audits, plus read endpoints for the frontend agent trace UI.

## Quick Start

```bash
pip install -e ".[dev]"
pytest
uvicorn decision_audit.main:app --reload
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/api/v1/decisions` | Log an agent decision |
| POST | `/api/v1/token-usage` | Log LLM token usage |
| POST | `/api/v1/evaluation-audit` | Log an evaluation audit entry |
| GET | `/api/v1/workflows/{id}/decisions` | Get decisions for a workflow |
| GET | `/api/v1/workflows/{id}/token-usage` | Get token usage with per-agent summary |

## Configuration

| Env Var | Default | Description |
|---------|---------|-------------|
| `AUDIT_ADAPTER` | `stub` | `stub` (in-memory) or `postgres` (asyncpg) |
| `DATABASE_URL` | `postgresql://localhost:5432/decision_audit` | PostgreSQL connection string |
| `LOG_LEVEL` | `INFO` | Logging level |
