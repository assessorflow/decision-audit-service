FROM python:3.12-slim AS base

WORKDIR /app

RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid 1000 --shell /bin/bash appuser

COPY pyproject.toml .
RUN pip install --no-cache-dir .

COPY src/ src/

USER appuser

EXPOSE 8080

CMD ["uvicorn", "decision_audit.main:app", "--host", "0.0.0.0", "--port", "8080"]
