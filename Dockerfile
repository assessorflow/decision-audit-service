FROM python:3.12-slim AS base

ARG PIP_EXTRA_INDEX_URL
ENV PIP_EXTRA_INDEX_URL=${PIP_EXTRA_INDEX_URL}

WORKDIR /app

# Install af-shared (peer dependency for all agents)
COPY --from=shared . /tmp/af-shared/
RUN pip install --no-cache-dir "/tmp/af-shared[langfuse]" && rm -rf /tmp/af-shared


RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid 1000 --shell /bin/bash appuser

COPY pyproject.toml .
COPY src/ src/
RUN pip install --no-cache-dir .

USER appuser

EXPOSE 8080

CMD ["uvicorn", "decision_audit.main:app", "--host", "0.0.0.0", "--port", "8080"]
