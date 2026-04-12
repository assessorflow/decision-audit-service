FROM python:3.12-slim AS base

WORKDIR /app

# Install af-shared (peer dependency for all agents)
COPY --from=shared . /tmp/af-shared/
RUN pip install --no-cache-dir "/tmp/af-shared[langfuse]" && rm -rf /tmp/af-shared


RUN groupadd --gid 1000 appuser && \
    useradd --uid 1000 --gid 1000 --shell /bin/bash appuser

COPY pyproject.toml README.md .
RUN pip install --no-cache-dir .

COPY src/ src/
RUN pip install --no-cache-dir -e .


USER appuser

EXPOSE 8080

CMD ["uvicorn", "decision_audit.main:app", "--host", "0.0.0.0", "--port", "8080"]
