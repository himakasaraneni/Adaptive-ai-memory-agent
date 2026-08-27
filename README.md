# Adaptive AI Memory Agent

A production-oriented foundation for an AI assistant that will adapt through persistent memory: extracting useful facts, storing and retrieving them semantically, resolving conflicts, and measuring retrieval quality across sessions.

## Current status

Phase 1 is implemented. The repository currently provides:

- A typed FastAPI application factory.
- Environment-backed Pydantic Settings configuration.
- Structured JSON logging.
- A lightweight `GET /health` liveness endpoint.
- Python 3.12 packaging through `pyproject.toml` and `uv.lock`.
- A non-root application container.
- A pinned Qdrant container with persistent storage and an independent health check.
- Automated configuration, API, logging, and Compose contract tests.

It does **not** yet provide chat, Mem0, embeddings, vector search, persistent memory, conflict resolution, or evaluation results.

## Architecture

```mermaid
flowchart LR
    Client --> API[FastAPI API layer]
    API --> Health[Lightweight liveness]
    API -. Phase 2+ .-> Services[Application services]
    Services -. Phase 2+ .-> Memory[Memory layer]
    Memory -. Phase 2+ .-> Embeddings[Embedding provider]
    Memory -. Phase 2+ .-> Qdrant[(Qdrant)]
    Services -. Phase 3+ .-> Agent[Agent orchestration]
```

The package boundaries for future layers exist only as documented namespaces. Phase 1 deliberately avoids speculative interfaces before their concrete Qdrant and Mem0 behavior is designed.

## Model learning versus memory adaptation

This project does not claim that its underlying language model retrains or "self-learns." Persistent memory-based adaptation changes the information supplied to a model at inference time: the system extracts facts, stores them outside the model, retrieves relevant facts later, and places them in context.

Model learning changes model parameters through a training process. That is a different mechanism and is outside the current project scope.

## Requirements

- Python 3.12
- Docker Desktop or another Docker Engine with Compose v2
- Optional: [`uv`](https://docs.astral.sh/uv/) for reproducible local environment management

## Local setup

### With uv

```bash
uv python install 3.12
uv sync --python 3.12 --extra dev
uv run pytest -v
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### With pip

Create and activate a Python 3.12 virtual environment, then run:

```bash
python -m pip install -e ".[dev]"
python -m pytest -v
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Copy `.env.example` to `.env` to override local settings. Never commit `.env` or API keys.

## Docker

Build and start the API and Qdrant:

```bash
docker compose up --build -d
docker compose ps
```

Stop the containers without deleting Qdrant data:

```bash
docker compose down
```

The `qdrant_storage` named volume persists data across ordinary `down` and `up` cycles.

## API

### `GET /health`

`/health` reports only whether the application process can serve requests. It intentionally does not contact Qdrant or any other external dependency.

```bash
curl http://localhost:8000/health
```

```json
{
  "status": "ok",
  "service": "adaptive-ai-memory-agent",
  "environment": "development"
}
```

A separate `/ready` endpoint will be considered when external integrations exist. Qdrant uses its own Docker health check in Phase 1.

Interactive OpenAPI documentation is available at `http://localhost:8000/docs` while the API runs.

## Configuration

All application variables use the `AAMA_` prefix.

| Variable | Default | Purpose |
| --- | --- | --- |
| `AAMA_APP_NAME` | `adaptive-ai-memory-agent` | Service name |
| `AAMA_ENVIRONMENT` | `development` | Runtime environment label |
| `AAMA_LOG_LEVEL` | `INFO` | Structured logging threshold |
| `AAMA_HOST` | `0.0.0.0` | Documented bind host |
| `AAMA_PORT` | `8000` | Documented application port |
| `AAMA_QDRANT_URL` | `http://localhost:6333` | Future Qdrant integration URL |

`AAMA_QDRANT_URL` is wired into the API container for future use, but Phase 1 application code does not contact Qdrant.

## Tests and configuration validation

```bash
uv run pytest -v
docker compose config
```

Tests use HTTPX's real ASGI transport rather than making network calls or mocking the application.

## Repository layout

```text
app/          FastAPI code and future domain boundaries
tests/        Automated tests
docker/       Container-specific documentation
evaluation/   Reserved benchmark area
scripts/      Reserved repeatable developer workflows
docs/         Design specifications and implementation plans
```

## Roadmap

1. **Phase 1 — Foundation:** configuration, FastAPI, liveness, Docker, Qdrant container, and tests.
2. **Phase 2 — Basic persistent memory:** embedding and memory-store interfaces, Qdrant integration, user isolation, memory APIs, and Mem0 integration.
3. **Phase 3 — Agent integration:** memory-aware prompt construction, LLM generation, memory provenance, and latency reporting.
4. **Phase 4 — Memory intelligence:** deduplication, conflict resolution, supersession, lifecycle rules, and history retention.
5. **Phase 5 — Evaluation:** multi-session synthetic scenarios and automated retrieval, staleness, conflict, and latency metrics.
6. **Phase 6 — Production polish:** operational hardening, benchmark reporting, diagrams, and demo material.

## Design records

- [Phase 1 design](docs/superpowers/specs/2026-08-27-adaptive-ai-memory-agent-phase-1-design.md)
- [Phase 1 implementation plan](docs/superpowers/plans/2026-08-27-adaptive-ai-memory-agent-phase-1.md)
