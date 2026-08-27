# Adaptive AI Memory Agent — Phase 1 Design

## Scope

Phase 1 creates a production-oriented Python service scaffold only. It includes configuration, a FastAPI application factory, lightweight liveness, tests, Docker packaging, a Qdrant service definition, and developer documentation.

Phase 1 does not implement Mem0, embeddings, an LLM, persistent memory, retrieval, chat, readiness checks, or evaluation logic.

## Runtime and Packaging

- Python 3.12 is the supported runtime.
- Project metadata and dependencies live in `pyproject.toml`.
- The project supports both `uv sync --extra dev` and `python -m pip install -e ".[dev]"`.
- Runtime dependencies are FastAPI, Uvicorn, and Pydantic Settings.
- Test dependencies are pytest and HTTPX.
- Secrets and environment-specific values are loaded from environment variables; `.env.example` contains safe defaults only.

## Architecture

The application uses focused layers without introducing unused service interfaces:

```text
app/
├── api/             # HTTP routes
├── core/            # Settings and application-wide infrastructure
├── models/          # Pydantic API contracts
├── agents/          # Reserved package for Phase 3
├── memory/          # Reserved package for Phase 2
├── embeddings/      # Reserved package for Phase 2
├── services/        # Reserved package for application use cases
└── main.py          # FastAPI application factory and ASGI app
```

Empty future-facing packages contain only package markers and brief module documentation. No speculative classes or protocols are added in Phase 1.

## Configuration

`Settings` is a cached Pydantic Settings model with an `AAMA_` environment prefix. It defines the application name, environment name, log level, host, port, and Qdrant URL. The Qdrant URL is configuration for future integration and Docker wiring; the application does not contact it in Phase 1.

## HTTP Contract

`create_app(settings: Settings | None = None) -> FastAPI` is the composition root. Passing settings explicitly enables deterministic tests; production uses environment-backed settings.

`GET /health` is a liveness endpoint. It returns HTTP 200 with a typed payload:

```json
{
  "status": "ok",
  "service": "adaptive-ai-memory-agent",
  "environment": "development"
}
```

The endpoint performs no network or external dependency checks. A separate `/ready` endpoint may be introduced in a later phase when dependencies are integrated.

## Containers

The application image uses Python 3.12 and runs Uvicorn as a non-root user. Docker Compose defines:

- `api`, built from the repository Dockerfile and exposing port 8000.
- `qdrant`, using an explicitly versioned Qdrant image, exposing ports 6333 and 6334, with persistent named storage.

Qdrant has its own Docker health check against its HTTP readiness endpoint. The API service does not depend on Qdrant health in Phase 1 because liveness and external readiness are intentionally separate.

## Testing and Verification

Tests are written before production behavior and cover:

- Default and environment-overridden settings.
- Application metadata created by the factory.
- The exact `/health` response contract.
- Rejection of unsupported HTTP methods on `/health`.
- Proof that `/health` remains successful without a reachable Qdrant service.

Completion requires:

1. The complete pytest suite passes.
2. `docker compose config` succeeds.
3. The FastAPI process starts and serves `/health`.
4. The Qdrant container reaches its Docker health-check state.
5. The final repository tree is inspected and reported.

If Docker is unavailable in the execution environment, this is reported explicitly rather than represented as verified.

## Documentation

The README explains setup, commands, the liveness/readiness distinction, the phased roadmap, and the difference between persistent memory-based adaptation and model-weight learning. It claims only Phase 1 functionality.

## Phase 2 Boundary

Phase 2 should begin with explicit embedding and memory-store interfaces, followed by Qdrant integration, user isolation, memory CRUD/search APIs, and Mem0 integration. Those changes require a new design and approval cycle.
