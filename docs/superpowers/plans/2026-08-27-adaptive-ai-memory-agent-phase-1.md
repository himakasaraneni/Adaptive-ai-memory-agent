# Adaptive AI Memory Agent Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Build and verify a production-oriented FastAPI scaffold with environment configuration, lightweight liveness, Docker packaging, and an independently health-checked Qdrant service.

**Architecture:** A FastAPI application factory composes typed settings and a small API router. Future agent, memory, embedding, and service packages remain empty boundaries in Phase 1; Docker Compose runs the API and Qdrant without coupling application liveness to Qdrant readiness.

**Tech Stack:** Python 3.12, FastAPI, Uvicorn, Pydantic Settings, pytest, HTTPX, Docker, Docker Compose, Qdrant

**Spec:** `docs/superpowers/specs/2026-08-27-adaptive-ai-memory-agent-phase-1-design.md`

## Global Constraints

- Python 3.12 is the supported runtime.
- Use `pyproject.toml`; support `uv sync --extra dev` and `python -m pip install -e ".[dev]"`.
- Runtime dependencies are FastAPI, Uvicorn, and Pydantic Settings; test dependencies are pytest and HTTPX.
- `GET /health` is lightweight liveness and must perform no network or external dependency checks.
- Do not implement `/ready`, Mem0, embeddings, LLM integration, persistent memory, retrieval, chat, or evaluation logic.
- Qdrant uses its own Docker health check and persistent named storage.
- Never store secrets in version control.

---

### Task 1: Packaging and Typed Configuration

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `app/__init__.py`
- Create: `app/core/__init__.py`
- Create: `app/core/config.py`
- Create: `tests/__init__.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: Environment variables with the `AAMA_` prefix and optional `.env` values.
- Produces: `Settings(BaseSettings)` and `get_settings() -> Settings`.

- [x] **Step 1: Create packaging metadata, a minimal installable README, and the failing configuration tests**

```python
from app.core.config import Settings


def test_settings_have_safe_development_defaults() -> None:
    settings = Settings(_env_file=None)
    assert settings.app_name == "adaptive-ai-memory-agent"
    assert settings.environment == "development"
    assert settings.host == "0.0.0.0"
    assert settings.port == 8000
    assert str(settings.qdrant_url) == "http://localhost:6333/"


def test_settings_accept_prefixed_environment_variables(monkeypatch) -> None:
    monkeypatch.setenv("AAMA_ENVIRONMENT", "test")
    monkeypatch.setenv("AAMA_PORT", "9000")
    settings = Settings(_env_file=None)
    assert settings.environment == "test"
    assert settings.port == 9000
```

- [x] **Step 2: Install development dependencies and verify the tests fail because `app.core.config` is absent**

Run: `python -m pip install -e ".[dev]"`

Run: `python -m pytest tests/test_config.py -v`

Expected: collection fails with `ModuleNotFoundError: No module named 'app.core.config'`.

- [x] **Step 3: Implement the minimal typed settings model**

```python
from functools import lru_cache
from typing import Literal

from pydantic import AnyHttpUrl
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AAMA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )
    app_name: str = "adaptive-ai-memory-agent"
    environment: str = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000
    qdrant_url: AnyHttpUrl = "http://localhost:6333"


@lru_cache
def get_settings() -> Settings:
    return Settings()
```

- [x] **Step 4: Run the configuration tests**

Run: `python -m pytest tests/test_config.py -v`

Expected: 2 passed.

- [x] **Step 5: Commit the configuration foundation**

```bash
git add pyproject.toml .gitignore .env.example app tests
git commit -m "build: add typed application configuration"
```

### Task 2: FastAPI Factory and Lightweight Liveness

**Files:**
- Create: `app/api/__init__.py`
- Create: `app/api/health.py`
- Create: `app/models/__init__.py`
- Create: `app/models/health.py`
- Create: `app/main.py`
- Create: `tests/test_health.py`
- Create: `tests/test_app.py`

**Interfaces:**
- Consumes: `Settings` and `get_settings()` from Task 1.
- Produces: `HealthResponse(BaseModel)`, `router: APIRouter`, `create_app(settings: Settings | None = None) -> FastAPI`, and `app: FastAPI`.

- [x] **Step 1: Write failing API behavior tests**

```python
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app


def test_create_app_uses_configured_metadata() -> None:
    app = create_app(Settings(app_name="test-agent", environment="test", _env_file=None))
    assert app.title == "test-agent"


def test_health_returns_typed_liveness_payload() -> None:
    client = TestClient(create_app(Settings(environment="test", _env_file=None)))
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "adaptive-ai-memory-agent",
        "environment": "test",
    }


def test_health_rejects_post() -> None:
    client = TestClient(create_app(Settings(_env_file=None)))
    assert client.post("/health").status_code == 405


def test_health_does_not_require_qdrant() -> None:
    settings = Settings(qdrant_url="http://127.0.0.1:1", _env_file=None)
    response = TestClient(create_app(settings)).get("/health")
    assert response.status_code == 200
```

- [x] **Step 2: Verify the API tests fail because `app.main` is absent**

Run: `python -m pytest tests/test_app.py tests/test_health.py -v`

Expected: collection fails with `ModuleNotFoundError: No module named 'app.main'`.

- [x] **Step 3: Implement the response model, router factory, and application factory**

```python
from typing import Literal
from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str
    environment: str
```

```python
from fastapi import APIRouter
from app.core.config import Settings
from app.models.health import HealthResponse


def create_health_router(settings: Settings) -> APIRouter:
    router = APIRouter(tags=["health"])

    @router.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(service=settings.app_name, environment=settings.environment)

    return router
```

```python
from fastapi import FastAPI
from app.api.health import create_health_router
from app.core.config import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    application = FastAPI(title=resolved_settings.app_name)
    application.include_router(create_health_router(resolved_settings))
    return application


app = create_app()
```

- [x] **Step 4: Run all tests and confirm they pass**

Run: `python -m pytest -v`

Expected: 6 passed.

- [x] **Step 5: Commit the FastAPI liveness slice**

```bash
git add app tests
git commit -m "feat: add FastAPI liveness endpoint"
```

### Task 3: Dockerized API and Qdrant

**Files:**
- Create: `Dockerfile`
- Create: `.dockerignore`
- Create: `docker-compose.yml`
- Create: `docker/qdrant/README.md`

**Interfaces:**
- Consumes: ASGI object `app.main:app` and `AAMA_*` settings from Tasks 1–2.
- Produces: `api` and `qdrant` Compose services; `qdrant_storage` named volume.

- [x] **Step 1: Add a resolved Compose contract test and verify it fails before configuration exists**

Create `tests/test_container_config.py`:

```python
import json
import subprocess


def test_compose_defines_api_qdrant_and_persistent_storage() -> None:
    result = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        check=True,
        capture_output=True,
        text=True,
    )
    compose = json.loads(result.stdout)
    assert set(compose["services"]) == {"api", "qdrant"}
    assert compose["services"]["qdrant"]["healthcheck"]["test"]
    assert "qdrant_storage" in compose["volumes"]
```

Run: `python -m pytest tests/test_container_config.py -v`

Expected: FAIL because Compose cannot find a configuration file.

- [x] **Step 2: Create the non-root application image and Compose configuration**

The Dockerfile installs the project into `python:3.12-slim`, creates an unprivileged `appuser`, exposes port 8000, and starts `uvicorn app.main:app --host 0.0.0.0 --port 8000`.

Compose uses `qdrant/qdrant:v1.19.0`, the current stable image verified during planning, mounts `qdrant_storage:/qdrant/storage`, and runs its health check with the image's shell TCP probe against port 6333. The API maps port 8000 and sets `AAMA_QDRANT_URL=http://qdrant:6333` without adding `depends_on`.

- [x] **Step 3: Run the static contract test and validate resolved Compose configuration**

Run: `python -m pytest tests/test_container_config.py -v`

Expected: 1 passed after Compose resolves both services and the named volume.

Run: `docker compose config`

Expected: exit code 0 with resolved `api`, `qdrant`, and `qdrant_storage` definitions.

- [x] **Step 4: Build and start the services, then verify both health paths**

Run: `docker compose up --build -d`

Run: `docker compose ps`

Expected: `qdrant` reports `healthy`; `api` reports running.

Run: `curl http://localhost:8000/health`

Expected: HTTP 200 and `{"status":"ok","service":"adaptive-ai-memory-agent","environment":"development"}`.

- [x] **Step 5: Commit container support**

```bash
git add Dockerfile .dockerignore docker-compose.yml docker tests/test_container_config.py
git commit -m "build: add API and Qdrant containers"
```

### Task 4: Repository Structure, Documentation, and Final Verification

**Files:**
- Create: `app/agents/__init__.py`
- Create: `app/memory/__init__.py`
- Create: `app/embeddings/__init__.py`
- Create: `app/services/__init__.py`
- Create: `evaluation/README.md`
- Create: `scripts/README.md`
- Modify: `README.md`
- Create: `app/core/logging.py`
- Create: `tests/test_logging.py`
- Modify: `docs/superpowers/plans/2026-08-27-adaptive-ai-memory-agent-phase-1.md`

**Interfaces:**
- Consumes: All Phase 1 runtime, test, and container commands.
- Produces: Developer onboarding documentation and explicit placeholders-by-package without implementation claims.

- [x] **Step 1: Write failing structured logging tests**

Create `tests/test_logging.py` with assertions that `JsonFormatter` emits valid JSON containing `timestamp`, `level`, `logger`, and `message`, and that `configure_logging("INFO")` installs one JSON-formatted root handler at the requested level.

Run: `python -m pytest tests/test_logging.py -v`

Expected: collection fails because `app.core.logging` does not exist.

- [x] **Step 2: Implement JSON logging and wire it into the application factory**

Use the Python standard library only. `JsonFormatter.format(record)` serializes stable event fields, includes exception text when present, and `configure_logging(level)` replaces root handlers with one stdout stream handler. `create_app` calls it with `settings.log_level`.

- [x] **Step 3: Create reserved package markers and README documentation**

Document prerequisites, local installation, `uv` and `pip` workflows, environment variables, test commands, direct Uvicorn startup, Docker Compose startup, example `/health` request/response, liveness versus readiness, architecture, current Phase 1 scope, future phases, and memory adaptation versus model-weight learning.

- [x] **Step 4: Run the complete automated test suite**

Run: `python -m pytest -v`

Expected: all tests pass with no warnings or errors.

- [x] **Step 5: Verify direct FastAPI startup and liveness**

Run: `python -m uvicorn app.main:app --host 127.0.0.1 --port 8001`

In a second shell run: `curl http://127.0.0.1:8001/health`

Expected: Uvicorn starts successfully and the endpoint returns HTTP 200 with the exact liveness payload.

- [x] **Step 6: Repeat container verification and inspect the final tree**

Run: `docker compose config`

Run: `docker compose ps`

Run: `tree /F /A`

Expected: valid Compose configuration, healthy Qdrant, running API, and only Phase 1 repository files.

- [x] **Step 7: Mark completed plan checkboxes and commit documentation**

```bash
git add README.md app evaluation scripts docs/superpowers/plans/2026-08-27-adaptive-ai-memory-agent-phase-1.md
git commit -m "docs: complete phase 1 project scaffold"
```
