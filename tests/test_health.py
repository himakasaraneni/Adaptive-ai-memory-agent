import httpx
import pytest

from app.core.config import Settings
from app.main import create_app


@pytest.mark.anyio
async def test_health_returns_liveness_payload() -> None:
    """Catch changes that break the public liveness response contract."""
    application = create_app(Settings(environment="test", _env_file=None))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "adaptive-ai-memory-agent",
        "environment": "test",
    }


@pytest.mark.anyio
async def test_health_rejects_unsupported_method() -> None:
    """Catch accidental registration of a mutating liveness route."""
    application = create_app(Settings(_env_file=None))

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application),
        base_url="http://test",
    ) as client:
        response = await client.post("/health")

    assert response.status_code == 405


@pytest.mark.anyio
async def test_health_does_not_require_qdrant() -> None:
    """Catch external dependency checks leaking into liveness."""
    settings = Settings(qdrant_url="http://127.0.0.1:1", _env_file=None)

    application = create_app(settings)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application),
        base_url="http://test",
    ) as client:
        response = await client.get("/health")

    assert response.status_code == 200
