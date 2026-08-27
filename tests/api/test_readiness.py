import pytest

from app.memory.filters import DependencyReadiness


@pytest.mark.anyio
async def test_ready_reports_qdrant_unavailable_without_breaking_health(
    api_client, fake_store
) -> None:
    fake_store.readiness_result = DependencyReadiness(status="unavailable")

    ready = await api_client.get("/ready")
    health = await api_client.get("/health")

    assert ready.status_code == 503
    assert ready.json() == {
        "status": "not_ready",
        "dependencies": {"qdrant": "unavailable"},
    }
    assert health.status_code == 200


@pytest.mark.anyio
async def test_ready_reports_success_only_when_qdrant_is_ready(api_client) -> None:
    response = await api_client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "dependencies": {"qdrant": "ready"},
    }
