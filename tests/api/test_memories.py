from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.core.errors import MemoryNotFound
from app.memory.models import Memory, ScoredMemory


def _scored_memory(score: float) -> ScoredMemory:
    now = datetime(2026, 8, 27, tzinfo=timezone.utc)
    return ScoredMemory(
        memory=Memory(
            memory_id=uuid4(),
            user_id="user_A",
            text="Uses Python",
            metadata={},
            created_at=now,
            updated_at=now,
        ),
        similarity_score=score,
    )


@pytest.mark.anyio
async def test_create_rejects_client_supplied_id(api_client) -> None:
    response = await api_client.post(
        "/users/user_A/memories",
        json={"text": "Uses Python", "memory_id": str(uuid4())},
    )

    assert response.status_code == 422


@pytest.mark.anyio
async def test_search_returns_raw_similarity_score(api_client, fake_service) -> None:
    score = 0.823716402053833
    fake_service.search_result = [_scored_memory(score)]

    response = await api_client.post(
        "/users/user_A/memories/search",
        json={"query": "preferred language", "top_k": 5, "score_threshold": 0.75},
    )

    assert response.status_code == 200
    assert response.json()["items"][0]["similarity_score"] == score
    assert fake_service.search_request.user_id == "user_A"
    assert fake_service.search_request.score_threshold == 0.75


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("payload", "invalid_field"),
    [
        ({"query": "x", "top_k": 0}, "top_k"),
        ({"query": "x", "top_k": 101}, "top_k"),
        ({"query": "x", "score_threshold": 1.1}, "score_threshold"),
        ({"query": "x", "filters": {"metadata": {"weight": 0.5}}}, "metadata"),
    ],
)
async def test_search_validation(api_client, payload, invalid_field) -> None:
    response = await api_client.post("/users/user_A/memories/search", json=payload)

    assert response.status_code == 422
    assert invalid_field in response.text


@pytest.mark.anyio
async def test_memory_route_status_contract(api_client) -> None:
    created = await api_client.post(
        "/users/user_A/memories", json={"text": "Uses Python"}
    )
    memory_id = created.json()["memory_id"]
    fetched = await api_client.get(f"/users/user_A/memories/{memory_id}")
    listed = await api_client.get("/users/user_A/memories?limit=10")
    patched = await api_client.patch(
        f"/users/user_A/memories/{memory_id}",
        json={"metadata": {"topic": "code"}},
    )
    deleted = await api_client.delete(f"/users/user_A/memories/{memory_id}")

    assert [
        created.status_code,
        fetched.status_code,
        listed.status_code,
        patched.status_code,
        deleted.status_code,
    ] == [201, 200, 200, 200, 204]


@pytest.mark.anyio
async def test_missing_and_other_user_patch_have_same_public_response(
    api_client, fake_service
) -> None:
    fake_service.patch_error = MemoryNotFound()

    missing = await api_client.patch(
        f"/users/user_A/memories/{uuid4()}", json={"text": "x"}
    )
    other = await api_client.patch(
        f"/users/user_A/memories/{uuid4()}", json={"text": "x"}
    )

    expected = {
        "error": {"code": "memory_not_found", "message": "Memory was not found."}
    }
    assert missing.status_code == other.status_code == 404
    assert missing.json() == other.json() == expected


@pytest.mark.anyio
async def test_user_id_with_surrounding_whitespace_is_rejected(api_client) -> None:
    response = await api_client.post("/users/%20user_A/memories", json={"text": "x"})

    assert response.status_code == 422


@pytest.mark.anyio
async def test_empty_patch_is_rejected_as_request_validation(api_client) -> None:
    response = await api_client.patch(
        f"/users/user_A/memories/{uuid4()}", json={}
    )

    assert response.status_code == 422
