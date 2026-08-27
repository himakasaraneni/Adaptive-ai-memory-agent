from uuid import uuid4

import httpx
import pytest


@pytest.mark.integration
@pytest.mark.anyio
async def test_running_api_persists_and_returns_scored_user_scoped_memories() -> None:
    suffix = uuid4().hex
    user_a = f"e2e_A_{suffix}"
    user_b = f"e2e_B_{suffix}"
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8000", timeout=30.0
    ) as client:
        created = await client.post(
            f"/users/{user_a}/memories", json={"text": "Prefers Python"}
        )
        assert created.status_code == 201, created.text
        other = await client.post(
            f"/users/{user_b}/memories", json={"text": "Prefers Python"}
        )
        assert other.status_code == 201, other.text

        response = await client.post(
            f"/users/{user_a}/memories/search",
            json={"query": "preferred programming language", "top_k": 5},
        )
        assert response.status_code == 200, response.text
        items = response.json()["items"]
        assert items
        assert all(item["user_id"] == user_a for item in items)
        assert all(isinstance(item["similarity_score"], float) for item in items)

        memory_id = created.json()["memory_id"]
        patched = await client.patch(
            f"/users/{user_a}/memories/{memory_id}",
            json={"metadata": {"topic": "code"}},
        )
        cross_user = await client.patch(
            f"/users/{user_b}/memories/{memory_id}", json={"text": "stolen"}
        )
        deleted = await client.delete(f"/users/{user_a}/memories/{memory_id}")
        ready = await client.get("/ready")

        assert patched.status_code == 200
        assert patched.json()["metadata"] == {"topic": "code"}
        assert cross_user.status_code == 404
        assert deleted.status_code == 204
        assert ready.status_code == 200

        await client.delete(f"/users/{user_b}/memories/{other.json()['memory_id']}")
