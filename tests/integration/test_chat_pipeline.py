import pytest

from app.services.memory import SearchMemory


@pytest.mark.integration
@pytest.mark.anyio
async def test_real_fastembed_qdrant_chat_pipeline_is_scoped_and_read_only(
    real_chat_api,
) -> None:
    client = real_chat_api.client
    user_a = real_chat_api.user_a
    user_b = real_chat_api.user_b

    python = await client.post(
        f"/users/{user_a}/memories",
        json={"text": "My preferred programming language is Python."},
    )
    ai_systems = await client.post(
        f"/users/{user_a}/memories",
        json={"text": "I enjoy building evaluated AI systems."},
    )
    java = await client.post(
        f"/users/{user_b}/memories",
        json={"text": "My preferred programming language is Java."},
    )
    assert [python.status_code, ai_systems.status_code, java.status_code] == [201, 201, 201]

    before = await client.get(f"/users/{user_a}/memories?limit=20")
    expected = await real_chat_api.memory_service.search(
        user_a,
        SearchMemory(
            query="What programming language do I prefer?",
            top_k=5,
            score_threshold=-1.0,
        ),
    )
    response = await client.post(
        f"/users/{user_a}/chat",
        json={
            "message": "What programming language do I prefer?",
            "top_k": 5,
            "score_threshold": -1.0,
        },
    )
    after = await client.get(f"/users/{user_a}/memories?limit=20")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == "Based on your memory, you prefer Python."
    assert body["memories"]
    assert body["memories"][0]["text"] == "My preferred programming language is Python."
    assert all("Java" not in item["text"] for item in body["memories"])
    assert [item["memory_id"] for item in body["memories"]] == [
        str(item.memory.memory_id) for item in expected
    ]
    assert [item["similarity_score"] for item in body["memories"]] == [
        item.similarity_score for item in expected
    ]
    assert before.json() == after.json()
    assert "My preferred programming language is Python." in real_chat_api.llm.requests[0][1]
    assert "Java" not in real_chat_api.llm.requests[0][1]


@pytest.mark.integration
@pytest.mark.anyio
async def test_real_pipeline_zero_memory_chat_has_empty_provenance(real_chat_api) -> None:
    response = await real_chat_api.client.post(
        f"/users/empty-{real_chat_api.user_a}/chat",
        json={"message": "What do you know about me?", "score_threshold": -1.0},
    )

    assert response.status_code == 200
    assert response.json()["memories"] == []
    assert "No relevant stored memories were found" in real_chat_api.llm.requests[-1][1]
