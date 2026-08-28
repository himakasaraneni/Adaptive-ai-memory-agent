from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.agents.models import ChatResult, ChatTimings
from app.core.errors import LLMProviderUnavailable
from app.memory.models import Memory, ScoredMemory


def _chat_result() -> ChatResult:
    score = 0.823716402053833
    now = datetime(2026, 8, 28, tzinfo=timezone.utc)
    return ChatResult(
        answer="You prefer Python.",
        memories=[
            ScoredMemory(
                memory=Memory(
                    memory_id=uuid4(),
                    user_id="user_A",
                    text="Uses Python",
                    metadata={"topic": "code"},
                    created_at=now,
                    updated_at=now,
                ),
                similarity_score=score,
            )
        ],
        timings_ms=ChatTimings(retrieval=1.25, generation=2.5, total=4.0),
    )


@pytest.mark.anyio
async def test_chat_returns_typed_answer_exact_provenance_and_raw_score(
    api_client, fake_chat_agent
) -> None:
    fake_chat_agent.result = _chat_result()

    response = await api_client.post(
        "/users/user_A/chat",
        json={"message": "What language do I prefer?", "top_k": 3, "score_threshold": 0.7},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "You prefer Python."
    assert body["memories"][0]["similarity_score"] == 0.823716402053833
    assert body["memories"][0]["text"] == "Uses Python"
    assert body["timings_ms"] == {"retrieval": 1.25, "generation": 2.5, "memory_processing": 0.0, "total": 4.0}
    assert body["memory_processing"] == {"status": "disabled", "actions": [], "error_code": None}
    call = fake_chat_agent.calls[0]
    assert call["user_id"] == "user_A"
    assert call["message"] == "What language do I prefer?"
    assert call["top_k"] == 3
    assert call["score_threshold"] == 0.7
    assert call["request_id"]


@pytest.mark.anyio
async def test_chat_uses_configured_request_defaults(api_client, fake_chat_agent) -> None:
    fake_chat_agent.result = ChatResult(
        answer="No memory", memories=[], timings_ms=ChatTimings(retrieval=0, generation=1, total=1)
    )

    response = await api_client.post("/users/user_A/chat", json={"message": "hello"})

    assert response.status_code == 200
    assert fake_chat_agent.calls[0]["top_k"] == 5
    assert fake_chat_agent.calls[0]["score_threshold"] == 0.65


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("payload", "field"),
    [
        ({"message": "   "}, "message"),
        ({"message": "x", "top_k": 0}, "top_k"),
        ({"message": "x", "top_k": 21}, "top_k"),
        ({"message": "x", "score_threshold": -1.1}, "score_threshold"),
        ({"message": "x", "score_threshold": 1.1}, "score_threshold"),
        ({"message": "x", "unexpected": True}, "unexpected"),
    ],
)
async def test_chat_rejects_invalid_requests(api_client, payload, field) -> None:
    response = await api_client.post("/users/user_A/chat", json=payload)

    assert response.status_code == 422
    assert field in response.text


@pytest.mark.anyio
async def test_chat_rejects_message_over_configured_limit(api_client) -> None:
    response = await api_client.post("/users/user_A/chat", json={"message": "x" * 41})

    assert response.status_code == 422


@pytest.mark.anyio
async def test_chat_maps_provider_failure_to_safe_503(api_client, fake_chat_agent) -> None:
    fake_chat_agent.error = LLMProviderUnavailable(RuntimeError("secret upstream detail"))

    response = await api_client.post("/users/user_A/chat", json={"message": "hello"})

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "code": "llm_unavailable",
            "message": "Language model service is unavailable.",
        }
    }
    assert "secret upstream detail" not in response.text


@pytest.mark.anyio
async def test_chat_user_path_is_forwarded_without_cross_user_substitution(
    api_client, fake_chat_agent
) -> None:
    fake_chat_agent.result = ChatResult(
        answer="none", memories=[], timings_ms=ChatTimings(retrieval=0, generation=0, total=0)
    )

    await api_client.post("/users/user_B/chat", json={"message": "hello"})

    assert fake_chat_agent.calls[0]["user_id"] == "user_B"
