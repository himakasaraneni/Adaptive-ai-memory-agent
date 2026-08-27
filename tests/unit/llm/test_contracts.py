from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.agents.models import ChatResult, ChatTimings
from app.llm.base import LLMProvider
from app.memory.models import Memory, ScoredMemory
from tests.fakes.llm import DeterministicLLMProvider


@pytest.mark.anyio
async def test_deterministic_provider_records_prompts_and_returns_configured_answer() -> None:
    provider = DeterministicLLMProvider(answer="A stable answer")

    result = await provider.generate(system_prompt="system", user_prompt="user")

    assert result == "A stable answer"
    assert provider.requests == [("system", "user")]
    assert isinstance(provider, LLMProvider)


def test_chat_result_preserves_raw_memory_score_and_timings() -> None:
    score = 0.812345678901234
    memory = Memory(
        memory_id=uuid4(),
        user_id="user-a",
        text="Prefers Python",
        metadata={},
        created_at=datetime(2026, 8, 28, tzinfo=timezone.utc),
        updated_at=datetime(2026, 8, 28, tzinfo=timezone.utc),
    )
    result = ChatResult(
        answer="Python",
        memories=[ScoredMemory(memory=memory, similarity_score=score)],
        timings_ms=ChatTimings(retrieval=1.25, generation=2.5, total=3.75),
    )

    assert result.memories[0].similarity_score == score
    assert result.timings_ms.total == 3.75
