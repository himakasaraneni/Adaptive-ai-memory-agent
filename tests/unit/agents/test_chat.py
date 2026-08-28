from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.agents.chat import ChatAgent
from app.agents.context import ContextBuilder, MEMORY_SYSTEM_PROMPT
from app.core.errors import LLMProviderUnavailable
from app.memory.models import Memory, ScoredMemory
from app.services.memory import SearchMemory
from tests.fakes.llm import DeterministicLLMProvider
from app.memory.lifecycle import MemoryProcessingResult


def _scored(text: str, score: float, user_id: str = "user-a") -> ScoredMemory:
    now = datetime(2026, 8, 28, tzinfo=timezone.utc)
    return ScoredMemory(
        memory=Memory(
            memory_id=uuid4(),
            user_id=user_id,
            text=text,
            metadata={},
            created_at=now,
            updated_at=now,
        ),
        similarity_score=score,
    )


class ReadOnlyMemoryServiceSpy:
    def __init__(self, results: list[ScoredMemory]) -> None:
        self.results = results
        self.search_calls: list[tuple[str, SearchMemory]] = []
        self.mutations: list[str] = []
        self.search_error: Exception | None = None

    async def search(self, user_id: str, request: SearchMemory) -> list[ScoredMemory]:
        self.search_calls.append((user_id, request))
        if self.search_error:
            raise self.search_error
        return self.results

    async def create(self, *args: object, **kwargs: object) -> None:
        self.mutations.append("create")
        raise AssertionError("chat must not create memories")

    async def patch(self, *args: object, **kwargs: object) -> None:
        self.mutations.append("patch")
        raise AssertionError("chat must not patch memories")

    async def delete(self, *args: object, **kwargs: object) -> None:
        self.mutations.append("delete")
        raise AssertionError("chat must not delete memories")


class Timer:
    def __init__(self, values: list[float]) -> None:
        self.values = iter(values)

    def __call__(self) -> float:
        return next(self.values)


@pytest.mark.anyio
async def test_chat_orchestrates_scoped_search_context_and_generation() -> None:
    raw_score = 0.812345678901234
    memory = _scored("Prefers Python", raw_score)
    service = ReadOnlyMemoryServiceSpy([memory])
    provider = DeterministicLLMProvider(answer="You prefer Python.")
    agent = ChatAgent(
        memory_service=service,
        context_builder=ContextBuilder(max_chars=2000),
        llm=provider,
        timer=Timer([10.0, 10.1, 10.13, 10.14, 10.20, 10.22]),
    )

    result = await agent.respond(
        user_id="user-a",
        message="  What language do I prefer?  ",
        top_k=3,
        score_threshold=0.7,
        request_id="request-1",
    )

    assert service.search_calls[0][0] == "user-a"
    search = service.search_calls[0][1]
    assert search.query == "  What language do I prefer?  "
    assert search.top_k == 3
    assert search.score_threshold == 0.7
    assert provider.requests[0][0] == MEMORY_SYSTEM_PROMPT
    assert "Prefers Python" in provider.requests[0][1]
    assert result.answer == "You prefer Python."
    assert result.memories == [memory]
    assert result.memories[0].similarity_score == raw_score
    assert result.timings_ms.retrieval == 30.0
    assert result.timings_ms.generation == 60.0
    assert result.timings_ms.total == 220.0
    assert service.mutations == []


@pytest.mark.anyio
async def test_chat_calls_llm_with_explicit_no_memory_context() -> None:
    service = ReadOnlyMemoryServiceSpy([])
    provider = DeterministicLLMProvider(answer="I do not have a stored preference.")
    agent = ChatAgent(
        memory_service=service,
        context_builder=ContextBuilder(max_chars=256),
        llm=provider,
        timer=Timer([1, 1, 1, 1, 1, 1]),
    )

    result = await agent.respond(
        user_id="new-user", message="What do I prefer?", top_k=5, score_threshold=0.65
    )

    assert result.memories == []
    assert "No relevant stored memories were found" in provider.requests[0][1]
    assert service.mutations == []


@pytest.mark.anyio
async def test_chat_provenance_contains_only_context_budget_inclusions() -> None:
    first = _scored("short", 0.9)
    second = _scored("Z" * 1000, 0.8)
    service = ReadOnlyMemoryServiceSpy([first, second])
    provider = DeterministicLLMProvider()
    agent = ChatAgent(
        memory_service=service,
        context_builder=ContextBuilder(max_chars=300),
        llm=provider,
        timer=Timer([1, 1, 1, 1, 1, 1]),
    )

    result = await agent.respond(
        user_id="user-a", message="question", top_k=2, score_threshold=0.1
    )

    assert result.memories == [first]
    assert second.memory.text not in provider.requests[0][1]


class FailingLLM:
    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        raise LLMProviderUnavailable(RuntimeError("vendor detail"))


@pytest.mark.anyio
async def test_chat_propagates_stable_provider_error_without_writes() -> None:
    service = ReadOnlyMemoryServiceSpy([])
    agent = ChatAgent(
        memory_service=service,
        context_builder=ContextBuilder(max_chars=256),
        llm=FailingLLM(),
        timer=Timer([1, 1, 1, 1]),
    )

    with pytest.raises(LLMProviderUnavailable):
        await agent.respond(
            user_id="user-a", message="question", top_k=5, score_threshold=0.65
        )

    assert service.mutations == []


@pytest.mark.anyio
async def test_chat_logs_operational_fields_without_prompt_or_memory_text(caplog) -> None:
    service = ReadOnlyMemoryServiceSpy([_scored("PRIVATE MEMORY", 0.9)])
    agent = ChatAgent(
        memory_service=service,
        context_builder=ContextBuilder(max_chars=500),
        llm=DeterministicLLMProvider(),
        timer=Timer([1, 1, 1, 1, 1, 1]),
    )

    with caplog.at_level("INFO"):
        await agent.respond(
            user_id="user-a",
            message="PRIVATE PROMPT",
            top_k=5,
            score_threshold=0.65,
            request_id="req-safe",
        )

    text = caplog.text
    assert "chat_completed" in text
    assert "PRIVATE MEMORY" not in text
    assert "PRIVATE PROMPT" not in text
    record = next(record for record in caplog.records if record.message == "chat_completed")
    assert record.request_id == "req-safe"
    assert record.retrieved_count == 1
    assert record.used_count == 1


@pytest.mark.anyio
async def test_chat_logs_request_correlated_retrieval_failures(caplog) -> None:
    service = ReadOnlyMemoryServiceSpy([])
    service.search_error = RuntimeError("qdrant unavailable")
    agent = ChatAgent(
        memory_service=service,
        context_builder=ContextBuilder(max_chars=500),
        llm=DeterministicLLMProvider(),
        timer=Timer([1, 1]),
    )

    with caplog.at_level("ERROR"), pytest.raises(RuntimeError):
        await agent.respond(
            user_id="user-a",
            message="question",
            top_k=5,
            score_threshold=0.65,
            request_id="req-retrieval",
        )

    record = next(record for record in caplog.records if record.message == "chat_failed")
    assert record.request_id == "req-retrieval"
    assert record.user_id == "user-a"
    assert record.stage == "retrieval"
    assert record.outcome == "failed"
    assert record.retrieved_count == 0
    assert record.used_count == 0


@pytest.mark.anyio
async def test_lifecycle_runs_after_generation_with_user_message_only() -> None:
    events = []
    class LLM:
        async def generate(self, **kwargs): events.append("generation"); return "assistant secret"
    class Lifecycle:
        async def process(self, **kwargs): events.append(("memory", kwargs)); return MemoryProcessingResult(status="no_candidates")
    agent = ChatAgent(memory_service=ReadOnlyMemoryServiceSpy([]), context_builder=ContextBuilder(max_chars=256), llm=LLM(), lifecycle=Lifecycle(), timer=Timer([1,1.01,1.02,1.03,1.04,1.05,1.06,1.08]))
    result = await agent.respond(user_id="u", message="user source", top_k=1, score_threshold=.7, request_id="r")
    assert events[0] == "generation"
    assert events[1][1]["user_message"] == "user source"
    assert "assistant secret" not in str(events[1])
    assert result.memory_processing.status == "no_candidates"
    assert result.timings_ms.memory_processing == 10.0
    assert result.timings_ms.total == 80.0


@pytest.mark.anyio
async def test_lifecycle_failure_preserves_generated_answer() -> None:
    class Lifecycle:
        async def process(self, **kwargs): raise RuntimeError("private provider detail")
    agent = ChatAgent(memory_service=ReadOnlyMemoryServiceSpy([]), context_builder=ContextBuilder(max_chars=256), llm=DeterministicLLMProvider(answer="safe answer"), lifecycle=Lifecycle(), timer=Timer([1,1,1,1,1,1,1,1]))
    result = await agent.respond(user_id="u",message="hello",top_k=1,score_threshold=.7)
    assert result.answer == "safe answer"
    assert result.memory_processing.status == "degraded"
    assert result.memory_processing.error_code == "memory_processing_failed"
