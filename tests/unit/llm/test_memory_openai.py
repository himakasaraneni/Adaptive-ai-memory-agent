from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.core.errors import MemoryIntelligenceResponseInvalid, MemoryIntelligenceUnavailable
from app.llm.memory_openai import OpenAIMemoryIntelligenceProvider
from app.memory.lifecycle import MemoryCandidateBatch, MemoryRelationshipDecision
from app.memory.models import Memory, ScoredMemory
from datetime import datetime, timezone
from pydantic import ValidationError


class Responses:
    def __init__(self, parsed: object = None, error: Exception | None = None) -> None:
        self.parsed, self.error, self.calls = parsed, error, []
    async def parse(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return SimpleNamespace(output=[SimpleNamespace(content=[SimpleNamespace(parsed=self.parsed, refusal=None)])])


def provider(responses: Responses) -> OpenAIMemoryIntelligenceProvider:
    return OpenAIMemoryIntelligenceProvider(api_key="k", model="gpt-5-mini", timeout_seconds=4, max_output_tokens=222, max_candidates=2, client=SimpleNamespace(responses=responses))


@pytest.mark.anyio
async def test_extract_uses_structured_parse_and_bounds() -> None:
    batch = MemoryCandidateBatch(candidates=[{"text":"Uses Java", "memory_type":"skill_or_expertise", "reason":"stable"}])
    responses = Responses(batch)
    result = await provider(responses).extract_candidates(user_message="I use Java")
    assert result == batch.candidates
    call = responses.calls[0]
    assert call["text_format"] is MemoryCandidateBatch
    assert call["store"] is False and call["max_output_tokens"] == 222
    assert "user-authored" in str(call["instructions"])


@pytest.mark.anyio
async def test_classification_passes_only_bounded_memory_data() -> None:
    mid = uuid4(); now = datetime.now(timezone.utc)
    scored = ScoredMemory(memory=Memory(memory_id=mid,user_id="u",text="Uses Java",created_at=now,updated_at=now), similarity_score=.8123456789)
    decision = MemoryRelationshipDecision(relationship="duplicate", matched_memory_id=mid, reason="same")
    responses = Responses(decision)
    result = await provider(responses).classify_relationship(candidate=MemoryCandidateBatch(candidates=[{"text":"Java user","memory_type":"skill_or_expertise","reason":"stable"}]).candidates[0], existing=[scored])
    assert result == decision
    assert responses.calls[0]["text_format"] is MemoryRelationshipDecision
    assert str(mid) in str(responses.calls[0]["input"])
    assert ".8123456789" in str(responses.calls[0]["input"])


@pytest.mark.anyio
async def test_invalid_or_excess_output_cannot_proceed() -> None:
    batch = MemoryCandidateBatch(candidates=[{"text":"One","memory_type":"other","reason":"r"},{"text":"Two","memory_type":"other","reason":"r"},{"text":"Three","memory_type":"other","reason":"r"}])
    with pytest.raises(MemoryIntelligenceResponseInvalid):
        await provider(Responses(batch)).extract_candidates(user_message="x")
    with pytest.raises(MemoryIntelligenceResponseInvalid):
        await provider(Responses(None)).extract_candidates(user_message="x")


@pytest.mark.anyio
async def test_upstream_failure_is_translated() -> None:
    with pytest.raises(MemoryIntelligenceUnavailable):
        await provider(Responses(error=TimeoutError())).extract_candidates(user_message="x")


@pytest.mark.anyio
async def test_structured_validation_failure_is_invalid_not_unavailable() -> None:
    error = None
    try:
        MemoryCandidateBatch.model_validate({"candidates": [{"text": "x"}]})
    except ValidationError as exc:
        error = exc
    with pytest.raises(MemoryIntelligenceResponseInvalid):
        await provider(Responses(error=error)).extract_candidates(user_message="x")
