"""Structured OpenAI adapter for memory proposals and relationship decisions."""

import json
from collections.abc import Sequence
from typing import Any, TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel
from pydantic import ValidationError

from app.core.errors import MemoryIntelligenceResponseInvalid, MemoryIntelligenceUnavailable
from app.memory.lifecycle import MemoryCandidate, MemoryCandidateBatch, MemoryRelationshipDecision
from app.memory.models import ScoredMemory

T = TypeVar("T", bound=BaseModel)

EXTRACTION_INSTRUCTIONS = """Extract only durable facts explicitly grounded in the user-authored message. Return zero candidates for transient requests. Never infer facts from an assistant answer. Use concise standalone wording."""
CLASSIFICATION_INSTRUCTIONS = """Classify the candidate against only the supplied active memories as duplicate, supersedes, or distinct. For duplicate/supersedes select exactly one supplied memory_id; distinct has no match."""


class OpenAIMemoryIntelligenceProvider:
    def __init__(self, *, api_key: str, model: str, timeout_seconds: float, max_output_tokens: int, max_candidates: int, client: Any | None = None) -> None:
        self._client = client or AsyncOpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=0)
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._max_candidates = max_candidates

    async def _parse(self, *, instructions: str, input: str, text_format: type[T]) -> T:
        try:
            response = await self._client.responses.parse(model=self._model, instructions=instructions, input=input, text_format=text_format, max_output_tokens=self._max_output_tokens, store=False)
        except ValidationError as exc:
            raise MemoryIntelligenceResponseInvalid(exc) from exc
        except Exception as exc:
            raise MemoryIntelligenceUnavailable(exc) from exc
        try:
            for item in response.output:
                for content in item.content:
                    parsed = getattr(content, "parsed", None)
                    if isinstance(parsed, text_format):
                        return parsed
        except (AttributeError, TypeError):
            pass
        raise MemoryIntelligenceResponseInvalid()

    async def extract_candidates(self, *, user_message: str) -> list[MemoryCandidate]:
        batch = await self._parse(instructions=EXTRACTION_INSTRUCTIONS, input=user_message, text_format=MemoryCandidateBatch)
        if len(batch.candidates) > self._max_candidates:
            raise MemoryIntelligenceResponseInvalid()
        return batch.candidates

    async def classify_relationship(self, *, candidate: MemoryCandidate, existing: Sequence[ScoredMemory]) -> MemoryRelationshipDecision:
        payload = {
            "candidate": candidate.model_dump(mode="json"),
            "existing": [
                {"memory_id": str(item.memory.memory_id), "text": item.memory.text, "memory_type": item.memory.memory_type, "similarity_score": item.similarity_score}
                for item in existing
            ],
        }
        return await self._parse(instructions=CLASSIFICATION_INSTRUCTIONS, input=json.dumps(payload), text_format=MemoryRelationshipDecision)
