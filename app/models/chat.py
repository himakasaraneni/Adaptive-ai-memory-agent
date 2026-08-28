"""Typed HTTP contracts for memory-augmented chat."""

from typing import Annotated, Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.agents.models import ChatResult, ChatTimings
from app.memory.models import JsonScalar, ScoredMemory
from app.memory.lifecycle import MemoryProcessingResult


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: Annotated[str, StringConstraints(min_length=1, max_length=100_000)]
    top_k: int = Field(default=5, ge=1, le=20)
    score_threshold: float = Field(default=0.65, ge=-1.0, le=1.0)

    @field_validator("message")
    @classmethod
    def reject_blank_message(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("message cannot be blank")
        return value


class ChatMemoryResponse(BaseModel):
    memory_id: UUID
    text: str
    memory_type: str | None
    source: str | None
    metadata: dict[str, JsonScalar]
    similarity_score: float

    @classmethod
    def from_domain(cls, result: ScoredMemory) -> "ChatMemoryResponse":
        return cls(
            memory_id=result.memory.memory_id,
            text=result.memory.text,
            memory_type=result.memory.memory_type,
            source=result.memory.source,
            metadata=result.memory.metadata,
            similarity_score=result.similarity_score,
        )


class ChatResponse(BaseModel):
    answer: str
    memories: list[ChatMemoryResponse]
    timings_ms: ChatTimings
    memory_processing: MemoryProcessingResult

    @classmethod
    def from_domain(cls, result: ChatResult) -> "ChatResponse":
        return cls(
            answer=result.answer,
            memories=[ChatMemoryResponse.from_domain(item) for item in result.memories],
            timings_ms=result.timings_ms,
            memory_processing=result.memory_processing,
        )
