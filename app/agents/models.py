"""Domain results produced by conversational agents."""

from pydantic import BaseModel, ConfigDict, Field

from app.memory.models import ScoredMemory
from app.memory.lifecycle import MemoryProcessingResult


class ChatTimings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    retrieval: float = Field(ge=0)
    generation: float = Field(ge=0)
    memory_processing: float = Field(default=0, ge=0)
    total: float = Field(ge=0)


class ChatResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str
    memories: list[ScoredMemory]
    timings_ms: ChatTimings
    memory_processing: MemoryProcessingResult = Field(default_factory=lambda: MemoryProcessingResult(status="disabled"))
