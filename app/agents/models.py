"""Domain results produced by conversational agents."""

from pydantic import BaseModel, ConfigDict, Field

from app.memory.models import ScoredMemory


class ChatTimings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    retrieval: float = Field(ge=0)
    generation: float = Field(ge=0)
    total: float = Field(ge=0)


class ChatResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str
    memories: list[ScoredMemory]
    timings_ms: ChatTimings
