"""Typed HTTP contracts for the memory API."""

from datetime import datetime
from typing import Annotated, Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from app.memory.filters import MemoryFilters
from app.memory.models import JsonScalar, Memory, MemoryStatus, ScoredMemory, validate_metadata
from app.services.memory import CreateMemory, PatchMemory, SearchMemory


class CreateMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]
    memory_type: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)] | None = None
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | None = None
    metadata: dict[str, JsonScalar] = Field(default_factory=dict)

    @field_validator("metadata", mode="before")
    @classmethod
    def validate_flat_metadata(cls, value: Any):
        return validate_metadata(value)

    def to_command(self) -> CreateMemory:
        return CreateMemory(**self.model_dump())


class PatchMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)] | None = None
    memory_type: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)] | None = None
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | None = None
    metadata: dict[str, JsonScalar] | None = None

    @field_validator("metadata", mode="before")
    @classmethod
    def validate_flat_metadata(cls, value: Any):
        return None if value is None else validate_metadata(value)

    @model_validator(mode="after")
    def validate_patch_fields(self) -> "PatchMemoryRequest":
        if not self.model_fields_set:
            raise ValueError("at least one mutable field is required")
        if "text" in self.model_fields_set and self.text is None:
            raise ValueError("text cannot be null")
        if "metadata" in self.model_fields_set and self.metadata is None:
            raise ValueError("metadata cannot be null")
        return self

    def to_command(self) -> PatchMemory:
        return PatchMemory(**self.model_dump(exclude_unset=True))


class SearchMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]
    top_k: int = Field(default=10, ge=1, le=100)
    score_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    filters: MemoryFilters = Field(default_factory=MemoryFilters)

    def to_command(self) -> SearchMemory:
        return SearchMemory(**self.model_dump())


class MemoryResponse(BaseModel):
    memory_id: UUID
    user_id: str
    text: str
    memory_type: str | None
    source: str | None
    metadata: dict[str, JsonScalar]
    created_at: datetime
    updated_at: datetime
    memory_status: MemoryStatus
    supersedes: UUID | None = None
    superseded_by: UUID | None = None
    superseded_at: datetime | None = None

    @classmethod
    def from_domain(cls, memory: Memory) -> "MemoryResponse":
        return cls(**memory.model_dump())


class ScoredMemoryResponse(MemoryResponse):
    similarity_score: float

    @classmethod
    def from_domain(cls, result: ScoredMemory) -> "ScoredMemoryResponse":
        return cls(**result.memory.model_dump(), similarity_score=result.similarity_score)


class MemoryListResponse(BaseModel):
    items: list[MemoryResponse]
    next_cursor: str | None = None


class MemorySearchResponse(BaseModel):
    items: list[ScoredMemoryResponse]


class MemoryHistoryResponse(BaseModel):
    items: list[MemoryResponse]
