"""Application use cases for user-scoped memory operations."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from numbers import Real
from typing import Annotated, Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from app.core.errors import EmbeddingResultInvalid, MemoryNotFound
from app.embeddings.base import EmbeddingProvider
from app.memory.filters import MemoryFilters, MemoryPage
from app.memory.models import JsonScalar, Memory, ScoredMemory, validate_metadata
from app.memory.store import MemoryStore


class CreateMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]
    memory_type: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)] | None = None
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | None = None
    metadata: dict[str, JsonScalar] = Field(default_factory=dict)

    @field_validator("metadata", mode="before")
    @classmethod
    def validate_flat_metadata(cls, value: Any) -> dict[str, JsonScalar]:
        return validate_metadata(value)


class PatchMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)] | None = None
    memory_type: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)] | None = None
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | None = None
    metadata: dict[str, JsonScalar] | None = None

    @field_validator("metadata", mode="before")
    @classmethod
    def validate_flat_metadata(cls, value: Any) -> dict[str, JsonScalar] | None:
        return None if value is None else validate_metadata(value)

    @model_validator(mode="after")
    def reject_empty_patch(self) -> "PatchMemory":
        if not self.model_fields_set:
            raise ValueError("at least one mutable field is required")
        if "text" in self.model_fields_set and self.text is None:
            raise ValueError("text cannot be null")
        if "metadata" in self.model_fields_set and self.metadata is None:
            raise ValueError("metadata cannot be null")
        return self


class SearchMemory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, StringConstraints(min_length=1, max_length=10_000)]
    top_k: int = Field(default=10, ge=1, le=100)
    score_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    filters: MemoryFilters | None = None

    @field_validator("query")
    @classmethod
    def reject_blank_query_without_changing_it(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query cannot be blank")
        return value


class MemoryService:
    def __init__(
        self,
        *,
        embeddings: EmbeddingProvider,
        store: MemoryStore,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.embeddings = embeddings
        self.store = store
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    async def create(self, user_id: str, request: CreateMemory) -> Memory:
        user_id = _validate_user_id(user_id)
        now = self.clock()
        memory = Memory(
            memory_id=uuid4(),
            user_id=user_id,
            text=request.text,
            memory_type=request.memory_type,
            source=request.source,
            metadata=request.metadata,
            created_at=now,
            updated_at=now,
        )
        vectors = await self.embeddings.embed_documents([memory.text])
        if len(vectors) != 1:
            raise EmbeddingResultInvalid()
        vector = _validate_vector(vectors[0], self.embeddings.dimensions)
        return await self.store.create(memory, vector)

    async def get(self, user_id: str, memory_id: UUID) -> Memory:
        result = await self.store.get(_validate_user_id(user_id), memory_id)
        if result is None:
            raise MemoryNotFound()
        return result

    async def list(
        self,
        user_id: str,
        *,
        limit: int,
        cursor: str | None,
        filters: MemoryFilters | None,
    ) -> MemoryPage:
        return await self.store.list(
            _validate_user_id(user_id), limit=limit, cursor=cursor, filters=filters
        )

    async def search(self, user_id: str, request: SearchMemory) -> list[ScoredMemory]:
        vector = _validate_vector(
            await self.embeddings.embed_query(request.query), self.embeddings.dimensions
        )
        return await self.store.search(
            _validate_user_id(user_id),
            vector,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            filters=request.filters,
        )

    async def patch(self, user_id: str, memory_id: UUID, request: PatchMemory) -> Memory:
        user_id = _validate_user_id(user_id)
        current = await self.store.get(user_id, memory_id)
        if current is None:
            raise MemoryNotFound()

        changes = request.model_dump(exclude_unset=True)
        changes["updated_at"] = self.clock()
        updated = current.model_copy(update=changes)
        vector: list[float] | None = None
        if updated.text != current.text:
            vectors = await self.embeddings.embed_documents([updated.text])
            if len(vectors) != 1:
                raise EmbeddingResultInvalid()
            vector = _validate_vector(vectors[0], self.embeddings.dimensions)

        result = await self.store.update(user_id, memory_id, updated, vector)
        if result is None:
            raise MemoryNotFound()
        return result

    async def delete(self, user_id: str, memory_id: UUID) -> None:
        if not await self.store.delete(_validate_user_id(user_id), memory_id):
            raise MemoryNotFound()


def _validate_user_id(user_id: str) -> str:
    if not isinstance(user_id, str) or not user_id or user_id != user_id.strip() or len(user_id) > 128:
        raise ValueError("user_id must contain 1 to 128 characters without surrounding whitespace")
    return user_id


def _validate_vector(vector: Sequence[float], dimensions: int) -> list[float]:
    values = list(vector)
    if len(values) != dimensions or not all(
        isinstance(value, Real)
        and not isinstance(value, bool)
        and math.isfinite(value)
        for value in values
    ):
        raise EmbeddingResultInvalid()
    return [float(value) for value in values]
