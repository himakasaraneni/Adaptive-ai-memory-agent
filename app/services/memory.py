"""Application use cases for user-scoped memory operations."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from numbers import Real
from typing import Annotated, Any
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from app.core.errors import EmbeddingResultInvalid, MemoryLifecyclePartialFailure, MemoryNotFound, MemoryStoreMisconfigured
from app.memory.lifecycle import MemoryAction, MemoryActionType
from app.embeddings.base import EmbeddingProvider
from app.memory.filters import MemoryFilters, MemoryPage
from app.memory.models import JsonScalar, Memory, MemoryStatus, ScoredMemory, validate_metadata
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
        return await self.create_lifecycle(user_id, request)

    async def create_lifecycle(self, user_id: str, request: CreateMemory, *, supersedes: UUID | None = None) -> Memory:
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
            supersedes=supersedes,
        )
        vectors = await self.embeddings.embed_documents([memory.text])
        if len(vectors) != 1:
            raise EmbeddingResultInvalid()
        vector = _validate_vector(vectors[0], self.embeddings.dimensions)
        return await self.store.create(memory, vector)

    async def supersede(self, user_id: str, old_memory_id: UUID, request: CreateMemory) -> tuple[Memory, Memory]:
        user_id = _validate_user_id(user_id)
        old = await self.store.get(user_id, old_memory_id)
        if old is None or old.memory_status is not MemoryStatus.ACTIVE:
            raise MemoryNotFound()
        new = await self.create_lifecycle(user_id, request, supersedes=old_memory_id)
        verified_new = await self.store.get(user_id, new.memory_id)
        if verified_new is None or verified_new.supersedes != old_memory_id:
            raise MemoryStoreMisconfigured()
        now = self.clock()
        updated_old = old.model_copy(update={"memory_status": MemoryStatus.SUPERSEDED, "superseded_by": new.memory_id, "superseded_at": now, "updated_at": now})
        partial_action = MemoryAction(action=MemoryActionType.CREATE, candidate=new.text, created_memory_id=new.memory_id, matched_memory_id=old_memory_id)
        try:
            result = await self.store.update(user_id, old_memory_id, updated_old, None)
            if result is None:
                raise MemoryNotFound()
            verified_old = await self.store.get(user_id, old_memory_id)
            verified_new = await self.store.get(user_id, new.memory_id)
            if verified_old is None or verified_new is None or verified_old.memory_status is not MemoryStatus.SUPERSEDED or verified_old.superseded_by != new.memory_id or verified_new.supersedes != old_memory_id:
                raise MemoryStoreMisconfigured()
            return verified_old, verified_new
        except Exception as exc:
            raise MemoryLifecyclePartialFailure(exc, actions=[partial_action]) from exc

    async def history(self, user_id: str, memory_id: UUID, *, max_items: int = 100) -> list[Memory]:
        user_id = _validate_user_id(user_id)
        root = await self.store.get(user_id, memory_id)
        if root is None:
            raise MemoryNotFound()
        seen: set[UUID] = set()
        current = root
        while current.supersedes is not None:
            if current.memory_id in seen or len(seen) >= max_items:
                raise ValueError("invalid lifecycle chain")
            seen.add(current.memory_id)
            prior = await self.store.get(user_id, current.supersedes)
            if prior is None:
                raise MemoryNotFound()
            if prior.superseded_by != current.memory_id:
                raise MemoryStoreMisconfigured()
            current = prior
        chain: list[Memory] = []
        while current is not None and len(chain) < max_items:
            if current.memory_id in {item.memory_id for item in chain}:
                raise ValueError("invalid lifecycle chain")
            chain.append(current)
            if current.superseded_by is None:
                break
            next_memory = await self.store.get(user_id, current.superseded_by)
            if next_memory is None:
                raise MemoryNotFound()
            if next_memory.supersedes != current.memory_id:
                raise MemoryStoreMisconfigured()
            current = next_memory
        if current.superseded_by is not None:
            raise MemoryStoreMisconfigured()
        if root.memory_id not in {item.memory_id for item in chain}:
            raise MemoryStoreMisconfigured()
        return chain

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
