from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from uuid import UUID

from app.memory.filters import DependencyReadiness, MemoryFilters, MemoryPage
from app.memory.models import Memory, ScoredMemory


class FakeMemoryStore:
    def __init__(self, *, get_result: Memory | None = None, search_results: list[ScoredMemory] | None = None) -> None:
        self.get_result = get_result
        self.search_results = search_results or []
        self.events: list[tuple[object, ...]] = []
        self.create_calls: list[SimpleNamespace] = []
        self.update_calls: list[SimpleNamespace] = []
        self.delete_calls: list[SimpleNamespace] = []
        self.search_calls: list[SimpleNamespace] = []

    @property
    def update_call(self) -> SimpleNamespace:
        return self.update_calls[-1]

    @property
    def search_call(self) -> SimpleNamespace:
        return self.search_calls[-1]

    async def initialize(self) -> None:
        self.events.append(("initialize",))

    async def readiness(self) -> DependencyReadiness:
        return DependencyReadiness(status="ready")

    async def create(self, memory: Memory, vector: Sequence[float]) -> Memory:
        call = SimpleNamespace(memory=memory, vector=list(vector))
        self.create_calls.append(call)
        return memory

    async def get(self, user_id: str, memory_id: UUID) -> Memory | None:
        self.events.append(("get", user_id, memory_id))
        return self.get_result

    async def list(self, user_id: str, *, limit: int, cursor: str | None, filters: MemoryFilters | None) -> MemoryPage:
        return MemoryPage(items=[])

    async def search(self, user_id: str, query_vector: Sequence[float], *, top_k: int, score_threshold: float | None, filters: MemoryFilters | None) -> list[ScoredMemory]:
        call = SimpleNamespace(user_id=user_id, query_vector=list(query_vector), top_k=top_k, score_threshold=score_threshold, filters=filters)
        self.search_calls.append(call)
        return self.search_results

    async def update(self, user_id: str, memory_id: UUID, memory: Memory, vector: Sequence[float] | None) -> Memory | None:
        call = SimpleNamespace(user_id=user_id, memory_id=memory_id, memory=memory, vector=None if vector is None else list(vector))
        self.update_calls.append(call)
        return memory

    async def delete(self, user_id: str, memory_id: UUID) -> bool:
        self.delete_calls.append(SimpleNamespace(user_id=user_id, memory_id=memory_id))
        return self.get_result is not None
