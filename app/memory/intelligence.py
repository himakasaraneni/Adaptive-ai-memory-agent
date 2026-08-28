"""Boundary for model-assisted memory proposals; it has no mutation capability."""

from collections.abc import Sequence
from typing import Protocol

from app.memory.lifecycle import MemoryCandidate, MemoryRelationshipDecision
from app.memory.models import ScoredMemory


class MemoryIntelligenceProvider(Protocol):
    async def extract_candidates(self, *, user_message: str) -> list[MemoryCandidate]: ...

    async def classify_relationship(
        self, *, candidate: MemoryCandidate, existing: Sequence[ScoredMemory]
    ) -> MemoryRelationshipDecision: ...

