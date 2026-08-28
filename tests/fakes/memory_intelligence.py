"""Deterministic memory-intelligence fake."""

from collections.abc import Sequence

from app.memory.lifecycle import MemoryCandidate, MemoryRelationshipDecision
from app.memory.models import ScoredMemory


class FakeMemoryIntelligenceProvider:
    def __init__(self, candidates: list[MemoryCandidate] | None = None, decisions: list[MemoryRelationshipDecision] | None = None, error: Exception | None = None) -> None:
        self.candidates = candidates or []
        self.decisions = decisions or []
        self.error = error
        self.extraction_calls: list[str] = []
        self.classification_calls: list[tuple[MemoryCandidate, Sequence[ScoredMemory]]] = []

    async def extract_candidates(self, *, user_message: str) -> list[MemoryCandidate]:
        self.extraction_calls.append(user_message)
        if self.error:
            raise self.error
        return list(self.candidates)

    async def classify_relationship(self, *, candidate: MemoryCandidate, existing: Sequence[ScoredMemory]) -> MemoryRelationshipDecision:
        self.classification_calls.append((candidate, existing))
        if self.error:
            raise self.error
        if not self.decisions:
            raise AssertionError("No fake relationship decision configured")
        return self.decisions.pop(0)
