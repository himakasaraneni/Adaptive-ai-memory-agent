"""Deterministic, pre-provider safety and candidate-worthiness policy."""

import re
from dataclasses import dataclass

from app.memory.lifecycle import MemoryCandidate, MemoryCandidateType

_CREDENTIAL = re.compile(
    r"(?is)(?:\b(?:my\s+)?(?:password|api[ _-]?key|access[ _-]?token|bearer[ _-]?token|client[ _-]?secret|secret[ _-]?key|private[ _-]?key)\b\s*(?:is|=|:)\s*\S+|-----BEGIN\s+PRIVATE\s+KEY-----)"
)


@dataclass(frozen=True)
class MessageInspection:
    sensitive: bool


@dataclass(frozen=True)
class CandidatePolicyDecision:
    accepted: bool
    code: str


class MemoryPolicy:
    def inspect_message(self, message: str) -> MessageInspection:
        return MessageInspection(sensitive=bool(_CREDENTIAL.search(message)))

    def evaluate_candidate(self, candidate: MemoryCandidate) -> CandidatePolicyDecision:
        text = candidate.text.casefold()
        transient = candidate.memory_type is MemoryCandidateType.OTHER and any(
            token in text for token in (" now", "today", "this time", "do this", "current request")
        )
        return CandidatePolicyDecision(accepted=not transient, code="accepted" if not transient else "transient")
