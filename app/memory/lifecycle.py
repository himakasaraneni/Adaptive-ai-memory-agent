"""Typed contracts for automatic memory lifecycle processing."""

from enum import StrEnum
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


class MemoryCandidateType(StrEnum):
    PREFERENCE = "preference"
    PROFILE_FACT = "profile_fact"
    LONG_TERM_GOAL = "long_term_goal"
    PERSISTENT_CONSTRAINT = "persistent_constraint"
    SKILL_OR_EXPERTISE = "skill_or_expertise"
    PROJECT_CONTEXT = "project_context"
    OTHER = "other"


class MemoryCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=1000)]
    memory_type: MemoryCandidateType
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class MemoryCandidateBatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidates: list[MemoryCandidate]


class MemoryRelationship(StrEnum):
    DUPLICATE = "duplicate"
    SUPERSEDES = "supersedes"
    DISTINCT = "distinct"


class MemoryRelationshipDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    relationship: MemoryRelationship
    matched_memory_id: UUID | None = None
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]

    @model_validator(mode="after")
    def require_match_for_linked_relationship(self) -> "MemoryRelationshipDecision":
        if self.relationship is not MemoryRelationship.DISTINCT and self.matched_memory_id is None:
            raise ValueError("matched_memory_id is required")
        if self.relationship is MemoryRelationship.DISTINCT and self.matched_memory_id is not None:
            raise ValueError("distinct relationship cannot name a match")
        return self


class MemoryActionType(StrEnum):
    CREATE = "create"
    DUPLICATE = "duplicate"
    SUPERSEDE = "supersede"
    IGNORE = "ignore"
    IGNORE_SENSITIVE = "ignore_sensitive"


class MemoryAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: MemoryActionType
    candidate: str | None = None
    created_memory_id: UUID | None = None
    matched_memory_id: UUID | None = None
    superseded_memory_id: UUID | None = None
    similarity_score: float | None = None

    @model_validator(mode="after")
    def hide_sensitive_candidate(self) -> "MemoryAction":
        if self.action is MemoryActionType.IGNORE_SENSITIVE and self.candidate is not None:
            raise ValueError("sensitive actions cannot expose candidate text")
        return self


class MemoryProcessingStatus(StrEnum):
    COMPLETED = "completed"
    NO_CANDIDATES = "no_candidates"
    DEGRADED = "degraded"
    DISABLED = "disabled"


class MemoryProcessingResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: MemoryProcessingStatus
    actions: list[MemoryAction] = Field(default_factory=list)
    error_code: str | None = None
