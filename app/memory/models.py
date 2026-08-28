"""Domain models for stored and scored memories."""

import math
from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Any, TypeAlias
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

JsonScalar: TypeAlias = str | int | float | bool | None


class MemoryStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"


def validate_metadata(value: Any, *, filter_values: bool = False) -> dict[str, JsonScalar]:
    if not isinstance(value, dict) or len(value) > 20:
        raise ValueError("metadata must be an object with at most 20 entries")
    validated: dict[str, JsonScalar] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not 1 <= len(key) <= 64 or not key.strip():
            raise ValueError("metadata keys must contain 1 to 64 characters")
        allowed = (str, int, bool) if filter_values else (str, int, float, bool, type(None))
        if not isinstance(item, allowed) or filter_values and isinstance(item, float):
            raise ValueError("metadata values must be supported JSON scalars")
        if isinstance(item, str) and len(item) > 512:
            raise ValueError("metadata string values may contain at most 512 characters")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("metadata floats must be finite")
        validated[key] = item
    return validated


class Memory(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_id: UUID
    user_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]
    memory_type: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)] | None = None
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | None = None
    metadata: dict[str, JsonScalar] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    memory_status: MemoryStatus = MemoryStatus.ACTIVE
    supersedes: UUID | None = None
    superseded_by: UUID | None = None
    superseded_at: datetime | None = None

    @field_validator("metadata", mode="before")
    @classmethod
    def validate_flat_metadata(cls, value: Any) -> dict[str, JsonScalar]:
        return validate_metadata(value)

    @field_validator("created_at", "updated_at")
    @classmethod
    def normalize_utc_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        return value.astimezone(timezone.utc)

    @field_validator("superseded_at")
    @classmethod
    def normalize_optional_timestamp(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        return cls.normalize_utc_timestamp(value)

    @model_validator(mode="after")
    def validate_lifecycle(self) -> "Memory":
        if self.memory_status is MemoryStatus.ACTIVE:
            if self.superseded_by is not None or self.superseded_at is not None:
                raise ValueError("active memory cannot have superseded fields")
        elif self.superseded_by is None or self.superseded_at is None:
            raise ValueError("superseded memory requires superseded_by and superseded_at")
        return self


class ScoredMemory(BaseModel):
    memory: Memory
    similarity_score: float
