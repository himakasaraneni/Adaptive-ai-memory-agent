"""User-supplied exact-match memory filters."""

from typing import Annotated, Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from app.memory.models import validate_metadata

MetadataFilterScalar: TypeAlias = str | int | bool


class MemoryFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_type: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)] | None = None
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | None = None
    metadata: dict[str, MetadataFilterScalar] = Field(default_factory=dict)

    @field_validator("metadata", mode="before")
    @classmethod
    def validate_exact_metadata(cls, value: Any) -> dict[str, MetadataFilterScalar]:
        return validate_metadata(value, filter_values=True)  # type: ignore[return-value]


class MemoryPage(BaseModel):
    items: list["Memory"]
    next_cursor: str | None = None


class DependencyReadiness(BaseModel):
    status: Literal["ready", "unavailable", "misconfigured"]


from app.memory.models import Memory  # noqa: E402
