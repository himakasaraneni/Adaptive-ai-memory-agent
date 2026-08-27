from datetime import datetime, timezone
from math import inf
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.memory.models import Memory, ScoredMemory


def _memory(**changes: object) -> Memory:
    values = {
        "memory_id": uuid4(),
        "user_id": "user_A",
        "text": "Uses Python",
        "metadata": {},
        "created_at": datetime(2026, 8, 27, tzinfo=timezone.utc),
        "updated_at": datetime(2026, 8, 27, tzinfo=timezone.utc),
    }
    values.update(changes)
    return Memory(**values)


@pytest.mark.parametrize("field", ["user_id", "text"])
def test_memory_rejects_blank_required_text(field: str) -> None:
    with pytest.raises(ValidationError):
        _memory(**{field: "   "})


def test_memory_rejects_nested_metadata_values() -> None:
    with pytest.raises(ValidationError):
        _memory(metadata={"nested": {"language": "Python"}})


def test_memory_rejects_non_finite_metadata_float() -> None:
    with pytest.raises(ValidationError):
        _memory(metadata={"confidence": inf})


def test_memory_rejects_naive_timestamp() -> None:
    with pytest.raises(ValidationError):
        _memory(created_at=datetime(2026, 8, 27))


def test_memory_normalizes_aware_timestamp_to_utc() -> None:
    memory = _memory(created_at="2026-08-27T05:30:00+05:30")

    assert memory.created_at == datetime(2026, 8, 27, tzinfo=timezone.utc)


def test_scored_memory_preserves_raw_score() -> None:
    score = 0.823716402053833

    result = ScoredMemory(memory=_memory(), similarity_score=score)

    assert result.similarity_score == score
