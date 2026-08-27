from math import nan

import pytest
from pydantic import ValidationError

from app.memory.filters import MemoryFilters


def test_filters_accept_exact_scalar_metadata() -> None:
    filters = MemoryFilters(
        memory_type="preference",
        source="chat",
        metadata={"language": "Python", "priority": 2, "active": True},
    )

    assert filters.metadata == {"language": "Python", "priority": 2, "active": True}


@pytest.mark.parametrize("value", [1.5, None, nan, {"nested": True}, ["x"]])
def test_filters_reject_unsupported_metadata_values(value: object) -> None:
    with pytest.raises(ValidationError):
        MemoryFilters(metadata={"confidence": value})
