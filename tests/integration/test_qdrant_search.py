import math
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest
from qdrant_client.http import models

from app.memory.filters import MemoryFilters
from app.memory.models import Memory


def _memory(
    *,
    user_id: str = "user_A",
    text: str,
    memory_type: str | None = None,
    source: str | None = None,
    metadata: dict | None = None,
) -> Memory:
    now = datetime(2026, 8, 27, tzinfo=timezone.utc)
    return Memory(
        memory_id=uuid4(),
        user_id=user_id,
        text=text,
        memory_type=memory_type,
        source=source,
        metadata=metadata or {},
        created_at=now,
        updated_at=now,
    )


def _qdrant_user_filter(user_id: str) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="user_id", match=models.MatchValue(value=user_id)
            )
        ]
    )


@pytest.mark.integration
@pytest.mark.anyio
async def test_search_ranks_known_vectors_and_preserves_raw_qdrant_scores(
    qdrant_store, qdrant_client
) -> None:
    first = _memory(text="first")
    second = _memory(text="second")
    await qdrant_store.create(first, [1.0, 0.0])
    await qdrant_store.create(second, [0.8, 0.6])
    raw = (
        await qdrant_client.query_points(
            collection_name=qdrant_store.collection_name,
            query=[1.0, 0.0],
            query_filter=_qdrant_user_filter("user_A"),
            limit=2,
            with_payload=True,
            with_vectors=False,
        )
    ).points

    results = await qdrant_store.search(
        "user_A",
        [1.0, 0.0],
        top_k=2,
        score_threshold=None,
        filters=None,
    )

    assert [item.memory.memory_id for item in results] == [
        UUID(str(point.id)) for point in raw
    ]
    assert [item.similarity_score for item in results] == [point.score for point in raw]


@pytest.mark.integration
@pytest.mark.anyio
async def test_search_applies_threshold_top_k_and_tenant_filter_in_qdrant(qdrant_store) -> None:
    await qdrant_store.create(_memory(text="strong"), [1.0, 0.0])
    await qdrant_store.create(_memory(text="weak"), [0.5, math.sqrt(0.75)])
    await qdrant_store.create(
        _memory(user_id="user_B", text="other"), [1.0, 0.0]
    )

    results = await qdrant_store.search(
        "user_A", [1.0, 0.0], top_k=1, score_threshold=0.75, filters=None
    )

    assert [result.memory.text for result in results] == ["strong"]
    assert all(result.memory.user_id == "user_A" for result in results)
    assert all(result.similarity_score >= 0.75 for result in results)


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize(
    ("filters", "matching"),
    [
        (MemoryFilters(memory_type="preference"), "all filters"),
        (MemoryFilters(source="manual"), "all filters"),
        (MemoryFilters(metadata={"topic": "code"}), "all filters"),
        (MemoryFilters(metadata={"priority": 2}), "all filters"),
        (MemoryFilters(metadata={"active": True}), "all filters"),
    ],
)
async def test_search_applies_each_exact_filter(qdrant_store, filters, matching) -> None:
    await qdrant_store.create(
        _memory(
            text=matching,
            memory_type="preference",
            source="manual",
            metadata={"topic": "code", "priority": 2, "active": True},
        ),
        [1.0, 0.0],
    )
    await qdrant_store.create(
        _memory(
            text="nonmatching",
            memory_type="fact",
            source="import",
            metadata={"topic": "travel", "priority": 3, "active": False},
        ),
        [1.0, 0.0],
    )

    results = await qdrant_store.search(
        "user_A", [1.0, 0.0], top_k=10, score_threshold=None, filters=filters
    )

    assert [result.memory.text for result in results] == [matching]
