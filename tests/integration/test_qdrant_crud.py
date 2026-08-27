from datetime import datetime, timezone
from uuid import uuid4

import pytest
from qdrant_client.http import models

from app.memory.models import Memory


def _memory(*, user_id: str = "user_A", text: str = "Uses Python", metadata=None) -> Memory:
    now = datetime(2026, 8, 27, tzinfo=timezone.utc)
    return Memory(
        memory_id=uuid4(),
        user_id=user_id,
        text=text,
        memory_type="preference",
        source="manual",
        metadata=metadata or {},
        created_at=now,
        updated_at=now,
    )


async def _record(qdrant_store, memory_id):
    records = await qdrant_store.client.retrieve(
        collection_name=qdrant_store.collection_name,
        ids=[memory_id],
        with_payload=True,
        with_vectors=True,
    )
    return records[0]


async def _ranking(qdrant_store, vector):
    response = await qdrant_store.client.query_points(
        collection_name=qdrant_store.collection_name,
        query=vector,
        query_filter=models.Filter(
            must=[models.FieldCondition(key="user_id", match=models.MatchValue(value="user_A"))]
        ),
        limit=10,
        with_payload=True,
    )
    return [(str(point.id), point.score) for point in response.points]


@pytest.mark.integration
@pytest.mark.anyio
async def test_other_user_cannot_get_update_or_delete_memory(qdrant_store) -> None:
    memory = _memory(user_id="user_B")
    await qdrant_store.create(memory, [1.0, 0.0])

    assert await qdrant_store.get("user_A", memory.memory_id) is None
    assert await qdrant_store.update(
        "user_A",
        memory.memory_id,
        memory.model_copy(update={"text": "changed"}),
        [0.0, 1.0],
    ) is None
    assert await qdrant_store.delete("user_A", memory.memory_id) is False
    unchanged = await qdrant_store.get("user_B", memory.memory_id)
    assert unchanged is not None
    assert unchanged.text == memory.text


@pytest.mark.integration
@pytest.mark.anyio
async def test_update_rechecks_owner_immediately_before_mutation(qdrant_store) -> None:
    memory = _memory(user_id="user_A")
    await qdrant_store.create(memory, [1.0, 0.0])
    await qdrant_store.client.set_payload(
        collection_name=qdrant_store.collection_name,
        payload={"user_id": "user_B"},
        points=[memory.memory_id],
        wait=True,
    )

    result = await qdrant_store.update(
        "user_A",
        memory.memory_id,
        memory.model_copy(update={"text": "changed"}),
        [0.0, 1.0],
    )

    assert result is None


@pytest.mark.integration
@pytest.mark.anyio
async def test_list_cursor_never_crosses_user_scope(qdrant_store) -> None:
    await qdrant_store.create(_memory(user_id="user_A", text="one"), [1.0, 0.0])
    await qdrant_store.create(_memory(user_id="user_A", text="two"), [0.0, 1.0])
    await qdrant_store.create(_memory(user_id="user_B", text="hidden"), [1.0, 0.0])

    first = await qdrant_store.list("user_A", limit=1, cursor=None, filters=None)
    second = await qdrant_store.list(
        "user_A", limit=1, cursor=first.next_cursor, filters=None
    )

    assert {item.text for item in first.items + second.items} == {"one", "two"}
    assert all(item.user_id == "user_A" for item in first.items + second.items)


@pytest.mark.integration
@pytest.mark.anyio
async def test_metadata_only_patch_preserves_vector_and_ranking_but_changes_payload(qdrant_store) -> None:
    target = _memory(text="target")
    competitor = _memory(text="competitor")
    await qdrant_store.create(target, [1.0, 0.0])
    await qdrant_store.create(competitor, [0.0, 1.0])
    before_record = await _record(qdrant_store, target.memory_id)
    before_ranking = await _ranking(qdrant_store, [1.0, 0.0])
    changed = target.model_copy(update={"metadata": {"topic": "code"}})

    result = await qdrant_store.update("user_A", target.memory_id, changed, None)

    after_record = await _record(qdrant_store, target.memory_id)
    after_ranking = await _ranking(qdrant_store, [1.0, 0.0])
    assert result == changed
    assert after_record.vector == before_record.vector
    assert after_ranking == before_ranking
    assert after_record.payload["metadata"] == {"topic": "code"}


@pytest.mark.integration
@pytest.mark.anyio
async def test_text_patch_changes_vector_and_can_change_ranking(qdrant_store) -> None:
    target = _memory(text="old target")
    competitor = _memory(text="competitor")
    await qdrant_store.create(target, [1.0, 0.0])
    await qdrant_store.create(competitor, [0.8, 0.2])
    before = await _ranking(qdrant_store, [1.0, 0.0])
    changed = target.model_copy(update={"text": "new target"})

    await qdrant_store.update("user_A", target.memory_id, changed, [0.0, 1.0])

    after = await _ranking(qdrant_store, [1.0, 0.0])
    record = await _record(qdrant_store, target.memory_id)
    assert before[0][0] == str(target.memory_id)
    assert after[0][0] == str(competitor.memory_id)
    assert record.vector == [0.0, 1.0]
    assert record.payload["text"] == "new target"


@pytest.mark.integration
@pytest.mark.anyio
@pytest.mark.parametrize("vector", [None, [0.0, 1.0]])
async def test_other_user_patch_changes_neither_payload_nor_vector(qdrant_store, vector) -> None:
    memory = _memory(user_id="user_B", metadata={"topic": "private"})
    await qdrant_store.create(memory, [1.0, 0.0])
    before = await _record(qdrant_store, memory.memory_id)
    changed = memory.model_copy(update={"text": "stolen", "metadata": {"topic": "changed"}})

    result = await qdrant_store.update("user_A", memory.memory_id, changed, vector)

    after = await _record(qdrant_store, memory.memory_id)
    assert result is None
    assert after.payload == before.payload
    assert after.vector == before.vector


@pytest.mark.integration
@pytest.mark.anyio
async def test_owned_delete_removes_memory(qdrant_store) -> None:
    memory = _memory()
    await qdrant_store.create(memory, [1.0, 0.0])

    assert await qdrant_store.delete("user_A", memory.memory_id) is True
    assert await qdrant_store.get("user_A", memory.memory_id) is None
