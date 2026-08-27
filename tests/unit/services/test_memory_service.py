import math
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest

from app.core.errors import EmbeddingResultInvalid, MemoryNotFound
from app.memory.models import Memory, ScoredMemory
from app.services.memory import CreateMemory, MemoryService, PatchMemory, SearchMemory
from tests.fakes.embeddings import DeterministicEmbeddingProvider
from tests.fakes.memory_store import FakeMemoryStore

MEMORY_ID = uuid4()
NOW = datetime(2026, 8, 27, 4, 0, tzinfo=timezone.utc)


def fixed_clock() -> datetime:
    return NOW


def _memory(**changes: object) -> Memory:
    values = {
        "memory_id": MEMORY_ID,
        "user_id": "user_A",
        "text": "Uses Python",
        "metadata": {},
        "created_at": NOW,
        "updated_at": NOW,
    }
    values.update(changes)
    return Memory(**values)


def _service_with(store: FakeMemoryStore, vectors: dict[str, list[float]], dimensions: int = 2):
    embeddings = DeterministicEmbeddingProvider(vectors, dimensions)
    return MemoryService(embeddings=embeddings, store=store, clock=fixed_clock), embeddings


@pytest.mark.anyio
async def test_create_uses_document_embedding_and_server_uuid_without_lookup() -> None:
    store = FakeMemoryStore()
    service, embeddings = _service_with(store, {"Uses Python": [1.0, 0.0]})

    created = await service.create("user_A", CreateMemory(text="Uses Python"))

    assert created.user_id == "user_A"
    assert isinstance(created.memory_id, UUID)
    assert embeddings.document_inputs == [["Uses Python"]]
    assert store.create_calls[0].vector == [1.0, 0.0]
    assert not any(event[0] == "get" for event in store.events)


@pytest.mark.anyio
@pytest.mark.parametrize("vector", [[1.0], [1.0, math.nan], [1.0, math.inf], [True, 0.0]])
async def test_create_rejects_invalid_provider_vector(vector: list[float]) -> None:
    service, _ = _service_with(FakeMemoryStore(), {"Uses Python": vector})

    with pytest.raises(EmbeddingResultInvalid):
        await service.create("user_A", CreateMemory(text="Uses Python"))


@pytest.mark.anyio
async def test_search_uses_query_embedding_and_preserves_store_scores() -> None:
    raw_score = 0.823716402053833
    store = FakeMemoryStore(search_results=[ScoredMemory(memory=_memory(), similarity_score=raw_score)])
    service, embeddings = _service_with(store, {"preferred language": [1.0, 0.0]})

    results = await service.search(
        "user_A",
        SearchMemory(query="preferred language", top_k=3, score_threshold=0.75),
    )

    assert embeddings.query_inputs == ["preferred language"]
    assert store.search_call.user_id == "user_A"
    assert store.search_call.top_k == 3
    assert store.search_call.score_threshold == 0.75
    assert results[0].similarity_score == raw_score


@pytest.mark.anyio
async def test_text_patch_owner_lookup_precedes_reembedding_and_store_update() -> None:
    store = FakeMemoryStore(get_result=_memory(text="Uses Java"))
    service, embeddings = _service_with(store, {"Uses Python": [1.0, 0.0]})

    updated = await service.patch("user_A", MEMORY_ID, PatchMemory(text="Uses Python"))

    assert store.events[0] == ("get", "user_A", MEMORY_ID)
    assert embeddings.document_inputs == [["Uses Python"]]
    assert store.update_call.user_id == "user_A"
    assert store.update_call.memory_id == MEMORY_ID
    assert store.update_call.vector == [1.0, 0.0]
    assert updated.text == "Uses Python"


@pytest.mark.anyio
async def test_missing_owner_patch_performs_no_embedding_or_write() -> None:
    store = FakeMemoryStore(get_result=None)
    service, embeddings = _service_with(store, {})

    with pytest.raises(MemoryNotFound):
        await service.patch("user_A", MEMORY_ID, PatchMemory(text="Uses Python"))

    assert embeddings.document_inputs == []
    assert store.update_calls == []


@pytest.mark.anyio
async def test_metadata_patch_does_not_reembed_and_supplies_no_vector() -> None:
    store = FakeMemoryStore(get_result=_memory())
    service, embeddings = _service_with(store, {})

    updated = await service.patch("user_A", MEMORY_ID, PatchMemory(metadata={"topic": "code"}))

    assert embeddings.document_inputs == []
    assert store.update_call.vector is None
    assert updated.metadata == {"topic": "code"}


@pytest.mark.anyio
async def test_get_and_delete_hide_missing_or_other_owner() -> None:
    service, _ = _service_with(FakeMemoryStore(get_result=None), {})

    with pytest.raises(MemoryNotFound):
        await service.get("user_B", MEMORY_ID)
    with pytest.raises(MemoryNotFound):
        await service.delete("user_B", MEMORY_ID)
