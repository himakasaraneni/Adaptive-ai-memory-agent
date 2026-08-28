from uuid import uuid4

import pytest
from qdrant_client.http import models

from app.core.errors import MemoryStoreMisconfigured
from app.memory.qdrant import QdrantMemoryStore


@pytest.mark.integration
@pytest.mark.anyio
async def test_initialize_creates_cosine_collection_metadata_and_indexes(
    qdrant_store, qdrant_client
) -> None:
    info = await qdrant_client.get_collection(qdrant_store.collection_name)

    assert info.config.params.vectors.size == 2
    assert info.config.params.vectors.distance == models.Distance.COSINE
    assert info.config.metadata == {
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "embedding_dimensions": 2,
        "distance": "Cosine",
        "schema_version": 2,
    }
    assert {"user_id", "memory_type", "source", "memory_status"} <= set(info.payload_schema)
    assert info.payload_schema["user_id"].params.is_tenant is True


@pytest.mark.integration
@pytest.mark.anyio
async def test_initialize_rejects_dimension_mismatch(qdrant_client) -> None:
    collection = f"test_bad_{uuid4().hex}"
    await qdrant_client.create_collection(
        collection_name=collection,
        vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE),
    )
    store = QdrantMemoryStore(qdrant_client, collection, dimensions=2)

    try:
        with pytest.raises(MemoryStoreMisconfigured):
            await store.initialize()
    finally:
        await qdrant_client.delete_collection(collection)


@pytest.mark.integration
@pytest.mark.anyio
async def test_readiness_reports_ready_for_valid_collection(qdrant_store) -> None:
    readiness = await qdrant_store.readiness()

    assert readiness.status == "ready"
