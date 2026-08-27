import os
from collections.abc import AsyncIterator
from uuid import uuid4

import pytest
from qdrant_client import AsyncQdrantClient

from app.memory.qdrant import QdrantMemoryStore


@pytest.fixture
async def qdrant_client() -> AsyncIterator[AsyncQdrantClient]:
    client = AsyncQdrantClient(url="http://127.0.0.1:6333", timeout=5.0)
    try:
        await client.get_collections()
    except Exception as exc:
        await client.close()
        if os.getenv("AAMA_REQUIRE_QDRANT_TESTS") == "1":
            pytest.fail(f"Required Qdrant service unavailable: {type(exc).__name__}")
        pytest.skip(f"Qdrant integration service unavailable: {type(exc).__name__}")
    yield client
    await client.close()


@pytest.fixture
async def qdrant_store(qdrant_client: AsyncQdrantClient) -> AsyncIterator[QdrantMemoryStore]:
    collection = f"test_memories_{uuid4().hex}"
    store = QdrantMemoryStore(qdrant_client, collection, dimensions=2)
    await store.initialize()
    yield store
    await qdrant_client.delete_collection(collection)
