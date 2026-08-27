import os
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from qdrant_client import AsyncQdrantClient

from app.agents.chat import ChatAgent
from app.agents.context import ContextBuilder
from app.core.config import Settings
from app.embeddings.fastembed import FastEmbedEmbeddingProvider
from app.main import create_app
from app.memory.qdrant import QdrantMemoryStore
from app.services.memory import MemoryService
from tests.fakes.llm import DeterministicLLMProvider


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


@pytest.fixture(scope="session")
def real_embeddings() -> FastEmbedEmbeddingProvider:
    cache_dir = Path.cwd() / ".fastembed-cache"
    return FastEmbedEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=str(cache_dir),
        dimensions=384,
    )


@pytest.fixture
async def real_chat_api(qdrant_client, real_embeddings):
    collection = f"test_chat_{uuid4().hex}"
    store = QdrantMemoryStore(qdrant_client, collection, dimensions=384)
    await store.initialize()
    service = MemoryService(embeddings=real_embeddings, store=store)
    llm = DeterministicLLMProvider(answer="Based on your memory, you prefer Python.")
    agent = ChatAgent(
        memory_service=service,
        context_builder=ContextBuilder(max_chars=8000),
        llm=llm,
    )
    settings = Settings(environment="test", _env_file=None)
    application = create_app(
        settings,
        memory_service=service,
        memory_store=store,
        chat_agent=agent,
    )
    user_a = f"chat_A_{uuid4().hex}"
    user_b = f"chat_B_{uuid4().hex}"
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application), base_url="http://test"
    ) as client:
        yield SimpleNamespace(
            client=client,
            llm=llm,
            memory_service=service,
            user_a=user_a,
            user_b=user_b,
        )
    await qdrant_client.delete_collection(collection)
