"""FastAPI dependency accessors and production dependency composition."""

from typing import Annotated

from fastapi import Depends, Request
from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.embeddings.fastembed import FastEmbedEmbeddingProvider
from app.memory.qdrant import QdrantMemoryStore
from app.memory.store import MemoryStore
from app.services.memory import MemoryService


def build_dependencies(settings: Settings):
    client = AsyncQdrantClient(
        url=str(settings.qdrant_url), timeout=settings.qdrant_timeout_seconds
    )
    embeddings = FastEmbedEmbeddingProvider(
        model_name=settings.embedding_model,
        cache_dir=settings.embedding_cache_path,
        dimensions=settings.embedding_dimensions,
    )
    store = QdrantMemoryStore(
        client,
        settings.qdrant_collection,
        dimensions=settings.embedding_dimensions,
        embedding_model=settings.embedding_model,
    )
    service = MemoryService(embeddings=embeddings, store=store)
    return client, store, service


def get_memory_service(request: Request) -> MemoryService:
    return request.app.state.memory_service


def get_memory_store(request: Request) -> MemoryStore:
    return request.app.state.memory_store


MemoryServiceDep = Annotated[MemoryService, Depends(get_memory_service)]
MemoryStoreDep = Annotated[MemoryStore, Depends(get_memory_store)]
