"""FastAPI dependency accessors and production dependency composition."""

from typing import Annotated

from fastapi import Depends, Request
from qdrant_client import AsyncQdrantClient

from app.agents.chat import ChatAgent
from app.agents.context import ContextBuilder
from app.core.config import Settings
from app.core.errors import LLMConfigurationError
from app.embeddings.fastembed import FastEmbedEmbeddingProvider
from app.memory.qdrant import QdrantMemoryStore
from app.memory.store import MemoryStore
from app.llm.openai import OpenAIResponsesProvider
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
    chat_agent = build_chat_agent(settings, service)
    return client, store, service, chat_agent


def build_chat_agent(settings: Settings, service: MemoryService) -> ChatAgent:
    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value().strip():
        llm = _MissingLLMProvider()
    else:
        llm = OpenAIResponsesProvider(
            api_key=settings.llm_api_key.get_secret_value(),
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_output_tokens=settings.llm_max_output_tokens,
        )
    return ChatAgent(
        memory_service=service,
        context_builder=ContextBuilder(max_chars=settings.chat_context_max_chars),
        llm=llm,
    )


class _MissingLLMProvider:
    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        raise LLMConfigurationError()


def get_memory_service(request: Request) -> MemoryService:
    return request.app.state.memory_service


def get_memory_store(request: Request) -> MemoryStore:
    return request.app.state.memory_store


def get_chat_agent(request: Request) -> ChatAgent:
    return request.app.state.chat_agent


MemoryServiceDep = Annotated[MemoryService, Depends(get_memory_service)]
MemoryStoreDep = Annotated[MemoryStore, Depends(get_memory_store)]
ChatAgentDep = Annotated[ChatAgent, Depends(get_chat_agent)]
