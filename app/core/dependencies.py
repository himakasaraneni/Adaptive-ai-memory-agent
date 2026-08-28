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
from app.llm.memory_openai import OpenAIMemoryIntelligenceProvider
from app.memory.policy import MemoryPolicy
from app.services.memory import MemoryService
from app.services.memory_lifecycle import MemoryLifecycleService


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
        api_key = settings.llm_api_key.get_secret_value()
        llm = OpenAIResponsesProvider(
            api_key=api_key,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_output_tokens=settings.llm_max_output_tokens,
        )
    lifecycle = None
    if settings.memory_auto_write and settings.llm_api_key is not None and settings.llm_api_key.get_secret_value().strip():
        lifecycle = MemoryLifecycleService(
            provider=OpenAIMemoryIntelligenceProvider(
                api_key=settings.llm_api_key.get_secret_value(),
                model=settings.memory_intelligence_model,
                timeout_seconds=settings.memory_intelligence_timeout_seconds,
                max_output_tokens=settings.memory_intelligence_max_output_tokens,
                max_candidates=settings.memory_max_candidates,
            ),
            policy=MemoryPolicy(),
            memories=service,
            enabled=True,
            match_threshold=settings.memory_match_threshold,
            match_top_k=settings.memory_match_top_k,
        )
    return ChatAgent(
        memory_service=service,
        context_builder=ContextBuilder(max_chars=settings.chat_context_max_chars),
        llm=llm,
        lifecycle=lifecycle,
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
