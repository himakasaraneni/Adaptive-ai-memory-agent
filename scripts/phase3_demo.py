"""Run a credential-free Phase 3 demo with real FastEmbed/Qdrant retrieval."""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import httpx
from qdrant_client import AsyncQdrantClient

from app.agents.chat import ChatAgent
from app.agents.context import ContextBuilder
from app.core.config import Settings
from app.embeddings.fastembed import FastEmbedEmbeddingProvider
from app.main import create_app
from app.memory.qdrant import QdrantMemoryStore
from app.services.memory import MemoryService


class DemoLLM:
    """Deterministic generation for a repeatable, credential-free retrieval demo."""

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        if "No relevant stored memories were found" in user_prompt:
            return "I do not have a relevant stored memory for this user."
        return "Based on the retrieved memory, you prefer Python."


async def main() -> None:
    qdrant = AsyncQdrantClient(url="http://127.0.0.1:6333", timeout=10)
    collection = f"phase3_demo_{uuid4().hex}"
    store = QdrantMemoryStore(qdrant, collection, dimensions=384)
    await store.initialize()
    try:
        embeddings = FastEmbedEmbeddingProvider(
            model_name="BAAI/bge-small-en-v1.5",
            cache_dir=str(Path.cwd() / ".fastembed-cache"),
            dimensions=384,
        )
        memory_service = MemoryService(embeddings=embeddings, store=store)
        chat_agent = ChatAgent(
            memory_service=memory_service,
            context_builder=ContextBuilder(max_chars=8000),
            llm=DemoLLM(),
        )
        application = create_app(
            Settings(environment="demo", log_level="WARNING", _env_file=None),
            memory_service=memory_service,
            memory_store=store,
            chat_agent=chat_agent,
        )
        suffix = uuid4().hex
        user_a = f"demo_A_{suffix}"
        user_b = f"demo_B_{suffix}"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=application), base_url="http://demo"
        ) as client:
            created = []
            for user_id, text in (
                (user_a, "My preferred programming language is Python."),
                (user_a, "I enjoy building evaluated AI systems."),
                (user_b, "My preferred programming language is Java."),
            ):
                response = await client.post(
                    f"/users/{user_id}/memories", json={"text": text}
                )
                response.raise_for_status()
                created.append(response.json())

            chat = await client.post(
                f"/users/{user_a}/chat",
                json={
                    "message": "What programming language do I prefer?",
                    "top_k": 5,
                    "score_threshold": -1.0,
                },
            )
            chat.raise_for_status()
            empty = await client.post(
                f"/users/demo_empty_{suffix}/chat",
                json={"message": "What do you know about me?", "score_threshold": -1.0},
            )
            empty.raise_for_status()

        print(
            json.dumps(
                {
                    "generation_provider": "deterministic demo provider",
                    "retrieval_provider": "FastEmbed BAAI/bge-small-en-v1.5 + Qdrant cosine",
                    "created": created,
                    "user_a_chat": {"status_code": chat.status_code, **chat.json()},
                    "zero_memory_chat": {"status_code": empty.status_code, **empty.json()},
                },
                indent=2,
            )
        )
    finally:
        await qdrant.delete_collection(collection)
        await qdrant.close()


if __name__ == "__main__":
    asyncio.run(main())
