"""Credential-free Phase 4 lifecycle demo using live Qdrant and deterministic providers."""

import asyncio
from uuid import uuid4

from qdrant_client import AsyncQdrantClient

from app.agents.chat import ChatAgent
from app.agents.context import ContextBuilder
from app.memory.lifecycle import MemoryCandidate, MemoryRelationshipDecision
from app.memory.policy import MemoryPolicy
from app.memory.qdrant import QdrantMemoryStore
from app.services.memory import MemoryService
from app.services.memory_lifecycle import MemoryLifecycleService
from tests.fakes.embeddings import DeterministicEmbeddingProvider
from tests.fakes.llm import DeterministicLLMProvider
from tests.fakes.memory_intelligence import FakeMemoryIntelligenceProvider


async def main() -> None:
    collection = f"phase4_demo_{uuid4().hex}"
    client = AsyncQdrantClient(url="http://127.0.0.1:6333")
    store = QdrantMemoryStore(client, collection, dimensions=2)
    await store.initialize()
    embeddings = DeterministicEmbeddingProvider({"I use Java":[1,0], "Uses Java":[1,0], "What language do I use?":[1,0], "I use Python now":[1,0], "Uses Python":[1,0], "password = demo-secret":[0,1]}, 2)
    memories = MemoryService(embeddings=embeddings, store=store)
    intelligence = FakeMemoryIntelligenceProvider([MemoryCandidate(text="Uses Java", memory_type="skill_or_expertise", reason="durable user fact")])
    lifecycle = MemoryLifecycleService(provider=intelligence, policy=MemoryPolicy(), memories=memories, enabled=True, match_threshold=.7, match_top_k=3)
    agent = ChatAgent(memory_service=memories, context_builder=ContextBuilder(max_chars=2000), llm=DeterministicLLMProvider(answer="Acknowledged."), lifecycle=lifecycle)
    try:
        first = await agent.respond(user_id="demo", message="I use Java", top_k=3, score_threshold=.7)
        print("CURRENT TURN", first.model_dump(mode="json"))
        intelligence.candidates = []
        second = await agent.respond(user_id="demo", message="What language do I use?", top_k=3, score_threshold=.7)
        print("NEXT TURN", second.model_dump(mode="json"))
        old_id = second.memories[0].memory.memory_id
        intelligence.candidates = [MemoryCandidate(text="Uses Python", memory_type="skill_or_expertise", reason="updated user fact")]
        intelligence.decisions = [MemoryRelationshipDecision(relationship="supersedes", matched_memory_id=old_id, reason="changed language")]
        changed = await agent.respond(user_id="demo", message="I use Python now", top_k=3, score_threshold=.7)
        new_id = changed.memory_processing.actions[0].created_memory_id
        print("SUPERSEDE", changed.memory_processing.model_dump(mode="json"))
        print("HISTORY", [item.model_dump(mode="json") for item in await memories.history("demo", new_id)])
        intelligence.candidates = [MemoryCandidate(text="Uses Python", memory_type="skill_or_expertise", reason="same fact")]
        intelligence.decisions = [MemoryRelationshipDecision(relationship="duplicate", matched_memory_id=new_id, reason="same")]
        duplicate = await lifecycle.process(user_id="demo", user_message="I use Python now", request_id="duplicate")
        print("DUPLICATE", duplicate.model_dump(mode="json"))
        sensitive = await lifecycle.process(user_id="demo", user_message="password = demo-secret", request_id="secret")
        print("SENSITIVE", sensitive.model_dump(mode="json"))
    finally:
        await client.delete_collection(collection)
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
