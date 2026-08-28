from datetime import datetime, timezone
from uuid import uuid4

import pytest
from qdrant_client.http import models

from app.core.errors import MemoryNotFound
from app.memory.qdrant import QdrantMemoryStore
from app.services.memory import CreateMemory, MemoryService, SearchMemory
from tests.fakes.embeddings import DeterministicEmbeddingProvider


@pytest.mark.integration
@pytest.mark.anyio
async def test_supersession_filters_active_search_and_preserves_owner_history(qdrant_store) -> None:
    embeddings=DeterministicEmbeddingProvider({"old preference":[1.,0.],"new preference":[0.,1.],"query":[0.,1.]},2)
    service=MemoryService(embeddings=embeddings,store=qdrant_store)
    old=await service.create("user-a",CreateMemory(text="old preference"))
    old_updated,new=await service.supersede("user-a",old.memory_id,CreateMemory(text="new preference",source="automatic"))
    results=await service.search("user-a",SearchMemory(query="query",top_k=10,score_threshold=-1))
    assert [item.memory.memory_id for item in results] == [new.memory_id]
    assert results[0].similarity_score == 1.0
    history=await service.history("user-a",new.memory_id)
    assert [item.memory_id for item in history] == [old.memory_id,new.memory_id]
    assert history[0].memory_status == "superseded"
    with pytest.raises(MemoryNotFound): await service.history("user-b",new.memory_id)


@pytest.mark.integration
@pytest.mark.anyio
async def test_phase3_collection_migration_is_idempotent_and_preserves_vector(qdrant_client) -> None:
    collection=f"legacy_{uuid4().hex}"; point_id=uuid4(); now=datetime.now(timezone.utc).isoformat()
    await qdrant_client.create_collection(collection_name=collection,vectors_config=models.VectorParams(size=2,distance=models.Distance.COSINE),metadata={"embedding_model":"BAAI/bge-small-en-v1.5","embedding_dimensions":2,"distance":"Cosine","schema_version":1})
    for field in ("user_id","memory_type","source"):
        schema=models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD,is_tenant=True) if field=="user_id" else models.PayloadSchemaType.KEYWORD
        await qdrant_client.create_payload_index(collection_name=collection,field_name=field,field_schema=schema,wait=True)
    await qdrant_client.upsert(collection_name=collection,points=[models.PointStruct(id=point_id,vector=[.25,.75],payload={"user_id":"u","text":"legacy","memory_type":None,"source":None,"metadata":{},"created_at":now,"updated_at":now})],wait=True)
    store=QdrantMemoryStore(qdrant_client,collection,dimensions=2)
    try:
        before=(await qdrant_client.retrieve(collection_name=collection,ids=[point_id],with_vectors=True))[0].vector
        assert (await store.readiness()).status == "misconfigured"
        await store.migrate_to_v2(); await store.migrate_to_v2()
        assert (await store.readiness()).status == "ready"
        records=await qdrant_client.retrieve(collection_name=collection,ids=[point_id],with_vectors=True,with_payload=True)
        assert records[0].vector == before
        assert records[0].payload["memory_status"] == "active"
    finally:
        await qdrant_client.delete_collection(collection)
