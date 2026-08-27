# Adaptive AI Memory Agent Phase 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Implement explicit local document/query embedding, persistent Qdrant memory CRUD, tenant-scoped semantic retrieval with raw similarity scores, typed HTTP APIs, and dependency readiness.

**Architecture:** `MemoryService` coordinates an application-owned `EmbeddingProvider` and `MemoryStore`. `FastEmbedEmbeddingProvider` maps public query/document methods to FastEmbed's model-aware APIs, while `QdrantMemoryStore` owns collection schema, payload conversion, tenant filters, and current Qdrant operations.

**Tech Stack:** Python 3.12, FastAPI, Pydantic Settings, FastEmbed 0.8.x, Qdrant Client 1.19.x, Qdrant 1.19.0, HTTPX, pytest, Docker Compose

**Spec:** `docs/superpowers/specs/2026-08-27-adaptive-ai-memory-agent-phase-2-design.md`

## Global Constraints

- Keep `GET /health` network-free and unchanged.
- Do not implement chat, LLM generation, automatic extraction, contradiction resolution, evaluation benchmarks, authentication, or Mem0.
- Use `BAAI/bge-small-en-v1.5`, 384 dimensions, and cosine distance.
- `embed_query` must delegate to FastEmbed `query_embed`; `embed_documents` must delegate to `passage_embed`; application code must not add retrieval prefixes.
- Generate memory IDs server-side with one UUID4 and no pre-write collision lookup.
- Every Qdrant selection and mutation is scoped by `user_id`; this is storage-level isolation, not HTTP authorization.
- PATCH performs an owner-scoped lookup and the store rechecks ownership immediately before mutation.
- `MemoryStore.update(..., vector=None)` is the intentional metadata-only path: after the ownership recheck, use filtered Qdrant `overwrite_payload` so the complete payload changes and the existing vector is preserved. A supplied vector is the text-change path and updates both vector and complete payload.
- Pass `top_k`, `score_threshold`, and filters into Qdrant; never post-filter semantic results.
- Preserve Qdrant scores as raw, unrounded `similarity_score` floats.
- Unit/API tests must not download a model or require Docker; integration tests use the pinned Qdrant service and deterministic vectors.

---

### Task 1: Dependencies, Configuration, Domain Models, and Interfaces

**Files:**
- Modify: `pyproject.toml`
- Modify: `.env.example`
- Modify: `app/core/config.py`
- Create: `app/embeddings/base.py`
- Create: `app/memory/models.py`
- Create: `app/memory/filters.py`
- Create: `app/memory/store.py`
- Create: `app/core/errors.py`
- Create: `tests/unit/test_memory_models.py`
- Create: `tests/unit/test_memory_filters.py`
- Create: `tests/unit/test_phase2_config.py`
- Create: `tests/fakes/embeddings.py`
- Create: `tests/fakes/memory_store.py`

**Interfaces:**
- Produces: `EmbeddingProvider`, `Memory`, `ScoredMemory`, `MemoryFilters`, `MemoryPage`, `DependencyReadiness`, `MemoryStore`, application exception types, and Phase 2 settings.
- Consumes: Phase 1 `Settings` and Pydantic conventions.

- [x] **Step 1: Add Phase 2 dependency ranges and write failing configuration/domain tests**

Add runtime dependencies:

```toml
"fastembed>=0.8,<1",
"qdrant-client>=1.19,<2",
```

Create tests that define the intended validation behavior:

```python
from math import nan
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.memory.filters import MemoryFilters
from app.memory.models import Memory, ScoredMemory


def test_phase2_settings_use_approved_retrieval_configuration() -> None:
    settings = Settings(_env_file=None)
    assert settings.qdrant_collection == "adaptive_memories_v1"
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.embedding_dimensions == 384
    assert settings.qdrant_timeout_seconds == 5.0


def test_metadata_rejects_nested_values() -> None:
    with pytest.raises(ValidationError):
        Memory(
            memory_id=uuid4(),
            user_id="user_A",
            text="Uses Python",
            metadata={"nested": {"language": "Python"}},
            created_at="2026-08-27T00:00:00Z",
            updated_at="2026-08-27T00:00:00Z",
        )


def test_metadata_rejects_non_finite_float() -> None:
    with pytest.raises(ValidationError):
        MemoryFilters(metadata={"confidence": nan})


def test_scored_memory_preserves_score() -> None:
    score = 0.823716402053833
    result = ScoredMemory(memory=_memory(), similarity_score=score)
    assert result.similarity_score == score
```

- [x] **Step 2: Sync dependencies and verify the new tests fail for missing Phase 2 models**

Run: `uv sync --python 3.12 --extra dev`

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_memory_models.py tests/unit/test_memory_filters.py tests/unit/test_phase2_config.py -v`

Expected: collection fails because the new modules and settings do not exist.

- [x] **Step 3: Implement settings and focused domain contracts**

Add settings:

```python
qdrant_collection: str = "adaptive_memories_v1"
qdrant_timeout_seconds: float = 5.0
embedding_provider: Literal["fastembed"] = "fastembed"
embedding_model: str = "BAAI/bge-small-en-v1.5"
embedding_dimensions: int = 384
embedding_cache_path: str = "/opt/fastembed-cache"
```

Define domain types with Pydantic validators enforcing UTC-aware timestamps, non-empty trimmed text/user IDs, flat metadata, metadata limits, and finite floats:

```python
JsonScalar = str | int | float | bool | None
MetadataFilterScalar = str | int | bool


class Memory(BaseModel):
    memory_id: UUID
    user_id: Annotated[str, StringConstraints(min_length=1, max_length=128)]
    text: Annotated[str, StringConstraints(min_length=1, max_length=10_000)]
    memory_type: Annotated[str, StringConstraints(min_length=1, max_length=64)] | None = None
    source: Annotated[str, StringConstraints(min_length=1, max_length=128)] | None = None
    metadata: dict[str, JsonScalar] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class ScoredMemory(BaseModel):
    memory: Memory
    similarity_score: float
```

Define filters and pages:

```python
class MemoryFilters(BaseModel):
    memory_type: str | None = None
    source: str | None = None
    metadata: dict[str, MetadataFilterScalar] = Field(default_factory=dict)


class MemoryPage(BaseModel):
    items: list[Memory]
    next_cursor: str | None = None


class DependencyReadiness(BaseModel):
    status: Literal["ready", "unavailable", "misconfigured"]
```

Add the exact `EmbeddingProvider` and `MemoryStore` signatures shown in the plan header/specification. Each exception has a stable `code` and `message`; infrastructure exceptions accept a chained cause but never expose it through `message`:

```python
class MemoryNotFound(Exception):
    code = "memory_not_found"
    message = "Memory was not found."


class EmbeddingUnavailable(Exception):
    code = "embedding_unavailable"
    message = "Embedding generation is unavailable."


class EmbeddingResultInvalid(Exception):
    code = "embedding_result_invalid"
    message = "Embedding generation returned an invalid result."


class MemoryStoreUnavailable(Exception):
    code = "memory_store_unavailable"
    message = "Memory storage is unavailable."


class MemoryStoreMisconfigured(Exception):
    code = "memory_store_misconfigured"
    message = "Memory storage is misconfigured."
```

- [x] **Step 4: Add deterministic fakes used by later tasks**

```python
class DeterministicEmbeddingProvider:
    model_name = "test-embedding"

    def __init__(self, vectors: dict[str, list[float]], dimensions: int) -> None:
        self.vectors = vectors
        self.dimensions = dimensions
        self.document_inputs: list[list[str]] = []
        self.query_inputs: list[str] = []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        values = list(texts)
        self.document_inputs.append(values)
        return [self.vectors[text] for text in values]

    async def embed_query(self, text: str) -> list[float]:
        self.query_inputs.append(text)
        return self.vectors[text]
```

`FakeMemoryStore` stores call arguments and returns explicitly configured domain values. It does not duplicate Qdrant behavior or calculate similarity.

- [x] **Step 5: Run the focused tests and complete suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/test_memory_models.py tests/unit/test_memory_filters.py tests/unit/test_phase2_config.py -v`

Expected: all focused tests pass.

Run: `.\.venv\Scripts\python.exe -m pytest -v`

Expected: all Phase 1 and new tests pass.

- [x] **Step 6: Commit the contracts**

```bash
git add pyproject.toml uv.lock .env.example app/core app/embeddings app/memory tests/unit tests/fakes
git commit -m "feat: define phase 2 memory contracts"
```

### Task 2: FastEmbed Production Adapter

**Files:**
- Create: `app/embeddings/fastembed.py`
- Create: `tests/unit/embeddings/test_fastembed.py`
- Create: `tests/model/test_fastembed_smoke.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Consumes: `EmbeddingProvider`, model name, cache path, and configured dimensions.
- Produces: `FastEmbedEmbeddingProvider` implementing the public provider protocol.

- [x] **Step 1: Write failing adapter tests against a model double**

```python
class ModelDouble:
    def __init__(self) -> None:
        self.query_inputs: list[str] = []
        self.passage_inputs: list[list[str]] = []

    def query_embed(self, query: str):
        self.query_inputs.append(query)
        yield numpy.array([1.0, 0.0], dtype=numpy.float32)

    def passage_embed(self, texts: list[str]):
        self.passage_inputs.append(texts)
        for _ in texts:
            yield numpy.array([0.0, 1.0], dtype=numpy.float32)

    def embed(self, texts):
        raise AssertionError("generic embed must not be used")


@pytest.mark.anyio
async def test_query_uses_model_aware_query_api_without_prefixes() -> None:
    model = ModelDouble()
    provider = FastEmbedEmbeddingProvider(model=model, dimensions=2)
    vector = await provider.embed_query("preferred language")
    assert model.query_inputs == ["preferred language"]
    assert vector == [1.0, 0.0]


@pytest.mark.anyio
async def test_documents_use_model_aware_passage_api_without_prefixes() -> None:
    model = ModelDouble()
    provider = FastEmbedEmbeddingProvider(model=model, dimensions=2)
    vectors = await provider.embed_documents(["Uses Python"])
    assert model.passage_inputs == [["Uses Python"]]
    assert vectors == [[0.0, 1.0]]
```

- [x] **Step 2: Verify the adapter tests fail because the implementation is absent**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/embeddings/test_fastembed.py -v`

Expected: collection fails with `ModuleNotFoundError` for `app.embeddings.fastembed`.

- [x] **Step 3: Implement the adapter with worker-thread execution**

```python
class FastEmbedEmbeddingProvider:
    def __init__(
        self,
        *,
        model_name: str,
        cache_dir: str,
        dimensions: int,
        model: TextEmbedding | None = None,
    ) -> None:
        self.model_name = model_name
        self.dimensions = dimensions
        self._model = model or TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    async def embed_query(self, text: str) -> list[float]:
        def generate() -> list[float]:
            return list(self._model.query_embed(text))[0].tolist()
        return await asyncio.to_thread(generate)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        values = list(texts)
        def generate() -> list[list[float]]:
            return [vector.tolist() for vector in self._model.passage_embed(values)]
        return await asyncio.to_thread(generate)
```

Catch FastEmbed/model exceptions and raise `EmbeddingUnavailable` with the original cause chained for logs.

- [x] **Step 4: Add an opt-in real-model smoke marker**

```python
@pytest.mark.model
@pytest.mark.anyio
async def test_real_model_produces_384_finite_query_and_passage_vectors(tmp_path) -> None:
    provider = FastEmbedEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=str(tmp_path),
        dimensions=384,
    )
    query = await provider.embed_query("preferred language")
    documents = await provider.embed_documents(["Uses Python"])
    assert len(query) == 384
    assert len(documents[0]) == 384
    assert all(math.isfinite(value) for value in query + documents[0])
```

Configure pytest to exclude `model` and `integration` from default runs while registering both markers:

```toml
addopts = ["-ra", "-p", "no:cacheprovider", "-m", "not integration and not model"]
markers = [
    "integration: requires running local services",
    "model: downloads or loads the production embedding model",
]
```

- [x] **Step 5: Run adapter tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/embeddings/test_fastembed.py -v`

Expected: adapter tests pass with no download.

- [x] **Step 6: Commit the embedding adapter**

```bash
git add app/embeddings tests/unit/embeddings tests/model pyproject.toml
git commit -m "feat: add model-aware FastEmbed adapter"
```

### Task 3: Memory Service Use Cases

**Files:**
- Create: `app/services/memory.py`
- Create: `tests/unit/services/test_memory_service.py`

**Interfaces:**
- Consumes: `EmbeddingProvider`, `MemoryStore`, domain types, and application exceptions.
- Produces: `MemoryService.create/get/list/search/patch/delete`.

- [x] **Step 1: Write failing create and vector-validation tests**

```python
@pytest.mark.anyio
async def test_create_uses_document_embedding_and_server_uuid() -> None:
    embeddings = DeterministicEmbeddingProvider({"Uses Python": [1.0, 0.0]}, 2)
    store = FakeMemoryStore()
    service = MemoryService(embeddings=embeddings, store=store, clock=fixed_clock)
    created = await service.create("user_A", CreateMemory(text="Uses Python"))
    assert created.user_id == "user_A"
    assert isinstance(created.memory_id, UUID)
    assert embeddings.document_inputs == [["Uses Python"]]
    assert store.created_vector == [1.0, 0.0]
    assert store.get_calls == []


@pytest.mark.anyio
@pytest.mark.parametrize("vector", [[1.0], [1.0, math.nan], [1.0, math.inf]])
async def test_create_rejects_invalid_provider_vector(vector) -> None:
    service = _service(vectors={"Uses Python": vector}, dimensions=2)
    with pytest.raises(EmbeddingResultInvalid):
        await service.create("user_A", CreateMemory(text="Uses Python"))
```

- [x] **Step 2: Write failing search and raw-score tests**

```python
@pytest.mark.anyio
async def test_search_uses_query_embedding_and_preserves_store_scores() -> None:
    raw_score = 0.823716402053833
    store = FakeMemoryStore(search_results=[ScoredMemory(memory=_memory(), similarity_score=raw_score)])
    embeddings = DeterministicEmbeddingProvider({"preferred language": [1.0, 0.0]}, 2)
    service = MemoryService(embeddings=embeddings, store=store, clock=fixed_clock)
    results = await service.search(
        "user_A",
        SearchMemory(query="preferred language", top_k=3, score_threshold=0.75),
    )
    assert embeddings.query_inputs == ["preferred language"]
    assert store.search_call.user_id == "user_A"
    assert store.search_call.top_k == 3
    assert store.search_call.score_threshold == 0.75
    assert results[0].similarity_score == raw_score
```

- [x] **Step 3: Write failing PATCH ownership and embedding tests**

```python
@pytest.mark.anyio
async def test_text_patch_owner_lookup_precedes_reembedding_and_store_recheck() -> None:
    store = FakeMemoryStore(get_result=_memory(text="Uses Java"))
    service, embeddings = _service_with(store, {"Uses Python": [1.0, 0.0]})
    updated = await service.patch(
        "user_A", MEMORY_ID, PatchMemory(text="Uses Python")
    )
    assert store.events[0] == ("get", "user_A", MEMORY_ID)
    assert embeddings.document_inputs == [["Uses Python"]]
    assert store.update_call.user_id == "user_A"
    assert store.update_call.memory_id == MEMORY_ID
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
async def test_metadata_patch_does_not_reembed() -> None:
    store = FakeMemoryStore(get_result=_memory())
    service, embeddings = _service_with(store, {})
    await service.patch("user_A", MEMORY_ID, PatchMemory(metadata={"topic": "code"}))
    assert embeddings.document_inputs == []
    assert store.update_call.vector is None
```

- [x] **Step 4: Verify all service tests fail because `MemoryService` is absent**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/services/test_memory_service.py -v`

Expected: collection fails for the missing service.

- [x] **Step 5: Implement minimal service behavior**

Implement create/get/list/search/patch/delete exactly as specified. Use injected `clock: Callable[[], datetime]` for deterministic timestamps and a private vector validator:

```python
def _validate_vector(vector: Sequence[float], dimensions: int) -> list[float]:
    values = list(vector)
    if len(values) != dimensions or not all(
        isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
        for value in values
    ):
        raise EmbeddingResultInvalid()
    return [float(value) for value in values]
```

For PATCH, call `store.get(user_id, memory_id)` first, merge mutable fields, embed only changed text, then call `store.update(user_id, memory_id, memory, vector)` and map a `None` result to `MemoryNotFound`.

- [x] **Step 6: Run service tests and complete suite**

Run: `.\.venv\Scripts\python.exe -m pytest tests/unit/services/test_memory_service.py -v`

Expected: all service tests pass.

Run: `.\.venv\Scripts\python.exe -m pytest -v`

Expected: complete default suite passes.

- [x] **Step 7: Commit the service layer**

```bash
git add app/services tests/unit/services tests/fakes
git commit -m "feat: add memory service use cases"
```

### Task 4: Qdrant Collection Lifecycle and User-Scoped CRUD

**Files:**
- Create: `app/memory/qdrant.py`
- Create: `tests/integration/conftest.py`
- Create: `tests/integration/test_qdrant_lifecycle.py`
- Create: `tests/integration/test_qdrant_crud.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Consumes: `AsyncQdrantClient`, `MemoryStore`, approved collection schema, domain types.
- Produces: `QdrantMemoryStore.initialize/readiness/create/get/list/update/delete`.

- [x] **Step 1: Add integration marker and real-Qdrant fixtures**

```python
@pytest.fixture
async def qdrant_client() -> AsyncIterator[AsyncQdrantClient]:
    client = AsyncQdrantClient(url="http://127.0.0.1:6333", timeout=5.0)
    try:
        await client.get_collections()
    except Exception as exc:
        if os.getenv("AAMA_REQUIRE_QDRANT_TESTS") == "1":
            pytest.fail(f"Required Qdrant service unavailable: {type(exc).__name__}")
        pytest.skip(f"Qdrant integration service unavailable: {type(exc).__name__}")
    yield client
    await client.close()


@pytest.fixture
async def qdrant_store(qdrant_client) -> AsyncIterator[QdrantMemoryStore]:
    collection = f"test_memories_{uuid4().hex}"
    store = QdrantMemoryStore(qdrant_client, collection, dimensions=2)
    await store.initialize()
    yield store
    await qdrant_client.delete_collection(collection)
```

Default tests exclude `integration`; the required integration command selects it explicitly.

- [x] **Step 2: Write failing lifecycle tests**

```python
@pytest.mark.integration
@pytest.mark.anyio
async def test_initialize_creates_cosine_collection_metadata_and_indexes(qdrant_store, qdrant_client) -> None:
    info = await qdrant_client.get_collection(qdrant_store.collection_name)
    assert info.config.params.vectors.size == 2
    assert info.config.params.vectors.distance == models.Distance.COSINE
    assert {"user_id", "memory_type", "source"} <= set(info.payload_schema)
    assert info.payload_schema["user_id"].params.is_tenant is True


@pytest.mark.integration
@pytest.mark.anyio
async def test_initialize_rejects_dimension_mismatch(qdrant_client) -> None:
    await _create_collection(qdrant_client, size=3)
    store = QdrantMemoryStore(qdrant_client, COLLECTION, dimensions=2)
    with pytest.raises(MemoryStoreMisconfigured):
        await store.initialize()
```

- [x] **Step 3: Write failing owner-scoped CRUD tests**

```python
@pytest.mark.integration
@pytest.mark.anyio
async def test_other_user_cannot_get_update_or_delete_memory(qdrant_store) -> None:
    memory = _memory(user_id="user_B")
    await qdrant_store.create(memory, [1.0, 0.0])
    assert await qdrant_store.get("user_A", memory.memory_id) is None
    assert await qdrant_store.update(
        "user_A", memory.memory_id, memory.model_copy(update={"text": "changed"}), [0.0, 1.0]
    ) is None
    assert await qdrant_store.delete("user_A", memory.memory_id) is False
    unchanged = await qdrant_store.get("user_B", memory.memory_id)
    assert unchanged is not None
    assert unchanged.text == memory.text


@pytest.mark.integration
@pytest.mark.anyio
async def test_update_rechecks_owner_immediately_before_upsert(qdrant_store, monkeypatch) -> None:
    memory = _memory(user_id="user_A")
    await qdrant_store.create(memory, [1.0, 0.0])
    await _replace_payload_owner(qdrant_store, memory.memory_id, "user_B")
    result = await qdrant_store.update(
        "user_A", memory.memory_id, memory.model_copy(update={"text": "changed"}), [0.0, 1.0]
    )
    assert result is None
```

Add explicit cursor/list and owned mutation cases:

```python
@pytest.mark.integration
@pytest.mark.anyio
async def test_list_cursor_never_crosses_user_scope(qdrant_store) -> None:
    await qdrant_store.create(_memory(user_id="user_A", text="one"), [1.0, 0.0])
    await qdrant_store.create(_memory(user_id="user_A", text="two"), [0.0, 1.0])
    await qdrant_store.create(_memory(user_id="user_B", text="hidden"), [1.0, 0.0])
    first = await qdrant_store.list("user_A", limit=1, cursor=None, filters=None)
    second = await qdrant_store.list("user_A", limit=1, cursor=first.next_cursor, filters=None)
    assert {item.text for item in first.items + second.items} == {"one", "two"}
    assert all(item.user_id == "user_A" for item in first.items + second.items)


@pytest.mark.integration
@pytest.mark.anyio
async def test_owned_metadata_update_and_delete(qdrant_store) -> None:
    memory = _memory(user_id="user_A")
    await qdrant_store.create(memory, [1.0, 0.0])
    changed = memory.model_copy(update={"metadata": {"topic": "code"}})
    assert await qdrant_store.update("user_A", memory.memory_id, changed, None) == changed
    assert await qdrant_store.delete("user_A", memory.memory_id) is True
    assert await qdrant_store.get("user_A", memory.memory_id) is None
```

Also add integration coverage that snapshots the stored vector and semantic ranking before a metadata-only update, proves both are unchanged afterward while requested payload fields change, proves a text update replaces the vector and can change ranking, and proves a cross-user update changes neither payload nor vector.

- [x] **Step 4: Verify integration tests fail because the Qdrant adapter is absent**

Run: `.\.venv\Scripts\python.exe -m pytest -m integration tests/integration/test_qdrant_lifecycle.py tests/integration/test_qdrant_crud.py -v`

Expected: collection fails for missing `QdrantMemoryStore`.

- [x] **Step 5: Implement collection lifecycle and CRUD**

Use current Qdrant types:

```python
await client.create_collection(
    collection_name=name,
    vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE),
    metadata=collection_metadata,
)
await client.create_payload_index(
    collection_name=name,
    field_name="user_id",
    field_schema=models.KeywordIndexParams(
        type=models.KeywordIndexType.KEYWORD,
        is_tenant=True,
    ),
)
```

Create the user filter centrally and make it impossible for optional filters to replace it:

```python
def _owner_filter(user_id: str, memory_id: UUID | None = None) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))
    ]
    if memory_id is not None:
        must.append(models.HasIdCondition(has_id=[str(memory_id)]))
    return models.Filter(must=must)
```

Use filtered scroll for get/list and filtered delete for delete. Inside update, repeat the owner-filtered lookup immediately before mutation. For `vector=None`, call filtered `overwrite_payload` with the complete updated payload, preserving the existing vector. For a supplied vector, update both vector and complete payload only after that recheck. Never route metadata-only PATCH through `upsert`. Convert Qdrant transport and response exceptions to the stable application exceptions.

- [x] **Step 6: Run lifecycle/CRUD integration tests**

Run: `.\.venv\Scripts\python.exe -m pytest -m integration tests/integration/test_qdrant_lifecycle.py tests/integration/test_qdrant_crud.py -v`

Expected: all lifecycle and CRUD integration tests pass against Compose Qdrant.

- [x] **Step 7: Commit lifecycle and CRUD**

```bash
git add app/memory/qdrant.py tests/integration pyproject.toml
git commit -m "feat: add user-scoped Qdrant memory CRUD"
```

### Task 5: Tenant-Filtered Semantic Search and Raw Scores

**Files:**
- Modify: `app/memory/qdrant.py`
- Create: `tests/integration/test_qdrant_search.py`

**Interfaces:**
- Consumes: query vectors, `MemoryFilters`, top-k, threshold, and required user ID.
- Produces: ranked `list[ScoredMemory]` with raw Qdrant scores.

- [x] **Step 1: Write known-vector ranking and score-preservation tests**

```python
@pytest.mark.integration
@pytest.mark.anyio
async def test_search_ranks_known_vectors_and_preserves_qdrant_scores(qdrant_store, qdrant_client) -> None:
    first = _memory(user_id="user_A", text="first")
    second = _memory(user_id="user_A", text="second")
    await qdrant_store.create(first, [1.0, 0.0])
    await qdrant_store.create(second, [0.8, 0.6])
    raw = (
        await qdrant_client.query_points(
            collection_name=qdrant_store.collection_name,
            query=[1.0, 0.0],
            query_filter=_qdrant_user_filter("user_A"),
            limit=2,
            with_payload=True,
            with_vectors=False,
        )
    ).points
    results = await qdrant_store.search("user_A", [1.0, 0.0], top_k=2, score_threshold=None, filters=None)
    assert [item.memory.memory_id for item in results] == [UUID(str(point.id)) for point in raw]
    assert [item.similarity_score for item in results] == [point.score for point in raw]
```

- [x] **Step 2: Write server-side threshold/top-k/filter/tenant tests**

```python
@pytest.mark.integration
@pytest.mark.anyio
async def test_search_applies_threshold_top_k_and_tenant_filter_in_qdrant(qdrant_store) -> None:
    await qdrant_store.create(_memory(user_id="user_A", text="strong"), [1.0, 0.0])
    await qdrant_store.create(_memory(user_id="user_A", text="weak"), [0.5, math.sqrt(0.75)])
    await qdrant_store.create(_memory(user_id="user_B", text="other"), [1.0, 0.0])
    results = await qdrant_store.search(
        "user_A", [1.0, 0.0], top_k=1, score_threshold=0.75, filters=None
    )
    assert [result.memory.text for result in results] == ["strong"]
    assert all(result.memory.user_id == "user_A" for result in results)
    assert all(result.similarity_score >= 0.75 for result in results)
```

Add separate exact-filter tests for `memory_type`, `source`, and string/integer/boolean metadata values.

- [x] **Step 3: Verify search tests fail for unimplemented search**

Run: `.\.venv\Scripts\python.exe -m pytest -m integration tests/integration/test_qdrant_search.py -v`

Expected: failures indicate search is absent or incomplete.

- [x] **Step 4: Implement one current `query_points` call**

```python
response = await self._client.query_points(
    collection_name=self.collection_name,
    query=list(query_vector),
    query_filter=self._search_filter(user_id, filters),
    limit=top_k,
    score_threshold=score_threshold,
    with_payload=True,
    with_vectors=False,
)
return [
    ScoredMemory(
        memory=self._memory_from_point(point),
        similarity_score=float(point.score),
    )
    for point in response.points
]
```

Do not sort, round, recompute, clamp, or post-filter the returned score/result sequence.

- [x] **Step 5: Run search integration tests and full integration suite**

Run: `.\.venv\Scripts\python.exe -m pytest -m integration tests/integration -v`

Expected: all Qdrant integration tests pass.

- [x] **Step 6: Commit semantic retrieval**

```bash
git add app/memory/qdrant.py tests/integration/test_qdrant_search.py
git commit -m "feat: add scored tenant-filtered memory search"
```

### Task 6: Typed Memory and Readiness APIs

**Files:**
- Create: `app/models/memory.py`
- Create: `app/models/readiness.py`
- Create: `app/api/errors.py`
- Create: `app/api/memories.py`
- Create: `app/api/readiness.py`
- Create: `app/core/dependencies.py`
- Modify: `app/main.py`
- Create: `tests/api/test_memories.py`
- Create: `tests/api/test_readiness.py`
- Modify: `tests/test_health.py`

**Interfaces:**
- Consumes: `MemoryService`, `MemoryStore.readiness`, application exceptions, and Phase 1 factory.
- Produces: nested user memory routes, typed error responses, and `GET /ready`.

- [x] **Step 1: Write failing create/search API tests**

```python
@pytest.mark.anyio
async def test_create_generates_id_and_rejects_client_id(api_client) -> None:
    response = await api_client.post(
        "/users/user_A/memories",
        json={"text": "Uses Python", "memory_id": str(uuid4())},
    )
    assert response.status_code == 422


@pytest.mark.anyio
async def test_search_returns_raw_similarity_score(api_client, fake_service) -> None:
    score = 0.823716402053833
    fake_service.search_result = [_scored_memory(score)]
    response = await api_client.post(
        "/users/user_A/memories/search",
        json={"query": "preferred language", "top_k": 5, "score_threshold": 0.75},
    )
    assert response.status_code == 200
    assert response.json()["items"][0]["similarity_score"] == score
    assert fake_service.search_request.user_id == "user_A"
    assert fake_service.search_request.score_threshold == 0.75
```

- [x] **Step 2: Write failing CRUD validation and cross-user semantics tests**

Add table-driven validation tests and one successful lifecycle test:

```python
@pytest.mark.anyio
@pytest.mark.parametrize(
    ("payload", "invalid_field"),
    [
        ({"query": "x", "top_k": 0}, "top_k"),
        ({"query": "x", "top_k": 101}, "top_k"),
        ({"query": "x", "score_threshold": 1.1}, "score_threshold"),
        ({"query": "x", "filters": {"metadata": {"weight": 0.5}}}, "metadata"),
    ],
)
async def test_search_validation(api_client, payload, invalid_field) -> None:
    response = await api_client.post("/users/user_A/memories/search", json=payload)
    assert response.status_code == 422
    assert invalid_field in response.text


@pytest.mark.anyio
async def test_memory_route_status_contract(api_client, fake_service) -> None:
    created = await api_client.post("/users/user_A/memories", json={"text": "Uses Python"})
    fetched = await api_client.get(f"/users/user_A/memories/{created.json()['memory_id']}")
    listed = await api_client.get("/users/user_A/memories?limit=10")
    patched = await api_client.patch(
        f"/users/user_A/memories/{created.json()['memory_id']}",
        json={"metadata": {"topic": "code"}},
    )
    deleted = await api_client.delete(f"/users/user_A/memories/{created.json()['memory_id']}")
    assert [created.status_code, fetched.status_code, listed.status_code, patched.status_code, deleted.status_code] == [201, 200, 200, 200, 204]
```

```python
@pytest.mark.anyio
async def test_missing_and_other_user_patch_have_same_public_response(api_client, fake_service) -> None:
    fake_service.patch_error = MemoryNotFound()
    missing = await api_client.patch(f"/users/user_A/memories/{uuid4()}", json={"text": "x"})
    other = await api_client.patch(f"/users/user_A/memories/{OTHER_USER_MEMORY_ID}", json={"text": "x"})
    assert missing.status_code == other.status_code == 404
    assert missing.json() == other.json() == {
        "error": {"code": "memory_not_found", "message": "Memory was not found."}
    }
```

- [x] **Step 3: Write failing readiness/liveness separation tests**

```python
@pytest.mark.anyio
async def test_ready_reports_qdrant_unavailable_without_breaking_health(api_client, fake_store) -> None:
    fake_store.readiness_result = DependencyReadiness(status="unavailable")
    ready = await api_client.get("/ready")
    health = await api_client.get("/health")
    assert ready.status_code == 503
    assert ready.json()["status"] == "not_ready"
    assert health.status_code == 200
```

- [x] **Step 4: Verify API tests fail because routes and contracts are absent**

Run: `.\.venv\Scripts\python.exe -m pytest tests/api -v`

Expected: failures show missing routes/contracts.

- [x] **Step 5: Implement Pydantic HTTP models and route factories**

Define `CreateMemoryRequest`, `PatchMemoryRequest`, `SearchMemoryRequest`, `MemoryResponse`, `ScoredMemoryResponse`, `MemoryListResponse`, `MemorySearchResponse`, readiness responses, and stable error models. Configure request models with `extra="forbid"` so client IDs and path-owned user IDs are rejected. Use this exact search shape:

```python
class SearchMemoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]
    top_k: int = Field(default=10, ge=1, le=100)
    score_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    filters: MemoryFilters = Field(default_factory=MemoryFilters)


class ScoredMemoryResponse(MemoryResponse):
    similarity_score: float


class MemorySearchResponse(BaseModel):
    items: list[ScoredMemoryResponse]
```

Create routes with exact statuses:

```python
@router.post("", response_model=MemoryResponse, status_code=201)
async def create_memory(user_id: UserId, request: CreateMemoryRequest, service: MemoryServiceDep):
    return await service.create(user_id, request.to_command())

@router.post("/search", response_model=MemorySearchResponse)
async def search_memories(user_id: UserId, request: SearchMemoryRequest, service: MemoryServiceDep):
    results = await service.search(user_id, request.to_command())
    return MemorySearchResponse.from_domain(results)

@router.patch("/{memory_id}", response_model=MemoryResponse)
async def patch_memory(user_id: UserId, memory_id: UUID, request: PatchMemoryRequest, service: MemoryServiceDep):
    return await service.patch(user_id, memory_id, request.to_command())

@router.delete("/{memory_id}", status_code=204)
async def delete_memory(user_id: UserId, memory_id: UUID, service: MemoryServiceDep) -> None:
    await service.delete(user_id, memory_id)
```

Declare `/search` before `/{memory_id}` routes so the literal path is never consumed by UUID parsing.

Map known exceptions to stable errors in one FastAPI exception-handler module. Log chained infrastructure causes but never serialize them.

- [x] **Step 6: Add explicit dependency composition and lifespan**

Create one shared FastEmbed model, async Qdrant client, store, and service per application. Allow `create_app(settings, memory_service=None, memory_store=None)` overrides for deterministic API tests. Lifespan attempts `store.initialize`, records readiness failure without terminating liveness, and closes the async Qdrant client on shutdown.

- [x] **Step 7: Run API and complete default tests**

Run: `.\.venv\Scripts\python.exe -m pytest tests/api -v`

Expected: all API tests pass.

Run: `.\.venv\Scripts\python.exe -m pytest -v`

Expected: all non-model, non-integration tests and Phase 1 tests pass.

- [x] **Step 8: Commit API and readiness behavior**

```bash
git add app/api app/core app/models app/main.py tests/api tests/test_health.py
git commit -m "feat: expose memory and readiness APIs"
```

### Task 7: Container Model Preload and End-to-End Verification

**Files:**
- Modify: `Dockerfile`
- Modify: `docker-compose.yml`
- Modify: `.dockerignore`
- Modify: `tests/test_container_config.py`
- Create: `tests/integration/test_memory_api_e2e.py`

**Interfaces:**
- Consumes: configured model/cache, API routes, Qdrant health, and collection lifecycle.
- Produces: predictable model-ready image and verified Compose stack.

- [x] **Step 1: Extend the failing resolved-Compose contract test**

```python
def test_compose_wires_phase2_runtime_and_preserves_liveness_healthcheck() -> None:
    compose = resolved_compose()
    api = compose["services"]["api"]
    assert api["environment"]["AAMA_EMBEDDING_MODEL"] == "BAAI/bge-small-en-v1.5"
    assert api["environment"]["AAMA_EMBEDDING_DIMENSIONS"] == "384"
    assert api["environment"]["AAMA_QDRANT_COLLECTION"] == "adaptive_memories_v1"
    assert "/health" in " ".join(api["healthcheck"]["test"])
    assert "/ready" not in " ".join(api["healthcheck"]["test"])
```

- [x] **Step 2: Verify the Compose contract fails for missing Phase 2 wiring**

Run: `.\.venv\Scripts\python.exe -m pytest tests/test_container_config.py -v`

Expected: failure identifies missing Phase 2 environment values.

- [x] **Step 3: Preload the model in the image and wire Compose**

Add before `USER appuser`:

```dockerfile
ENV FASTEMBED_CACHE_PATH=/opt/fastembed-cache
RUN mkdir -p "$FASTEMBED_CACHE_PATH" \
    && python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='BAAI/bge-small-en-v1.5', cache_dir='/opt/fastembed-cache')" \
    && chown -R appuser:appgroup "$FASTEMBED_CACHE_PATH"
```

Add Phase 2 environment values and gate the API on Qdrant container health:

```yaml
depends_on:
  qdrant:
    condition: service_healthy
environment:
  AAMA_QDRANT_URL: http://qdrant:6333
  AAMA_QDRANT_COLLECTION: adaptive_memories_v1
  AAMA_QDRANT_TIMEOUT_SECONDS: "5"
  AAMA_EMBEDDING_MODEL: BAAI/bge-small-en-v1.5
  AAMA_EMBEDDING_DIMENSIONS: "384"
  AAMA_EMBEDDING_CACHE_PATH: /opt/fastembed-cache
```

- [x] **Step 4: Add an end-to-end scored-search test**

The test calls the running API, creates an owned memory and another user's memory, searches through `user_A`, verifies scored storage-level partitioning, then exercises owned PATCH, DELETE, and readiness:

```python
@pytest.mark.integration
@pytest.mark.anyio
async def test_running_api_persists_and_returns_scored_user_scoped_memories() -> None:
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000") as client:
        created = await client.post("/users/user_A/memories", json={"text": "Prefers Python"})
        assert created.status_code == 201
        await client.post("/users/user_B/memories", json={"text": "Prefers Python"})
        response = await client.post(
            "/users/user_A/memories/search",
            json={"query": "preferred programming language", "top_k": 5},
        )
        assert response.status_code == 200
        assert response.json()["items"]
        assert all(item["user_id"] == "user_A" for item in response.json()["items"])
        assert all(isinstance(item["similarity_score"], float) for item in response.json()["items"])
        memory_id = created.json()["memory_id"]
        patched = await client.patch(
            f"/users/user_A/memories/{memory_id}", json={"metadata": {"topic": "code"}}
        )
        deleted = await client.delete(f"/users/user_A/memories/{memory_id}")
        ready = await client.get("/ready")
        assert patched.status_code == 200
        assert deleted.status_code == 204
        assert ready.status_code == 200
```

- [x] **Step 5: Validate, rebuild, and condition-wait for health**

Run: `docker compose config --quiet`

Run: `docker compose up --build -d`

Condition-wait until `docker compose ps --format json` reports both `api` and `qdrant` healthy. Do not use a fixed sleep.

- [x] **Step 6: Run all verification layers**

Run: `.\.venv\Scripts\python.exe -m pytest -v`

Expected: complete default suite passes without warnings.

Run: `$env:AAMA_REQUIRE_QDRANT_TESTS='1'; .\.venv\Scripts\python.exe -m pytest -m integration tests/integration -v`

Expected: complete Qdrant and running-API integration suite passes.

Run: `curl http://localhost:8000/health`

Expected: HTTP 200 even if a separate test temporarily stops Qdrant.

Run: `curl http://localhost:8000/ready`

Expected: HTTP 200 with Qdrant ready after restoration.

Run: `docker inspect --format '{{.State.Health.Status}}' $(docker compose ps -q qdrant)`

Expected: `healthy`.

- [x] **Step 7: Commit container behavior**

```bash
git add Dockerfile docker-compose.yml .dockerignore tests/test_container_config.py tests/integration/test_memory_api_e2e.py
git commit -m "build: preload embeddings and verify phase 2 stack"
```

### Task 8: Documentation and Final Phase 2 Audit

**Files:**
- Modify: `README.md`
- Modify: `docker/qdrant/README.md`
- Modify: `docs/superpowers/plans/2026-08-27-adaptive-ai-memory-agent-phase-2.md`

**Interfaces:**
- Consumes: verified commands and implemented HTTP contracts.
- Produces: truthful Phase 2 setup, API, architecture, score, and limitation documentation.

- [x] **Step 1: Document only verified Phase 2 behavior**

Update the README with:

- explicit memory and query data-flow diagrams;
- setup and model-cache behavior;
- all memory endpoint requests/responses;
- raw `similarity_score` semantics and model-specific thresholds;
- user-scoped retrieval and storage-level tenant isolation;
- explicit warning that no authentication binds callers to `{user_id}`;
- readiness versus liveness;
- unit, integration, model-smoke, and Docker commands;
- Mem0 deferral and Phase 2 limitations.

- [x] **Step 2: Run a requirements audit against the specification**

For each Phase 2 completion criterion, record the exact test or command that proves it. Search the repository for prohibited claims:

Run: `rg -n "self-learning|retraining|secure multitenancy|authorization complete|Mem0" README.md app tests`

Expected: no inaccurate learning, authorization, or implemented-Mem0 claims.

- [x] **Step 3: Run fresh final verification**

Run: `.\.venv\Scripts\python.exe -m pytest -v`

Run: `$env:AAMA_REQUIRE_QDRANT_TESTS='1'; .\.venv\Scripts\python.exe -m pytest -m integration tests/integration -v`

Run: `docker compose config --quiet`

Run: `docker compose ps`

Run: `curl http://localhost:8000/health`

Run: `curl http://localhost:8000/ready`

Expected: both suites pass, Compose validates, both containers are healthy, and both endpoints return HTTP 200 in the healthy stack.

- [x] **Step 4: Inspect repository state and commit documentation**

Run: `git diff --check`

Run: `rg --files | sort`

Mark completed plan checkboxes only after their commands have passed.

```bash
git add README.md docker/qdrant/README.md docs/superpowers/plans/2026-08-27-adaptive-ai-memory-agent-phase-2.md
git commit -m "docs: complete phase 2 persistent memory"
```

## Completion Evidence

- Domain/configuration contracts: `tests/unit/test_memory_models.py`, `tests/unit/test_memory_filters.py`, and `tests/unit/test_phase2_config.py`.
- Model-aware query/passage behavior: `tests/unit/embeddings/test_fastembed.py`; real 384-dimensional finite-vector smoke test: `tests/model/test_fastembed_smoke.py`.
- Service sequencing, server UUID4 creation, vector validation, raw-score preservation, and PATCH embedding decisions: `tests/unit/services/test_memory_service.py`.
- Collection schema, tenant index, owner-scoped CRUD, metadata-only vector preservation, text-vector replacement, ranking effects, and cross-user mutation denial: `tests/integration/test_qdrant_lifecycle.py` and `tests/integration/test_qdrant_crud.py`.
- Server-side tenant/filter/threshold/top-k search and raw Qdrant scores: `tests/integration/test_qdrant_search.py`.
- Typed HTTP contracts, stable 404 behavior, liveness/readiness separation, and validation: `tests/api/` and `tests/test_health.py`.
- Resolved Compose wiring and liveness health-check contract: `tests/test_container_config.py` plus `docker compose config --quiet`.
- Running API create/search/PATCH/delete and scored storage isolation: `tests/integration/test_memory_api_e2e.py`.
- Final verified counts on 2026-08-27: 49 default tests passed (20 deselected), 19 integration tests passed, and 1 model smoke test passed.
