# Adaptive AI Memory Agent — Phase 2 Design

## 1. Purpose and Scope

Phase 2 implements the persistent-memory and semantic-retrieval subsystem for the Adaptive AI Memory Agent. It makes the complete retrieval path explicit and independently testable:

```text
memory text
  → document embedding
  → dense vector
  → Qdrant point and payload

query text
  → query embedding
  → tenant-filtered cosine search in Qdrant
  → ranked memories with raw similarity scores
```

By the end of Phase 2, the application can create, retrieve, list, search, update, and delete user-scoped memories. It also reports Qdrant dependency readiness separately from application liveness.

Phase 2 does not implement chat, LLM generation, agent orchestration, automatic memory extraction, semantic deduplication, contradiction resolution, supersession, a large evaluation benchmark, or Mem0 integration.

## 2. Phase 1 Constraints Preserved

- Python 3.12 remains the supported runtime.
- FastAPI remains composed through `create_app`.
- Configuration remains environment-backed through Pydantic Settings and the `AAMA_` prefix.
- Structured JSON logging remains the application logging format.
- `GET /health` remains a lightweight, network-free liveness endpoint.
- Qdrant remains an independently health-checked Docker service with persistent named storage.
- API keys and environment-specific secrets are never committed.

## 3. Architectural Approach

The application owns its memory contracts and retrieval behavior. External technology is isolated behind two interfaces:

```text
Memory API
   ↓
MemoryService
   ├── EmbeddingProvider
   │      └── FastEmbedEmbeddingProvider
   ↓
MemoryStore
   └── QdrantMemoryStore
          ↓
       Qdrant
```

`MemoryService` is the use-case boundary. It chooses whether a document or query embedding is required, validates vector properties, supplies timestamps and server-generated identifiers, and coordinates persistence. It does not know Qdrant request types.

`QdrantMemoryStore` owns Qdrant collection lifecycle, payload conversion, filters, point operations, and conversion of scored points into domain results. It does not generate embeddings.

The FastAPI routes validate HTTP requests, invoke `MemoryService`, and serialize typed responses. They do not call FastEmbed or Qdrant directly.

This is the minimum abstraction needed to replace or deterministically test two external boundaries. No repository, unit-of-work, event bus, generic provider registry, or Mem0 wrapper is added.

## 4. Embedding Provider

### 4.1 Interface

```python
from collections.abc import Sequence
from typing import Protocol


class EmbeddingProvider(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    async def embed_documents(
        self,
        texts: Sequence[str],
    ) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...
```

The document/query distinction is mandatory. Retrieval models may use different instructions for indexed passages and search queries; a generic `embed(text)` method would make that distinction easy to violate.

### 4.2 Production implementation

`FastEmbedEmbeddingProvider` uses:

- Model: `BAAI/bge-small-en-v1.5`
- Dimensions: 384
- Distance compatibility: cosine
- Runtime: FastEmbed ONNX CPU inference

`embed_documents` delegates to FastEmbed's model-aware `TextEmbedding.passage_embed(...)`. `embed_query` delegates to `TextEmbedding.query_embed(...)`. Application code does not hardcode `query:` or `passage:` prefixes; model-specific retrieval formatting remains inside FastEmbed. The adapter returns ordinary `list[float]` values and does not expose NumPy or FastEmbed types outside the adapter.

FastEmbed inference is CPU-bound and synchronous. Its calls execute through a worker thread so FastAPI's event loop is not blocked. The application constructs one model instance and reuses it rather than loading model weights per request.

The Docker image preloads the model during image construction. This makes container startup independent of a first-request model download. Local development may populate a configured model cache during first setup. Default tests do not download the model.

### 4.3 Deterministic test fake

`DeterministicEmbeddingProvider` lives in test support, not production code. It receives an explicit mapping from input text to known vectors and records whether each call used the query or document method. Unknown input fails the test immediately.

This allows ranking tests to use hand-derived cosine relationships and proves orchestration without testing a mock's call count as a substitute for observable behavior.

### 4.4 Vector validation

Before storage or search, `MemoryService` verifies:

- exactly 384 elements;
- every element is a finite real number;
- the provider returned one vector per requested document.

An invalid provider result becomes `EmbeddingResultInvalid`, mapped to a safe HTTP 503 response. A model execution failure becomes `EmbeddingUnavailable`.

## 5. Memory Domain

### 5.1 Stored memory

```python
JsonScalar = str | int | float | bool | None


class Memory(BaseModel):
    memory_id: UUID
    user_id: str
    text: str
    memory_type: str | None
    source: str | None
    metadata: dict[str, JsonScalar]
    created_at: datetime
    updated_at: datetime
```

Concrete purposes:

- `memory_id`: stable Qdrant point and API resource identifier.
- `user_id`: tenant ownership and mandatory retrieval filter.
- `text`: human-readable memory and embedding input.
- `memory_type`: optional controlled categorization and filter.
- `source`: optional provenance label and filter.
- `metadata`: small, flat, application-defined scalar attributes.
- `created_at` and `updated_at`: lifecycle and audit context.

No confidence, supersession, contradiction, or extraction fields are added because Phase 2 has no trustworthy producer or behavior for them.

### 5.2 Search result

Similarity is query-specific and is therefore not stored on `Memory`:

```python
class ScoredMemory(BaseModel):
    memory: Memory
    similarity_score: float
```

The HTTP response flattens this shape for client convenience, but the domain distinction remains explicit.

### 5.3 Identifier creation

Normal create requests do not accept `memory_id`. `MemoryService` generates one UUID version 4 server-side, embeds the memory, and persists the resulting point. Creation does not add a pre-write existence lookup or collision-retry database round trip.

The Qdrant write uses its actual upsert semantics; Phase 2 does not claim atomic create-only behavior. UUID4 makes accidental collision operationally negligible for this scope, and clients cannot select an identifier to overwrite. Phase 2 does not expose import IDs, idempotency keys, or client-controlled identifiers.

Semantic duplicates and repeated HTTP request idempotency are explicitly deferred. Two successful create requests with identical text may create two memories in Phase 2.

## 6. Metadata Contract

Phase 2 metadata is a flat object whose keys are non-empty strings and whose values are JSON scalars. Nested objects and arrays are rejected with HTTP 422.

Reserved Qdrant payload fields are stored outside the nested `metadata` object. A metadata key therefore cannot overwrite `user_id`, `text`, timestamps, or other system fields.

Reasonable validation bounds are applied at the API boundary:

- at most 20 metadata entries;
- key length from 1 through 64 characters;
- string value length at most 512 characters;
- finite floating-point values only.

Search supports exact matches for string, integer, and boolean metadata values. Stored float and null metadata remain returnable but are not Phase 2 search-filter values because Qdrant uses range and null-specific conditions rather than exact `MatchValue` semantics for them. Arbitrary metadata fields are not automatically indexed. If later evaluation shows a recurring filter needs an index, it can be promoted deliberately rather than creating one payload index per user-defined key.

## 7. Qdrant Memory Store

### 7.1 Collection

One shared collection stores all users:

```text
name: adaptive_memories_v1
vector size: 384
distance: cosine
point ID: memory UUID
```

Qdrant payload:

```json
{
  "user_id": "user_A",
  "text": "Prefers Python for backend development.",
  "memory_type": "preference",
  "source": "manual",
  "metadata": {
    "topic": "programming"
  },
  "created_at": "2026-08-27T10:30:00Z",
  "updated_at": "2026-08-27T10:30:00Z"
}
```

Vectors are not returned by list, get, search, or API operations.

### 7.2 Collection metadata and schema validation

Collection metadata records:

```json
{
  "schema_version": 1,
  "embedding_provider": "fastembed",
  "embedding_model": "BAAI/bge-small-en-v1.5",
  "dimensions": 384,
  "distance": "cosine"
}
```

Initialization is idempotent:

1. If the collection does not exist, create it with the approved vector configuration and metadata.
2. Create the fixed payload indexes before ingestion.
3. If the collection exists, verify vector size, distance, collection metadata, and required payload indexes.
4. Never delete, recreate, or silently migrate an incompatible collection.
5. Report an incompatible collection as `MemoryStoreMisconfigured`.

### 7.3 Payload indexes

Create these indexes:

- `user_id`: keyword index with `is_tenant=true`.
- `memory_type`: keyword index.
- `source`: keyword index.

The tenant index is mandatory for readiness. Optional filter indexes are created even when fields are nullable because known filterable fields should be indexed before ingestion.

### 7.4 Async client

The adapter uses `AsyncQdrantClient` with a globally configured timeout. It calls the current `query_points` API for vector search and reads scored results from `.points`.

The store accepts a constructed client, allowing tests to use a real remote test client without changing service code. It does not use Qdrant client's document-inference shortcuts because embeddings must remain an explicit application stage.

## 8. MemoryStore Interface

```python
class MemoryStore(Protocol):
    async def initialize(self) -> None: ...

    async def readiness(self) -> DependencyReadiness: ...

    async def create(
        self,
        memory: Memory,
        vector: Sequence[float],
    ) -> Memory: ...

    async def get(
        self,
        user_id: str,
        memory_id: UUID,
    ) -> Memory | None: ...

    async def list(
        self,
        user_id: str,
        *,
        limit: int,
        cursor: str | None,
        filters: MemoryFilters | None,
    ) -> MemoryPage: ...

    async def search(
        self,
        user_id: str,
        query_vector: Sequence[float],
        *,
        top_k: int,
        score_threshold: float | None,
        filters: MemoryFilters | None,
    ) -> list[ScoredMemory]: ...

    async def update(
        self,
        user_id: str,
        memory_id: UUID,
        memory: Memory,
        vector: Sequence[float] | None,
    ) -> Memory | None: ...

    async def delete(
        self,
        user_id: str,
        memory_id: UUID,
    ) -> bool: ...
```

The protocol describes domain behavior only. Qdrant request models do not cross it.

## 9. User-Scoped Retrieval and Storage-Level Tenant Isolation

Tenant-scoped data partitioning is a store invariant, not merely a route convention.

Every selection operation includes a Qdrant-side `user_id == requested_user_id` condition:

- search combines the tenant condition with optional filters in one Qdrant `must` filter;
- list scrolls with the tenant condition;
- get selects by point ID and tenant together;
- delete selects by point ID and tenant together;
- update performs an owner-scoped lookup by point ID and tenant before any mutation.

No operation retrieves a broad cross-user result set and filters it in Python.

An absent memory and a memory owned by another user both return `MemoryNotFound`. The API never reveals that another user's identifier exists.

This is storage-level tenant isolation, not complete authorization. Phase 2 has no authentication mechanism that binds the network caller's identity to the `{user_id}` path parameter. A caller that can reach the API can request another path user unless a trusted upstream layer prevents it. Authentication, authenticated-principal-to-user binding, and access-control policy are production-hardening work for a later phase.

Cross-user Qdrant tests remain mandatory because they prove user-scoped retrieval and mutation behavior at the storage/query layer. They do not claim that the HTTP API authenticates callers.

### 9.1 Update safety

PATCH follows this mandatory sequence:

1. Perform an owner-scoped lookup using both `user_id` and `memory_id` in Qdrant.
2. If no owned point is returned, stop and return the same 404 used for a nonexistent ID.
3. Construct the updated domain object from the owned stored record and validated patch fields.
4. Re-embed only if text changed.
5. Call the store update with the expected `user_id` and `memory_id`.
6. Immediately before writing, the store repeats the combined point-ID and tenant selection; if ownership no longer matches, it returns no result and performs no write.
7. Persist only that re-verified point.

The adapter never blindly upserts a caller-selected `memory_id`. The update write receives a complete `Memory` obtained through the owner-scoped service flow plus the expected path ownership, and the adapter rechecks both immediately before mutation.

The `vector` argument is also an explicit mutation-mode signal:

- `vector=None` means the text is unchanged. After the mandatory owner-scoped recheck, the adapter uses Qdrant's filtered `overwrite_payload` operation with the complete updated payload. This replaces payload fields while preserving the existing vector; it must not use an upsert that requires a replacement vector.
- a supplied vector means the text changed. After the same immediate owner-scoped recheck, the adapter updates both the vector and the complete updated payload.

The final mutation selector remains constrained by `user_id + memory_id` wherever the Qdrant operation supports filtered selection. Integration tests prove that metadata-only PATCH preserves vector-driven ranking while changing payload fields, text PATCH changes the stored vector and can change ranking, and a cross-user PATCH changes neither payload nor vector.

Integration tests create a memory for one user, attempt every operation on its ID through another user's path, and prove that cross-user PATCH, GET, search, list, and DELETE operations expose or mutate nothing. Qdrant point IDs are collection-wide, so the tests do not attempt to create the same point ID twice.

## 10. Semantic Search and Scores

### 10.1 Request semantics

Search accepts:

- non-empty `query`;
- `top_k` from 1 through 100, default 10;
- optional `score_threshold` from -1.0 through 1.0 for cosine similarity;
- optional exact-match `memory_type`;
- optional exact-match `source`;
- optional exact-match metadata conditions whose values are strings, integers, or booleans.

The query is embedded with `embed_query`, never `embed_documents`.

### 10.2 Qdrant query

`QdrantMemoryStore.search` passes all retrieval constraints into one `query_points` request:

- query vector;
- mandatory tenant filter;
- optional metadata/source/type conditions;
- `limit=top_k`;
- `score_threshold=score_threshold`;
- payload enabled;
- vectors disabled.

User isolation and thresholding therefore occur inside Qdrant, not after retrieval.

### 10.3 Score contract

Every returned search item contains `similarity_score`.

Rules:

- copy the Qdrant scored-point `score` into `similarity_score` as a Python float;
- do not round, normalize, clamp, percentage-format, or recompute it;
- preserve Qdrant's descending ranking for cosine search;
- never add a score to non-search memory responses;
- document that useful thresholds depend on the embedding model, query distribution, and dataset.

This contract permits the later evaluation layer to sweep thresholds such as 0.60, 0.75, and 0.85 and calculate precision/recall trade-offs without changing retrieval implementation.

## 11. Memory Service Behavior

### 11.1 Create

1. Validate user ID and request fields.
2. Generate a UUID version 4 and UTC timestamps.
3. Call `embed_documents([text])`.
4. Validate the resulting vector.
5. Persist the point using the store's documented Qdrant upsert operation.
6. Return the stored memory with HTTP 201.

### 11.2 Get and list

Get and list pass the route user ID directly to owner-scoped store methods. List uses Qdrant scroll pagination and returns an opaque cursor rather than offset pagination.

### 11.3 Search

1. Validate query parameters and filters.
2. Generate the query vector with `embed_query`.
3. Validate the vector.
4. Call the tenant-filtered store search.
5. Return ranked hits with their unchanged scores.

### 11.4 Patch

1. Perform the owner-scoped lookup.
2. Return `MemoryNotFound` if the owned record is absent.
3. Merge only mutable fields: `text`, `memory_type`, `source`, and `metadata`.
4. Reject an empty patch.
5. Re-embed when and only when `text` changes.
6. Set `updated_at` to the current UTC time.
7. Ask the store to recheck point ID plus tenant immediately before persistence and persist only the re-verified owned record.

`memory_id`, `user_id`, and `created_at` are immutable and absent from the patch model.

### 11.5 Delete

Delete uses an owner-scoped Qdrant selector. It returns HTTP 204 when an owned point was deleted and `MemoryNotFound` otherwise.

## 12. HTTP API

```text
POST   /users/{user_id}/memories
GET    /users/{user_id}/memories
POST   /users/{user_id}/memories/search
GET    /users/{user_id}/memories/{memory_id}
PATCH  /users/{user_id}/memories/{memory_id}
DELETE /users/{user_id}/memories/{memory_id}

GET    /health
GET    /ready
```

User IDs are normalized only by rejecting leading/trailing whitespace, empty values, and values longer than 128 characters. They remain case-sensitive opaque identifiers.

### 12.1 Create request

```json
{
  "text": "Prefers Python for backend development.",
  "memory_type": "preference",
  "source": "manual",
  "metadata": {
    "topic": "programming"
  }
}
```

The create schema contains no `memory_id` or `user_id` field. The user comes from the path and the server supplies the ID.

### 12.2 Search request

```json
{
  "query": "Which language does the user prefer?",
  "top_k": 5,
  "score_threshold": 0.75,
  "filters": {
    "memory_type": "preference",
    "source": "manual",
    "metadata": {
      "topic": "programming"
    }
  }
}
```

### 12.3 Search response

```json
{
  "items": [
    {
      "memory_id": "b768c631-e060-4ec1-a160-2cbb4be502d7",
      "user_id": "user_A",
      "text": "Prefers Python for backend development.",
      "memory_type": "preference",
      "source": "manual",
      "metadata": {
        "topic": "programming"
      },
      "created_at": "2026-08-27T10:30:00Z",
      "updated_at": "2026-08-27T10:30:00Z",
      "similarity_score": 0.8237164
    }
  ]
}
```

The API does not round `similarity_score` for display.

### 12.4 List pagination

List accepts `limit` from 1 through 100 and an optional opaque cursor. It returns:

```json
{
  "items": [],
  "next_cursor": null
}
```

The cursor encodes the Qdrant scroll offset as an opaque URL-safe value. Clients do not construct or inspect it.

## 13. Readiness and Lifecycle

`GET /health` is unchanged.

`GET /ready` checks:

- Qdrant is reachable within the configured global timeout;
- the memory collection exists;
- vector dimensions are 384;
- distance is cosine;
- collection metadata identifies the configured embedding model and schema version;
- required payload indexes exist.

Success returns HTTP 200:

```json
{
  "status": "ready",
  "dependencies": {
    "qdrant": {
      "status": "ready"
    }
  }
}
```

Failure returns HTTP 503:

```json
{
  "status": "not_ready",
  "dependencies": {
    "qdrant": {
      "status": "unavailable"
    }
  }
}
```

Raw infrastructure exception messages are logged but not returned.

The FastAPI lifespan constructs shared dependencies and attempts idempotent store initialization. If Qdrant is unavailable, the application remains live so `/health` can succeed and `/ready` can report 503. Memory endpoints return the mapped dependency failure until initialization succeeds after an application restart. A readiness GET never creates or changes infrastructure.

Docker Compose may gate the API container on Qdrant's container health for the normal local stack. Direct application startup remains tolerant of a missing Qdrant dependency so liveness and readiness retain distinct meanings.

## 14. Failure Model

Adapter exceptions are translated into application exceptions before reaching HTTP routes.

| Condition | HTTP | Stable public code |
| --- | ---: | --- |
| Malformed UUID, body, metadata, threshold, or filter | 422 | FastAPI validation detail |
| Missing or other-user memory | 404 | `memory_not_found` |
| Embedding runtime unavailable | 503 | `embedding_unavailable` |
| Invalid embedding dimensions or non-finite result | 503 | `embedding_result_invalid` |
| Qdrant unavailable or timed out | 503 | `memory_store_unavailable` |
| Collection dimension, metric, metadata, or index mismatch | 503 | `memory_store_misconfigured` |
| Unexpected internal failure | 500 | `internal_error` |

Each application error response contains a stable code and safe message. Infrastructure details and stack traces appear only in structured logs. Other-user resources deliberately use `memory_not_found` so storage behavior does not disclose point ownership. This does not replace caller authentication or authorization, which are out of scope.

## 15. Dependency Injection and Composition

The application composition root creates one embedding provider, one async Qdrant client, one Qdrant store, and one memory service. Routes obtain the service through a small FastAPI dependency function.

Tests override that dependency with real deterministic fakes. No general-purpose dependency injection container is introduced.

Configuration additions include:

- Qdrant collection name;
- Qdrant request timeout;
- embedding provider name, constrained to the implemented provider;
- embedding model name;
- embedding dimensions;
- embedding cache path.

Dimensions, model, distance, and collection schema are validated as a coherent configuration rather than independently trusted strings.

## 16. Testing Strategy

### 16.1 Unit tests

Unit tests require neither Docker nor model downloads:

- deterministic fake returns explicit vectors;
- document creation uses `embed_documents`;
- search uses `embed_query`;
- vector count, dimension, and finite-value validation;
- create generates one server-owned UUID4 without a pre-write lookup;
- metadata-only patch does not re-embed;
- text patch does re-embed;
- empty patch is rejected;
- owner lookup occurs before update persistence;
- missing and other-user updates do not write;
- store and embedding failures map to application errors;
- raw similarity scores survive service and HTTP serialization unchanged.

### 16.2 API tests

API tests use HTTPX ASGI transport and dependency overrides:

- create, get, list, search, patch, and delete contracts;
- path-based user ownership;
- validation of text, IDs, top-k, thresholds, and flat metadata;
- 404 equivalence for missing and other-user resources;
- 503 mapping without raw infrastructure details;
- `/health` remains successful when Qdrant is unavailable;
- `/ready` returns typed 200 and 503 responses;
- search responses require `similarity_score`.

### 16.3 Qdrant integration tests

Integration tests use the real Compose Qdrant service and deterministic embeddings. They use isolated collection names and remove only those test collections during teardown.

Coverage includes:

- collection creation and repeat initialization;
- vector size, distance, metadata, and payload-index verification;
- create and owner-scoped get;
- cursor-based owner-scoped list;
- tenant-filtered search;
- known-vector cosine ranking;
- top-k behavior;
- server-side score thresholding;
- exact preservation of returned Qdrant scores;
- type, source, and metadata filters;
- owner-scoped text and metadata updates;
- update-induced re-ranking;
- owner-scoped deletion;
- missing records;
- cross-user attempts for every operation;
- Qdrant unavailability and readiness mapping.

Known test vectors make score expectations hand-checkable. Tests assert descending order, threshold compliance, and absence of all cross-tenant points.

### 16.4 FastEmbed tests

The adapter is unit-tested with an injected model double. Tests prove `embed_query` consumes `TextEmbedding.query_embed(...)` and `embed_documents` consumes `TextEmbedding.passage_embed(...)`; the generic FastEmbed `embed(...)` method is not used for these retrieval paths. The tests pass unmodified text into the adapter and assert that application code adds no manual query or passage prefixes.

A separate opt-in smoke test may load the real model and verify 384 finite values for both query and document inputs. The default suite never requires an external paid API or a network model download.

## 17. Docker and Runtime Changes

The application image installs `qdrant-client` and `fastembed`. During the Docker build, it loads `BAAI/bge-small-en-v1.5` into a fixed cache directory retained in the image.

Compose changes:

- configure the collection, embedding model, dimensions, cache path, and Qdrant timeout;
- optionally gate API startup on Qdrant container health for the standard local stack;
- retain Qdrant's independent container health check and volume;
- update the API container health check to continue calling `/health`, not `/ready`.

The API health check remains liveness-oriented so temporary Qdrant failure does not cause Docker to misclassify the application process itself as dead.

## 18. Mem0 Decision

Mem0 is not installed or integrated in Phase 2.

Mem0's current OSS layer can configure its own LLM, embedder, vector store, reranker, and history storage. Making it primary now would duplicate or hide the direct FastEmbed-to-Qdrant path and introduce LLM-driven behavior excluded from this phase.

Mem0 will be reconsidered during the memory-intelligence phase as an optional orchestration adapter for extraction, update decisions, and history. The application-owned retrieval path will remain independently usable and evaluable even if that adapter is later added.

## 19. Planned File Changes

```text
app/
├── api/
│   ├── errors.py
│   ├── memories.py
│   └── readiness.py
├── core/
│   ├── config.py
│   └── dependencies.py
├── embeddings/
│   ├── base.py
│   └── fastembed.py
├── memory/
│   ├── filters.py
│   ├── models.py
│   ├── qdrant.py
│   └── store.py
├── models/
│   ├── memory.py
│   └── readiness.py
├── services/
│   └── memory.py
└── main.py

tests/
├── api/
├── fakes/
├── integration/
└── unit/
```

Existing Phase 1 tests remain in place unless moving one is required to share a fixture; unrelated reorganization is excluded.

## 20. Phase 2 Completion Criteria

Phase 2 is complete only when:

1. All unit and API tests pass without Docker or model downloads.
2. All Qdrant integration tests pass against the pinned Compose service.
3. The application image builds with the FastEmbed model preloaded.
4. Compose configuration validates.
5. The API and Qdrant containers reach healthy states.
6. `/health` remains independent of Qdrant.
7. `/ready` accurately reports Qdrant and schema readiness.
8. Every search is filtered by user inside Qdrant, providing storage-level tenant isolation without claiming HTTP caller authorization.
9. Cross-user get, list, search, patch, and delete tests pass.
10. Search results retain raw, unrounded Qdrant similarity scores.
11. Server-side top-k, score-threshold, and metadata-filter tests pass.
12. README documentation describes the explicit retrieval pipeline, API, score semantics, limitations, and verified commands.

No Phase 3–5 functionality may be claimed as implemented.
