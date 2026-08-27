# Adaptive AI Memory Agent

A production-oriented Phase 2 foundation for persistent, semantically searchable user memories. The service embeds memory text with FastEmbed, stores vectors and payloads in Qdrant, and returns Qdrant's raw cosine similarity scores for later retrieval evaluation.

## Current status and data flow

Phase 2 implements typed memory CRUD, semantic search, storage-level tenant partitioning, readiness, containers, and automated tests.

```text
memory text -> FastEmbed passage_embed -> 384-d vector -> Qdrant point + payload
query -> FastEmbed query_embed -> 384-d vector
      -> Qdrant cosine search + mandatory user_id filter + server-side threshold
      -> ranked memories + raw similarity_score
```

The application does not hardcode model prefixes. `MemoryService` owns use-case sequencing, UUID4 creation, timestamps, and vector validation. `FastEmbedEmbeddingProvider` owns model-aware query/passage embedding. `QdrantMemoryStore` owns collection schema, payload conversion, tenant filters, pagination, mutations, and scored search.

## Setup

Requirements: Python 3.12 and Docker Compose v2. With `uv`:

```powershell
uv python install 3.12
uv sync --python 3.12 --extra dev
docker compose config --quiet
docker compose up --build -d
docker compose ps
```

The application image preloads `BAAI/bge-small-en-v1.5` into `/opt/fastembed-cache` at build time. A successfully built image does not download the model during normal startup. Qdrant data persists in the `qdrant_storage` volume across ordinary `down` and `up` cycles.

## Memory API

```text
POST   /users/{user_id}/memories
GET    /users/{user_id}/memories
POST   /users/{user_id}/memories/search
GET    /users/{user_id}/memories/{memory_id}
PATCH  /users/{user_id}/memories/{memory_id}
DELETE /users/{user_id}/memories/{memory_id}
```

Create a memory; the server generates `memory_id`:

```powershell
curl.exe -X POST http://localhost:8000/users/user_A/memories -H "Content-Type: application/json" -d '{"text":"Prefers Python for backend development.","memory_type":"preference","source":"manual","metadata":{"topic":"programming"}}'
```

Search with server-side thresholding:

```powershell
curl.exe -X POST http://localhost:8000/users/user_A/memories/search -H "Content-Type: application/json" -d '{"query":"Which language does the user prefer?","top_k":5,"score_threshold":0.75,"filters":{"memory_type":"preference","metadata":{"topic":"programming"}}}'
```

Search responses flatten each memory and retain Qdrant's unrounded score:

```json
{
  "items": [{
    "memory_id": "b768c631-e060-4ec1-a160-2cbb4be502d7",
    "user_id": "user_A",
    "text": "Prefers Python for backend development.",
    "memory_type": "preference",
    "source": "manual",
    "metadata": {"topic": "programming"},
    "created_at": "2026-08-27T00:00:00Z",
    "updated_at": "2026-08-27T00:00:00Z",
    "similarity_score": 0.823716402053833
  }]
}
```

`similarity_score` is copied as a raw Python float. The service does not clamp, normalize, recompute, round, percentage-format, or post-filter it. Useful thresholds depend on the model, query distribution, and dataset; the evaluation phase can sweep values such as 0.60, 0.75, and 0.85 to measure precision/recall trade-offs.

Metadata is flat JSON with at most 20 entries. Stored values may be strings, integers, finite floats, booleans, or null. Search metadata filters support exact string, integer, and boolean values only.

PATCH accepts `text`, `memory_type`, `source`, and `metadata`. Metadata-only PATCH preserves the vector and replaces the complete payload after an owner-scoped recheck. Text PATCH generates a new passage embedding and updates vector plus payload.

## Tenant partitioning and authentication limitation

Every Qdrant get, list, search, update, and delete selection includes `user_id`; the shared collection has a tenant keyword index with `is_tenant=true`. Missing and other-user IDs have the same 404 behavior.

This is user-scoped retrieval, tenant-scoped data partitioning, and storage-level tenant isolation—not complete authorization or secure multitenancy. Phase 2 has no authentication binding the caller to `{user_id}`. A trusted identity layer is required before exposing the API as a production multi-user service.

## Liveness and readiness

```powershell
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/ready
```

`GET /health` is lightweight application liveness and does not contact Qdrant. `GET /ready` checks Qdrant collection availability and schema. If Qdrant is unavailable or misconfigured, `/ready` returns 503 while `/health` remains 200. Qdrant also has an independent Docker health check.

## Configuration

| Variable | Default |
| --- | --- |
| `AAMA_QDRANT_URL` | `http://localhost:6333` |
| `AAMA_QDRANT_COLLECTION` | `adaptive_memories_v1` |
| `AAMA_QDRANT_TIMEOUT_SECONDS` | `5.0` |
| `AAMA_EMBEDDING_PROVIDER` | `fastembed` |
| `AAMA_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` |
| `AAMA_EMBEDDING_DIMENSIONS` | `384` |
| `AAMA_EMBEDDING_CACHE_PATH` | `/opt/fastembed-cache` |

## Verification commands

```powershell
# Default unit, API, configuration, and container-contract suite
uv run pytest -v

# Real Qdrant and running-API integration suite
$env:AAMA_REQUIRE_QDRANT_TESTS='1'
uv run pytest -m integration tests/integration -v

# Real FastEmbed model smoke test
uv run pytest -m model tests/model/test_fastembed_smoke.py -v

docker compose config --quiet
docker compose ps
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/ready
docker inspect --format '{{.State.Health.Status}}' (docker compose ps -q qdrant)
```

The default suite excludes `integration` and `model`, so it needs neither Docker nor a model download.

## Phase 2 limits

There is no LLM, agent orchestration, authenticated identity binding, access-control policy, semantic duplicate detection, conflict resolution, supersession, memory history, or evaluated threshold recommendation. Mem0 remains deferred to the memory-intelligence phase. This project does not claim model retraining or self-learning.

Recommended Phase 3 order: authenticated-principal design, LLM/agent interfaces, memory-aware context assembly, explicit provenance, then end-to-end agent tests. Mem0 and memory-intelligence policies should remain a later, separately reviewed phase.

## Design records

- [Phase 1 design](docs/superpowers/specs/2026-08-27-adaptive-ai-memory-agent-phase-1-design.md)
- [Phase 1 implementation plan](docs/superpowers/plans/2026-08-27-adaptive-ai-memory-agent-phase-1.md)
- [Phase 2 design](docs/superpowers/specs/2026-08-27-adaptive-ai-memory-agent-phase-2-design.md)
- [Phase 2 implementation plan](docs/superpowers/plans/2026-08-27-adaptive-ai-memory-agent-phase-2.md)
