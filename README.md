# Adaptive AI Memory Agent

A production-oriented Phase 3 memory-augmented conversational agent. The service embeds and retrieves user-scoped memories with FastEmbed and Qdrant, safely assembles bounded untrusted context, and generates stateless answers through an OpenAI Responses API adapter. Chat responses retain the exact memory provenance and raw cosine similarity scores needed for later retrieval evaluation.

## Current status and data flow

Phase 3 implements typed memory CRUD, semantic search, storage-level tenant partitioning, bounded retrieval-augmented chat, explicit provenance and timings, readiness, containers, and automated tests.

```text
memory text -> FastEmbed passage_embed -> 384-d vector -> Qdrant point + payload
query -> FastEmbed query_embed -> 384-d vector
      -> Qdrant cosine search + mandatory user_id filter + server-side threshold
      -> ranked memories + raw similarity_score
user message -> ChatAgent -> MemoryService.search -> ContextBuilder
             -> LLMProvider -> answer + exact used memories + timings
```

The application does not hardcode model prefixes. `MemoryService` owns memory use cases and retrieval. `FastEmbedEmbeddingProvider` owns model-aware query/passage embedding. `QdrantMemoryStore` owns collection schema, tenant filters, mutations, and raw scored search. `ChatAgent` orchestrates retrieval and generation, `ContextBuilder` safely selects and quotes untrusted memory data, and `LLMProvider` isolates the hosted-model SDK.

## Setup

Requirements: Python 3.12 and Docker Compose v2. With `uv`:

```powershell
uv python install 3.12
uv sync --python 3.12 --extra dev
docker compose config --quiet
docker compose up --build -d
docker compose ps
```

Copy `.env.example` to `.env` and set `AAMA_LLM_API_KEY` to enable hosted chat. Never commit the key. The service and both health endpoints start without a key; chat then returns the stable `llm_misconfigured` 503 response.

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

## Chat API

```text
POST /users/{user_id}/chat
```

```powershell
curl.exe -X POST http://localhost:8000/users/user_A/chat -H "Content-Type: application/json" -d '{"message":"What programming language do I prefer?","top_k":5,"score_threshold":0.65}'
```

Example response shape:

```json
{
  "answer": "You prefer Python.",
  "memories": [{
    "memory_id": "b768c631-e060-4ec1-a160-2cbb4be502d7",
    "text": "Prefers Python for backend development.",
    "memory_type": "preference",
    "source": "manual",
    "metadata": {"topic": "programming"},
    "similarity_score": 0.823716402053833
  }],
  "timings_ms": {"retrieval": 12.34, "generation": 85.67, "total": 98.42}
}
```

`top_k` is 1–20 (default 5), and `score_threshold` is -1.0–1.0 (default 0.65). Retrieval uses the message unchanged as the FastEmbed query input. Context includes ranked whole memory blocks until the character budget is reached; the next block is excluded rather than truncated. Memory text and metadata are escaped and explicitly labeled untrusted reference data. Provenance contains exactly the blocks supplied to the model, in order, with unrounded Qdrant scores. When nothing qualifies, the model receives an explicit no-memory statement and the response contains an empty `memories` list.

The production adapter uses the official asynchronous [OpenAI Responses API](https://platform.openai.com/docs/api-reference/responses/create), sends system rules as `instructions`, disables response storage with `store=false`, applies an explicit timeout and output-token limit, and reads the SDK's `output_text`. The default model is [GPT-5 mini](https://platform.openai.com/docs/models/gpt-5-mini). Provider failures are translated to stable 503 responses; upstream payloads and secrets are never returned.

Chat is read-only. It never creates, patches, deletes, extracts, or automatically saves memories. The deterministic provider under `tests/fakes` exists only for repeatable tests and credential-free integration demonstrations; application production wiring always selects the OpenAI adapter or the safe missing-configuration provider.

## Tenant partitioning and authentication limitation

Every Qdrant get, list, search, update, and delete selection includes `user_id`; the shared collection has a tenant keyword index with `is_tenant=true`. Missing and other-user IDs have the same 404 behavior.

This is user-scoped retrieval, tenant-scoped data partitioning, and storage-level tenant isolation—not complete authorization or secure multitenancy. Phase 3 has no authentication binding the caller to `{user_id}`. A trusted identity layer is required before exposing the API as a production multi-user service.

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
| `AAMA_LLM_API_KEY` | unset; required for hosted chat |
| `AAMA_LLM_MODEL` | `gpt-5-mini` |
| `AAMA_LLM_TIMEOUT_SECONDS` | `30` |
| `AAMA_LLM_MAX_OUTPUT_TOKENS` | `512` |
| `AAMA_CHAT_DEFAULT_TOP_K` | `5` |
| `AAMA_CHAT_DEFAULT_SCORE_THRESHOLD` | `0.65` |
| `AAMA_CHAT_CONTEXT_MAX_CHARS` | `8000` |
| `AAMA_CHAT_MESSAGE_MAX_CHARS` | `4000` |

## Verification commands

```powershell
# Default unit, API, configuration, and container-contract suite
uv run pytest -v

# Real FastEmbed, Qdrant, and running-API integration suite
$env:AAMA_REQUIRE_QDRANT_TESTS='1'
uv run pytest -m integration tests/integration -v

# Real FastEmbed model smoke test
uv run pytest -m model tests/model/test_fastembed_smoke.py -v

# Optional live OpenAI smoke test (incurs a small API charge)
$env:AAMA_LLM_API_KEY='your-key'
uv run pytest -m llm tests/llm/test_openai_smoke.py -v

# Credential-free demo: real FastEmbed/Qdrant retrieval, deterministic generation
uv run python scripts/phase3_demo.py

docker compose config --quiet
docker compose ps
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/ready
docker inspect --format '{{.State.Health.Status}}' (docker compose ps -q qdrant)
```

The default suite excludes `integration`, `model`, and `llm`, so it needs neither Docker, a model download, nor hosted credentials.

## Phase 3 limits

There is no automatic memory extraction/writeback, Mem0, authenticated identity binding, access-control policy, conversation history, conflict resolution, supersession, semantic duplicate handling, UI, or evaluated threshold recommendation. The deterministic integration generator is not presented as a production model. This project does not claim model retraining or self-learning.

Recommended Phase 4 order: define an evaluated memory-intelligence contract first; add offline datasets and retrieval metrics; establish duplicate/conflict/supersession policies; then consider explicit, reviewable memory extraction and writeback. Authentication should be treated as an independent production-hardening track.

## Design records

- [Phase 1 design](docs/superpowers/specs/2026-08-27-adaptive-ai-memory-agent-phase-1-design.md)
- [Phase 1 implementation plan](docs/superpowers/plans/2026-08-27-adaptive-ai-memory-agent-phase-1.md)
- [Phase 2 design](docs/superpowers/specs/2026-08-27-adaptive-ai-memory-agent-phase-2-design.md)
- [Phase 2 implementation plan](docs/superpowers/plans/2026-08-27-adaptive-ai-memory-agent-phase-2.md)
- [Phase 3 design](docs/superpowers/specs/2026-08-28-adaptive-ai-memory-agent-phase-3-design.md)
- [Phase 3 implementation plan](docs/superpowers/plans/2026-08-28-adaptive-ai-memory-agent-phase-3.md)
- [Phase 3 verification record](docs/phase3-verification.md)
