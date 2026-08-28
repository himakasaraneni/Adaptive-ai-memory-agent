# Phase 4 Verification Record

Phase 4 adds a post-generation, user-grounded memory lifecycle while preserving pre-turn retrieval semantics and raw Qdrant scores.

## Verified contracts

- Response generation finishes before extraction or mutation.
- The extractor receives only the original user message.
- Obvious credentials are blocked before the provider and storage.
- Search, matching, and list operations are active-only and user-scoped in Qdrant.
- Duplicate decisions do not write; supersession preserves an owner-scoped chain.
- Schema v1→v2 migration is idempotent and preserves stored vectors.
- Lifecycle failures preserve the generated answer and return a safe degraded result.
- `AAMA_MEMORY_AUTO_WRITE=false` skips lifecycle provider and writes.

## Commands

```powershell
uv sync --python 3.12 --extra dev
uv run pytest -q

docker compose up -d qdrant
$env:AAMA_REQUIRE_QDRANT_TESTS='1'
uv run pytest -q -m integration

uv run pytest -q -m model tests/model/test_fastembed_smoke.py
docker compose config --quiet
docker compose build api
docker compose run --rm api python -m app.memory.migrate
docker compose up -d
curl.exe http://127.0.0.1:8000/health
curl.exe http://127.0.0.1:8000/ready
docker compose ps
```

The optional hosted memory-intelligence smoke requires `AAMA_LLM_API_KEY` and is intentionally excluded from default verification.

## Operational caveats

Supersession spans two Qdrant mutations and is not ACID. A failure after new-point creation returns degraded, leaves linked state available for repair, and does not claim success. The secret guard handles obvious credential disclosures only. `{user_id}` is storage partitioning, not authenticated authorization.
