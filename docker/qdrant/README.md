# Qdrant container

Qdrant `v1.19.0` is configured in the repository-level `docker-compose.yml`. Its data persists in the `qdrant_storage` named volume, and its container health check is independent of FastAPI liveness.

Phase 2 creates `adaptive_memories_v1` with a 384-dimensional cosine vector, collection metadata identifying `BAAI/bge-small-en-v1.5`, and keyword indexes for `user_id`, `memory_type`, and `source`. The `user_id` index uses `is_tenant=true`.

Every memory selection includes a Qdrant-side user filter. This provides storage-level tenant isolation, but the HTTP API does not authenticate callers or bind an identity to the path user.

```powershell
docker compose config --quiet
docker compose up -d qdrant
docker compose ps
curl.exe http://localhost:6333/healthz
docker inspect --format '{{.State.Health.Status}}' (docker compose ps -q qdrant)
```
