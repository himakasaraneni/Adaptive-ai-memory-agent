# Qdrant container

Qdrant is configured in the repository-level `docker-compose.yml`. Its data is persisted in the `qdrant_storage` named volume, and its container health check is independent of the FastAPI liveness endpoint.
