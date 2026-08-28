"""Explicit, idempotent Phase 3 -> Phase 4 Qdrant migration."""

import asyncio

from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.memory.qdrant import QdrantMemoryStore


async def main() -> None:
    settings = Settings()
    client = AsyncQdrantClient(url=str(settings.qdrant_url), timeout=settings.qdrant_timeout_seconds)
    try:
        store = QdrantMemoryStore(client, settings.qdrant_collection, dimensions=settings.embedding_dimensions, embedding_model=settings.embedding_model)
        await store.migrate_to_v2()
        print("Phase 4 Qdrant migration complete")
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
