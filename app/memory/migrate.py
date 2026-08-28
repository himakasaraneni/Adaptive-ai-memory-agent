"""Container-available entry point for the explicit Phase 4 migration."""

import asyncio

from qdrant_client import AsyncQdrantClient

from app.core.config import Settings
from app.memory.qdrant import QdrantMemoryStore


async def migrate(settings: Settings | None = None) -> None:
    resolved = settings or Settings()
    client = AsyncQdrantClient(url=str(resolved.qdrant_url), timeout=resolved.qdrant_timeout_seconds)
    try:
        await QdrantMemoryStore(client, resolved.qdrant_collection, dimensions=resolved.embedding_dimensions, embedding_model=resolved.embedding_model).migrate_to_v2()
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(migrate())
    print("Phase 4 Qdrant migration complete")
