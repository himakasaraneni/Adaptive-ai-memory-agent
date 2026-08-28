"""Qdrant-backed memory persistence with storage-level tenant isolation."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

from pydantic import ValidationError
from qdrant_client import AsyncQdrantClient
from qdrant_client.http import models
from qdrant_client.http.exceptions import ApiException

from app.core.errors import MemoryStoreMisconfigured, MemoryStoreUnavailable
from app.memory.filters import DependencyReadiness, MemoryFilters, MemoryPage
from app.memory.models import Memory, MemoryStatus, ScoredMemory


class QdrantMemoryStore:
    def __init__(
        self,
        client: AsyncQdrantClient,
        collection_name: str,
        *,
        dimensions: int,
        embedding_model: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.client = client
        self.collection_name = collection_name
        self.dimensions = dimensions
        self.embedding_model = embedding_model

    @property
    def collection_metadata(self) -> dict[str, object]:
        return {
            "embedding_model": self.embedding_model,
            "embedding_dimensions": self.dimensions,
            "distance": "Cosine",
            "schema_version": 2,
        }

    async def initialize(self) -> None:
        try:
            exists = await self.client.collection_exists(self.collection_name)
            if exists:
                self._verify_collection(await self.client.get_collection(self.collection_name))
                return
            await self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.dimensions, distance=models.Distance.COSINE
                ),
                metadata=self.collection_metadata,
            )
            await self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="user_id",
                field_schema=models.KeywordIndexParams(
                    type=models.KeywordIndexType.KEYWORD, is_tenant=True
                ),
                wait=True,
            )
            for field_name in ("memory_type", "source", "memory_status"):
                await self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            self._verify_collection(await self.client.get_collection(self.collection_name))
        except MemoryStoreMisconfigured:
            raise
        except Exception as exc:
            raise MemoryStoreUnavailable(exc) from exc

    async def migrate_to_v2(self, *, page_size: int = 100) -> None:
        """Idempotently backfill lifecycle state and publish schema metadata last."""
        try:
            if not await self.client.collection_exists(self.collection_name):
                raise MemoryStoreMisconfigured()
            info = await self.client.get_collection(self.collection_name)
            vectors = info.config.params.vectors
            if not isinstance(vectors, models.VectorParams) or vectors.size != self.dimensions or vectors.distance != models.Distance.COSINE:
                raise MemoryStoreMisconfigured()
            offset = None
            while True:
                points, offset = await self.client.scroll(collection_name=self.collection_name, limit=page_size, offset=offset, with_payload=True, with_vectors=False)
                missing = [point.id for point in points if "memory_status" not in (point.payload or {})]
                if missing:
                    await self.client.set_payload(collection_name=self.collection_name, payload={"memory_status": MemoryStatus.ACTIVE.value}, points=missing, wait=True)
                if offset is None:
                    break
            await self.client.create_payload_index(collection_name=self.collection_name, field_name="memory_status", field_schema=models.PayloadSchemaType.KEYWORD, wait=True)
            verify_offset = None
            while True:
                verify_points, verify_offset = await self.client.scroll(collection_name=self.collection_name, limit=page_size, offset=verify_offset, with_payload=True, with_vectors=False)
                for point in verify_points:
                    _point_to_memory(point)
                if verify_offset is None:
                    break
            await self.client.update_collection(collection_name=self.collection_name, metadata=self.collection_metadata)
            self._verify_collection(await self.client.get_collection(self.collection_name))
        except MemoryStoreMisconfigured:
            raise
        except Exception as exc:
            raise MemoryStoreUnavailable(exc) from exc

    async def readiness(self) -> DependencyReadiness:
        try:
            if not await self.client.collection_exists(self.collection_name):
                return DependencyReadiness(status="unavailable")
            self._verify_collection(await self.client.get_collection(self.collection_name))
        except MemoryStoreMisconfigured:
            return DependencyReadiness(status="misconfigured")
        except Exception:
            return DependencyReadiness(status="unavailable")
        return DependencyReadiness(status="ready")

    async def create(self, memory: Memory, vector: Sequence[float]) -> Memory:
        try:
            await self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    models.PointStruct(
                        id=memory.memory_id,
                        vector=list(vector),
                        payload=_memory_to_payload(memory),
                    )
                ],
                wait=True,
            )
            return memory
        except Exception as exc:
            raise MemoryStoreUnavailable(exc) from exc

    async def get(self, user_id: str, memory_id: UUID) -> Memory | None:
        try:
            points, _ = await self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=_owner_filter(user_id, memory_id),
                limit=1,
                with_payload=True,
                with_vectors=False,
            )
            return None if not points else _point_to_memory(points[0])
        except (ValidationError, KeyError, TypeError, ValueError) as exc:
            raise MemoryStoreMisconfigured(exc) from exc
        except Exception as exc:
            raise MemoryStoreUnavailable(exc) from exc

    async def list(
        self,
        user_id: str,
        *,
        limit: int,
        cursor: str | None,
        filters: MemoryFilters | None,
    ) -> MemoryPage:
        try:
            points, next_offset = await self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=_selection_filter(user_id, filters),
                limit=limit,
                offset=_decode_cursor(cursor),
                with_payload=True,
                with_vectors=False,
            )
            return MemoryPage(
                items=[_point_to_memory(point) for point in points],
                next_cursor=_encode_cursor(next_offset),
            )
        except (ValidationError, KeyError, TypeError, ValueError) as exc:
            raise MemoryStoreMisconfigured(exc) from exc
        except Exception as exc:
            raise MemoryStoreUnavailable(exc) from exc

    async def search(
        self,
        user_id: str,
        query_vector: Sequence[float],
        *,
        top_k: int,
        score_threshold: float | None,
        filters: MemoryFilters | None,
    ) -> list[ScoredMemory]:
        try:
            response = await self.client.query_points(
                collection_name=self.collection_name,
                query=list(query_vector),
                query_filter=_selection_filter(user_id, filters),
                limit=top_k,
                score_threshold=score_threshold,
                with_payload=True,
                with_vectors=False,
            )
            return [
                ScoredMemory(
                    memory=_point_to_memory(point),
                    similarity_score=float(point.score),
                )
                for point in response.points
            ]
        except (ValidationError, KeyError, TypeError, ValueError) as exc:
            raise MemoryStoreMisconfigured(exc) from exc
        except Exception as exc:
            raise MemoryStoreUnavailable(exc) from exc

    async def update(
        self,
        user_id: str,
        memory_id: UUID,
        memory: Memory,
        vector: Sequence[float] | None,
    ) -> Memory | None:
        try:
            # This lookup is intentionally adjacent to the mutation. It repeats the
            # service lookup and protects callers that use the adapter directly.
            if await self.get(user_id, memory_id) is None:
                return None
            owner_filter = _owner_filter(user_id, memory_id)
            payload = _memory_to_payload(memory)
            if vector is None:
                await self.client.overwrite_payload(
                    collection_name=self.collection_name,
                    payload=payload,
                    points=owner_filter,
                    wait=True,
                )
            else:
                await self.client.upsert(
                    collection_name=self.collection_name,
                    points=[
                        models.PointStruct(
                            id=memory_id, vector=list(vector), payload=payload
                        )
                    ],
                    update_filter=owner_filter,
                    wait=True,
                )
            return memory
        except (MemoryStoreMisconfigured, MemoryStoreUnavailable):
            raise
        except Exception as exc:
            raise MemoryStoreUnavailable(exc) from exc

    async def delete(self, user_id: str, memory_id: UUID) -> bool:
        try:
            if await self.get(user_id, memory_id) is None:
                return False
            await self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=_owner_filter(user_id, memory_id)
                ),
                wait=True,
            )
            return True
        except (MemoryStoreMisconfigured, MemoryStoreUnavailable):
            raise
        except Exception as exc:
            raise MemoryStoreUnavailable(exc) from exc

    def _verify_collection(self, info: models.CollectionInfo) -> None:
        vectors = info.config.params.vectors
        required_indexes = {"user_id", "memory_type", "source", "memory_status"}
        try:
            valid = (
                isinstance(vectors, models.VectorParams)
                and vectors.size == self.dimensions
                and vectors.distance == models.Distance.COSINE
                and info.config.metadata == self.collection_metadata
                and required_indexes <= set(info.payload_schema)
                and info.payload_schema["user_id"].params.is_tenant is True
            )
        except (AttributeError, KeyError, TypeError):
            valid = False
        if not valid:
            raise MemoryStoreMisconfigured()


def _owner_filter(user_id: str, memory_id: UUID | None = None) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))
    ]
    if memory_id is not None:
        must.append(models.HasIdCondition(has_id=[memory_id]))
    return models.Filter(must=must)


def _selection_filter(user_id: str, filters: MemoryFilters | None) -> models.Filter:
    result = _owner_filter(user_id)
    must = list(result.must or [])
    must.append(models.FieldCondition(key="memory_status", match=models.MatchValue(value=MemoryStatus.ACTIVE.value)))
    if filters is not None:
        if filters.memory_type is not None:
            must.append(models.FieldCondition(key="memory_type", match=models.MatchValue(value=filters.memory_type)))
        if filters.source is not None:
            must.append(models.FieldCondition(key="source", match=models.MatchValue(value=filters.source)))
        must.extend(
            models.FieldCondition(key=f"metadata.{key}", match=models.MatchValue(value=value))
            for key, value in filters.metadata.items()
        )
    return models.Filter(must=must)


def _memory_to_payload(memory: Memory) -> dict[str, object]:
    return {
        "user_id": memory.user_id,
        "text": memory.text,
        "memory_type": memory.memory_type,
        "source": memory.source,
        "metadata": memory.metadata,
        "created_at": memory.created_at.isoformat(),
        "updated_at": memory.updated_at.isoformat(),
        "memory_status": memory.memory_status.value,
        "supersedes": str(memory.supersedes) if memory.supersedes else None,
        "superseded_by": str(memory.superseded_by) if memory.superseded_by else None,
        "superseded_at": memory.superseded_at.isoformat() if memory.superseded_at else None,
    }


def _point_to_memory(point: models.Record | models.ScoredPoint) -> Memory:
    payload = point.payload or {}
    return Memory(memory_id=point.id, **payload)


def _encode_cursor(offset: int | str | UUID | None) -> str | None:
    if offset is None:
        return None
    return base64.urlsafe_b64encode(str(offset).encode()).decode().rstrip("=")


def _decode_cursor(cursor: str | None) -> str | None:
    if cursor is None:
        return None
    try:
        padding = "=" * (-len(cursor) % 4)
        return base64.urlsafe_b64decode((cursor + padding).encode()).decode()
    except Exception as exc:
        raise ValueError("invalid cursor") from exc
