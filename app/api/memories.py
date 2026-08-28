"""User-scoped memory HTTP routes."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Path, Query, Response
from pydantic import AfterValidator

from app.core.dependencies import MemoryServiceDep
from app.memory.filters import MemoryFilters
from app.models.memory import (
    CreateMemoryRequest,
    MemoryListResponse,
    MemoryHistoryResponse,
    MemoryResponse,
    MemorySearchResponse,
    PatchMemoryRequest,
    ScoredMemoryResponse,
    SearchMemoryRequest,
)


def _validate_user_id(value: str) -> str:
    if value != value.strip():
        raise ValueError("user_id cannot contain surrounding whitespace")
    return value


UserId = Annotated[
    str,
    Path(min_length=1, max_length=128),
    AfterValidator(_validate_user_id),
]


def create_memories_router() -> APIRouter:
    router = APIRouter(prefix="/users/{user_id}/memories", tags=["memories"])

    @router.post("", response_model=MemoryResponse, status_code=201)
    async def create_memory(user_id: UserId, request: CreateMemoryRequest, service: MemoryServiceDep):
        return MemoryResponse.from_domain(await service.create(user_id, request.to_command()))

    @router.get("", response_model=MemoryListResponse)
    async def list_memories(
        user_id: UserId,
        service: MemoryServiceDep,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        cursor: str | None = None,
        memory_type: str | None = None,
        source: str | None = None,
    ) -> MemoryListResponse:
        page = await service.list(
            user_id,
            limit=limit,
            cursor=cursor,
            filters=MemoryFilters(memory_type=memory_type, source=source),
        )
        return MemoryListResponse(
            items=[MemoryResponse.from_domain(item) for item in page.items],
            next_cursor=page.next_cursor,
        )

    @router.post("/search", response_model=MemorySearchResponse)
    async def search_memories(user_id: UserId, request: SearchMemoryRequest, service: MemoryServiceDep):
        results = await service.search(user_id, request.to_command())
        return MemorySearchResponse(
            items=[ScoredMemoryResponse.from_domain(item) for item in results]
        )

    @router.get("/{memory_id}/history", response_model=MemoryHistoryResponse)
    async def memory_history(user_id: UserId, memory_id: UUID, service: MemoryServiceDep):
        items = await service.history(user_id, memory_id)
        return MemoryHistoryResponse(items=[MemoryResponse.from_domain(item) for item in items])

    @router.get("/{memory_id}", response_model=MemoryResponse)
    async def get_memory(user_id: UserId, memory_id: UUID, service: MemoryServiceDep):
        return MemoryResponse.from_domain(await service.get(user_id, memory_id))

    @router.patch("/{memory_id}", response_model=MemoryResponse)
    async def patch_memory(
        user_id: UserId,
        memory_id: UUID,
        request: PatchMemoryRequest,
        service: MemoryServiceDep,
    ):
        return MemoryResponse.from_domain(
            await service.patch(user_id, memory_id, request.to_command())
        )

    @router.delete("/{memory_id}", status_code=204)
    async def delete_memory(user_id: UserId, memory_id: UUID, service: MemoryServiceDep) -> Response:
        await service.delete(user_id, memory_id)
        return Response(status_code=204)

    return router
