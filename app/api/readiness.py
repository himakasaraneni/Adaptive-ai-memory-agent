"""External-dependency readiness route, separate from liveness."""

from fastapi import APIRouter, Response

from app.core.dependencies import MemoryStoreDep
from app.models.readiness import ReadinessResponse


def create_readiness_router() -> APIRouter:
    router = APIRouter(tags=["health"])

    @router.get("/ready", response_model=ReadinessResponse)
    async def ready(store: MemoryStoreDep, response: Response) -> ReadinessResponse:
        dependency = await store.readiness()
        if dependency.status != "ready":
            response.status_code = 503
            return ReadinessResponse(
                status="not_ready", dependencies={"qdrant": dependency.status}
            )
        return ReadinessResponse(status="ready", dependencies={"qdrant": "ready"})

    return router
