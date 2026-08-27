"""Lightweight application liveness route."""

from fastapi import APIRouter

from app.core.config import Settings
from app.models.health import HealthResponse


def create_health_router(settings: Settings) -> APIRouter:
    """Create a liveness router bound to immutable application settings."""

    router = APIRouter(tags=["health"])

    @router.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            service=settings.app_name,
            environment=settings.environment,
        )

    return router

