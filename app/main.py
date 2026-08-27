"""FastAPI application composition root."""

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from app.api.health import create_health_router
from app.api.errors import install_exception_handlers
from app.api.memories import create_memories_router
from app.api.readiness import create_readiness_router
from app.core.config import Settings, get_settings
from app.core.dependencies import build_dependencies
from app.core.logging import configure_logging


def create_app(
    settings: Settings | None = None,
    *,
    memory_service: Any | None = None,
    memory_store: Any | None = None,
) -> FastAPI:
    """Create an application using explicit or environment-backed settings."""

    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)
    @asynccontextmanager
    async def lifespan(application: FastAPI):
        client = None
        if memory_service is None or memory_store is None:
            client, store, service = build_dependencies(resolved_settings)
            application.state.memory_store = store
            application.state.memory_service = service
        try:
            await application.state.memory_store.initialize()
        except Exception:
            # Liveness intentionally survives dependency initialization failures.
            pass
        yield
        if client is not None:
            await client.close()

    application = FastAPI(title=resolved_settings.app_name, lifespan=lifespan)
    if memory_service is not None:
        application.state.memory_service = memory_service
    if memory_store is not None:
        application.state.memory_store = memory_store
    application.include_router(create_health_router(resolved_settings))
    application.include_router(create_readiness_router())
    application.include_router(create_memories_router())
    install_exception_handlers(application)
    return application


app = create_app()
