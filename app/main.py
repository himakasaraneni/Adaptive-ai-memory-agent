"""FastAPI application composition root."""

from fastapi import FastAPI

from app.api.health import create_health_router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create an application using explicit or environment-backed settings."""

    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)
    application = FastAPI(title=resolved_settings.app_name)
    application.include_router(create_health_router(resolved_settings))
    return application


app = create_app()
