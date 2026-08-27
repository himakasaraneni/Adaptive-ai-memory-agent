"""Central mapping from stable application errors to HTTP responses."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.errors import (
    ApplicationError,
    EmbeddingResultInvalid,
    EmbeddingUnavailable,
    MemoryNotFound,
    MemoryStoreMisconfigured,
    MemoryStoreUnavailable,
    LLMConfigurationError,
    LLMProviderUnavailable,
    LLMResponseInvalid,
)

logger = logging.getLogger(__name__)


def install_exception_handlers(application: FastAPI) -> None:
    @application.exception_handler(ApplicationError)
    async def handle_application_error(request: Request, exc: ApplicationError) -> JSONResponse:
        status_code = 404 if isinstance(exc, MemoryNotFound) else 503
        if isinstance(
            exc,
            (
                EmbeddingUnavailable,
                EmbeddingResultInvalid,
                MemoryStoreUnavailable,
                MemoryStoreMisconfigured,
                LLMConfigurationError,
                LLMProviderUnavailable,
                LLMResponseInvalid,
            ),
        ):
            logger.error(
                "dependency_operation_failed",
                extra={"error_code": exc.code},
                exc_info=exc.cause,
            )
        return JSONResponse(
            status_code=status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )
