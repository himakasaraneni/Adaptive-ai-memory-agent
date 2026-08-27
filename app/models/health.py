"""Health endpoint response models."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Public liveness response contract."""

    status: Literal["ok"] = "ok"
    service: str
    environment: str

