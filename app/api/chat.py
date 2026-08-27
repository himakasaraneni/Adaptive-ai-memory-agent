"""User-scoped memory-augmented chat route."""

from uuid import uuid4

from fastapi import APIRouter, HTTPException

from app.api.memories import UserId
from app.core.config import Settings
from app.core.dependencies import ChatAgentDep
from app.models.chat import ChatRequest, ChatResponse


def create_chat_router(settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/users/{user_id}/chat", tags=["chat"])

    @router.post("", response_model=ChatResponse)
    async def chat(user_id: UserId, request: ChatRequest, agent: ChatAgentDep) -> ChatResponse:
        if len(request.message) > settings.chat_message_max_chars:
            raise HTTPException(
                status_code=422,
                detail=f"message may contain at most {settings.chat_message_max_chars} characters",
            )
        top_k = (
            request.top_k
            if "top_k" in request.model_fields_set
            else settings.chat_default_top_k
        )
        threshold = (
            request.score_threshold
            if "score_threshold" in request.model_fields_set
            else settings.chat_default_score_threshold
        )
        result = await agent.respond(
            user_id=user_id,
            message=request.message,
            top_k=top_k,
            score_threshold=threshold,
            request_id=str(uuid4()),
        )
        return ChatResponse.from_domain(result)

    return router
