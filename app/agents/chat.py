"""Memory-augmented conversational orchestration."""

import logging
import time
from collections.abc import Callable
from html import escape

from app.agents.context import MEMORY_SYSTEM_PROMPT, ContextBuilder
from app.agents.models import ChatResult, ChatTimings
from app.llm.base import LLMProvider
from app.services.memory import MemoryService, SearchMemory
from app.memory.lifecycle import MemoryProcessingResult
from app.services.memory_lifecycle import MemoryLifecycleService

logger = logging.getLogger(__name__)


class ChatAgent:
    """Retrieve user-scoped memories, build safe context, and generate an answer."""

    def __init__(
        self,
        *,
        memory_service: MemoryService,
        context_builder: ContextBuilder,
        llm: LLMProvider,
        lifecycle: MemoryLifecycleService | None = None,
        timer: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._memory_service = memory_service
        self._context_builder = context_builder
        self._llm = llm
        self._lifecycle = lifecycle
        self._timer = timer

    async def respond(
        self,
        *,
        user_id: str,
        message: str,
        top_k: int,
        score_threshold: float,
        request_id: str | None = None,
    ) -> ChatResult:
        total_started = self._timer()
        stage = "retrieval"
        retrieved_count = 0
        used_count = 0
        try:
            retrieval_started = self._timer()
            retrieved = await self._memory_service.search(
                user_id,
                SearchMemory(
                    query=message,
                    top_k=top_k,
                    score_threshold=score_threshold,
                ),
            )
            retrieval_finished = self._timer()
            retrieved_count = len(retrieved)

            stage = "context"
            context = self._context_builder.build(retrieved)
            used_count = len(context.memories)
            user_prompt = (
                "<memory_context>\n"
                f"{context.text}\n"
                "</memory_context>\n"
                "<user_message>\n"
                f"{escape(message, quote=True)}\n"
                "</user_message>"
            )

            stage = "generation"
            generation_started = self._timer()
            answer = await self._llm.generate(
                system_prompt=MEMORY_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
        except Exception:
            logger.exception(
                "chat_failed",
                extra={
                    "request_id": request_id,
                    "user_id": user_id,
                    "stage": stage,
                    "outcome": "failed",
                    "retrieved_count": retrieved_count,
                    "used_count": used_count,
                },
            )
            raise
        generation_finished = self._timer()
        memory_processing_ms = 0.0
        memory_processing = MemoryProcessingResult(status="disabled")
        if self._lifecycle is not None:
            memory_started = self._timer()
            try:
                memory_processing = await self._lifecycle.process(user_id=user_id, user_message=message, request_id=request_id or "")
            except Exception as exc:
                error_code = getattr(exc, "code", "memory_processing_failed")
                actions = getattr(exc, "actions", [])
                memory_processing = MemoryProcessingResult(status="degraded", actions=actions, error_code=error_code)
                logger.exception("memory_processing_degraded", extra={"request_id": request_id, "user_id": user_id, "stage": "memory_processing", "outcome": "degraded", "error_code": error_code})
            memory_finished = self._timer()
            memory_processing_ms = _milliseconds(memory_finished - memory_started)
        total_finished = self._timer()

        timings = ChatTimings(
            retrieval=_milliseconds(retrieval_finished - retrieval_started),
            generation=_milliseconds(generation_finished - generation_started),
            memory_processing=memory_processing_ms,
            total=_milliseconds(total_finished - total_started),
        )
        logger.info(
            "chat_completed",
            extra={
                "request_id": request_id,
                "user_id": user_id,
                "stage": "complete",
                "outcome": "completed",
                "retrieved_count": len(retrieved),
                "used_count": len(context.memories),
                "retrieval_ms": timings.retrieval,
                "generation_ms": timings.generation,
                "memory_processing_ms": timings.memory_processing,
                "total_ms": timings.total,
            },
        )
        return ChatResult(answer=answer, memories=context.memories, timings_ms=timings, memory_processing=memory_processing)


def _milliseconds(seconds: float) -> float:
    return round(max(0.0, seconds * 1000), 2)
