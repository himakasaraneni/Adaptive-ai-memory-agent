"""Ordered application orchestration for automatic memory lifecycle decisions."""

import logging

from app.core.errors import MemoryIntelligenceResponseInvalid, MemoryLifecyclePartialFailure
from app.memory.intelligence import MemoryIntelligenceProvider
from app.memory.lifecycle import (
    MemoryAction,
    MemoryActionType,
    MemoryProcessingResult,
    MemoryProcessingStatus,
    MemoryRelationship,
)
from app.memory.policy import MemoryPolicy
from app.services.memory import CreateMemory, MemoryService, SearchMemory

logger = logging.getLogger(__name__)


class MemoryLifecycleService:
    def __init__(self, *, provider: MemoryIntelligenceProvider, policy: MemoryPolicy, memories: MemoryService, enabled: bool, match_threshold: float, match_top_k: int) -> None:
        self.provider = provider
        self.policy = policy
        self.memories = memories
        self.enabled = enabled
        self.match_threshold = match_threshold
        self.match_top_k = match_top_k

    async def process(self, *, user_id: str, user_message: str, request_id: str) -> MemoryProcessingResult:
        actions: list[MemoryAction] = []
        try:
            return await self._process(user_id=user_id, user_message=user_message, request_id=request_id, actions=actions)
        except MemoryLifecyclePartialFailure as exc:
            exc.actions = actions + list(exc.actions)
            raise
        except Exception as exc:
            raise MemoryLifecyclePartialFailure(exc, actions=actions) from exc

    async def _process(self, *, user_id: str, user_message: str, request_id: str, actions: list[MemoryAction]) -> MemoryProcessingResult:
        if not self.enabled:
            return MemoryProcessingResult(status=MemoryProcessingStatus.DISABLED)
        if self.policy.inspect_message(user_message).sensitive:
            return MemoryProcessingResult(status=MemoryProcessingStatus.COMPLETED, actions=[MemoryAction(action=MemoryActionType.IGNORE_SENSITIVE)])
        candidates = await self.provider.extract_candidates(user_message=user_message)
        if not candidates:
            return MemoryProcessingResult(status=MemoryProcessingStatus.NO_CANDIDATES)
        for candidate in candidates:
            if not self.policy.evaluate_candidate(candidate).accepted:
                actions.append(MemoryAction(action=MemoryActionType.IGNORE, candidate=candidate.text))
                continue
            matches = await self.memories.search(user_id, SearchMemory(query=candidate.text, top_k=self.match_top_k, score_threshold=self.match_threshold))
            request = CreateMemory(text=candidate.text, memory_type=candidate.memory_type.value, source="automatic")
            if not matches:
                created = await self.memories.create(user_id, request)
                actions.append(MemoryAction(action=MemoryActionType.CREATE, candidate=candidate.text, created_memory_id=created.memory_id))
                continue
            decision = await self.provider.classify_relationship(candidate=candidate, existing=matches)
            selected = next((item for item in matches if item.memory.memory_id == decision.matched_memory_id), None)
            if decision.relationship is not MemoryRelationship.DISTINCT and selected is None:
                raise MemoryIntelligenceResponseInvalid()
            if decision.relationship is MemoryRelationship.DISTINCT:
                created = await self.memories.create(user_id, request)
                actions.append(MemoryAction(action=MemoryActionType.CREATE, candidate=candidate.text, created_memory_id=created.memory_id))
            elif decision.relationship is MemoryRelationship.DUPLICATE:
                actions.append(MemoryAction(action=MemoryActionType.DUPLICATE, candidate=candidate.text, matched_memory_id=selected.memory.memory_id, similarity_score=selected.similarity_score))
            else:
                old, new = await self.memories.supersede(user_id, selected.memory.memory_id, request)
                actions.append(MemoryAction(action=MemoryActionType.SUPERSEDE, candidate=candidate.text, created_memory_id=new.memory_id, matched_memory_id=old.memory_id, superseded_memory_id=old.memory_id, similarity_score=selected.similarity_score))
        result = MemoryProcessingResult(status=MemoryProcessingStatus.COMPLETED, actions=actions)
        logger.info(
            "memory_processing_completed",
            extra={
                "request_id": request_id,
                "user_id": user_id,
                "stage": "memory_processing",
                "outcome": result.status.value,
                "action_count": len(actions),
                "action_types": [item.action.value for item in actions],
                "memory_ids": [str(value) for item in actions for value in (item.created_memory_id, item.matched_memory_id) if value is not None],
                "similarity_scores": [item.similarity_score for item in actions if item.similarity_score is not None],
            },
        )
        return result
