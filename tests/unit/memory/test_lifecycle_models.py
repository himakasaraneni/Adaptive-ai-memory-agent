from datetime import datetime, timezone
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.memory.lifecycle import (
    MemoryAction,
    MemoryActionType,
    MemoryCandidate,
    MemoryProcessingResult,
    MemoryProcessingStatus,
    MemoryRelationship,
    MemoryRelationshipDecision,
)
from app.memory.models import Memory, MemoryStatus


def memory(**changes: object) -> Memory:
    now = datetime.now(timezone.utc)
    values = dict(memory_id=uuid4(), user_id="u", text="Uses Python", created_at=now, updated_at=now)
    values.update(changes)
    return Memory(**values)


def test_legacy_memory_defaults_to_active() -> None:
    assert memory().memory_status is MemoryStatus.ACTIVE


def test_superseded_memory_requires_complete_links() -> None:
    with pytest.raises(ValidationError):
        memory(memory_status="superseded")
    with pytest.raises(ValidationError):
        memory(memory_status="active", superseded_by=uuid4())


def test_lifecycle_contract_values_and_strict_candidate() -> None:
    candidate = MemoryCandidate(text="Prefers concise answers", memory_type="preference", reason="Stable preference")
    decision = MemoryRelationshipDecision(relationship="duplicate", matched_memory_id=uuid4(), reason="Same fact")
    action = MemoryAction(action=MemoryActionType.DUPLICATE, candidate=candidate.text, matched_memory_id=decision.matched_memory_id)
    result = MemoryProcessingResult(status=MemoryProcessingStatus.COMPLETED, actions=[action])
    assert decision.relationship is MemoryRelationship.DUPLICATE
    assert result.actions[0].action is MemoryActionType.DUPLICATE
    with pytest.raises(ValidationError):
        MemoryCandidate(text="x", memory_type="preference", reason="r", unexpected=True)


def test_sensitive_action_cannot_expose_candidate() -> None:
    with pytest.raises(ValidationError):
        MemoryAction(action="ignore_sensitive", candidate="secret")


def test_distinct_relationship_cannot_name_a_match() -> None:
    with pytest.raises(ValidationError):
        MemoryRelationshipDecision(relationship="distinct", matched_memory_id=uuid4(), reason="separate")
