from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.memory.lifecycle import MemoryCandidate, MemoryRelationshipDecision
from app.memory.models import Memory, ScoredMemory
from app.memory.policy import MemoryPolicy
from app.services.memory_lifecycle import MemoryLifecycleService
from app.core.errors import MemoryLifecyclePartialFailure
from tests.fakes.memory_intelligence import FakeMemoryIntelligenceProvider


class Memories:
    def __init__(self, matches=None): self.matches=matches or []; self.searches=[]; self.creates=[]; self.supersedes=[]
    async def search(self, user_id, request): self.searches.append(request); return self.matches
    async def create(self, user_id, request):
        self.creates.append(request); now=datetime.now(timezone.utc)
        return Memory(memory_id=uuid4(),user_id=user_id,text=request.text,memory_type=request.memory_type,source=request.source,created_at=now,updated_at=now)
    async def supersede(self,user_id,old_id,request):
        self.supersedes.append((old_id,request)); new=await self.create(user_id,request); now=datetime.now(timezone.utc)
        old=self.matches[0].memory.model_copy(update={"memory_status":"superseded","superseded_by":new.memory_id,"superseded_at":now})
        return old,new


def candidate(text="Prefers dark mode"): return MemoryCandidate(text=text,memory_type="preference",reason="stable")
def service(provider, memories, enabled=True): return MemoryLifecycleService(provider=provider,policy=MemoryPolicy(),memories=memories,enabled=enabled,match_threshold=.7,match_top_k=3)


@pytest.mark.anyio
async def test_sensitive_skips_provider_and_store() -> None:
    p=FakeMemoryIntelligenceProvider([candidate()]); m=Memories()
    result=await service(p,m).process(user_id="u",user_message="password = secret",request_id="r")
    assert result.actions[0].action == "ignore_sensitive" and result.actions[0].candidate is None
    assert not p.extraction_calls and not m.searches


@pytest.mark.anyio
async def test_no_match_creates_automatic_memory_with_threshold() -> None:
    p=FakeMemoryIntelligenceProvider([candidate()]); m=Memories()
    result=await service(p,m).process(user_id="u",user_message="I prefer dark mode",request_id="r")
    assert result.actions[0].action == "create" and m.creates[0].source == "automatic"
    assert m.searches[0].score_threshold == .7


@pytest.mark.anyio
async def test_duplicate_preserves_raw_similarity_and_does_not_write() -> None:
    now=datetime.now(timezone.utc); old=Memory(memory_id=uuid4(),user_id="u",text="dark",created_at=now,updated_at=now)
    m=Memories([ScoredMemory(memory=old,similarity_score=.812345678901)])
    p=FakeMemoryIntelligenceProvider([candidate()],[MemoryRelationshipDecision(relationship="duplicate",matched_memory_id=old.memory_id,reason="same")])
    result=await service(p,m).process(user_id="u",user_message="I prefer dark mode",request_id="r")
    assert result.actions[0].similarity_score == .812345678901 and not m.creates


@pytest.mark.anyio
async def test_supersedes_uses_selected_existing_id() -> None:
    now=datetime.now(timezone.utc); old=Memory(memory_id=uuid4(),user_id="u",text="old",created_at=now,updated_at=now)
    m=Memories([ScoredMemory(memory=old,similarity_score=.9)])
    p=FakeMemoryIntelligenceProvider([candidate("Prefers light mode")],[MemoryRelationshipDecision(relationship="supersedes",matched_memory_id=old.memory_id,reason="changed")])
    result=await service(p,m).process(user_id="u",user_message="I prefer light mode",request_id="r")
    assert result.actions[0].action == "supersede" and m.supersedes[0][0] == old.memory_id


@pytest.mark.anyio
async def test_unknown_classifier_id_is_rejected_without_write() -> None:
    now=datetime.now(timezone.utc); old=Memory(memory_id=uuid4(),user_id="u",text="old",created_at=now,updated_at=now)
    m=Memories([ScoredMemory(memory=old,similarity_score=.9)])
    p=FakeMemoryIntelligenceProvider([candidate()],[MemoryRelationshipDecision(relationship="duplicate",matched_memory_id=uuid4(),reason="same")])
    with pytest.raises(Exception): await service(p,m).process(user_id="u",user_message="x",request_id="r")
    assert not m.creates and not m.supersedes


@pytest.mark.anyio
async def test_later_candidate_failure_preserves_completed_actions() -> None:
    class Sequenced(Memories):
        async def search(self,user_id,request):
            self.searches.append(request)
            if len(self.searches)==1: return []
            now=datetime.now(timezone.utc); old=Memory(memory_id=uuid4(),user_id="u",text="old",created_at=now,updated_at=now)
            return [ScoredMemory(memory=old,similarity_score=.9)]
    m=Sequenced(); p=FakeMemoryIntelligenceProvider([candidate("Prefers dark mode"),candidate("Prefers light mode")],[MemoryRelationshipDecision(relationship="duplicate",matched_memory_id=uuid4(),reason="invalid id")])
    with pytest.raises(MemoryLifecyclePartialFailure) as caught:
        await service(p,m).process(user_id="u",user_message="preferences",request_id="r")
    assert caught.value.actions[0].action == "create"
