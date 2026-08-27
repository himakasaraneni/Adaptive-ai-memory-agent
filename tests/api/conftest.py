from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from app.core.config import Settings
from app.memory.filters import DependencyReadiness, MemoryPage
from app.memory.models import Memory
from app.main import create_app


class FakeApiService:
    def __init__(self) -> None:
        self.memories: dict[object, Memory] = {}
        self.search_result = []
        self.patch_error = None
        self.search_request = None

    async def create(self, user_id, request):
        now = datetime(2026, 8, 27, tzinfo=timezone.utc)
        memory = Memory(
            memory_id=uuid4(), user_id=user_id, created_at=now, updated_at=now, **request.model_dump()
        )
        self.memories[memory.memory_id] = memory
        return memory

    async def get(self, user_id, memory_id):
        return self.memories[memory_id]

    async def list(self, user_id, **kwargs):
        return MemoryPage(items=list(self.memories.values()))

    async def search(self, user_id, request):
        self.search_request = SimpleNamespace(user_id=user_id, **request.model_dump())
        return self.search_result

    async def patch(self, user_id, memory_id, request):
        if self.patch_error is not None:
            raise self.patch_error
        current = self.memories[memory_id]
        updated = current.model_copy(update=request.model_dump(exclude_unset=True))
        self.memories[memory_id] = updated
        return updated

    async def delete(self, user_id, memory_id):
        self.memories.pop(memory_id)


class FakeReadyStore:
    def __init__(self) -> None:
        self.readiness_result = DependencyReadiness(status="ready")

    async def initialize(self):
        return None

    async def readiness(self):
        return self.readiness_result


class FakeChatAgent:
    def __init__(self) -> None:
        self.result = None
        self.error = None
        self.calls = []

    async def respond(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def fake_service() -> FakeApiService:
    return FakeApiService()


@pytest.fixture
def fake_store() -> FakeReadyStore:
    return FakeReadyStore()


@pytest.fixture
def fake_chat_agent() -> FakeChatAgent:
    return FakeChatAgent()


@pytest.fixture
async def api_client(fake_service, fake_store, fake_chat_agent):
    application = create_app(
        Settings(environment="test", chat_message_max_chars=40, _env_file=None),
        memory_service=fake_service,
        memory_store=fake_store,
        chat_agent=fake_chat_agent,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=application), base_url="http://test"
    ) as client:
        yield client
