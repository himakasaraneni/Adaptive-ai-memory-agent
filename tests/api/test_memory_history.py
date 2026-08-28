from datetime import datetime, timezone
from uuid import uuid4

import pytest

from app.core.errors import MemoryNotFound
from app.memory.models import Memory


@pytest.mark.anyio
async def test_history_endpoint_returns_oldest_to_newest(api_client, fake_service) -> None:
    now=datetime.now(timezone.utc); first_id=uuid4(); second_id=uuid4()
    first=Memory(memory_id=first_id,user_id="u",text="old",created_at=now,updated_at=now,memory_status="superseded",superseded_by=second_id,superseded_at=now)
    second=Memory(memory_id=second_id,user_id="u",text="new",created_at=now,updated_at=now,supersedes=first_id)
    async def history(user_id, memory_id): return [first,second]
    fake_service.history=history
    response=await api_client.get(f"/users/u/memories/{second_id}/history")
    assert response.status_code == 200
    assert [item["memory_id"] for item in response.json()["items"]] == [str(first_id),str(second_id)]
    assert response.json()["items"][0]["memory_status"] == "superseded"
