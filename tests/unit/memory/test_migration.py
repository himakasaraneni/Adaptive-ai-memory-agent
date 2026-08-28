from datetime import datetime, timezone
from uuid import uuid4

from app.memory.models import Memory
from app.memory.qdrant import QdrantMemoryStore, _memory_to_payload, _selection_filter


def test_schema_v2_and_active_selection_filter() -> None:
    store = QdrantMemoryStore(object(), "c", dimensions=2)
    assert store.collection_metadata["schema_version"] == 2
    conditions = _selection_filter("u", None).must
    assert any(getattr(item, "key", None) == "memory_status" and item.match.value == "active" for item in conditions)


def test_lifecycle_payload_is_persisted_without_vector_concerns() -> None:
    now = datetime.now(timezone.utc); old = uuid4()
    payload = _memory_to_payload(Memory(memory_id=uuid4(), user_id="u", text="new", created_at=now, updated_at=now, supersedes=old))
    assert payload["memory_status"] == "active"
    assert payload["supersedes"] == str(old)
    assert payload["superseded_by"] is None
