import pytest

from app.memory.lifecycle import MemoryCandidate
from app.memory.policy import MemoryPolicy


@pytest.mark.parametrize("message", [
    "my password is hunter2", "API key: sk-test", "access token = abc",
    "save my private key -----BEGIN PRIVATE KEY-----", "bearer token is xyz",
    "client secret: value", "secret key = value",
])
def test_obvious_credentials_are_sensitive(message: str) -> None:
    assert MemoryPolicy().inspect_message(message).sensitive is True


@pytest.mark.parametrize("message", ["I prefer dark mode", "How do API keys work?", "Reset my password", "Use token counting"])
def test_benign_mentions_are_not_blocked(message: str) -> None:
    assert MemoryPolicy().inspect_message(message).sensitive is False


def test_candidate_worthiness_is_deterministic() -> None:
    policy = MemoryPolicy()
    worthy = MemoryCandidate(text="Prefers dark mode", memory_type="preference", reason="stable")
    transient = MemoryCandidate(text="Do this now", memory_type="other", reason="transient request")
    assert policy.evaluate_candidate(worthy).accepted is True
    assert policy.evaluate_candidate(transient).accepted is False


def test_sensitive_inspection_does_not_retain_value() -> None:
    decision = MemoryPolicy().inspect_message("password = unique-secret-value")
    assert "unique-secret-value" not in repr(decision)
