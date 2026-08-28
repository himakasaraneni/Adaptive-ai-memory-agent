import pytest
from pydantic import ValidationError

from app.core.config import Settings


def test_settings_have_safe_development_defaults() -> None:
    """Catch unsafe or incomplete defaults used in local development."""
    settings = Settings(_env_file=None)

    assert settings.app_name == "adaptive-ai-memory-agent"
    assert settings.environment == "development"
    assert settings.host == "0.0.0.0"
    assert settings.port == 8000
    assert str(settings.qdrant_url) == "http://localhost:6333/"
    assert settings.llm_model == "gpt-5-mini"
    assert settings.llm_timeout_seconds == 30.0
    assert settings.llm_max_output_tokens == 512
    assert settings.chat_default_top_k == 5
    assert settings.chat_default_score_threshold == 0.65
    assert settings.chat_context_max_chars == 8000
    assert settings.chat_message_max_chars == 4000
    assert settings.llm_api_key is None
    assert settings.memory_auto_write is True
    assert settings.memory_match_threshold == 0.70
    assert settings.memory_match_top_k == 3
    assert settings.memory_intelligence_model == "gpt-5-mini"
    assert settings.memory_max_candidates == 5


def test_settings_accept_prefixed_environment_variables(monkeypatch) -> None:
    """Catch configuration that ignores the documented AAMA_ variables."""
    monkeypatch.setenv("AAMA_ENVIRONMENT", "test")
    monkeypatch.setenv("AAMA_PORT", "9000")

    settings = Settings(_env_file=None)

    assert settings.environment == "test"
    assert settings.port == 9000


def test_llm_api_key_is_stored_as_a_secret(monkeypatch) -> None:
    monkeypatch.setenv("AAMA_LLM_API_KEY", "not-a-real-key")

    settings = Settings(_env_file=None)

    assert settings.llm_api_key is not None
    assert settings.llm_api_key.get_secret_value() == "not-a-real-key"
    assert "not-a-real-key" not in repr(settings)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("llm_timeout_seconds", 0),
        ("llm_max_output_tokens", 0),
        ("chat_default_top_k", 0),
        ("chat_default_top_k", 21),
        ("chat_default_score_threshold", -1.01),
        ("chat_default_score_threshold", 1.01),
        ("chat_context_max_chars", 255),
        ("chat_message_max_chars", 0),
        ("memory_match_threshold", -1.01),
        ("memory_match_top_k", 0),
        ("memory_match_top_k", 11),
        ("memory_max_candidates", 0),
        ("memory_max_candidates", 11),
        ("memory_intelligence_timeout_seconds", 0),
        ("memory_intelligence_max_output_tokens", 0),
    ],
)
def test_phase3_settings_reject_invalid_bounds(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})
