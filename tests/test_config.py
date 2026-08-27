from app.core.config import Settings


def test_settings_have_safe_development_defaults() -> None:
    """Catch unsafe or incomplete defaults used in local development."""
    settings = Settings(_env_file=None)

    assert settings.app_name == "adaptive-ai-memory-agent"
    assert settings.environment == "development"
    assert settings.host == "0.0.0.0"
    assert settings.port == 8000
    assert str(settings.qdrant_url) == "http://localhost:6333/"


def test_settings_accept_prefixed_environment_variables(monkeypatch) -> None:
    """Catch configuration that ignores the documented AAMA_ variables."""
    monkeypatch.setenv("AAMA_ENVIRONMENT", "test")
    monkeypatch.setenv("AAMA_PORT", "9000")

    settings = Settings(_env_file=None)

    assert settings.environment == "test"
    assert settings.port == 9000
