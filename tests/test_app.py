from app.core.config import Settings
from app.main import create_app


def test_create_app_uses_configured_metadata() -> None:
    """Catch an application factory that discards injected settings."""
    application = create_app(
        Settings(app_name="test-agent", environment="test", _env_file=None)
    )

    assert application.title == "test-agent"

