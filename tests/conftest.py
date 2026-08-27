import pytest


@pytest.fixture
def anyio_backend() -> str:
    """Run async API tests on the installed asyncio backend."""

    return "asyncio"
