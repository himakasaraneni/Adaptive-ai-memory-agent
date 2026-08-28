from app.core.config import Settings
from app.core.dependencies import build_chat_agent


def test_production_wires_separate_memory_lifecycle_when_configured() -> None:
    agent = build_chat_agent(Settings(_env_file=None, llm_api_key="test", memory_auto_write=True), object())
    assert agent._lifecycle is not None
    assert agent._lifecycle.provider is not agent._llm


def test_auto_write_disabled_skips_memory_provider() -> None:
    agent = build_chat_agent(Settings(_env_file=None, llm_api_key="test", memory_auto_write=False), object())
    assert agent._lifecycle is None
