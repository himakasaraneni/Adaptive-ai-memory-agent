import pytest

from app.core.config import Settings
from app.llm.memory_openai import OpenAIMemoryIntelligenceProvider


@pytest.mark.memory_llm
@pytest.mark.anyio
async def test_live_structured_candidate_extraction() -> None:
    settings = Settings(_env_file=None)
    if settings.llm_api_key is None or not settings.llm_api_key.get_secret_value().strip():
        pytest.skip("AAMA_LLM_API_KEY is not configured")
    provider = OpenAIMemoryIntelligenceProvider(
        api_key=settings.llm_api_key.get_secret_value(),
        model=settings.memory_intelligence_model,
        timeout_seconds=settings.memory_intelligence_timeout_seconds,
        max_output_tokens=settings.memory_intelligence_max_output_tokens,
        max_candidates=settings.memory_max_candidates,
    )
    candidates = await provider.extract_candidates(user_message="I prefer concise technical answers.")
    assert candidates
    assert candidates[0].text
