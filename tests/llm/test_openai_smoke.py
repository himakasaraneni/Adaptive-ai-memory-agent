import os

import pytest

from app.llm.openai import OpenAIResponsesProvider


@pytest.mark.llm
@pytest.mark.anyio
async def test_live_openai_provider_smoke() -> None:
    api_key = os.getenv("AAMA_LLM_API_KEY")
    if not api_key:
        pytest.skip("AAMA_LLM_API_KEY is not configured")
    provider = OpenAIResponsesProvider(
        api_key=api_key,
        model=os.getenv("AAMA_LLM_MODEL", "gpt-5-mini"),
        timeout_seconds=30,
        max_output_tokens=32,
    )

    answer = await provider.generate(
        system_prompt="Answer briefly and accurately.",
        user_prompt="Reply with exactly: phase-three-ready",
    )

    assert answer.strip()
