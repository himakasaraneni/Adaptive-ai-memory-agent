from types import SimpleNamespace

import pytest

from app.core.errors import LLMProviderUnavailable, LLMResponseInvalid
from app.llm.openai import OpenAIResponsesProvider


class FakeResponses:
    def __init__(self, response: object = None, error: Exception | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


def _provider(responses: FakeResponses) -> OpenAIResponsesProvider:
    return OpenAIResponsesProvider(
        api_key="test-key",
        model="gpt-5-mini",
        timeout_seconds=7.5,
        max_output_tokens=321,
        client=SimpleNamespace(responses=responses),
    )


@pytest.mark.anyio
async def test_openai_provider_maps_prompts_to_responses_api() -> None:
    responses = FakeResponses(SimpleNamespace(output_text="  useful answer  "))

    answer = await _provider(responses).generate(system_prompt="system rules", user_prompt="question")

    assert answer == "useful answer"
    assert responses.calls == [
        {
            "model": "gpt-5-mini",
            "instructions": "system rules",
            "input": "question",
            "max_output_tokens": 321,
            "store": False,
        }
    ]


@pytest.mark.anyio
@pytest.mark.parametrize("output", ["", "   ", None])
async def test_openai_provider_rejects_empty_output(output: str | None) -> None:
    provider = _provider(FakeResponses(SimpleNamespace(output_text=output)))

    with pytest.raises(LLMResponseInvalid):
        await provider.generate(system_prompt="system", user_prompt="user")


@pytest.mark.anyio
@pytest.mark.parametrize("error", [TimeoutError("late"), RuntimeError("upstream secret")])
async def test_openai_provider_translates_upstream_failures(error: Exception) -> None:
    provider = _provider(FakeResponses(error=error))

    with pytest.raises(LLMProviderUnavailable) as caught:
        await provider.generate(system_prompt="system", user_prompt="user")

    assert caught.value.cause is error
    assert "upstream secret" not in str(caught.value)


def test_openai_provider_builds_sdk_client_with_timeout_and_no_retries(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_client(**kwargs: object) -> object:
        captured.update(kwargs)
        return SimpleNamespace(responses=FakeResponses())

    monkeypatch.setattr("app.llm.openai.AsyncOpenAI", fake_client)

    OpenAIResponsesProvider(
        api_key="test-key",
        model="gpt-5-mini",
        timeout_seconds=9.0,
        max_output_tokens=100,
    )

    assert captured == {"api_key": "test-key", "timeout": 9.0, "max_retries": 0}
