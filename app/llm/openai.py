"""OpenAI Responses API implementation of the LLM provider boundary."""

from typing import Any

from openai import AsyncOpenAI

from app.core.errors import LLMProviderUnavailable, LLMResponseInvalid


class OpenAIResponsesProvider:
    """Generate one stateless response through OpenAI's Responses API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        timeout_seconds: float,
        max_output_tokens: int,
        client: Any | None = None,
    ) -> None:
        self._client = client or AsyncOpenAI(
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )
        self._model = model
        self._max_output_tokens = max_output_tokens

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        try:
            response = await self._client.responses.create(
                model=self._model,
                instructions=system_prompt,
                input=user_prompt,
                max_output_tokens=self._max_output_tokens,
                store=False,
            )
        except Exception as exc:
            raise LLMProviderUnavailable(exc) from exc

        output = getattr(response, "output_text", None)
        if not isinstance(output, str) or not output.strip():
            raise LLMResponseInvalid()
        return output.strip()
