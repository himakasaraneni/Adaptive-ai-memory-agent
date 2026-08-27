"""Vendor-neutral language-model generation contract."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMProvider(Protocol):
    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        """Generate one response from explicit system and user prompts."""
        ...
