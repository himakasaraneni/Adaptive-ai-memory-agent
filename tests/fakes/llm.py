class DeterministicLLMProvider:
    def __init__(self, answer: str = "Deterministic answer") -> None:
        self.answer = answer
        self.requests: list[tuple[str, str]] = []

    async def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.requests.append((system_prompt, user_prompt))
        return self.answer
