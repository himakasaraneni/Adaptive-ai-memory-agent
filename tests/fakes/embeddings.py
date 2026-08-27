from collections.abc import Sequence


class DeterministicEmbeddingProvider:
    model_name = "test-embedding"

    def __init__(self, vectors: dict[str, list[float]], dimensions: int) -> None:
        self.vectors = vectors
        self.dimensions = dimensions
        self.document_inputs: list[list[str]] = []
        self.query_inputs: list[str] = []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        values = list(texts)
        self.document_inputs.append(values)
        return [self.vectors[text] for text in values]

    async def embed_query(self, text: str) -> list[float]:
        self.query_inputs.append(text)
        return self.vectors[text]
