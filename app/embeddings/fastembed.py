"""FastEmbed adapter using model-aware query and passage APIs."""

import asyncio
from collections.abc import Sequence
from typing import Any

from fastembed import TextEmbedding

from app.core.errors import EmbeddingUnavailable


class FastEmbedEmbeddingProvider:
    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        cache_dir: str = "/opt/fastembed-cache",
        dimensions: int,
        model: TextEmbedding | Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.dimensions = dimensions
        self._model = model or TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    async def embed_query(self, text: str) -> list[float]:
        def generate() -> list[float]:
            vector = next(iter(self._model.query_embed(text)))
            return [float(value) for value in vector.tolist()]

        try:
            return await asyncio.to_thread(generate)
        except Exception as exc:
            raise EmbeddingUnavailable(exc) from exc

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        values = list(texts)

        def generate() -> list[list[float]]:
            return [
                [float(value) for value in vector.tolist()]
                for vector in self._model.passage_embed(values)
            ]

        try:
            return await asyncio.to_thread(generate)
        except Exception as exc:
            raise EmbeddingUnavailable(exc) from exc
