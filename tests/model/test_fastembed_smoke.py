import math
from pathlib import Path

import pytest

from app.embeddings.fastembed import FastEmbedEmbeddingProvider


@pytest.mark.model
@pytest.mark.anyio
async def test_real_model_produces_384_finite_query_and_passage_vectors() -> None:
    provider = FastEmbedEmbeddingProvider(
        model_name="BAAI/bge-small-en-v1.5",
        cache_dir=str(Path.cwd() / ".fastembed-cache"),
        dimensions=384,
    )

    query = await provider.embed_query("preferred language")
    documents = await provider.embed_documents(["Uses Python"])

    assert len(query) == 384
    assert len(documents) == 1
    assert len(documents[0]) == 384
    assert all(math.isfinite(value) for value in query + documents[0])
