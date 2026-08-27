import numpy
import pytest

from app.core.errors import EmbeddingUnavailable
from app.embeddings.fastembed import FastEmbedEmbeddingProvider


class ModelDouble:
    def __init__(self) -> None:
        self.query_inputs: list[str] = []
        self.passage_inputs: list[list[str]] = []

    def query_embed(self, query: str):
        self.query_inputs.append(query)
        yield numpy.array([1.0, 0.0], dtype=numpy.float32)

    def passage_embed(self, texts: list[str]):
        self.passage_inputs.append(texts)
        for _ in texts:
            yield numpy.array([0.0, 1.0], dtype=numpy.float32)

    def embed(self, texts: list[str]):
        raise AssertionError("generic embed must not be used")


@pytest.mark.anyio
async def test_query_uses_model_aware_query_api_without_prefixes() -> None:
    model = ModelDouble()
    provider = FastEmbedEmbeddingProvider(model=model, dimensions=2)

    vector = await provider.embed_query("preferred language")

    assert model.query_inputs == ["preferred language"]
    assert vector == [1.0, 0.0]


@pytest.mark.anyio
async def test_documents_use_model_aware_passage_api_without_prefixes() -> None:
    model = ModelDouble()
    provider = FastEmbedEmbeddingProvider(model=model, dimensions=2)

    vectors = await provider.embed_documents(["Uses Python"])

    assert model.passage_inputs == [["Uses Python"]]
    assert vectors == [[0.0, 1.0]]


@pytest.mark.anyio
async def test_model_errors_become_stable_embedding_error() -> None:
    failure = RuntimeError("secret model detail")

    class FailingModel(ModelDouble):
        def query_embed(self, query: str):
            raise failure

    provider = FastEmbedEmbeddingProvider(model=FailingModel(), dimensions=2)

    with pytest.raises(EmbeddingUnavailable) as caught:
        await provider.embed_query("query")

    assert caught.value.message == "Embedding generation is unavailable."
    assert caught.value.__cause__ is failure
