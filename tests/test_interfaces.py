from simple_rag.interfaces import Embedder, LLMClient, VectorStore
from simple_rag.models import Chunk, RetrievedChunk


class MinimalEmbedder:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


class MinimalVectorStore:
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        pass

    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]:
        return []

    def count(self) -> int:
        return 0


class MinimalLLM:
    def complete(self, prompt: str) -> str:
        return ""


def test_minimal_embedder_satisfies_protocol():
    assert isinstance(MinimalEmbedder(), Embedder)


def test_minimal_vector_store_satisfies_protocol():
    assert isinstance(MinimalVectorStore(), VectorStore)


def test_minimal_llm_satisfies_protocol():
    assert isinstance(MinimalLLM(), LLMClient)


def test_object_missing_methods_does_not_satisfy_protocols():
    assert not isinstance(object(), Embedder)
    assert not isinstance(MinimalEmbedder(), VectorStore)
    assert not isinstance(MinimalEmbedder(), LLMClient)
