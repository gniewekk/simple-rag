"""Top-k retrieval of the stored chunks most relevant to a question."""

from simple_rag.interfaces import Embedder, VectorStore
from simple_rag.models import RetrievedChunk


class Retriever:
    """Embeds a question and returns the ``top_k`` closest chunks from the store."""

    def __init__(self, embedder: Embedder, store: VectorStore, top_k: int = 4) -> None:
        if top_k <= 0:
            raise ValueError(f"top_k must be positive, got {top_k}")
        self.embedder = embedder
        self.store = store
        self.top_k = top_k

    def retrieve(self, question: str) -> list[RetrievedChunk]:
        if not question.strip():
            raise ValueError("question must not be empty")
        [embedding] = self.embedder.embed([question])
        results = self.store.query(embedding, self.top_k)
        return sorted(results, key=lambda r: r.score, reverse=True)[: self.top_k]
