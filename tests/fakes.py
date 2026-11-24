"""Offline test doubles for the Embedder, VectorStore and LLMClient protocols."""

import hashlib
import math
import re

from simple_rag.models import Chunk, RetrievedChunk


class FakeEmbedder:
    """Deterministic bag-of-words hashing vectorizer.

    Each lowercase word increments one of ``dim`` buckets, and vectors are
    L2-normalized, so texts that share words have a higher cosine similarity.
    """

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            digest = hashlib.md5(word.encode("utf-8")).digest()
            vector[int.from_bytes(digest[:4], "big") % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in vector))
        return [x / norm for x in vector] if norm else vector


def cosine_similarity(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if not norm:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / norm


class InMemoryVectorStore:
    """Dict-backed vector store that upserts by chunk ID and ranks by cosine."""

    def __init__(self) -> None:
        self._entries: dict[str, tuple[Chunk, list[float]]] = {}
        self.query_calls = 0

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"got {len(chunks)} chunks but {len(embeddings)} embeddings"
            )
        for chunk, embedding in zip(chunks, embeddings):
            self._entries[chunk.id] = (chunk, embedding)

    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]:
        self.query_calls += 1
        results = [
            RetrievedChunk(chunk=chunk, score=cosine_similarity(embedding, stored))
            for chunk, stored in self._entries.values()
        ]
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:k]

    def count(self) -> int:
        return len(self._entries)


class FakeLLM:
    """Records every prompt and returns a canned answer."""

    def __init__(self, answer: str = "fake answer") -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.answer
