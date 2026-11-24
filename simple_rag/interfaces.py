"""Protocols for the swappable external components of the RAG pipeline."""

from typing import Protocol, runtime_checkable

from simple_rag.models import Chunk, RetrievedChunk


@runtime_checkable
class Embedder(Protocol):
    """Turns texts into fixed-length vectors, one per text, in input order."""

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@runtime_checkable
class VectorStore(Protocol):
    """Stores chunks with their embeddings and finds the closest ones."""

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...

    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]: ...

    def count(self) -> int: ...


@runtime_checkable
class LLMClient(Protocol):
    """Sends a prompt to a language model and returns its reply text."""

    def complete(self, prompt: str) -> str: ...
