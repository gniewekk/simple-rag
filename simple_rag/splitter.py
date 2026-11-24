"""Fixed-size character chunking with overlap."""

import hashlib

from simple_rag.models import Chunk, Document


def chunk_id(source: str, chunk_index: int) -> str:
    """Stable ID for the chunk at ``chunk_index`` of the document at ``source``."""
    return hashlib.sha256(f"{source}:{chunk_index}".encode()).hexdigest()


class CharacterSplitter:
    """Splits documents into overlapping windows of at most ``chunk_size`` characters."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must not be negative, got {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be smaller than "
                f"chunk_size ({chunk_size})"
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, docs: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for doc in docs:
            source = doc.metadata.get("source", "")
            for index, text in enumerate(self._windows(doc.text)):
                chunks.append(
                    Chunk(
                        id=chunk_id(source, index),
                        text=text,
                        metadata={**doc.metadata, "chunk_index": index},
                    )
                )
        return chunks

    def _windows(self, text: str) -> list[str]:
        step = self.chunk_size - self.chunk_overlap
        windows: list[str] = []
        start = 0
        while start < len(text):
            windows.append(text[start : start + self.chunk_size])
            if start + self.chunk_size >= len(text):
                break
            start += step
        return windows
