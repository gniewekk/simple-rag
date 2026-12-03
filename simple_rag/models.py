"""Shared data structures and exceptions passed between RAG stages."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Document:
    """A loaded file: its full text and metadata (always contains ``source``)."""

    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class Chunk:
    """A piece of a document; metadata is the parent's plus ``chunk_index``."""

    id: str
    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by retrieval; a higher ``score`` means more similar."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by an LLM completion call."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class Answer:
    """A generated answer and the unique sources of its context chunks."""

    text: str
    sources: list[str]


class RagError(Exception):
    """Base class for user-facing errors raised by simple_rag."""


class LoaderError(RagError):
    """Raised when documents cannot be loaded from the given path."""


class ConfigError(RagError):
    """Raised when required configuration is missing or invalid."""


class GenerationError(RagError):
    """Raised when the LLM request fails."""
