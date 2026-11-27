"""Orchestration of the ingest and ask RAG flows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from simple_rag.config import Config
from simple_rag.embedder import SentenceTransformerEmbedder
from simple_rag.generator import Generator
from simple_rag.interfaces import Embedder, VectorStore
from simple_rag.llm_client import OpenAIChatClient
from simple_rag.loader import load_directory
from simple_rag.models import Answer, ConfigError, Document
from simple_rag.retriever import Retriever
from simple_rag.splitter import CharacterSplitter
from simple_rag.vector_store import ChromaVectorStore


@dataclass(frozen=True)
class IngestResult:
    """Counts reported after ingesting a directory."""

    documents: int
    chunks: int


class RagPipeline:
    """Wires document loading, chunking, embedding, storage, retrieval and generation."""

    def __init__(
        self,
        loader: Callable[[str | Path], list[Document]],
        splitter: CharacterSplitter,
        embedder: Embedder,
        store: VectorStore,
        retriever: Retriever,
        generator: Generator | None,
    ) -> None:
        self.loader = loader
        self.splitter = splitter
        self.embedder = embedder
        self.store = store
        self.retriever = retriever
        self.generator = generator

    def ingest(self, path: str | Path) -> IngestResult:
        """Load, split, embed, and store all supported documents under ``path``."""
        documents = self.loader(path)
        chunks = self.splitter.split(documents)
        if chunks:
            embeddings = self.embedder.embed([chunk.text for chunk in chunks])
            self.store.add(chunks, embeddings)
        return IngestResult(documents=len(documents), chunks=len(chunks))

    def ask(self, question: str) -> Answer:
        """Retrieve relevant chunks for ``question`` and generate a grounded answer."""
        if not question.strip():
            raise ValueError("question must not be empty")
        if self.generator is None:
            raise ConfigError(
                "LLM_API_KEY is not set; set it in the environment or in .env "
                "(any non-empty value works for local servers such as Ollama)"
            )
        chunks = self.retriever.retrieve(question)
        return self.generator.generate(question, chunks)


def build_pipeline(config: Config) -> RagPipeline:
    """Wire the concrete RAG components using settings from ``config``.

    The LLM client is only created when ``config.llm_api_key`` is set, so
    ``ingest`` can run without an API key; calling ``ask`` without one raises
    ``ConfigError``.
    """
    splitter = CharacterSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    embedder = SentenceTransformerEmbedder(model_name=config.embedding_model)
    store = ChromaVectorStore(persist_dir=config.chroma_dir)
    retriever = Retriever(embedder=embedder, store=store, top_k=config.top_k)
    generator = (
        Generator(
            OpenAIChatClient(
                model=config.llm_model,
                api_key=config.require_llm_api_key(),
                base_url=config.llm_base_url,
            )
        )
        if config.llm_api_key
        else None
    )
    return RagPipeline(
        loader=load_directory,
        splitter=splitter,
        embedder=embedder,
        store=store,
        retriever=retriever,
        generator=generator,
    )
