"""Persistent ChromaDB vector store implementing the VectorStore protocol."""

from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.config import Settings

from simple_rag.models import Chunk, RetrievedChunk

DEFAULT_COLLECTION_NAME = "simple_rag"


class ChromaVectorStore:
    """Stores chunks and embeddings on disk; similarity search uses cosine space."""

    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"got {len(chunks)} chunks but {len(embeddings)} embeddings"
            )
        if not chunks:
            return
        self._collection.upsert(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            metadatas=[dict(chunk.metadata) for chunk in chunks],
            embeddings=embeddings,
        )

    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]:
        n_results = min(k, self.count())
        if n_results <= 0:
            return []

        result = self._collection.query(
            query_embeddings=[embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        ids = result["ids"][0]
        documents = result["documents"][0]
        metadatas = result["metadatas"][0]
        distances = result["distances"][0]

        return [
            RetrievedChunk(
                chunk=Chunk(
                    id=chunk_id,
                    text=document,
                    metadata=dict(metadata or {}),
                ),
                score=1.0 - distance,
            )
            for chunk_id, document, metadata, distance in zip(
                ids, documents, metadatas, distances
            )
        ]

    def count(self) -> int:
        return self._collection.count()
