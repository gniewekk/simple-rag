"""Simple RAG: a minimal, modular Retrieval-Augmented Generation system.

Each RAG stage (loading, splitting, embedding, storage, retrieval, generation)
lives in its own module and communicates only through the shared data
structures in ``simple_rag.models``.
"""
