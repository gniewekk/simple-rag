from dataclasses import FrozenInstanceError

import pytest

from simple_rag.models import (
    Answer,
    Chunk,
    ConfigError,
    Document,
    GenerationError,
    LoaderError,
    RagError,
    RetrievedChunk,
)


def test_document_fields():
    doc = Document(text="hello", metadata={"source": "notes.txt"})
    assert doc.text == "hello"
    assert doc.metadata == {"source": "notes.txt"}


def test_chunk_fields():
    chunk = Chunk(id="abc", text="hel", metadata={"source": "a.txt", "chunk_index": 0})
    assert chunk.id == "abc"
    assert chunk.text == "hel"
    assert chunk.metadata["chunk_index"] == 0


def test_retrieved_chunk_fields():
    chunk = Chunk(id="abc", text="hel", metadata={"source": "a.txt", "chunk_index": 0})
    retrieved = RetrievedChunk(chunk=chunk, score=0.9)
    assert retrieved.chunk is chunk
    assert retrieved.score == 0.9


def test_answer_fields():
    answer = Answer(text="42", sources=["a.txt", "b.md"])
    assert answer.text == "42"
    assert answer.sources == ["a.txt", "b.md"]


@pytest.mark.parametrize(
    ("instance", "field"),
    [
        (Document(text="t", metadata={}), "text"),
        (Chunk(id="i", text="t", metadata={}), "id"),
        (
            RetrievedChunk(chunk=Chunk(id="i", text="t", metadata={}), score=1.0),
            "score",
        ),
        (Answer(text="t", sources=[]), "text"),
    ],
)
def test_instances_are_immutable(instance, field):
    with pytest.raises(FrozenInstanceError):
        setattr(instance, field, "changed")


@pytest.mark.parametrize("error_cls", [LoaderError, ConfigError, GenerationError])
def test_errors_derive_from_rag_error(error_cls):
    assert issubclass(error_cls, RagError)
    assert issubclass(RagError, Exception)
