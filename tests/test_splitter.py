import hashlib
import string

import pytest

from simple_rag.models import Document
from simple_rag.splitter import CharacterSplitter


def test_valid_parameters_are_stored():
    splitter = CharacterSplitter(chunk_size=10, chunk_overlap=2)
    assert splitter.chunk_size == 10
    assert splitter.chunk_overlap == 2


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap", "message"),
    [
        (0, 0, "chunk_size must be positive"),
        (-5, 0, "chunk_size must be positive"),
        (10, -1, "chunk_overlap must not be negative"),
        (10, 10, "must be smaller than chunk_size"),
        (10, 15, "must be smaller than chunk_size"),
    ],
)
def test_invalid_parameters_raise_value_error(chunk_size, chunk_overlap, message):
    with pytest.raises(ValueError, match=message):
        CharacterSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def test_overlapping_chunks_example():
    text = string.ascii_lowercase[:25]
    doc = Document(text=text, metadata={"source": "a.txt"})

    chunks = CharacterSplitter(chunk_size=10, chunk_overlap=2).split([doc])

    assert [c.text for c in chunks] == [text[0:10], text[8:18], text[16:25]]
    assert len(chunks[-1].text) == 9


def test_short_document_gives_single_chunk():
    doc = Document(text="short", metadata={"source": "a.txt"})

    chunks = CharacterSplitter(chunk_size=10, chunk_overlap=2).split([doc])

    assert [c.text for c in chunks] == ["short"]


def test_empty_document_gives_no_chunks():
    doc = Document(text="", metadata={"source": "a.txt"})
    assert CharacterSplitter(chunk_size=10, chunk_overlap=2).split([doc]) == []


def test_chunks_inherit_metadata_and_get_chunk_index():
    doc = Document(text="x" * 25, metadata={"source": "a.txt", "lang": "en"})

    chunks = CharacterSplitter(chunk_size=10, chunk_overlap=2).split([doc])

    assert [c.metadata for c in chunks] == [
        {"source": "a.txt", "lang": "en", "chunk_index": i} for i in range(3)
    ]
    assert doc.metadata == {"source": "a.txt", "lang": "en"}


def test_chunk_ids_are_stable_across_runs():
    doc = Document(text="x" * 25, metadata={"source": "a.txt"})

    first = CharacterSplitter(chunk_size=10, chunk_overlap=2).split([doc])
    second = CharacterSplitter(chunk_size=10, chunk_overlap=2).split([doc])

    assert [c.id for c in first] == [c.id for c in second]


def test_chunk_ids_are_sha256_of_source_and_index():
    doc = Document(text="hello", metadata={"source": "a.txt"})

    [chunk] = CharacterSplitter(chunk_size=10, chunk_overlap=2).split([doc])

    assert chunk.id == hashlib.sha256(b"a.txt:0").hexdigest()


def test_chunk_ids_are_unique_across_documents():
    docs = [
        Document(text="x" * 25, metadata={"source": "a.txt"}),
        Document(text="x" * 25, metadata={"source": "b.md"}),
    ]

    chunks = CharacterSplitter(chunk_size=10, chunk_overlap=2).split(docs)

    assert len(chunks) == 6
    assert len({c.id for c in chunks}) == 6
