import pytest

from simple_rag.interfaces import VectorStore
from simple_rag.models import Chunk
from simple_rag.vector_store import ChromaVectorStore


def make_chunk(
    chunk_id: str, text: str, source: str = "a.txt", index: int = 0
) -> Chunk:
    return Chunk(
        id=chunk_id,
        text=text,
        metadata={"source": source, "chunk_index": index},
    )


def test_chroma_vector_store_satisfies_protocol(tmp_path):
    assert isinstance(ChromaVectorStore(tmp_path), VectorStore)


def test_add_increases_count(tmp_path):
    store = ChromaVectorStore(tmp_path)
    store.add(
        [make_chunk("1", "one"), make_chunk("2", "two")],
        [[1.0, 0.0], [0.0, 1.0]],
    )
    assert store.count() == 2


def test_readd_same_id_is_upsert_not_duplicate(tmp_path):
    store = ChromaVectorStore(tmp_path)
    store.add([make_chunk("1", "old")], [[1.0, 0.0]])
    store.add([make_chunk("1", "new")], [[0.0, 1.0]])

    assert store.count() == 1
    [result] = store.query([0.0, 1.0], k=5)
    assert result.chunk.text == "new"


def test_length_mismatch_raises_and_stores_nothing(tmp_path):
    store = ChromaVectorStore(tmp_path)
    with pytest.raises(ValueError, match="chunks but .* embeddings"):
        store.add([make_chunk("1", "one"), make_chunk("2", "two")], [[1.0, 0.0]])
    assert store.count() == 0


def test_query_returns_top_k_by_descending_score(tmp_path):
    store = ChromaVectorStore(tmp_path)
    store.add(
        [
            make_chunk("a", "a"),
            make_chunk("b", "b"),
            make_chunk("c", "c"),
            make_chunk("d", "d"),
            make_chunk("e", "e"),
        ],
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.5, 0.5],
            [0.1, 0.9],
            [0.0, 1.0],
        ],
    )

    results = store.query([1.0, 0.0], k=3)

    assert len(results) == 3
    assert [r.chunk.id for r in results] == ["a", "b", "c"]
    assert results[0].score > results[1].score > results[2].score
    assert results[0].score == pytest.approx(1.0)


def test_query_returns_fewer_than_k_when_store_is_small(tmp_path):
    store = ChromaVectorStore(tmp_path)
    store.add(
        [make_chunk("a", "a"), make_chunk("b", "b")],
        [[1.0, 0.0], [0.0, 1.0]],
    )

    results = store.query([1.0, 0.0], k=5)

    assert len(results) == 2
    assert results[0].chunk.id == "a"


def test_query_empty_store_returns_empty_list(tmp_path):
    store = ChromaVectorStore(tmp_path)
    assert store.query([1.0, 0.0], k=3) == []


def test_store_persists_across_reopen(tmp_path):
    first = ChromaVectorStore(tmp_path)
    first.add(
        [make_chunk("1", "persisted", source="notes.txt", index=0)],
        [[1.0, 0.0]],
    )
    assert first.count() == 1
    del first

    second = ChromaVectorStore(tmp_path)
    results = second.query([1.0, 0.0], k=1)

    assert second.count() == 1
    assert results[0].chunk.id == "1"
    assert results[0].chunk.text == "persisted"
    assert results[0].chunk.metadata["source"] == "notes.txt"
