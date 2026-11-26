import pytest
from fakes import FakeEmbedder, InMemoryVectorStore

from simple_rag.models import Chunk
from simple_rag.retriever import Retriever


def make_chunk(chunk_id: str, text: str, source: str = "a.txt") -> Chunk:
    return Chunk(id=chunk_id, text=text, metadata={"source": source, "chunk_index": 0})


def make_store(embedder: FakeEmbedder, chunks: list[Chunk]) -> InMemoryVectorStore:
    store = InMemoryVectorStore()
    store.add(chunks, embedder.embed([c.text for c in chunks]))
    return store


def test_relevant_chunk_ranks_first():
    embedder = FakeEmbedder()
    store = make_store(
        embedder,
        [
            make_chunk("bananas", "Bananas are a yellow fruit", "fruit.txt"),
            make_chunk("paris", "Paris is the capital of France", "geo.txt"),
            make_chunk("python", "Python is a programming language", "code.txt"),
        ],
    )

    results = Retriever(embedder, store).retrieve("What is the capital of France?")

    assert results[0].chunk.id == "paris"
    assert results[0].chunk.text == "Paris is the capital of France"
    assert results[0].chunk.metadata["source"] == "geo.txt"
    assert isinstance(results[0].score, float)


def test_results_are_ordered_by_descending_score():
    embedder = FakeEmbedder()
    store = make_store(
        embedder, [make_chunk(str(i), f"chunk number {i}") for i in range(10)]
    )

    results = Retriever(embedder, store).retrieve("chunk number 3")

    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_custom_top_k_is_respected():
    embedder = FakeEmbedder()
    store = make_store(
        embedder, [make_chunk(str(i), f"chunk number {i}") for i in range(10)]
    )

    results = Retriever(embedder, store, top_k=2).retrieve("chunk")

    assert len(results) == 2


def test_top_k_defaults_to_four():
    embedder = FakeEmbedder()
    store = make_store(
        embedder, [make_chunk(str(i), f"chunk number {i}") for i in range(10)]
    )
    retriever = Retriever(embedder, store)

    assert retriever.top_k == 4
    assert len(retriever.retrieve("chunk")) == 4


def test_fewer_chunks_than_top_k_returns_all():
    embedder = FakeEmbedder()
    store = make_store(embedder, [make_chunk("only", "the only chunk")])

    assert len(Retriever(embedder, store, top_k=4).retrieve("chunk")) == 1


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_blank_question_raises_without_querying_store(question):
    store = InMemoryVectorStore()
    retriever = Retriever(FakeEmbedder(), store)

    with pytest.raises(ValueError):
        retriever.retrieve(question)
    assert store.query_calls == 0


@pytest.mark.parametrize("top_k", [0, -1])
def test_non_positive_top_k_raises(top_k):
    with pytest.raises(ValueError):
        Retriever(FakeEmbedder(), InMemoryVectorStore(), top_k=top_k)
