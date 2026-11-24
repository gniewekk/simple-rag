import pytest
from fakes import FakeEmbedder, FakeLLM, InMemoryVectorStore, cosine_similarity

from simple_rag.interfaces import Embedder, LLMClient, VectorStore
from simple_rag.models import Chunk


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(id=chunk_id, text=text, metadata={"source": "a.txt", "chunk_index": 0})


def test_fakes_satisfy_protocols():
    assert isinstance(FakeEmbedder(), Embedder)
    assert isinstance(InMemoryVectorStore(), VectorStore)
    assert isinstance(FakeLLM(), LLMClient)


def test_fake_embedder_is_deterministic():
    texts = ["Paris is the capital of France", "bananas are yellow"]
    assert FakeEmbedder().embed(texts) == FakeEmbedder().embed(texts)


def test_fake_embedder_returns_one_vector_per_text_with_fixed_length():
    vectors = FakeEmbedder(dim=32).embed(["a b", "c", ""])
    assert len(vectors) == 3
    assert all(len(v) == 32 for v in vectors)


def test_fake_embedder_shared_words_score_higher():
    question, related, unrelated = FakeEmbedder().embed(
        [
            "What is the capital of France?",
            "Paris is the capital of France",
            "Bananas are a yellow fruit",
        ]
    )
    assert cosine_similarity(question, related) > cosine_similarity(question, unrelated)


def test_in_memory_store_upserts_by_id():
    store = InMemoryVectorStore()
    store.add([make_chunk("1", "old")], [[1.0, 0.0]])
    store.add([make_chunk("1", "new")], [[0.0, 1.0]])

    assert store.count() == 1
    [result] = store.query([0.0, 1.0], k=5)
    assert result.chunk.text == "new"


def test_in_memory_store_query_orders_by_descending_score_and_limits_k():
    store = InMemoryVectorStore()
    store.add(
        [make_chunk("a", "a"), make_chunk("b", "b"), make_chunk("c", "c")],
        [[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]],
    )

    results = store.query([1.0, 0.0], k=2)

    assert [r.chunk.id for r in results] == ["a", "b"]
    assert results[0].score > results[1].score


def test_in_memory_store_rejects_length_mismatch():
    store = InMemoryVectorStore()
    with pytest.raises(ValueError):
        store.add([make_chunk("a", "a"), make_chunk("b", "b")], [[1.0]])
    assert store.count() == 0


def test_fake_llm_records_prompts_and_returns_canned_answer():
    llm = FakeLLM(answer="42")
    assert llm.complete("Q?") == "42"
    assert llm.prompts == ["Q?"]
