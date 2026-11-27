from unittest.mock import MagicMock

import pytest
from fakes import FakeEmbedder, FakeLLM, InMemoryVectorStore

from simple_rag.config import Config
from simple_rag.generator import Generator
from simple_rag.loader import load_directory
from simple_rag.models import ConfigError
from simple_rag.pipeline import IngestResult, RagPipeline, build_pipeline
from simple_rag.retriever import Retriever
from simple_rag.splitter import CharacterSplitter


def make_pipeline(
    *,
    chunk_size: int = 100,
    chunk_overlap: int = 20,
    top_k: int = 2,
    llm_answer: str = "Paris is the capital of France.",
    with_generator: bool = True,
) -> tuple[RagPipeline, InMemoryVectorStore, FakeLLM]:
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    llm = FakeLLM(llm_answer)
    pipeline = RagPipeline(
        loader=load_directory,
        splitter=CharacterSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap),
        embedder=embedder,
        store=store,
        retriever=Retriever(embedder=embedder, store=store, top_k=top_k),
        generator=Generator(llm) if with_generator else None,
    )
    return pipeline, store, llm


def test_ingest_stores_all_chunks_and_reports_counts(tmp_path):
    (tmp_path / "a.txt").write_text("alpha " * 30, encoding="utf-8")
    (tmp_path / "b.md").write_text("beta content", encoding="utf-8")
    pipeline, store, _ = make_pipeline(chunk_size=100, chunk_overlap=20)

    result = pipeline.ingest(tmp_path)

    assert result == IngestResult(documents=2, chunks=store.count())
    assert result.chunks == 3


def test_reingest_is_idempotent(tmp_path):
    (tmp_path / "a.txt").write_text("alpha " * 30, encoding="utf-8")
    (tmp_path / "b.md").write_text("beta content", encoding="utf-8")
    pipeline, store, _ = make_pipeline(chunk_size=100, chunk_overlap=20)

    first = pipeline.ingest(tmp_path)
    count_after_first = store.count()
    second = pipeline.ingest(tmp_path)

    assert second == first
    assert store.count() == count_after_first


def test_ingest_empty_directory_reports_zero_counts(tmp_path):
    pipeline, store, _ = make_pipeline()

    result = pipeline.ingest(tmp_path)

    assert result == IngestResult(documents=0, chunks=0)
    assert store.count() == 0


def test_ask_passes_relevant_chunk_to_llm_and_returns_source(tmp_path):
    france = tmp_path / "france.txt"
    france.write_text("Paris is the capital of France.", encoding="utf-8")
    (tmp_path / "cooking.txt").write_text(
        "Boil salted water before adding pasta.", encoding="utf-8"
    )
    pipeline, _, llm = make_pipeline(top_k=1, llm_answer="Paris.")

    pipeline.ingest(tmp_path)
    answer = pipeline.ask("What is the capital of France?")

    assert answer.text == "Paris."
    assert answer.sources == [str(france)]
    assert len(llm.prompts) == 1
    assert "Paris is the capital of France." in llm.prompts[0]


def test_ask_with_blank_question_raises_value_error():
    pipeline, _, _ = make_pipeline()

    with pytest.raises(ValueError, match="question"):
        pipeline.ask("   ")


def test_ask_without_generator_raises_config_error():
    pipeline, _, _ = make_pipeline(with_generator=False)

    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        pipeline.ask("What is the capital of France?")


def test_build_pipeline_wires_config_into_all_components(tmp_path, monkeypatch):
    embedder_cls = MagicMock(return_value=FakeEmbedder())
    store_cls = MagicMock(return_value=InMemoryVectorStore())
    llm_cls = MagicMock(return_value=FakeLLM())
    monkeypatch.setattr("simple_rag.pipeline.SentenceTransformerEmbedder", embedder_cls)
    monkeypatch.setattr("simple_rag.pipeline.ChromaVectorStore", store_cls)
    monkeypatch.setattr("simple_rag.pipeline.OpenAIChatClient", llm_cls)

    config = Config(
        embedding_model="custom-embedding-model",
        chunk_size=500,
        chunk_overlap=50,
        top_k=7,
        chroma_dir=tmp_path / "chroma",
        llm_base_url="http://localhost:11434/v1",
        llm_model="llama3",
        llm_api_key="test-key",
    )

    pipeline = build_pipeline(config)

    assert pipeline.loader is load_directory
    assert pipeline.splitter.chunk_size == 500
    assert pipeline.splitter.chunk_overlap == 50
    embedder_cls.assert_called_once_with(model_name="custom-embedding-model")
    store_cls.assert_called_once_with(persist_dir=tmp_path / "chroma")
    assert pipeline.retriever.top_k == 7
    assert pipeline.retriever.embedder is embedder_cls.return_value
    assert pipeline.retriever.store is store_cls.return_value
    llm_cls.assert_called_once_with(
        model="llama3",
        api_key="test-key",
        base_url="http://localhost:11434/v1",
    )
    assert pipeline.generator is not None
    assert pipeline.generator.llm is llm_cls.return_value


def test_build_pipeline_without_api_key_allows_ingest_and_defers_error_to_ask(
    tmp_path, monkeypatch
):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "note.txt").write_text("Hello world", encoding="utf-8")

    monkeypatch.setattr(
        "simple_rag.pipeline.SentenceTransformerEmbedder",
        MagicMock(return_value=FakeEmbedder()),
    )
    monkeypatch.setattr(
        "simple_rag.pipeline.ChromaVectorStore",
        MagicMock(return_value=InMemoryVectorStore()),
    )
    llm_cls = MagicMock()
    monkeypatch.setattr("simple_rag.pipeline.OpenAIChatClient", llm_cls)

    pipeline = build_pipeline(Config(chroma_dir=tmp_path / "chroma", llm_api_key=None))

    llm_cls.assert_not_called()
    assert pipeline.ingest(docs_dir) == IngestResult(documents=1, chunks=1)
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        pipeline.ask("What does the note say?")
