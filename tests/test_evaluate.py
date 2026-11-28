"""Unit tests for the DeepEval RAG evaluation script."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("deepeval")

from eval.evaluate import (
    OpenAICompatibleJudge,
    collect_test_cases,
    evaluate_cases,
    format_summary,
    load_dataset,
)
from simple_rag.generator import Generator
from simple_rag.models import ConfigError, Document
from simple_rag.pipeline import RagPipeline
from simple_rag.retriever import Retriever
from simple_rag.splitter import CharacterSplitter
from tests.fakes import FakeEmbedder, FakeLLM, InMemoryVectorStore


def test_load_dataset_reads_sample_file() -> None:
    dataset = load_dataset(Path("eval/dataset.json"))
    assert len(dataset) == 8
    assert all("question" in item and "reference" in item for item in dataset)


def test_load_dataset_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "missing.json")


def test_load_dataset_invalid_structure_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.json"
    bad_file.write_text(json.dumps([{"question": "Only question"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="reference"):
        load_dataset(bad_file)


def test_collect_test_cases_uses_retriever_and_generator() -> None:
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    splitter = CharacterSplitter(chunk_size=200, chunk_overlap=0)
    retriever = Retriever(embedder=embedder, store=store, top_k=2)
    llm = FakeLLM(answer="Helios Robotics was founded in 2019.")
    generator = Generator(llm=llm)

    docs = [
        Document(
            text="Helios Robotics was founded in 2019 in Gdansk, Poland.",
            metadata={"source": "company_overview.md"},
        )
    ]
    pipeline = RagPipeline(
        loader=lambda _: docs,
        splitter=splitter,
        embedder=embedder,
        store=store,
        retriever=retriever,
        generator=generator,
    )
    pipeline.ingest("ignored")

    dataset = [
        {
            "id": "q1",
            "question": "When was Helios Robotics founded?",
            "reference": "In 2019 in Gdansk, Poland.",
        }
    ]
    cases = collect_test_cases(pipeline, dataset)
    assert len(cases) == 1
    case_id, test_case, sources = cases[0]
    assert case_id == "q1"
    assert test_case.input == "When was Helios Robotics founded?"
    assert test_case.actual_output == "Helios Robotics was founded in 2019."
    assert test_case.expected_output == "In 2019 in Gdansk, Poland."
    assert test_case.retrieval_context == [
        "Helios Robotics was founded in 2019 in Gdansk, Poland."
    ]
    assert sources == ["company_overview.md"]


def test_collect_test_cases_requires_generator() -> None:
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    pipeline = RagPipeline(
        loader=lambda _: [],
        splitter=CharacterSplitter(chunk_size=100, chunk_overlap=0),
        embedder=embedder,
        store=store,
        retriever=Retriever(embedder=embedder, store=store, top_k=2),
        generator=None,
    )
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        collect_test_cases(pipeline, [{"question": "Q?", "reference": "A."}])


def test_openai_compatible_judge_passes_config_and_json_mode() -> None:
    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = fake_response

    with (
        patch("eval.evaluate.OpenAI", return_value=mock_client) as mock_openai,
        patch("eval.evaluate.AsyncOpenAI") as mock_async_openai,
    ):
        judge = OpenAICompatibleJudge(
            model="deepseek-chat",
            api_key="test-key",
            base_url="https://api.deepseek.com",
        )
        result = judge.generate("Evaluate this", schema=object)

    mock_openai.assert_called_once_with(
        base_url="https://api.deepseek.com",
        api_key="test-key",
    )
    mock_async_openai.assert_called_once_with(
        base_url="https://api.deepseek.com",
        api_key="test-key",
    )
    assert judge.get_model_name() == "deepseek-chat"
    assert result == '{"ok": true}'
    mock_client.chat.completions.create.assert_called_once_with(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "Evaluate this"}],
        temperature=0,
        response_format={"type": "json_object"},
    )


class _StubMetric:
    def __init__(self, score: float, passed: bool, reason: str) -> None:
        self.score = score
        self._passed = passed
        self.reason = reason

    def measure(self, test_case: object) -> float:
        return self.score

    def is_successful(self) -> bool:
        return self._passed


def test_evaluate_cases_and_format_summary() -> None:
    test_case = SimpleNamespace(
        input="Q1?",
        actual_output="Answer 1",
        expected_output="Ref 1",
    )
    metric = _StubMetric(score=0.85, passed=True, reason="Grounded")

    report = evaluate_cases([("q1", test_case, ["doc.md"])], [metric])
    assert report["num_cases"] == 1
    assert report["summary"]["_StubMetric"] == 0.85
    assert report["cases"][0]["metrics"]["_StubMetric"]["passed"] is True

    summary_text = format_summary(report)
    assert "Evaluated 1 question(s)." in summary_text
    assert "_StubMetric: 0.8500" in summary_text
    assert "[q1]" in summary_text
