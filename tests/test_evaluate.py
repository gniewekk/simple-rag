"""Unit tests for the DeepEval RAG evaluation script."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("deepeval")

from eval.evaluate import (
    CollectedCase,
    OpenAICompatibleJudge,
    collect_test_cases,
    evaluate_cases,
    format_summary,
    load_dataset,
)
from simple_rag.generator import Generator
from simple_rag.models import ConfigError, Document, TokenUsage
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
    collected = cases[0]
    assert collected.case_id == "q1"
    assert collected.test_case.input == "When was Helios Robotics founded?"
    assert collected.test_case.actual_output == "Helios Robotics was founded in 2019."
    assert collected.test_case.expected_output == "In 2019 in Gdansk, Poland."
    assert collected.test_case.retrieval_context == [
        "Helios Robotics was founded in 2019 in Gdansk, Poland."
    ]
    assert collected.sources == ["company_overview.md"]
    assert collected.latency_ms["retrieval"] >= 0
    assert collected.latency_ms["generation"] >= 0
    assert collected.latency_ms["total"] >= 0
    assert collected.token_usage is None


def test_collect_test_cases_captures_llm_token_usage() -> None:
    embedder = FakeEmbedder()
    store = InMemoryVectorStore()
    splitter = CharacterSplitter(chunk_size=200, chunk_overlap=0)
    retriever = Retriever(embedder=embedder, store=store, top_k=2)

    class UsageLLM(FakeLLM):
        def __init__(self) -> None:
            super().__init__(answer="42")
            self.last_usage: TokenUsage | None = None

        def complete(self, prompt: str) -> str:
            self.last_usage = TokenUsage(
                prompt_tokens=100, completion_tokens=15, total_tokens=115
            )
            return super().complete(prompt)

    docs = [Document(text="The answer is 42.", metadata={"source": "guide.md"})]
    pipeline = RagPipeline(
        loader=lambda _: docs,
        splitter=splitter,
        embedder=embedder,
        store=store,
        retriever=retriever,
        generator=Generator(llm=UsageLLM()),
    )
    pipeline.ingest("ignored")

    cases = collect_test_cases(
        pipeline, [{"id": "q1", "question": "What is the answer?", "reference": "42"}]
    )
    assert cases[0].token_usage == {
        "prompt_tokens": 100,
        "completion_tokens": 15,
        "total_tokens": 115,
    }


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
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=SimpleNamespace(prompt_tokens=80, completion_tokens=20, total_tokens=100),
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
    assert judge.usage_summary() == {
        "prompt_tokens": 80,
        "completion_tokens": 20,
        "total_tokens": 100,
        "calls": 1,
    }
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
    case1 = CollectedCase(
        case_id="q1",
        test_case=SimpleNamespace(
            input="Q1?",
            actual_output="Answer 1",
            expected_output="Ref 1",
        ),
        sources=["doc.md"],
        latency_ms={"retrieval": 10.0, "generation": 190.0, "total": 200.0},
        token_usage={
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
        },
    )
    case2 = CollectedCase(
        case_id="q2",
        test_case=SimpleNamespace(
            input="Q2?",
            actual_output="Answer 2",
            expected_output="Ref 2",
        ),
        sources=["doc.md"],
        latency_ms={"retrieval": 20.0, "generation": 380.0, "total": 400.0},
        token_usage={
            "prompt_tokens": 200,
            "completion_tokens": 40,
            "total_tokens": 240,
        },
    )
    metric = _StubMetric(score=0.85, passed=True, reason="Grounded")
    judge_usage = {
        "prompt_tokens": 500,
        "completion_tokens": 80,
        "total_tokens": 580,
        "calls": 8,
    }

    report = evaluate_cases([case1, case2], [metric], judge_usage=judge_usage)
    assert report["num_cases"] == 2
    assert report["summary"]["_StubMetric"] == 0.85
    assert report["cases"][0]["metrics"]["_StubMetric"]["passed"] is True
    assert report["cases"][0]["latency_ms"]["total"] == 200.0
    assert report["cases"][0]["token_usage"]["total_tokens"] == 120

    perf = report["performance"]
    assert perf["latency_ms"] == {
        "avg_retrieval": 15.0,
        "avg_generation": 285.0,
        "avg_total": 300.0,
        "p50_total": 300.0,
        "p95_total": 390.0,
        "total": 600.0,
    }
    assert perf["tokens"]["generation"] == {
        "prompt_tokens": 300,
        "completion_tokens": 60,
        "total_tokens": 360,
        "avg_total_tokens": 180.0,
    }
    assert perf["tokens"]["judge"] == judge_usage

    summary_text = format_summary(report)
    assert "Evaluated 2 question(s)." in summary_text
    assert "_StubMetric: 0.8500" in summary_text
    assert "Response Latency:" in summary_text
    assert "avg total: 300.00 ms" in summary_text
    assert "Token Usage:" in summary_text
    assert (
        "generation: 360 total (300 prompt, 60 completion, avg 180.0/question)"
        in summary_text
    )
    assert "judge: 580 total (500 prompt, 80 completion, 8 calls)" in summary_text
    assert "[q1] _StubMetric=0.85 | 200.0ms | 120 tok (100p/20c)" in summary_text


def test_evaluate_cases_excludes_unanswerable_from_retrieval_and_relevancy_avg() -> (
    None
):
    class _PerCaseMetric:
        def __init__(self, scores: dict[str, float]) -> None:
            self._scores = scores
            self.score = 0.0
            self.reason = "ok"

        def measure(self, test_case: object) -> None:
            self.score = self._scores[test_case.input]  # type: ignore[attr-defined]

        def is_successful(self) -> bool:
            return self.score >= 0.5

    class _Faithfulness(_PerCaseMetric):
        pass

    class _AnswerRelevancy(_PerCaseMetric):
        pass

    class _ContextualPrecision(_PerCaseMetric):
        pass

    class _ContextualRecall(_PerCaseMetric):
        pass

    _Faithfulness.__name__ = "FaithfulnessMetric"
    _AnswerRelevancy.__name__ = "AnswerRelevancyMetric"
    _ContextualPrecision.__name__ = "ContextualPrecisionMetric"
    _ContextualRecall.__name__ = "ContextualRecallMetric"

    answerable = CollectedCase(
        case_id="q1",
        test_case=SimpleNamespace(
            input="Q1?", actual_output="A1", expected_output="R1"
        ),
        sources=["doc.md"],
        latency_ms={"retrieval": 1.0, "generation": 1.0, "total": 2.0},
        category="single_doc_detail",
    )
    unanswerable = CollectedCase(
        case_id="q2",
        test_case=SimpleNamespace(
            input="Q2?", actual_output="I don't know", expected_output="I don't know"
        ),
        sources=["doc.md"],
        latency_ms={"retrieval": 1.0, "generation": 1.0, "total": 2.0},
        category="unanswerable",
    )

    metrics = [
        _Faithfulness({"Q1?": 1.0, "Q2?": 0.5}),
        _AnswerRelevancy({"Q1?": 0.8, "Q2?": 0.0}),
        _ContextualPrecision({"Q1?": 0.6, "Q2?": 0.0}),
        _ContextualRecall({"Q1?": 0.9, "Q2?": 0.0}),
    ]
    report = evaluate_cases([answerable, unanswerable], metrics)
    assert report["summary"] == {
        "FaithfulnessMetric": 0.75,
        "AnswerRelevancyMetric": 0.8,
        "ContextualPrecisionMetric": 0.6,
        "ContextualRecallMetric": 0.9,
    }
    assert "excludes 1 unanswerable case(s)" in format_summary(report)
