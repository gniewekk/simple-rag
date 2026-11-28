"""Evaluate the RAG pipeline on a reference Q&A dataset using DeepEval."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Allow running directly as ``python eval/evaluate.py`` from the repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Disable DeepEval telemetry before importing deepeval.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval.metrics import (
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from openai import AsyncOpenAI, BadRequestError, OpenAI

from simple_rag.config import load_config
from simple_rag.models import ConfigError, RagError
from simple_rag.pipeline import RagPipeline, build_pipeline

DEFAULT_DATASET_PATH = Path("eval/dataset.json")
DEFAULT_THRESHOLD = 0.5


class OpenAICompatibleJudge(DeepEvalBaseLLM):
    """DeepEval judge model backed by any OpenAI-compatible chat endpoint.

    Reuses the project's ``LLM_BASE_URL``, ``LLM_API_KEY``, and ``LLM_MODEL``
    configuration so evaluation works with OpenAI, DeepSeek, Ollama, etc.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str | None = None,
    ) -> None:
        self._model_name = model
        self._api_key = api_key
        self._base_url = base_url
        self._async_client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        super().__init__(model=model)

    def load_model(self) -> OpenAI:
        return OpenAI(base_url=self._base_url, api_key=self._api_key)

    def get_model_name(self) -> str:
        return self._model_name

    def generate(self, prompt: str, schema: Any = None) -> str:
        client = self.model
        kwargs: dict[str, Any] = {
            "model": self._model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        if schema is not None:
            try:
                response = client.chat.completions.create(
                    **kwargs,
                    response_format={"type": "json_object"},
                )
                return response.choices[0].message.content or ""
            except BadRequestError:
                pass
        response = client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""

    async def a_generate(self, prompt: str, schema: Any = None) -> str:
        kwargs: dict[str, Any] = {
            "model": self._model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }
        if schema is not None:
            try:
                response = await self._async_client.chat.completions.create(
                    **kwargs,
                    response_format={"type": "json_object"},
                )
                return response.choices[0].message.content or ""
            except BadRequestError:
                pass
        response = await self._async_client.chat.completions.create(**kwargs)
        return response.choices[0].message.content or ""


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    """Load and validate a JSON list of evaluation questions and references."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"dataset file not found: {dataset_path}")

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("dataset must be a non-empty JSON array")

    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TypeError(f"dataset entry {index} must be a JSON object")
        if not item.get("question") or not item.get("reference"):
            raise ValueError(
                f"dataset entry {index} must include non-empty 'question' and 'reference'"
            )
    return raw


def collect_test_cases(
    pipeline: RagPipeline,
    dataset: list[dict[str, Any]],
) -> list[tuple[str, LLMTestCase, list[str]]]:
    """Run each dataset question through retrieval and generation."""
    if pipeline.generator is None:
        raise ConfigError(
            "LLM_API_KEY is not set; set it in the environment or in .env "
            "(any non-empty value works for local servers such as Ollama)"
        )

    cases: list[tuple[str, LLMTestCase, list[str]]] = []
    for index, item in enumerate(dataset, start=1):
        case_id = str(item.get("id", f"q{index}"))
        question = str(item["question"])
        reference = str(item["reference"])

        retrieved = pipeline.retriever.retrieve(question)
        answer = pipeline.generator.generate(question, retrieved)
        contexts = [item.chunk.text for item in retrieved]

        test_case = LLMTestCase(
            input=question,
            actual_output=answer.text,
            expected_output=reference,
            retrieval_context=contexts,
        )
        cases.append((case_id, test_case, answer.sources))
    return cases


def build_metrics(
    judge: DeepEvalBaseLLM,
    threshold: float = DEFAULT_THRESHOLD,
) -> list[BaseMetric]:
    """Build the core RAG DeepEval metrics configured with ``judge``."""
    common = {
        "threshold": threshold,
        "model": judge,
        "include_reason": True,
        "async_mode": False,
    }
    return [
        FaithfulnessMetric(**common),
        AnswerRelevancyMetric(**common),
        ContextualPrecisionMetric(**common),
        ContextualRecallMetric(**common),
    ]


def evaluate_cases(
    cases: list[tuple[str, LLMTestCase, list[str]]],
    metrics: list[BaseMetric],
) -> dict[str, Any]:
    """Measure all ``metrics`` on each test case and compute aggregate averages."""
    results: list[dict[str, Any]] = []
    totals: dict[str, list[float]] = {}

    for case_id, test_case, sources in cases:
        metric_scores: dict[str, dict[str, Any]] = {}
        for metric in metrics:
            metric.measure(test_case)
            name = metric.__class__.__name__
            score = float(metric.score) if metric.score is not None else 0.0
            metric_scores[name] = {
                "score": score,
                "passed": bool(metric.is_successful()),
                "reason": metric.reason,
            }
            totals.setdefault(name, []).append(score)

        results.append(
            {
                "id": case_id,
                "question": test_case.input,
                "actual_output": test_case.actual_output,
                "expected_output": test_case.expected_output,
                "sources": sources,
                "metrics": metric_scores,
            }
        )

    summary = {
        name: round(sum(scores) / len(scores), 4) if scores else 0.0
        for name, scores in totals.items()
    }
    return {
        "num_cases": len(cases),
        "summary": summary,
        "cases": results,
    }


def format_summary(report: dict[str, Any]) -> str:
    """Format an evaluation report as a readable terminal summary."""
    lines = [
        f"Evaluated {report['num_cases']} question(s).",
        "",
        "Average RAG Metric Scores:",
    ]
    for metric_name, avg_score in report["summary"].items():
        lines.append(f"  - {metric_name}: {avg_score:.4f}")

    lines.append("")
    lines.append("Per-Question Breakdown:")
    for case in report["cases"]:
        scores_str = ", ".join(
            f"{name}={info['score']:.2f}" for name, info in case["metrics"].items()
        )
        lines.append(f"  [{case['id']}] {scores_str}")
        lines.append(f"      Q: {case['question']}")
        lines.append(f"      A: {case['actual_output']}")
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eval/evaluate.py",
        description="Evaluate the simple-rag pipeline with DeepEval.",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the JSON evaluation dataset (default: eval/dataset.json).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Pass/fail score threshold for metrics (default: 0.5).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on the number of dataset questions to evaluate.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the full JSON evaluation report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config()
        api_key = config.require_llm_api_key()
        dataset = load_dataset(args.dataset)
        if args.limit is not None:
            if args.limit <= 0:
                raise ValueError("--limit must be a positive integer")
            dataset = dataset[: args.limit]

        pipeline = build_pipeline(config)
        cases = collect_test_cases(pipeline, dataset)
        judge = OpenAICompatibleJudge(
            model=config.llm_model,
            api_key=api_key,
            base_url=config.llm_base_url,
        )
        metrics = build_metrics(judge=judge, threshold=args.threshold)
        report = evaluate_cases(cases, metrics)
    except (RagError, ValueError, TypeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(format_summary(report))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved full report to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
