"""Evaluate the RAG pipeline on a reference Q&A dataset using DeepEval."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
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
from simple_rag.llm_client import extract_token_usage
from simple_rag.models import ConfigError, RagError, TokenUsage
from simple_rag.pipeline import RagPipeline, build_pipeline

DEFAULT_DATASET_PATH = Path("eval/dataset.json")
DEFAULT_THRESHOLD = 0.5
UNANSWERABLE_CATEGORY = "unanswerable"
UNANSWERABLE_EXCLUDED_METRICS = frozenset(
    {
        "AnswerRelevancyMetric",
        "ContextualPrecisionMetric",
        "ContextualRecallMetric",
    }
)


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
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.calls = 0
        super().__init__(model=model)

    def load_model(self) -> OpenAI:
        return OpenAI(base_url=self._base_url, api_key=self._api_key)

    def get_model_name(self) -> str:
        return self._model_name

    def _record_usage(self, response: Any) -> None:
        self.calls += 1
        usage = extract_token_usage(response)
        if usage is not None:
            self.prompt_tokens += usage.prompt_tokens
            self.completion_tokens += usage.completion_tokens
            self.total_tokens += usage.total_tokens

    def usage_summary(self) -> dict[str, int] | None:
        """Return accumulated token usage across judge calls, or ``None`` if unavailable."""
        if self.calls == 0 or self.total_tokens == 0:
            return None
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
        }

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
                self._record_usage(response)
                return response.choices[0].message.content or ""
            except BadRequestError:
                pass
        response = client.chat.completions.create(**kwargs)
        self._record_usage(response)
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
                self._record_usage(response)
                return response.choices[0].message.content or ""
            except BadRequestError:
                pass
        response = await self._async_client.chat.completions.create(**kwargs)
        self._record_usage(response)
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


@dataclass(frozen=True)
class CollectedCase:
    """One RAG run captured for evaluation, including latency and token usage."""

    case_id: str
    test_case: LLMTestCase
    sources: list[str]
    latency_ms: dict[str, float]
    token_usage: dict[str, int] | None = None
    category: str | None = None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (pct / 100.0) * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    weight = pos - low
    return ordered[low] + (ordered[high] - ordered[low]) * weight


def collect_test_cases(
    pipeline: RagPipeline,
    dataset: list[dict[str, Any]],
) -> list[CollectedCase]:
    """Run each dataset question through retrieval and generation."""
    if pipeline.generator is None:
        raise ConfigError(
            "LLM_API_KEY is not set; set it in the environment or in .env "
            "(any non-empty value works for local servers such as Ollama)"
        )

    cases: list[CollectedCase] = []
    llm = pipeline.generator.llm
    for index, item in enumerate(dataset, start=1):
        case_id = str(item.get("id", f"q{index}"))
        question = str(item["question"])
        reference = str(item["reference"])

        t0 = time.perf_counter()
        retrieved = pipeline.retriever.retrieve(question)
        t1 = time.perf_counter()

        if hasattr(llm, "last_usage"):
            llm.last_usage = None
        answer = pipeline.generator.generate(question, retrieved)
        t2 = time.perf_counter()

        retrieval_ms = (t1 - t0) * 1000.0
        generation_ms = (t2 - t1) * 1000.0
        latency_ms = {
            "retrieval": round(retrieval_ms, 2),
            "generation": round(generation_ms, 2),
            "total": round(retrieval_ms + generation_ms, 2),
        }

        raw_usage = getattr(llm, "last_usage", None)
        token_usage = (
            {
                "prompt_tokens": raw_usage.prompt_tokens,
                "completion_tokens": raw_usage.completion_tokens,
                "total_tokens": raw_usage.total_tokens,
            }
            if isinstance(raw_usage, TokenUsage)
            else None
        )

        contexts = [chunk.chunk.text for chunk in retrieved]
        test_case = LLMTestCase(
            input=question,
            actual_output=answer.text,
            expected_output=reference,
            retrieval_context=contexts,
        )
        cases.append(
            CollectedCase(
                case_id=case_id,
                test_case=test_case,
                sources=answer.sources,
                latency_ms=latency_ms,
                token_usage=token_usage,
                category=item.get("category"),
            )
        )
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
    cases: list[CollectedCase],
    metrics: list[BaseMetric],
    judge_usage: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Measure all ``metrics`` on each test case and compute aggregate averages."""
    results: list[dict[str, Any]] = []
    totals: dict[str, list[float]] = {}
    retrieval_times: list[float] = []
    generation_times: list[float] = []
    total_times: list[float] = []
    gen_prompt_tokens = 0
    gen_completion_tokens = 0
    gen_total_tokens = 0
    gen_usage_cases = 0

    for case in cases:
        metric_scores: dict[str, dict[str, Any]] = {}
        is_unanswerable = case.category == UNANSWERABLE_CATEGORY
        for metric in metrics:
            metric.measure(case.test_case)
            name = metric.__class__.__name__
            score = float(metric.score) if metric.score is not None else 0.0
            metric_scores[name] = {
                "score": score,
                "passed": bool(metric.is_successful()),
                "reason": metric.reason,
            }
            if not (is_unanswerable and name in UNANSWERABLE_EXCLUDED_METRICS):
                totals.setdefault(name, []).append(score)

        retrieval_times.append(case.latency_ms["retrieval"])
        generation_times.append(case.latency_ms["generation"])
        total_times.append(case.latency_ms["total"])
        if case.token_usage is not None:
            gen_prompt_tokens += case.token_usage["prompt_tokens"]
            gen_completion_tokens += case.token_usage["completion_tokens"]
            gen_total_tokens += case.token_usage["total_tokens"]
            gen_usage_cases += 1

        entry: dict[str, Any] = {
            "id": case.case_id,
            "question": case.test_case.input,
            "actual_output": case.test_case.actual_output,
            "expected_output": case.test_case.expected_output,
            "sources": case.sources,
            "latency_ms": case.latency_ms,
            "token_usage": case.token_usage,
            "metrics": metric_scores,
        }
        if case.category is not None:
            entry["category"] = case.category
        results.append(entry)

    summary = {
        name: round(sum(scores) / len(scores), 4) if scores else 0.0
        for name, scores in totals.items()
    }
    n = len(cases)
    latency_summary = {
        "avg_retrieval": round(sum(retrieval_times) / n, 2) if n else 0.0,
        "avg_generation": round(sum(generation_times) / n, 2) if n else 0.0,
        "avg_total": round(sum(total_times) / n, 2) if n else 0.0,
        "p50_total": round(_percentile(total_times, 50), 2),
        "p95_total": round(_percentile(total_times, 95), 2),
        "total": round(sum(total_times), 2),
    }
    generation_tokens_summary = (
        {
            "prompt_tokens": gen_prompt_tokens,
            "completion_tokens": gen_completion_tokens,
            "total_tokens": gen_total_tokens,
            "avg_total_tokens": round(gen_total_tokens / gen_usage_cases, 1),
        }
        if gen_usage_cases > 0
        else None
    )
    return {
        "num_cases": n,
        "summary": summary,
        "performance": {
            "latency_ms": latency_summary,
            "tokens": {
                "generation": generation_tokens_summary,
                "judge": judge_usage,
            },
        },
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
    unanswerable_count = sum(
        1 for c in report["cases"] if c.get("category") == UNANSWERABLE_CATEGORY
    )
    if unanswerable_count:
        lines.append(
            f"  (excludes {unanswerable_count} unanswerable case(s) from "
            "AnswerRelevancy / ContextualPrecision / ContextualRecall)"
        )

    perf = report.get("performance")
    if perf:
        lat = perf.get("latency_ms")
        if lat:
            lines.append("")
            lines.append("Response Latency:")
            lines.append(
                f"  - avg total: {lat['avg_total']:.2f} ms "
                f"(retrieval: {lat['avg_retrieval']:.2f} ms, "
                f"generation: {lat['avg_generation']:.2f} ms)"
            )
            lines.append(
                f"  - p50 / p95: {lat['p50_total']:.2f} ms / {lat['p95_total']:.2f} ms"
            )
            lines.append(f"  - total: {lat['total']:.2f} ms")

        tokens = perf.get("tokens") or {}
        gen_tok = tokens.get("generation")
        judge_tok = tokens.get("judge")
        if gen_tok or judge_tok:
            lines.append("")
            lines.append("Token Usage:")
            if gen_tok:
                lines.append(
                    f"  - generation: {gen_tok['total_tokens']} total "
                    f"({gen_tok['prompt_tokens']} prompt, "
                    f"{gen_tok['completion_tokens']} completion, "
                    f"avg {gen_tok['avg_total_tokens']:.1f}/question)"
                )
            if judge_tok:
                lines.append(
                    f"  - judge: {judge_tok['total_tokens']} total "
                    f"({judge_tok['prompt_tokens']} prompt, "
                    f"{judge_tok['completion_tokens']} completion, "
                    f"{judge_tok['calls']} calls)"
                )

    lines.append("")
    lines.append("Per-Question Breakdown:")
    for case in report["cases"]:
        scores_str = ", ".join(
            f"{name}={info['score']:.2f}" for name, info in case["metrics"].items()
        )
        extras: list[str] = []
        case_lat = case.get("latency_ms")
        if case_lat:
            extras.append(f"{case_lat['total']:.1f}ms")
        case_tok = case.get("token_usage")
        if case_tok:
            extras.append(
                f"{case_tok['total_tokens']} tok "
                f"({case_tok['prompt_tokens']}p/{case_tok['completion_tokens']}c)"
            )
        suffix = f" | {' | '.join(extras)}" if extras else ""
        lines.append(f"  [{case['id']}] {scores_str}{suffix}")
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
        report["performance"]["tokens"]["judge"] = judge.usage_summary()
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
