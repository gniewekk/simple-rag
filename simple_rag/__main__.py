"""Command-line interface for simple_rag: ``ingest`` and ``ask``."""

from __future__ import annotations

import argparse
import sys

from simple_rag.config import load_config
from simple_rag.models import RagError
from simple_rag.pipeline import build_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m simple_rag",
        description=(
            "Ingest local documents and ask questions grounded in their content."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest", help="Load, chunk, embed, and store documents from a directory."
    )
    ingest_parser.add_argument(
        "directory", help="Path to the directory of .txt/.md files."
    )

    ask_parser = subparsers.add_parser(
        "ask", help="Answer a question using the ingested documents."
    )
    ask_parser.add_argument("question", help="Question to answer.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config()
        pipeline = build_pipeline(config)

        if args.command == "ingest":
            result = pipeline.ingest(args.directory)
            print(f"Ingested {result.documents} documents ({result.chunks} chunks).")
            return 0

        if args.command == "ask":
            answer = pipeline.ask(args.question)
            print(answer.text)
            if answer.sources:
                print("\nSources:")
                for source in answer.sources:
                    print(f"- {source}")
            return 0
    except (RagError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
