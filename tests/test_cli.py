from unittest.mock import MagicMock

import pytest

from simple_rag.__main__ import main
from simple_rag.config import Config
from simple_rag.models import Answer, ConfigError, GenerationError, LoaderError
from simple_rag.pipeline import IngestResult


@pytest.fixture
def mock_pipeline(monkeypatch):
    pipeline = MagicMock()
    monkeypatch.setattr("simple_rag.__main__.load_config", lambda: Config())
    monkeypatch.setattr("simple_rag.__main__.build_pipeline", lambda config: pipeline)
    return pipeline


def test_ingest_prints_counts_and_exits_zero(mock_pipeline, capsys):
    mock_pipeline.ingest.return_value = IngestResult(documents=2, chunks=5)

    exit_code = main(["ingest", "docs"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "2 documents" in captured.out
    assert "5 chunks" in captured.out
    assert captured.err == ""
    mock_pipeline.ingest.assert_called_once_with("docs")


def test_ask_prints_answer_and_sources_and_exits_zero(mock_pipeline, capsys):
    mock_pipeline.ask.return_value = Answer(
        text="Paris is the capital of France.",
        sources=["docs/france.txt", "docs/europe.md"],
    )

    exit_code = main(["ask", "What is the capital of France?"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Paris is the capital of France." in captured.out
    assert "Sources:" in captured.out
    assert "docs/france.txt" in captured.out
    assert "docs/europe.md" in captured.out
    assert captured.err == ""
    mock_pipeline.ask.assert_called_once_with("What is the capital of France?")


def test_ask_without_sources_prints_answer_only(mock_pipeline, capsys):
    mock_pipeline.ask.return_value = Answer(text="I don't know.", sources=[])

    exit_code = main(["ask", "Unknown?"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "I don't know." in captured.out
    assert "Sources:" not in captured.out
    assert captured.err == ""


def test_missing_directory_prints_error_to_stderr_and_exits_one(mock_pipeline, capsys):
    mock_pipeline.ingest.side_effect = LoaderError("directory does not exist: missing")

    exit_code = main(["ingest", "missing"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.strip() == "error: directory does not exist: missing"


def test_empty_question_prints_error_to_stderr_and_exits_one(mock_pipeline, capsys):
    mock_pipeline.ask.side_effect = ValueError("question must not be empty")

    exit_code = main(["ask", ""])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.strip() == "error: question must not be empty"


@pytest.mark.parametrize(
    "error",
    [
        ConfigError("LLM_API_KEY is not set"),
        GenerationError("LLM request failed: connection refused"),
    ],
)
def test_rag_errors_print_to_stderr_and_exit_one(mock_pipeline, capsys, error):
    mock_pipeline.ask.side_effect = error

    exit_code = main(["ask", "Hello?"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.strip() == f"error: {error}"


def test_unexpected_exception_propagates(mock_pipeline):
    mock_pipeline.ask.side_effect = RuntimeError("unexpected bug")

    with pytest.raises(RuntimeError, match="unexpected bug"):
        main(["ask", "Hello?"])
