import pytest
from fakes import FakeLLM

from simple_rag.generator import (
    FALLBACK_ANSWER,
    GROUNDING_INSTRUCTION,
    Generator,
    build_prompt,
)
from simple_rag.models import Answer, Chunk, GenerationError, RagError, RetrievedChunk


class RaisingLLM:
    def complete(self, prompt: str) -> str:
        raise ConnectionError("connection refused")


def make_retrieved(text: str, source: str, index: int = 0) -> RetrievedChunk:
    chunk = Chunk(
        id=f"{source}:{index}",
        text=text,
        metadata={"source": source, "chunk_index": index},
    )
    return RetrievedChunk(chunk=chunk, score=0.9)


def test_prompt_contains_question_chunk_source_and_instruction():
    llm = FakeLLM()

    Generator(llm).generate("Q?", [make_retrieved("C", "a.txt")])

    [prompt] = llm.prompts
    assert "Q?" in prompt
    assert "C" in prompt
    assert "a.txt" in prompt
    assert GROUNDING_INSTRUCTION in prompt


def test_prompt_labels_every_chunk_with_its_source():
    prompt = build_prompt(
        "Q?",
        [make_retrieved("first text", "a.txt"), make_retrieved("second text", "b.md")],
    )

    assert "[1] (source: a.txt)\nfirst text" in prompt
    assert "[2] (source: b.md)\nsecond text" in prompt


def test_answer_text_comes_from_llm():
    answer = Generator(FakeLLM("42")).generate("Q?", [make_retrieved("C", "a.txt")])

    assert answer == Answer(text="42", sources=["a.txt"])


def test_sources_are_deduplicated_in_order_of_first_appearance():
    chunks = [
        make_retrieved("one", "a.txt", 0),
        make_retrieved("two", "b.md", 0),
        make_retrieved("three", "a.txt", 1),
    ]

    answer = Generator(FakeLLM()).generate("Q?", chunks)

    assert answer.sources == ["a.txt", "b.md"]


def test_empty_context_returns_fallback_without_calling_llm():
    llm = FakeLLM()

    answer = Generator(llm).generate("Q?", [])

    assert answer == Answer(text=FALLBACK_ANSWER, sources=[])
    assert llm.prompts == []


def test_llm_failure_raises_generation_error_with_cause():
    with pytest.raises(GenerationError) as exc_info:
        Generator(RaisingLLM()).generate("Q?", [make_retrieved("C", "a.txt")])

    message = str(exc_info.value)
    assert "LLM request failed" in message
    assert "connection refused" in message
    assert isinstance(exc_info.value.__cause__, ConnectionError)
    assert isinstance(exc_info.value, RagError)
