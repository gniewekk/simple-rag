"""Grounded answer generation from retrieved chunks through an LLM client."""

from simple_rag.interfaces import LLMClient
from simple_rag.models import Answer, GenerationError, RetrievedChunk

GROUNDING_INSTRUCTION = (
    "Answer the question using only the context below. "
    "If the answer is not in the context, say that you don't know."
)

PROMPT_TEMPLATE = (
    "{instruction}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"
)

FALLBACK_ANSWER = "I don't know: no relevant context was found in the documents."


def build_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    context = "\n\n".join(
        f"[{i}] (source: {r.chunk.metadata['source']})\n{r.chunk.text}"
        for i, r in enumerate(chunks, start=1)
    )
    return PROMPT_TEMPLATE.format(
        instruction=GROUNDING_INSTRUCTION, context=context, question=question
    )


def unique_sources(chunks: list[RetrievedChunk]) -> list[str]:
    return list(dict.fromkeys(r.chunk.metadata["source"] for r in chunks))


class Generator:
    """Builds a grounded prompt and asks the LLM to answer from it."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def generate(self, question: str, chunks: list[RetrievedChunk]) -> Answer:
        if not chunks:
            return Answer(text=FALLBACK_ANSWER, sources=[])
        try:
            text = self.llm.complete(build_prompt(question, chunks))
        except Exception as exc:
            raise GenerationError(f"LLM request failed: {exc}") from exc
        return Answer(text=text, sources=unique_sources(chunks))
