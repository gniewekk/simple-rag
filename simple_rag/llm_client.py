"""OpenAI-compatible chat client implementing the LLMClient protocol."""

from typing import Any

from openai import OpenAI

from simple_rag.models import TokenUsage


def extract_token_usage(response: Any) -> TokenUsage | None:
    """Extract integer token counts from an OpenAI-compatible response, if present."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None
    prompt = getattr(usage, "prompt_tokens", None)
    completion = getattr(usage, "completion_tokens", None)
    total = getattr(usage, "total_tokens", None)
    if (
        isinstance(prompt, bool)
        or isinstance(completion, bool)
        or isinstance(total, bool)
        or not (
            isinstance(prompt, int)
            and isinstance(completion, int)
            and isinstance(total, int)
        )
    ):
        return None
    return TokenUsage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=total,
    )


class OpenAIChatClient:
    """Sends a prompt as a single user message to any OpenAI-compatible endpoint.

    ``base_url=None`` targets the OpenAI API; e.g. ``http://localhost:11434/v1``
    targets a local Ollama server.
    """

    def __init__(self, model: str, api_key: str, base_url: str | None = None) -> None:
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key)
        self.last_usage: TokenUsage | None = None

    def complete(self, prompt: str) -> str:
        self.last_usage = None
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        self.last_usage = extract_token_usage(response)
        return response.choices[0].message.content or ""
