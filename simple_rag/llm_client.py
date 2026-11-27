"""OpenAI-compatible chat client implementing the LLMClient protocol."""

from openai import OpenAI


class OpenAIChatClient:
    """Sends a prompt as a single user message to any OpenAI-compatible endpoint.

    ``base_url=None`` targets the OpenAI API; e.g. ``http://localhost:11434/v1``
    targets a local Ollama server.
    """

    def __init__(self, model: str, api_key: str, base_url: str | None = None) -> None:
        self.model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def complete(self, prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content or ""
