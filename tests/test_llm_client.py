from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from simple_rag.interfaces import LLMClient
from simple_rag.llm_client import OpenAIChatClient
from simple_rag.models import TokenUsage


def make_response(content: str | None) -> MagicMock:
    response = MagicMock()
    response.choices[0].message.content = content
    return response


def test_openai_chat_client_satisfies_protocol():
    with patch("simple_rag.llm_client.OpenAI"):
        assert isinstance(OpenAIChatClient("m", "key"), LLMClient)


def test_client_is_built_with_base_url_and_api_key():
    with patch("simple_rag.llm_client.OpenAI") as ctor:
        OpenAIChatClient(
            model="llama3", api_key="secret", base_url="http://localhost:11434/v1"
        )

    ctor.assert_called_once_with(base_url="http://localhost:11434/v1", api_key="secret")


def test_base_url_defaults_to_openai_api():
    with patch("simple_rag.llm_client.OpenAI") as ctor:
        OpenAIChatClient(model="gpt", api_key="secret")

    ctor.assert_called_once_with(base_url=None, api_key="secret")


def test_complete_sends_prompt_with_model_and_zero_temperature():
    with patch("simple_rag.llm_client.OpenAI") as ctor:
        create = ctor.return_value.chat.completions.create
        create.return_value = make_response("the answer")
        client = OpenAIChatClient(model="llama3", api_key="secret")

        result = client.complete("my prompt")

    create.assert_called_once_with(
        model="llama3",
        messages=[{"role": "user", "content": "my prompt"}],
        temperature=0,
    )
    assert result == "the answer"


def test_complete_returns_empty_string_when_content_is_missing():
    with patch("simple_rag.llm_client.OpenAI") as ctor:
        ctor.return_value.chat.completions.create.return_value = make_response(None)
        client = OpenAIChatClient(model="llama3", api_key="secret")

        assert client.complete("my prompt") == ""
        assert client.last_usage is None


def test_complete_records_token_usage_when_present():
    response = make_response("the answer")
    response.usage = SimpleNamespace(
        prompt_tokens=120, completion_tokens=30, total_tokens=150
    )
    with patch("simple_rag.llm_client.OpenAI") as ctor:
        ctor.return_value.chat.completions.create.return_value = response
        client = OpenAIChatClient(model="gpt-4o-mini", api_key="secret")

        assert client.complete("my prompt") == "the answer"
        assert client.last_usage == TokenUsage(
            prompt_tokens=120, completion_tokens=30, total_tokens=150
        )
