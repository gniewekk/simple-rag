from pathlib import Path

import pytest

from simple_rag.config import Config, load_config
from simple_rag.models import ConfigError

ENV_VARS = [
    "EMBEDDING_MODEL",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "TOP_K",
    "CHROMA_DIR",
    "LLM_BASE_URL",
    "LLM_MODEL",
    "LLM_API_KEY",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_when_nothing_is_set():
    config = load_config(env_file=None)

    assert config.embedding_model == "all-MiniLM-L6-v2"
    assert config.chunk_size == 1000
    assert config.chunk_overlap == 200
    assert config.top_k == 4
    assert config.chroma_dir == Path("./.chroma")
    assert config.llm_base_url is None
    assert config.llm_api_key is None


def test_environment_overrides_chunk_size(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "500")

    config = load_config(env_file=None)

    assert config.chunk_size == 500
    assert config.chunk_overlap == 200


def test_all_settings_can_be_overridden(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "other-model")
    monkeypatch.setenv("CHUNK_OVERLAP", "50")
    monkeypatch.setenv("TOP_K", "2")
    monkeypatch.setenv("CHROMA_DIR", "/tmp/db")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "llama3")
    monkeypatch.setenv("LLM_API_KEY", "secret")

    config = load_config(env_file=None)

    assert config == Config(
        embedding_model="other-model",
        chunk_overlap=50,
        top_k=2,
        chroma_dir=Path("/tmp/db"),
        llm_base_url="http://localhost:11434/v1",
        llm_model="llama3",
        llm_api_key="secret",
    )


def test_values_are_read_from_env_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("CHUNK_SIZE=300\nLLM_API_KEY=from-file\n")

    config = load_config(env_file=env_file)

    assert config.chunk_size == 300
    assert config.llm_api_key == "from-file"


def test_environment_takes_precedence_over_env_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("CHUNK_SIZE=300\n")
    monkeypatch.setenv("CHUNK_SIZE", "500")

    assert load_config(env_file=env_file).chunk_size == 500


def test_missing_env_file_is_ignored(tmp_path):
    assert load_config(env_file=tmp_path / "missing.env").chunk_size == 1000


def test_empty_value_counts_as_unset(monkeypatch):
    monkeypatch.setenv("CHUNK_SIZE", "")
    monkeypatch.setenv("LLM_BASE_URL", "")

    config = load_config(env_file=None)

    assert config.chunk_size == 1000
    assert config.llm_base_url is None


def test_non_integer_value_raises_config_error(monkeypatch):
    monkeypatch.setenv("TOP_K", "many")

    with pytest.raises(ConfigError, match="TOP_K"):
        load_config(env_file=None)


def test_missing_api_key_is_only_reported_when_requested():
    config = load_config(env_file=None)

    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        config.require_llm_api_key()


def test_api_key_is_returned_when_set(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "secret")

    assert load_config(env_file=None).require_llm_api_key() == "secret"
