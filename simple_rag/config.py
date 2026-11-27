"""Settings read from environment variables, optionally loaded from a ``.env`` file."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values

from simple_rag.models import ConfigError

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_TOP_K = 4
DEFAULT_CHROMA_DIR = "./.chroma"
DEFAULT_LLM_MODEL = "gpt-4o-mini"


@dataclass(frozen=True)
class Config:
    """All runtime settings; only the LLM API key has no default."""

    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    top_k: int = DEFAULT_TOP_K
    chroma_dir: Path = Path(DEFAULT_CHROMA_DIR)
    llm_base_url: str | None = None
    llm_model: str = DEFAULT_LLM_MODEL
    llm_api_key: str | None = None

    def require_llm_api_key(self) -> str:
        """Return the API key, or raise ``ConfigError`` if it is not set."""
        if not self.llm_api_key:
            raise ConfigError(
                "LLM_API_KEY is not set; set it in the environment or in .env "
                "(any non-empty value works for local servers such as Ollama)"
            )
        return self.llm_api_key


def load_config(env_file: str | Path | None = ".env") -> Config:
    """Build a ``Config`` from ``env_file`` overlaid with the process environment.

    Process environment variables take precedence over the file; empty values
    count as unset. A missing ``env_file`` is ignored.
    """
    values: dict[str, str | None] = {}
    if env_file is not None and Path(env_file).is_file():
        values.update(dotenv_values(env_file))
    values.update(os.environ)
    env = {key: value for key, value in values.items() if value}

    return Config(
        embedding_model=env.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        chunk_size=_get_int(env, "CHUNK_SIZE", DEFAULT_CHUNK_SIZE),
        chunk_overlap=_get_int(env, "CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP),
        top_k=_get_int(env, "TOP_K", DEFAULT_TOP_K),
        chroma_dir=Path(env.get("CHROMA_DIR", DEFAULT_CHROMA_DIR)),
        llm_base_url=env.get("LLM_BASE_URL"),
        llm_model=env.get("LLM_MODEL", DEFAULT_LLM_MODEL),
        llm_api_key=env.get("LLM_API_KEY"),
    )


def _get_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from None
