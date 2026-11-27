# simple-rag

A minimal, modular Retrieval-Augmented Generation (RAG) baseline in Python. It ingests local `.txt` and `.md` files into a persistent local ChromaDB store and answers questions grounded in their content using any OpenAI-compatible chat endpoint.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For development (tests and linting):

```bash
pip install -r requirements-dev.txt
```

## Configuration

Settings are read from environment variables, optionally loaded from a `.env` file in the current working directory. Process environment variables take precedence over `.env`.

| Variable | Default | Description |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local `sentence-transformers` model name |
| `CHUNK_SIZE` | `1000` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `200` | Overlapping characters between consecutive chunks |
| `TOP_K` | `4` | Number of chunks retrieved per question |
| `CHROMA_DIR` | `./.chroma` | Directory where the local ChromaDB index is persisted |
| `LLM_BASE_URL` | *(unset / OpenAI)* | Base URL for an OpenAI-compatible chat API |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model name |
| `LLM_API_KEY` | *(required for `ask`)* | API key for the LLM endpoint |

`LLM_API_KEY` is only required when running `ask`; `ingest` works without it.

### Example `.env` for OpenAI

```dotenv
LLM_API_KEY=sk-your-key-here
LLM_MODEL=gpt-4o-mini
```

### Example `.env` for Ollama

Point `LLM_BASE_URL` at Ollama's OpenAI-compatible endpoint and set any non-empty `LLM_API_KEY`:

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.2
LLM_API_KEY=ollama
```

## Usage

Ingest all `.txt` and `.md` files from a directory:

```bash
python -m simple_rag ingest ./docs
```

Ask a question grounded in the ingested documents:

```bash
python -m simple_rag ask "What is the capital of France?"
```

Notes:
- The embedding model is downloaded on first run and cached locally by `sentence-transformers`.
- Re-ingesting the same unchanged directory is idempotent.
- If you change `EMBEDDING_MODEL` or want a clean re-index after editing files, remove `./.chroma` (or point `CHROMA_DIR` to a fresh directory) and run `ingest` again.

## Development

Run the fast offline test suite and linter:

```bash
pytest
ruff check .
```

Include slow tests (such as loading the real `all-MiniLM-L6-v2` model):

```bash
pytest --runslow
```
