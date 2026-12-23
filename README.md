# simple-rag

Basic RAG pipeline in Python. Indexes local `.txt` and `.md` files into a local ChromaDB directory using `sentence-transformers` and answers questions through any OpenAI-compatible chat API (OpenAI, Ollama, DeepSeek, etc.).

Built as a plain dense-retrieval baseline — no hybrid search, no reranker, no query rewriting yet.

## Baseline eval

Tested with [DeepEval](https://docs.confident-ai.com/) (pass threshold `0.50`) using the defaults (`all-MiniLM-L6-v2`, `CHUNK_SIZE=1000`, `CHUNK_OVERLAP=200`, `TOP_K=4`):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="eval/charts/benchmark_overview_dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="eval/charts/benchmark_overview.svg">
  <img alt="simple-rag DeepEval baseline results" src="eval/charts/benchmark_overview.svg">
</picture>

Raw JSON reports: [`eval/report.json`](eval/report.json) (small 6 KB test set, 8 questions) and [`eval/report_fastapi.json`](eval/report_fastapi.json) (801 KB of FastAPI docs, 16 questions).

*Note: `AnswerRelevancy`, `ContextualPrecision`, and `ContextualRecall` averages exclude `unanswerable` questions.*

On the tiny 6 KB set, plain vector search handles pretty much everything. On the FastAPI docs (most of which is a 742 KB `release-notes.md`), faithfulness stays at 100% because the prompt tells the model to say it doesn't know when context is missing, while retrieval precision and recall drop:

- Version-specific questions get tripped up by similar strings (asking when Python 3.9 support was dropped pulls in Python 3.8 chunks instead).
- Exact details like `Depends(max_concurrency=...)` or Pydantic v2 in `0.100.0` end up buried at rank 3–4 or missed completely.
- Noisy changelog entries often outrank the actual docs (`index.md`, `alternatives.md`).

## Setup

Needs Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For tests and linting:

```bash
pip install -r requirements-dev.txt
```

## Config

Reads from env vars or a `.env` file in the working directory (shell env vars win if both are set).

| Variable | Default | What it does |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | `sentence-transformers` model name |
| `CHUNK_SIZE` | `1000` | Max chars per chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between consecutive chunks |
| `TOP_K` | `4` | Chunks fetched per query |
| `CHROMA_DIR` | `./.chroma` | Where ChromaDB stores the index |
| `LLM_BASE_URL` | *(OpenAI default)* | Custom OpenAI-compatible base URL |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model name |
| `LLM_API_KEY` | *(needed for `ask`)* | API key (`ingest` doesn't need it) |

OpenAI `.env`:

```dotenv
LLM_API_KEY=sk-your-key-here
LLM_MODEL=gpt-4o-mini
```

Ollama `.env` (any non-empty key works):

```dotenv
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=llama3.2
LLM_API_KEY=ollama
```

## Usage

Index a folder of `.txt` / `.md` files:

```bash
python -m simple_rag ingest ./docs
```

Ask something:

```bash
python -m simple_rag ask "What is the capital of France?"
```

A few things to keep in mind:
- First run downloads the embedding model and caches it locally.
- Running `ingest` again on the same unchanged folder is safe (idempotent).
- If you switch `EMBEDDING_MODEL` or want a clean re-index after editing files, delete `./.chroma` (or change `CHROMA_DIR`) and re-run `ingest`.

## Tests

```bash
pytest
ruff check .
```

To also run slow tests (loads the real `all-MiniLM-L6-v2` model):

```bash
pytest --runslow
```
