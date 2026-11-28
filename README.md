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

## Sample Corpus & RAG Evaluation

The repository includes a sample corpus, reference Q&A dataset, and a DeepEval evaluation script under `eval/` for end-to-end smoke checks and RAG quality measurement:

- `eval/corpus/` — 5 sample `.txt` and `.md` documents about a fictional company (Helios Robotics) containing distinct, verifiable facts.
- `eval/dataset.json` — 8 evaluation questions with expected reference answers and `expected_sources` paths.
- `eval/corpus/fastapi-docs/` — 4 larger FastAPI documentation files (`index.md`, `python-types.md`, `alternatives.md`, `release-notes.md`) for evaluating retrieval on a larger, noisier corpus.
- `eval/dataset_fastapi.json` — 16 harder evaluation questions (single-doc, multi-section, multi-doc, needle-in-haystack, and unanswerable) with a baseline report saved in `eval/report_fastapi.json`.
- `eval/evaluate.py` — runs the dataset through the configured `RagPipeline` and computes `Faithfulness`, `AnswerRelevancy`, `ContextualPrecision`, and `ContextualRecall` via `deepeval` using your configured OpenAI-compatible LLM endpoint (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`) as the judge model.

To try the pipeline on the included sample corpus:

```bash
python -m simple_rag ingest ./eval/corpus
python -m simple_rag ask "When and where was Helios Robotics founded, and who is its CEO?"
```

### Running RAG Evaluation

Install the evaluation dependencies:

```bash
pip install -r requirements-eval.txt
```

Ingest the sample corpus (if not already ingested) and run the evaluation script against your configured LLM endpoint (e.g., OpenAI, DeepSeek, or Ollama):

```bash
python -m simple_rag ingest ./eval/corpus
python eval/evaluate.py
```

Optional flags:

- `--dataset <path>` — path to a JSON dataset (default: `eval/dataset.json`)
- `--threshold <float>` — pass/fail score threshold (default: `0.5`)
- `--limit <int>` — evaluate only the first `N` questions
- `--output <path>` — save the full per-question and summary JSON report (e.g. `python eval/evaluate.py --output eval/report.json`)

To run the larger FastAPI benchmark against an isolated ChromaDB directory:

```bash
CHROMA_DIR=./.chroma_fastapi python -m simple_rag ingest ./eval/corpus/fastapi-docs
CHROMA_DIR=./.chroma_fastapi python eval/evaluate.py --dataset eval/dataset_fastapi.json --output eval/report_fastapi.json
```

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
