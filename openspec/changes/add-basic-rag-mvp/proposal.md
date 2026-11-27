## Why

We need a working, end-to-end Retrieval-Augmented Generation (RAG) baseline: ingest local documents, then answer questions grounded in their content. The goal of this stage is the simplest system that works. Each RAG stage sits behind its own small interface, so a single component (e.g. a smarter splitter or a different vector database) can be replaced later without rewriting the others.

## What Changes

- Add a Python package `simple_rag` with one module per RAG stage, connected only through shared data structures:
  - **Document loader** reads `.txt` and `.md` files from a directory and returns `Document(text, metadata)` objects (`metadata` holds the source path).
  - **Text splitter** uses fixed-size character chunking with configurable `chunk_size` and `chunk_overlap`, and returns `Chunk(id, text, metadata)` objects.
  - **Embedder** wraps a local sentence-transformers model (`all-MiniLM-L6-v2`) and turns text into vectors. It is a separate component so the model can be swapped.
  - **Vector store** is a thin wrapper around a persistent local ChromaDB collection, with `add(chunks, embeddings)` and `query(embedding, k)`.
  - **Retriever** embeds the question, queries the vector store, and returns the top-k `RetrievedChunk(chunk, score)` results.
  - **LLM generator** builds a grounded prompt (context chunks plus the question) and calls an LLM through an OpenAI-compatible client. It returns `Answer(text, sources)`.
  - **Pipeline** is a small orchestration layer with two flows: `ingest(path)` (load → split → embed → store) and `ask(question)` (retrieve → generate).
- Add a minimal command-line interface: `python -m simple_rag ingest <dir>` and `python -m simple_rag ask "<question>"`.
- Add configuration through environment variables or a `.env` file: model names, chunking parameters, `top_k`, the Chroma persistence directory, and the LLM base URL and API key.
- Add `requirements.txt` and a `pytest` test suite with unit tests for each component. Tests use fake embedders and a fake LLM, so no network or model downloads are needed.
- Add a sample text corpus, a small reference Q&A dataset, and a RAG evaluation script (using `ragas` or `deepeval`) to measure retrieval and generation quality end-to-end.

## Capabilities

### New Capabilities
- `document-loading`: Load plain-text and Markdown files from a directory into `Document` objects with source metadata.
- `text-chunking`: Split documents into overlapping fixed-size chunks with stable IDs and inherited metadata.
- `embedding`: Convert text to vectors behind a swappable `Embedder` interface.
- `vector-store`: Persist chunks and embeddings locally and run similarity search over them.
- `retrieval`: Return the top-k chunks most relevant to a question.
- `answer-generation`: Produce an answer grounded in the retrieved context, with source references, via an LLM.
- `rag-pipeline`: Orchestrate the ingest and ask flows and expose them through the CLI.
- `rag-evaluation`: Provide a sample text corpus, reference Q&A dataset, and RAG evaluation script (`ragas` or `deepeval`) to measure retrieval and generation quality.

### Modified Capabilities
<!-- None: greenfield project. -->

## Tech Stack

| Concern | Choice | Reason |
|---|---|---|
| Language | Python 3.11+ | Project constraint |
| Vector DB | `chromadb` (persistent, local) | Embedded, no server; handles persistence and similarity search |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Free, local, small, good enough for an MVP |
| LLM client | `openai` SDK with configurable `base_url` | One client covers OpenAI and local OpenAI-compatible servers (e.g. Ollama) |
| Config | `python-dotenv` + a dataclass | Minimal, no framework |
| CLI | `argparse` (stdlib) | No extra dependency |
| Tests | `pytest` | Standard, simple |
| Evaluation | `ragas` or `deepeval` | Measure RAG retrieval and generation quality (faithfulness, relevancy, context precision/recall) |

We deliberately use no orchestration framework (LangChain, LlamaIndex). Each component is small enough to write directly, and owning the interfaces keeps the code modular and easy to follow.

## Out of Scope (this stage)

- File formats other than `.txt` and `.md` (PDF, DOCX, HTML, web scraping).
- Semantic, recursive, or token-aware chunking.
- Hybrid search (BM25), re-ranking, query rewriting, and metadata filtering.
- Conversation memory and multi-turn chat.
- Streaming responses, web UI, and REST API.
- Incremental re-indexing, deduplication, and deleting documents from the store.
- Observability, authentication, and multi-user support.
- Alternative vector stores such as FAISS (the interface allows adding them later).

## Impact

- New code: `simple_rag/` package (`loader.py`, `splitter.py`, `embedder.py`, `vector_store.py`, `retriever.py`, `generator.py`, `pipeline.py`, `models.py`, `config.py`, `__main__.py`), `tests/`, and `eval/` (sample corpus, reference dataset, and evaluation script).
- New dependencies: `chromadb`, `sentence-transformers`, `openai`, `python-dotenv`, `pytest`, plus `ragas` or `deepeval` for evaluation.
- Runtime: the embedding model is downloaded on first use. The `ask` command needs a reachable LLM endpoint (an OpenAI API key or a local OpenAI-compatible server). Ingestion works fully offline once the model is cached.
- Local state: the Chroma database is written to a configurable directory (default `./.chroma`), which should be git-ignored.
