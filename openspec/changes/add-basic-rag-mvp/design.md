# Design

## Context

Greenfield repository: no code exists yet. See `proposal.md` (Why, Tech Stack) for motivation and library choices, and `specs/` for required behavior. The constraints that shape the design are: Python, strict separation of loading / vectorization and storage / retrieval / generation, a local vector database, and basic chunking.

## Goals / Non-Goals

**Goals:**
- Each RAG stage is one module with one small public interface; modules talk only through the shared data classes in `models.py`.
- Every external dependency (embedding model, ChromaDB, LLM) sits behind an interface and is passed in, so unit tests run offline with fakes.
- One place (`pipeline.py`) knows how the stages are wired together.

**Non-Goals:**
- Async or parallel processing, batching tuned for large corpora.
- Plugin discovery or a registry for components; swapping is done by editing the factory.
- Packaging for PyPI (`pyproject.toml` build metadata); `requirements.txt` is enough.

## Decisions

### 1. Data structures (`models.py`)

Frozen dataclasses, no logic:

```python
@dataclass(frozen=True)
class Document:
    text: str
    metadata: dict[str, Any]  # always contains "source"


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    metadata: dict[str, Any]  # parent metadata + "chunk_index"


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float  # higher = more similar


@dataclass(frozen=True)
class Answer:
    text: str
    sources: list[str]
```

*Alternative:* Pydantic models. Rejected: validation is not needed for internal data and it adds a dependency.

### 2. Module interfaces

Interfaces are `typing.Protocol`s, so fakes need no inheritance:

```python
class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...
    def query(self, embedding: list[float], k: int) -> list[RetrievedChunk]: ...
    def count(self) -> int: ...


class LLMClient(Protocol):
    def complete(self, prompt: str) -> str: ...
```

Concrete components:

| Module | Public API | Depends on |
|---|---|---|
| `loader.py` | `load_directory(path) -> list[Document]` | stdlib only |
| `splitter.py` | `CharacterSplitter(chunk_size, chunk_overlap).split(docs) -> list[Chunk]` | `models` |
| `embedder.py` | `SentenceTransformerEmbedder(model_name)` implements `Embedder` | `sentence-transformers` |
| `vector_store.py` | `ChromaVectorStore(persist_dir, collection_name)` implements `VectorStore` | `chromadb` |
| `retriever.py` | `Retriever(embedder, store, top_k).retrieve(question) -> list[RetrievedChunk]` | `Embedder`, `VectorStore` |
| `generator.py` | `Generator(llm).generate(question, chunks) -> Answer`; `OpenAIChatClient(base_url, api_key, model)` implements `LLMClient` | `LLMClient`, `openai` |
| `pipeline.py` | `RagPipeline(loader, splitter, embedder, store, retriever, generator)` with `ingest(path)` and `ask(question)`; `build_pipeline(config)` factory | all of the above |
| `config.py` | `Config` dataclass, `load_config()` | `python-dotenv` |
| `__main__.py` | `argparse` CLI calling `build_pipeline` | `pipeline`, `config` |

`loader`, `splitter`, `retriever` and `generator` never import a third-party ML or DB library. Only the three adapter classes (`SentenceTransformerEmbedder`, `ChromaVectorStore`, `OpenAIChatClient`) do, which keeps each swap local to one file.

*Alternative:* abstract base classes. Rejected: Protocols give the same type checking with less coupling and simpler test fakes.

### 3. Chunking

Sliding window over characters: `step = chunk_size - chunk_overlap`, windows start at `0, step, 2*step, ...` until the end of the text, and the last window may be shorter. Chunk ID = `sha256(f"{source}:{chunk_index}")` as a hex string, which is stable across runs and unique per document position.

*Alternative:* recursive or sentence-aware splitting. Deferred (out of scope); the `split(docs)` signature lets a smarter splitter replace this one later.

### 4. Vector store on ChromaDB

- `chromadb.PersistentClient(path=persist_dir)` with telemetry disabled; one collection (default `simple_rag`) created with `metadata={"hnsw:space": "cosine"}`.
- We pass our own embeddings and never let Chroma embed text, so the embedder stays a separate, swappable component.
- `add` uses `collection.upsert`, which makes re-ingesting idempotent (see the `rag-pipeline` spec).
- Score = `1 - cosine_distance`, so higher is more similar, as the spec requires.

*Alternative:* FAISS. Rejected for the MVP: it needs manual persistence of the index and a separate store for text and metadata.

### 5. Generation

- `OpenAIChatClient.complete` sends a single user message through `client.chat.completions.create` with `temperature=0`. `base_url` defaults to the OpenAI API; pointing it at e.g. `http://localhost:11434/v1` uses Ollama.
- The prompt template is a module-level constant: a system-style instruction ("answer only from the context; if the answer is not in the context, say you don't know"), then numbered context blocks `[1] (source: a.txt)\n<text>`, then the question.
- Any exception from the client is wrapped in a `GenerationError` carrying the cause.

### 6. Errors and CLI

A small exception hierarchy in `models.py` (`RagError` → `LoaderError`, `ConfigError`, `GenerationError`, plus `ValueError` for invalid arguments). The CLI catches `RagError` and `ValueError`, prints `error: <message>` to stderr and exits with code 1. Anything else propagates, since it is a bug.

The API key is checked lazily: only `ask` (which builds `OpenAIChatClient`) requires it, so `ingest` works without one. For local servers that ignore keys, any non-empty value works.

### 7. Testing strategy

- `tests/fakes.py` provides `FakeEmbedder` (a deterministic bag-of-words hashing vectorizer, so texts sharing words are similar, which is enough for the "relevant chunk ranks first" scenario), `InMemoryVectorStore`, and `FakeLLM` (records prompts and returns a canned answer).
- `ChromaVectorStore` tests use the real `chromadb` on `tmp_path`. They are offline and fast.
- `SentenceTransformerEmbedder` gets a single test marked `@pytest.mark.slow` (it downloads the model), which is skipped by default.
- End-to-end integration and quality evaluation use a small sample corpus of `.txt`/`.md` files (e.g. `eval/corpus/`) paired with a reference Q&A dataset (e.g. `eval/dataset.json`). An evaluation script (e.g. `eval/evaluate.py`) integrates `deepeval` (using a `DeepEvalBaseLLM` adapter backed by the configured OpenAI-compatible endpoint from `load_config()`, e.g. DeepSeek, OpenAI, or Ollama, as the judge LLM), runs each question through `build_pipeline(load_config())` (collecting retrieved contexts via `pipeline.retriever.retrieve` and generated answers via `pipeline.generator.generate`), and reports core RAG metrics (faithfulness, answer relevancy, context precision/recall) against a reachable LLM endpoint.

## Risks / Trade-offs

- [Character chunking can split words and sentences mid-way] → Overlap reduces lost context. The splitter interface allows a smarter one later.
- [Chunk IDs depend on position, so editing a file can leave stale chunks with higher indices in the store] → Accepted for the MVP (incremental re-indexing is out of scope). Users can delete `./.chroma` and re-ingest.
- [Changing the embedding model makes existing vectors incompatible] → Documented. Re-ingest into a fresh directory. A dimension mismatch raises an error from Chroma.
- [First run downloads around 90 MB of model weights] → Cached by sentence-transformers. Tests never trigger it.
- [`chromadb` is a heavy dependency] → Accepted in exchange for built-in persistence. It is isolated in one adapter file.

## Open Questions

- Default LLM model name for the OpenAI endpoint (any current small chat model works; it is a config default only).
