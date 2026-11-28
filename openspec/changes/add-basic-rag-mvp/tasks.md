# Tasks

## 1. Project setup

- [x] 1.1 Confirm the existing `requirements.txt` (`chromadb`, `sentence-transformers`, `openai`, `python-dotenv`) and `requirements-dev.txt` (`-r requirements.txt`, `pytest`, `ruff`) are complete, editing only these two files if needed; verify `pip install -r requirements-dev.txt` succeeds in a fresh virtualenv
- [x] 1.2 Create `simple_rag/__init__.py` (package docstring only) and `tests/test_package.py`; verify the test imports `simple_rag` and `pytest` passes
- [x] 1.3 Create `tests/conftest.py` that adds a `--runslow` option and skips tests marked `slow` unless it is passed, plus `tests/test_markers.py` with one `slow`-marked test; verify `pytest` reports it skipped and `pytest --runslow` runs it

## 2. Shared data structures and interfaces

- [x] 2.1 Implement `simple_rag/models.py` with the `Document`, `Chunk`, `RetrievedChunk`, `Answer` frozen dataclasses and the `RagError`/`LoaderError`/`ConfigError`/`GenerationError` hierarchy, plus `tests/test_models.py`; verify tests confirm the fields and that instances are immutable
- [x] 2.2 Implement `simple_rag/interfaces.py` with the `Embedder`, `VectorStore` and `LLMClient` Protocols, plus `tests/test_interfaces.py`; verify a minimal fake class for each passes an `isinstance` check against a `runtime_checkable` Protocol
- [x] 2.3 Implement `tests/fakes.py` (`FakeEmbedder` bag-of-words hashing, `InMemoryVectorStore`, `FakeLLM` that records prompts) and `tests/test_fakes.py`; verify that `FakeEmbedder` is deterministic, that texts sharing words score higher than unrelated ones, and that `InMemoryVectorStore` upserts by ID

## 3. Document loading

- [x] 3.1 Implement `load_directory` in `simple_rag/loader.py` with `tests/test_loader.py`; verify tests cover the scenarios in `specs/document-loading/spec.md`: recursive `.txt`/`.md` loading in path order, unsupported files ignored, empty files skipped, and a `LoaderError` naming a missing path

## 4. Text chunking

- [x] 4.1 Implement parameter validation in `CharacterSplitter` (`simple_rag/splitter.py`) with `tests/test_splitter.py`; verify that invalid `chunk_size`/`chunk_overlap` combinations raise `ValueError`
- [x] 4.2 Implement the sliding-window `split(docs)` with inherited metadata and `chunk_index`, extending `tests/test_splitter.py`; verify the 25-character, size 10, overlap 2 example and the short-document case
- [x] 4.3 Add sha256-based stable chunk IDs in `simple_rag/splitter.py`, extending `tests/test_splitter.py`; verify that splitting twice gives identical IDs and that IDs are unique across two documents

## 5. Embedding

- [x] 5.1 Implement `SentenceTransformerEmbedder` in `simple_rag/embedder.py` with `tests/test_embedder.py`; verify, with the model constructor mocked, that `embed([])` returns `[]` and outputs are converted to `list[list[float]]` in input order
- [x] 5.2 Add a `@pytest.mark.slow` test in `tests/test_embedder.py` that loads `all-MiniLM-L6-v2`; verify `pytest --runslow -k embedder` passes, with equal-length deterministic vectors

## 6. Vector store

- [x] 6.1 Implement `ChromaVectorStore.add` and `count` (cosine collection, upsert, length check) in `simple_rag/vector_store.py` with `tests/test_vector_store.py` on `tmp_path`; verify the count after an add, no duplicates on re-add, and an error with nothing stored on length mismatch
- [x] 6.2 Implement `ChromaVectorStore.query` returning `RetrievedChunk` with `score = 1 - distance`, extending `tests/test_vector_store.py`; verify descending-score top-k, fewer-than-k, and empty-store cases
- [x] 6.3 Add a persistence test to `tests/test_vector_store.py` that reopens the store on the same directory; verify the previously added chunks are returned

## 7. Retrieval

- [x] 7.1 Implement `Retriever` in `simple_rag/retriever.py` with `tests/test_retriever.py` using `FakeEmbedder` and `InMemoryVectorStore`; verify that the Paris chunk ranks first, `top_k` is respected (default 4), and a blank question raises `ValueError` without querying the store

## 8. Answer generation

- [x] 8.1 Implement the prompt builder and `Generator.generate` in `simple_rag/generator.py` with `tests/test_generator.py` using `FakeLLM`; verify that the prompt contains the question, chunk texts, sources and the grounding instruction, sources are deduplicated in order, and empty context returns the fallback without calling the LLM
- [x] 8.2 Add error wrapping to `Generator` (any LLM exception becomes a `GenerationError`), extending `tests/test_generator.py`; verify that a raising fake LLM produces a `GenerationError` that mentions the failed request
- [x] 8.3 Implement `OpenAIChatClient` in `simple_rag/llm_client.py` with `tests/test_llm_client.py`; verify, with the `openai.OpenAI` client mocked, that `base_url`, `api_key`, `model` and `temperature=0` are passed and the message content is returned

## 9. Configuration

- [x] 9.1 Implement `Config` and `load_config()` in `simple_rag/config.py` (env vars, `.env` via `python-dotenv`, defaults 1000/200/4/`./.chroma`) with `tests/test_config.py`; verify the defaults, an env override (`chunk_size=500`), and that a missing API key is only reported when the LLM settings are requested

## 10. Pipeline and CLI

- [x] 10.1 Implement `RagPipeline.ingest` and `ask` in `simple_rag/pipeline.py` with `tests/test_pipeline.py` using the fakes; verify the ingest counts, idempotent re-ingest, and that `ask` passes the relevant chunk to the LLM and returns its source
- [x] 10.2 Add the `build_pipeline(config)` factory to `simple_rag/pipeline.py`, extending `tests/test_pipeline.py`; verify, with adapters mocked, that the config values reach the splitter, store, retriever and LLM client
- [x] 10.3 Implement the `argparse` CLI in `simple_rag/__main__.py` with `tests/test_cli.py`; verify that `ingest` and `ask` print the expected output with exit code 0 (pipeline mocked), and that a missing directory or empty question prints `error: ...` to stderr with exit code 1
- [x] 10.4 Write `README.md` covering setup, `.env` variables, and the `ingest`/`ask` commands (including an Ollama example); verify the documented commands run as written

## 11. Integration check

- [x] 11.1 Create a sample corpus folder (e.g. `eval/corpus/`) containing several `.txt`/`.md` text files with distinct, verifiable facts to test the RAG pipeline, along with a small set of evaluation questions and expected reference answers (e.g. `eval/dataset.json`)
- [x] 11.2 Run an end-to-end CLI smoke check: execute `python -m simple_rag ingest <sample_dir>` on the sample corpus, then `python -m simple_rag ask "<question>"` against a reachable LLM endpoint; verify the answer is grounded in and cites the expected sample file, and that `pytest` and `pytest --runslow` pass in full
- [x] 11.3 Implement RAG evaluation using `deepeval`: add `deepeval` to `requirements-dev.txt` (or `requirements-eval.txt`), create an evaluation script (e.g. `eval/evaluate.py`) using a `DeepEvalBaseLLM` adapter backed by the configured OpenAI-compatible endpoint from `load_config()` that runs the dataset questions through `build_pipeline(load_config())` (collecting retrieved contexts via `pipeline.retriever.retrieve` and generated answers via `pipeline.generator.generate`) and computes core RAG metrics (e.g. faithfulness, answer relevancy, context precision/recall), and update `README.md` with installation and usage instructions for running evaluation
- [x] 11.4 Run the evaluation script on the ingested sample corpus against a reachable LLM endpoint to assess how well the RAG performs; verify the metric scores are computed and output cleanly (and optionally saved to a report), and review the results for retrieval or generation issues

## Workflow follow-up

- Archive the change once implementation is reviewed, summarizing which RAG components were completed and how they fit together.
