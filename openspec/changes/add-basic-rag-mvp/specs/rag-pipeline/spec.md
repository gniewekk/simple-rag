# Spec Delta

## Purpose

Wires the RAG stages into two end-to-end flows, ingesting documents and answering questions, and exposes them through configuration and a command-line interface.

## ADDED Requirements

### Requirement: Ingest flow
Ingesting a directory SHALL load its documents, split them into chunks, embed the chunks, store them in the vector store, and report the number of documents and chunks processed.

#### Scenario: Ingest a directory
- **WHEN** a directory with two non-empty text files is ingested
- **THEN** the store contains all their chunks and the reported counts are 2 documents and the matching number of chunks

#### Scenario: Re-ingest is idempotent
- **WHEN** the same unchanged directory is ingested twice
- **THEN** the store's chunk count after the second run equals the count after the first

### Requirement: Ask flow
Asking a question SHALL retrieve the top-k relevant chunks and return the generated answer with its sources.

#### Scenario: Ask after ingest
- **WHEN** a directory is ingested and a question about its content is asked using a fake embedder and fake LLM
- **THEN** the LLM receives the relevant chunk in its prompt and the answer lists that chunk's source

### Requirement: Configuration
Settings SHALL be read from environment variables, optionally loaded from a `.env` file, with defaults for everything except the LLM API key: embedding model name, chunk size (default 1000), chunk overlap (default 200), top-k (default 4), vector store directory (default `./.chroma`), LLM base URL, LLM model name, and LLM API key.

#### Scenario: Override via environment
- **WHEN** the environment sets the chunk size to 500
- **THEN** ingestion uses a chunk size of 500

#### Scenario: Defaults
- **WHEN** no chunking or retrieval variables are set
- **THEN** chunk size 1000, overlap 200 and top-k 4 are used

### Requirement: Command-line interface
The system SHALL provide an `ingest <dir>` command that prints the document and chunk counts, and an `ask "<question>"` command that prints the answer followed by its sources.

#### Scenario: CLI ask
- **WHEN** the user runs the ask command with a question after ingesting documents
- **THEN** the answer text and a list of source paths are printed and the process exits with code 0

### Requirement: CLI error handling
On user-facing errors (missing directory, empty question, unreachable LLM, missing API key), the CLI SHALL print a short error message to stderr and exit with a non-zero code, without a stack trace.

#### Scenario: Missing directory
- **WHEN** the user runs the ingest command on a path that does not exist
- **THEN** an error naming the path is printed to stderr and the exit code is non-zero
