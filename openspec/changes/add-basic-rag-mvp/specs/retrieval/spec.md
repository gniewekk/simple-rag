# Spec Delta

## Purpose

Finds the stored chunks most relevant to a user's question, which become the context for answer generation.

## ADDED Requirements

### Requirement: Retrieved chunk data contract
Each retrieval result SHALL contain the full chunk (id, text, metadata) and its float similarity score.

#### Scenario: Result shape
- **WHEN** a question is retrieved against a non-empty store
- **THEN** every result exposes the chunk's text, its metadata `source`, and a score

### Requirement: Top-k retrieval for a question
The retriever SHALL embed the question with the configured embedder, query the vector store, and return up to `top_k` results ordered by descending score. `top_k` MUST be configurable and default to 4.

#### Scenario: Relevant chunk ranks first
- **WHEN** the store holds a chunk about "Paris is the capital of France" and unrelated chunks, and the question is "What is the capital of France?"
- **THEN** the Paris chunk is the first result

#### Scenario: Custom top_k
- **WHEN** retrieval runs with `top_k = 2` on a store with ten chunks
- **THEN** exactly two results are returned

### Requirement: Reject empty questions
The retriever SHALL raise an error for an empty or whitespace-only question.

#### Scenario: Blank question
- **WHEN** the question is "   "
- **THEN** an error is raised and the vector store is not queried
