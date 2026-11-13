# Spec Delta

## Purpose

Converts text into fixed-length numeric vectors so that chunks and questions can be compared by semantic similarity.

## ADDED Requirements

### Requirement: Embedding contract
An embedder SHALL accept a list of texts and return one vector (a list of floats) per text, in the same order. All vectors from one embedder MUST have the same dimension.

#### Scenario: Batch embedding
- **WHEN** three texts are embedded
- **THEN** three vectors of equal length are returned, in input order

#### Scenario: Empty input
- **WHEN** an empty list of texts is embedded
- **THEN** an empty list is returned

### Requirement: Deterministic output
Embedding the same text twice with the same embedder SHALL produce the same vector.

#### Scenario: Repeat embedding
- **WHEN** the text "hello" is embedded twice
- **THEN** both vectors are equal

### Requirement: Swappable embedder
Every stage that needs embeddings SHALL receive the embedder from outside rather than creating a specific model itself, so any implementation that satisfies the embedding contract can be used, including a fake one in tests.

#### Scenario: Fake embedder in tests
- **WHEN** the pipeline is built with a fake embedder that returns fixed vectors
- **THEN** ingestion and retrieval work without downloading any model
