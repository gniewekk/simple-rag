# Spec Delta

## Purpose

Stores chunks together with their embeddings on local disk and finds the stored chunks closest to a query vector.

## ADDED Requirements

### Requirement: Add chunks with embeddings
The vector store SHALL accept a list of chunks and a list of embeddings of the same length and store each chunk's id, text, metadata and embedding. Mismatched lengths MUST be rejected with an error.

#### Scenario: Add chunks
- **WHEN** two chunks and two embeddings are added
- **THEN** the store reports a count of two

#### Scenario: Length mismatch
- **WHEN** two chunks and one embedding are added
- **THEN** an error is raised and nothing is stored

### Requirement: Upsert by chunk ID
Adding a chunk whose ID already exists SHALL replace the stored entry instead of creating a duplicate.

#### Scenario: Re-add same chunk
- **WHEN** the same chunk is added twice
- **THEN** the store count does not increase on the second add

### Requirement: Similarity query
The vector store SHALL return up to `k` stored chunks ordered from most to least similar to a query embedding, each with a similarity score where a higher score means more similar.

#### Scenario: Top-k query
- **WHEN** the store holds five chunks and is queried with `k = 3`
- **THEN** three results are returned, ordered by descending score

#### Scenario: Fewer chunks than k
- **WHEN** the store holds two chunks and is queried with `k = 5`
- **THEN** two results are returned

#### Scenario: Empty store
- **WHEN** an empty store is queried
- **THEN** an empty result list is returned

### Requirement: Local persistence
The vector store SHALL persist its data in a configurable local directory, so data added in one process is available to a later process using the same directory.

#### Scenario: Reopen store
- **WHEN** chunks are added, the store is closed, and a new store is opened on the same directory
- **THEN** the new store returns the previously added chunks in queries
