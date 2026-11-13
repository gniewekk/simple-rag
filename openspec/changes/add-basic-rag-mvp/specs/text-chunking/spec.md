# Spec Delta

## Purpose

Splits loaded documents into small overlapping pieces of text so that each piece can be embedded and retrieved on its own.

## ADDED Requirements

### Requirement: Chunk data contract
Each chunk SHALL carry a string `id`, its `text`, and a metadata mapping that copies the parent document's metadata and adds an integer `chunk_index` (0-based position within that document).

#### Scenario: Chunk inherits metadata
- **WHEN** a document with metadata `source = "a.txt"` is split
- **THEN** every resulting chunk has `source = "a.txt"` and a `chunk_index` matching its position

### Requirement: Fixed-size character chunking with overlap
The splitter SHALL cut each document into chunks of at most `chunk_size` characters, where each chunk after the first starts `chunk_size - chunk_overlap` characters after the previous one.

#### Scenario: Overlapping chunks
- **WHEN** a 25-character text is split with `chunk_size = 10` and `chunk_overlap = 2`
- **THEN** chunks start at offsets 0, 8 and 16, and the last chunk holds the remaining 9 characters

#### Scenario: Short document
- **WHEN** a document shorter than `chunk_size` is split
- **THEN** exactly one chunk containing the whole text is returned

### Requirement: Stable chunk IDs
Chunk IDs SHALL be deterministic: splitting the same document with the same parameters MUST produce the same IDs, and IDs MUST be unique across all chunks of one run.

#### Scenario: Repeat split
- **WHEN** the same document is split twice with the same parameters
- **THEN** both runs produce identical chunk IDs

### Requirement: Validate chunking parameters
The splitter SHALL reject `chunk_size <= 0`, `chunk_overlap < 0`, and `chunk_overlap >= chunk_size` with a clear error.

#### Scenario: Overlap too large
- **WHEN** the splitter is configured with `chunk_size = 10` and `chunk_overlap = 10`
- **THEN** it raises an error explaining that the overlap must be smaller than the chunk size
