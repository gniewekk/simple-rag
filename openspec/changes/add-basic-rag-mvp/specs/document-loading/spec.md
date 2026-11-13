# Spec Delta

## Purpose

Turns local plain-text and Markdown files into documents that downstream RAG stages can consume, each tagged with the file it came from.

## ADDED Requirements

### Requirement: Document data contract
Each loaded document SHALL carry its full text content and a metadata mapping that includes a `source` key holding the path of the file it was read from.

#### Scenario: Document has text and source
- **WHEN** a file `notes.txt` containing "hello" is loaded
- **THEN** the resulting document has text "hello" and metadata `source` equal to the path of `notes.txt`

### Requirement: Load supported files from a directory
The loader SHALL read every `.txt` and `.md` file in the given directory, including its subdirectories, as UTF-8 text and return one document per file, ordered by path so results are deterministic.

#### Scenario: Mixed directory
- **WHEN** a directory contains `a.txt`, `b.md` and `sub/c.txt`
- **THEN** three documents are returned, ordered by path

#### Scenario: Unsupported files are ignored
- **WHEN** a directory contains `a.txt` and `image.png`
- **THEN** only one document, for `a.txt`, is returned

### Requirement: Skip empty files
The loader SHALL skip files whose content is empty or whitespace-only.

#### Scenario: Empty file
- **WHEN** a directory contains an empty `empty.txt` and a non-empty `a.txt`
- **THEN** only the document for `a.txt` is returned

### Requirement: Invalid input path
The loader SHALL fail with a clear error when the given path does not exist or is not a directory.

#### Scenario: Missing directory
- **WHEN** the loader is given a path that does not exist
- **THEN** it raises an error whose message names that path
