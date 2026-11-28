# Spec Delta

## Purpose

Provides a sample text corpus, a reference question-answer dataset, and a RAG evaluation script (using `deepeval`) to test the pipeline end-to-end and measure retrieval and generation quality.

## ADDED Requirements

### Requirement: Sample test corpus and evaluation dataset
A sample folder of `.txt`/`.md` files containing distinct, verifiable facts and a companion dataset of evaluation questions with expected reference answers SHALL be provided for integration testing and evaluation.

#### Scenario: Ingest and query sample corpus
- **WHEN** `python -m simple_rag ingest` is run on the sample corpus folder and `python -m simple_rag ask` is run with a question about one of its files against a reachable LLM endpoint
- **THEN** the answer is grounded in the sample file's content and cites that file as a source

### Requirement: RAG evaluation integration
An evaluation script using `deepeval` (with the configured OpenAI-compatible LLM endpoint from `load_config()` as the judge model) SHALL run the dataset questions through the configured `RagPipeline`, collecting retrieved chunk contexts and generated answers, and compute core RAG quality metrics (such as faithfulness, answer relevancy, and context precision/recall).

#### Scenario: Evaluate RAG pipeline
- **WHEN** the evaluation script is executed against the ingested sample corpus and a reachable LLM endpoint
- **THEN** each dataset question is evaluated using its retrieved contexts, generated answer, and reference answer, and the configured RAG metrics are computed without errors

### Requirement: Evaluation reporting
Running the evaluation script SHALL output the computed metric scores clearly (and optionally save them to a report file) so retrieval and generation quality can be reviewed.

#### Scenario: Produce evaluation scores
- **WHEN** the evaluation run completes
- **THEN** summary metric scores for the RAG pipeline are printed (and/or written to a report) for review

### Requirement: Documentation in README
`README.md` SHALL document the sample corpus (`eval/corpus/`), the reference dataset (`eval/dataset.json`), and how to run the RAG evaluation workflow (including any extra dependencies) once implemented.

#### Scenario: Developer discovers and runs evaluation from README
- **WHEN** a user reads `README.md`
- **THEN** they can see what is in `eval/` and follow documented commands to ingest/query the sample corpus and run the evaluation script
