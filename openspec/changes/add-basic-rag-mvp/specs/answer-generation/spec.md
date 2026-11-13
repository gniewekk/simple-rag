# Spec Delta

## Purpose

Produces a natural-language answer to the user's question from an LLM, grounded in the retrieved chunks and reporting which sources it used.

## ADDED Requirements

### Requirement: Answer data contract
The generator SHALL return an answer containing the answer `text` and a list of `sources`: the unique `source` values of the context chunks, in order of first appearance.

#### Scenario: Sources listed once
- **WHEN** an answer is generated from three chunks, two of which come from `a.txt` and one from `b.md`
- **THEN** the answer's sources are `["a.txt", "b.md"]`

### Requirement: Grounded prompt
The prompt sent to the LLM SHALL include the question, the text of every context chunk labelled with its source, and an instruction to answer only from that context and to say it does not know when the context is insufficient.

#### Scenario: Prompt contents
- **WHEN** the generator is called with the question "Q?" and one chunk "C" from `a.txt`
- **THEN** the prompt sent to the LLM contains "Q?", "C", `a.txt`, and the answer-only-from-context instruction

### Requirement: No context, no LLM call
When there are no context chunks, the generator SHALL return a fixed "I don't know" style answer with an empty source list and MUST NOT call the LLM.

#### Scenario: Empty context
- **WHEN** the generator is called with an empty chunk list
- **THEN** it returns the fallback answer with no sources and the LLM is not called

### Requirement: Swappable LLM backend
The generator SHALL receive its LLM client from outside and support any OpenAI-compatible chat endpoint through a configurable base URL, API key and model name.

#### Scenario: Fake LLM in tests
- **WHEN** the generator is built with a fake LLM client that returns "42"
- **THEN** the answer text is "42" and no network request is made

### Requirement: LLM errors are reported
If the LLM call fails, the generator SHALL raise an error that says the LLM request failed and includes the underlying cause.

#### Scenario: Endpoint unreachable
- **WHEN** the LLM client raises a connection error
- **THEN** the generator raises an error mentioning the failed LLM request
