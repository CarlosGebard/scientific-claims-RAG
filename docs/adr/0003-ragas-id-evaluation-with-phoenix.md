# ADR 0003: Ragas evaluates retrieval IDs while Phoenix retains observability

## Status

Accepted.

## Context

`victus-rag` retrieves scientific claims and has deterministic ground-truth
document IDs. Phoenix already receives OTLP traces for retrieval audits. An LLM
judge is useful for semantic review but is not deterministic or free.

## Decision

Add `eval ragas` as an optional dependency group. Its first metrics are Ragas
ID-based context precision and recall, using the existing evaluation IDs. Every
run writes a local JSON artifact and, when telemetry is enabled, emits a `rag.eval`
OTLP span to the existing Phoenix project.

## Consequences

Existing evaluation commands and their deterministic metrics stay unchanged.
Ragas is not imported by application query paths and the first integration makes
no LLM calls. Semantic Ragas metrics require a separate, explicit decision on the
judge model, cost, and text references.
