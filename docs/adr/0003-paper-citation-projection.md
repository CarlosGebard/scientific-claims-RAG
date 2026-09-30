# ADR 0003: Paper citations are projected into retrieval metadata

## Status

Accepted.

## Decision

CanonicalEvidence remains unchanged. Before indexing, Victus RAG derives a
validated manifest from the paper-link and paper-metadata lakes, then stores
the paper title, year, and DOI in each Qdrant evidence payload. The chat path
uses only the retrieved title; it never joins PostgreSQL or the metadata lake.

## Consequences

Refreshing existing payloads does not regenerate embeddings. The refresh fails
closed when a paper has no resolved title, preventing opaque internal IDs from
reaching users.
