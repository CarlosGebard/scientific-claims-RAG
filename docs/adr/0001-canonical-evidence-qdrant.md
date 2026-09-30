# ADR 0001: CanonicalEvidence is indexed in an independent Qdrant collection

## Status

Accepted.

## Context

Claims and canonical evidence have different identifiers, metadata and retrieval
semantics. Treating CanonicalEvidence as a claim would lose its source-block
traceability and break the retrieval result contract.

## Decision

Index one Qdrant point per `canonical_evidence_id` in
`canonical_evidence_bge_m3_v1`. Embed only `evidence_text`; retain paper, evidence
type, population, outcomes and source-block metadata in the payload. Use a UUIDv5
derived from the canonical ID and skip already existing point IDs during normal
ingestion.

## Consequences

The claim collection remains unchanged. Rebuilds are explicit via `--recreate`, and
new Parquet rows can be processed safely through the same ingestion command.
