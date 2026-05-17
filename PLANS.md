# Current Plan: uv CLI + Parquet Embeddings

## Goal

Move the project to a `uv` runtime, keep the official CLI inside `src`, load operational paths/providers from YAML, and replace local dense embedding generation with pre-embedded Parquet ingestion plus configurable query embedding providers.

## Scope

- Add Python package metadata and a `victus-rag` console script.
- Add YAML app config with defaults for paths, Qdrant, Parquet contracts, and query provider mode.
- Implement `QueryProvider`, `HTTPQueryProvider`, and `ParquetQueryProvider`.
- Update dense indexing to ingest strict PyArrow Parquet rows into Qdrant.
- Update dense/hybrid query and eval paths to use the configured query provider.
- Update docs/runbook/ADR for the runtime and data contract change.

## Assumptions

- Claim embeddings arrive in `data/claims_embedded.parquet`.
- The canonical claim Parquet contract is `id: string`, `text: string`, `embedding: list<float32>`, and `metadata: struct`.
- Offline query embeddings are optional and live at `data/queries_embedded.parquet` when enabled.
- Online query embedding providers expose an HTTP endpoint returning either `{"embedding": [...]}` or OpenAI-style `{"data": [{"embedding": [...]}]}`.

## Steps

1. Add `pyproject.toml` and update dependencies for `uv`.
2. Add `config/default.yaml` and typed config loading in `src/config.py`.
3. Add strict Parquet contract validation helpers.
4. Add query provider strategy implementations.
5. Replace dense indexing with Parquet-to-Qdrant ingestion.
6. Wire dense/hybrid retrieval and BEIR eval to query providers.
7. Update CLI defaults/help and docs.
8. Validate with CLI help and Python compilation.

## Validation

- `uv run victus-rag --help`
- `uv run victus-rag index dense --help`
- `uv run python -m compileall src scripts`
- Parquet schema inspection when `pyarrow` is available in the uv environment.

## Risks

- Existing worktree has user changes and deletions; edits must preserve them.
- Full Qdrant ingestion validation requires a running Qdrant service.
- Offline dense evaluation requires a real `queries_embedded.parquet`.
