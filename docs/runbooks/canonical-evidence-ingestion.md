# CanonicalEvidence ingestion runbook

## Required configuration

- A running Qdrant instance.
- A Hugging Face Inference Provider account with access to `BAAI/bge-m3`.
- A token in the environment variable configured by `evidence.token_env_var`
  (default: `HF_TOKEN`). Never put the token in YAML or a command line.

## Normal incremental load

```bash
uv run victus-rag export paper-citations \
  --paper-links-path ../victus-processing/data/lake/paper_pdf_links.jsonl \
  --paper-metadata-path ../victus-processing/data/lake/paper_metadata.jsonl

export HF_TOKEN='<token-with-inference-access>'
docker compose up -d qdrant
uv run victus-rag index canonical-evidence --parquet-path data/canonical_evidence.parquet
```

## Refresh paper citations

After metadata changes, regenerate the manifest and refresh the existing
payloads. This does not call the embedding provider or recreate the collection.

```bash
uv run victus-rag export paper-citations \
  --paper-links-path ../victus-processing/data/lake/paper_pdf_links.jsonl \
  --paper-metadata-path ../victus-processing/data/lake/paper_metadata.jsonl
uv run victus-rag index canonical-evidence --refresh-existing-payload
```

The export fails if any paper referenced by canonical evidence lacks a title.

The command reports `processed`, `inserted`, `skipped_existing` and
`collection_count`. Re-running it with the same Parquet must report zero inserts.

## Query smoke test

```bash
uv run victus-rag query canonical-evidence \
  --query 'diet and body weight' --top-k 5
```

## Intentional rebuild

`--recreate` deletes the dedicated evidence collection before inserting it again.
Do not use it for routine updates and do not point it at `claims_bge_m3`.

```bash
uv run victus-rag index canonical-evidence \
  --recreate
```

## Dedicated endpoint fallback

When a dedicated Hugging Face/TEI endpoint is intentionally running, override the
provider for a command with `--embedding-provider endpoint` and provide its URL via
`--embedding-endpoint-url`.
