# Operations

## Daily Commands

Inspect CLI:

```bash
uv run victus-rag --help
```

Build sparse index:

```bash
uv run victus-rag index sparse
```

Start Qdrant:

```bash
docker compose up -d qdrant
docker compose ps
```

Index dense vectors:

```bash
uv run victus-rag index qdrant --parquet-path data/claims_embedded.parquet
```

Run queries:

```bash
uv run victus-rag query sparse --query "query text" --top-k 5
uv run victus-rag query dense --query "query text" --top-k 5
uv run victus-rag query hybrid --query "query text" --top-k 5
```

Run evaluation:

```bash
uv run victus-rag eval sparse --top-k 5
uv run victus-rag eval dense --top-k 5
uv run victus-rag eval hybrid --top-k 5
```

BEIR:

```bash
uv run victus-rag eval generate-beir --overwrite
uv run victus-rag eval sparse-beir
uv run victus-rag eval dense-beir
uv run victus-rag eval hybrid-beir
```

The CLI loads `.env` from the repository root before executing commands. OpenAI-backed
generation expects `OPENAI_API_KEY` to be present there or already exported in the shell.

See [BEIR Dataset Creation](beir-creation.md) for the synthetic dataset pipeline.

## Artifacts

Default artifact root:

```text
artifacts/
```

BEIR metrics and rankings are written under:

```text
artifacts/metrics/
artifacts/runs/
```

## Troubleshooting

Qdrant unavailable:

```bash
docker compose ps
docker compose logs qdrant
```

Missing sparse index:

```bash
uv run victus-rag index sparse
```

Missing offline query embeddings:

```text
Use query_provider.mode: LOCAL_SENTENCE_TRANSFORMERS or ONLINE_HTTP
or provide data/queries_embedded.parquet.
```

Invalid Parquet contract:

```bash
uv run python -c "from src.config import load_app_config; from src.indexing.parquet_contract import validate_embedded_parquet_schema; c=load_app_config(); validate_embedded_parquet_schema(c.dense.claims_parquet_path, c.parquet_contract)"
```

## Pre-push Validation

```bash
uv run python -m compileall src
uv run victus-rag --help
uv run victus-rag index qdrant --help
```

There is no committed test suite in the current repository state.

## Rollback Basics

- Revert config changes in `config/default.yaml`.
- Recreate Qdrant collection with `uv run victus-rag index qdrant --recreate`.
- Rebuild sparse index with `uv run victus-rag index sparse`.
