# Setup

## Requirements

- Python 3.11+
- `uv`
- Docker Compose for Qdrant

## Install

```bash
uv sync
```

The CLI entrypoint is:

```bash
uv run victus-rag --help
```

## Configuration

Default app config:

```bash
config/default.yaml
```

Synthetic BEIR generation config:

```bash
config/beir_generation.yaml
```

Use another config file:

```bash
uv run victus-rag --config path/to/config.yaml --help
```

## First Use

Sparse:

```bash
uv run victus-rag index sparse
uv run victus-rag query sparse --query "mediterranean diet metabolic syndrome" --top-k 5
uv run victus-rag eval sparse --top-k 5
```

Dense:

```bash
docker compose up -d qdrant
uv run victus-rag index qdrant --parquet-path data/claims_embedded.parquet
uv run victus-rag query dense --query "mediterranean diet metabolic syndrome" --top-k 5
```

Default dense query mode is local CPU embeddings with `BAAI/bge-m3`.

Hybrid:

```bash
uv run victus-rag query hybrid --query "mediterranean diet metabolic syndrome" --top-k 5
```

## Quick Validation

```bash
uv run python -m compileall src
uv run victus-rag --help
uv run victus-rag eval generate-beir --help
```
