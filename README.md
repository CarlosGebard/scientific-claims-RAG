# victus-rag

Retrieval experimentation CLI for scientific claims.

The repository provides a CLI-first RAG retrieval lab for indexing, querying, and evaluating sparse, dense, and hybrid retrieval strategies. It does not generate answers; it focuses on retrieval behavior, metrics, and artifacts.

## Stack

- Python 3.11+
- `uv`
- Qdrant
- PyArrow Parquet
- BEIR
- YAML app config

## Quick Start

```bash
uv sync
uv run victus-rag --help
uv run victus-rag index sparse
uv run victus-rag query sparse --query "mediterranean diet metabolic syndrome" --top-k 5
```

Dense retrieval requires Qdrant and embedded claim vectors:

```bash
docker compose up -d qdrant
uv run victus-rag index qdrant --parquet-path data/claims_embedded.parquet
```

## Validation

```bash
uv run python -m compileall src
uv run victus-rag --help
uv run victus-rag index qdrant --help
```

## Documentation

- [Spanish overview](docs/README.es.md)
- [Setup](docs/setup.md)
- [Architecture](docs/architecture.md)
- [Contracts](docs/contracts.md)
- [BEIR dataset creation](docs/beir-creation.md)
- [Operations](docs/operations.md)
- [Security](docs/security.md)
