# victus-rag

CLI experimental para estudiar retrieval sobre claims científicos.

El repositorio permite:

- construir índice sparse local
- ingerir embeddings dense desde Parquet hacia Qdrant
- consultar sparse, dense e hybrid
- evaluar con métricas locales y BEIR

## Inicio rápido

```bash
uv sync
uv run victus-rag --help
uv run victus-rag index sparse
uv run victus-rag query sparse --query "mediterranean diet metabolic syndrome" --top-k 5
```

Dense:

```bash
docker compose up -d qdrant
uv run victus-rag index qdrant --parquet-path data/claims_embedded.parquet
```

## Validación

```bash
uv run python -m compileall src
uv run victus-rag --help
uv run victus-rag index qdrant --help
```

## Documentos

- [Setup](setup.md)
- [Arquitectura](architecture.md)
- [Contratos](contracts.md)
- [Operación](operations.md)
- [Seguridad](security.md)
