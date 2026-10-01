# victus-rag

[Español](docs/localization/README.es.md)

Retrieval experimentation CLI for scientific claims.

`victus-rag` is a CLI-first RAG retrieval lab for indexing, querying, and evaluating
sparse, dense, and hybrid retrieval strategies. It does not generate final answers; it
focuses on retrieval behavior, metrics, auditability, and local artifacts.

## Quick Start

```bash
uv sync
uv run victus-rag --help
uv run victus-rag index sparse
uv run victus-rag query sparse --query "mediterranean diet metabolic syndrome" --top-k 5
```

Local dense retrieval with Sentence Transformers is optional:

```bash
uv sync --extra local-embeddings
```

Dense retrieval requires Qdrant and embedded claim vectors:

```bash
docker compose up -d qdrant
uv run victus-rag index qdrant --parquet-path data/claims_embedded.parquet
uv run victus-rag query dense --query "mediterranean diet metabolic syndrome" --top-k 5
```

BEIR evaluation is optional:

```bash
uv sync --extra eval-beir
```

## CanonicalEvidence ingestion

Canonical evidence is indexed independently from claims. Configure the Hugging Face
Inference Provider in `config/default.yaml` (or a deployment-specific config) and
provide its token only through the environment:

```bash
export HF_TOKEN='<token-with-inference-access>'
docker compose up -d qdrant
uv run victus-rag index canonical-evidence
uv run victus-rag query canonical-evidence --query 'What evidence links diet and body weight?'
```

`index canonical-evidence` is incremental: points with an existing
`canonical_evidence_id` are skipped. Use `--recreate` only to deliberately rebuild
the dedicated `canonical_evidence_bge_m3_v1` collection. The default provider is
Hugging Face serverless inference; use `--embedding-provider endpoint` only when a
dedicated endpoint is intentionally available.

## Agent API

Start the private evidence-search API with `HF_TOKEN` and `RAG_API_TOKEN` set:

```bash
uv run victus-rag serve evidence --host 127.0.0.1 --port 8080
```

It exposes `POST /v1/evidence/search` and requires `Authorization: Bearer
<RAG_API_TOKEN>`. See [the API runbook](docs/runbooks/evidence-search-api.md).

## Validation

```bash
uv run python -m compileall src
uv run victus-rag --help
uv run victus-rag index qdrant --help
```

## Documentation

- [System Context](docs/000-SYSTEM-CONTEXT.md)
- [Architecture](docs/100-ARCHITECTURE.md)
- [Operations](docs/200-OPERATIONS.md)
- [Contracts](docs/300-CONTRACTS.md)
- [Decisions](docs/decisions/)
- [Runbooks](docs/runbooks/)

## Responsibilities

This repository owns:

- sparse, dense, and hybrid retrieval workflows
- claim-level indexing and querying
- local and BEIR-compatible evaluation
- retrieval metrics, rankings, failure-analysis artifacts, and optional telemetry
- CLI configuration for local execution

This repository does not own:

- PDF parsing or upstream document ingestion
- upstream claim generation
- corpus embedding generation or model training
- production serving or deployment orchestration
- final answer generation
