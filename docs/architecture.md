# Architecture

## Boundary

`victus-rag` owns retrieval experimentation. It does not own PDF parsing, embedding model serving, answer generation, registry integration, or production orchestration.

## Components

| Area | Path | Responsibility |
| --- | --- | --- |
| CLI | `src/cli.py` | Command parsing and dispatch |
| Config | `src/config.py`, `config/default.yaml` | Runtime paths, Qdrant, Parquet, query provider |
| Sparse retrieval | `src/retrieval/sparse.py` | Claim-centric BM25 index and search |
| Dense retrieval | `src/retrieval/dense.py` | Qdrant vector search |
| Query providers | `src/retrieval/query_provider.py` | Local sentence-transformers, online HTTP, or offline Parquet query embeddings |
| Hybrid retrieval | `src/retrieval/hybrid.py` | RRF fusion over sparse and dense results |
| Indexing | `src/indexing/` | Parquet contract validation and Qdrant upsert |
| Evaluation | `src/eval/` | Local eval, BEIR export, BEIR execution, artifacts |

## Main Flows

Sparse:

```text
data/claims/*.claims.json
  -> index sparse
  -> data/indexes/sparse_retrieval_v1.json
  -> query/eval sparse
```

Dense:

```text
data/claims_embedded.parquet
  -> validate Parquet contract
  -> index qdrant
  -> Qdrant collection
  -> query provider
  -> query/eval dense
```

Hybrid:

```text
sparse results + dense results
  -> reciprocal rank fusion
  -> ranked claim results
```

BEIR:

```text
claims Parquet + OpenAI + Qdrant top-3
  -> eval generate-beir
  -> data/beir/...
  -> eval *-beir
  -> artifacts/metrics and artifacts/runs
```
