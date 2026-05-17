# Contracts

## CLI

Entrypoint:

```bash
uv run victus-rag
```

Top-level commands:

```text
index
query
eval
export
```

## App Config

Default file:

```bash
config/default.yaml
```

Main sections:

| Section | Purpose |
| --- | --- |
| `paths` | data, indexes, eval files, BEIR output, artifacts |
| `qdrant` | URL and collection |
| `dense` | claim/query Parquet paths and vector settings |
| `parquet_contract` | claim Parquet column names |
| `query_provider` | `LOCAL_SENTENCE_TRANSFORMERS`, `ONLINE_HTTP`, or `OFFLINE_PARQUET` |

## Claim Parquet

Current checked-in claim Parquet contract:

| Column | Type | Purpose |
| --- | --- | --- |
| `claim_id` | string | stable point/document id |
| `claim_text` | string | retrieval text |
| `embedding` | list of float values | dense vector |

If `metadata_column` is empty, all other columns are copied into Qdrant payload metadata.

## Query Provider

Modes:

```text
ONLINE_HTTP
LOCAL_SENTENCE_TRANSFORMERS
OFFLINE_PARQUET
```

`LOCAL_SENTENCE_TRANSFORMERS` loads a local model for query embeddings. Default:

```yaml
local:
  model_name: BAAI/bge-m3
  device: cpu
  batch_size: 16
  normalize_embeddings: true
```

`ONLINE_HTTP` sends JSON to the configured endpoint:

```json
{"input": "query text"}
```

Accepted response shapes:

```json
{"embedding": [0.1, 0.2]}
```

```json
{"data": [{"embedding": [0.1, 0.2]}]}
```

`OFFLINE_PARQUET` expects a query Parquet file with configurable id, text, and embedding columns.

## Evaluation JSON

Evaluation files are loaded from `paths.eval_path`.

Supported query fields:

```json
{
  "queries": [
    {
      "id": "query_001",
      "query": "query text",
      "relevant_doc_ids": ["claim::paper::0"]
    }
  ]
}
```

Aliases supported by code:

- `query_id` or `id`
- `query` or `query_text`
- `relevant_doc_ids` or `relevant_ids`

## BEIR Export

Exported files:

```text
corpus.jsonl
queries.jsonl
query_metadata.jsonl
qrels/<split>.tsv
manifest.json
```

Default output:

```text
data/beir/claims_sparse_v1
```

## Synthetic BEIR Generation

Detailed documentation: [BEIR Dataset Creation](beir-creation.md).

Command:

```bash
uv run victus-rag eval generate-beir
```

Default output:

```text
data/beir/2026-05-17__claims-v1__bge-m3__eval-v1/
```

Generated files:

```text
corpus.jsonl
queries.jsonl
qrels/test.tsv
manifest.json
```

Default distribution:

| Type | Queries | Qrels |
| --- | ---: | ---: |
| single-specificity | 180 | 180 |
| multi-relevance | 20 | 60 |

OpenAI auth uses `OPENAI_API_KEY`.

Configurable defaults live in `config/beir_generation.yaml`:

```yaml
output_dir: data/beir/2026-05-17__claims-v1__bge-m3__eval-v1
total_queries: 200
single_specificity_count: 180
multi_relevance_count: 20
seed: 42
split: test
openai_model: gpt-4o-2024-08-06
llm_temperature: 0.2
llm_claim_batch_size: 5
single_prompt_file:
```

Prompt templates are optional files:

```bash
--single-prompt-file prompts/single.md
```
