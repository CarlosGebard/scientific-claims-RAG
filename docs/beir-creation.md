# BEIR Dataset Creation

This document describes how the repository creates a synthetic BEIR-compatible retrieval benchmark.

## Pipeline

The generation pipeline builds a complete BEIR dataset from the embedded claim universe.

```text
claims Parquet
  -> corpus.jsonl
  -> single-specificity query generation
  -> multi-relevance qrel generation
  -> queries.jsonl
  -> qrels/<split>.tsv
  -> manifest.json
```

### 1. Load Claims

The source dataset is the configured embedded claims Parquet file.

The pipeline reads the claim identifier and claim text using the configured Parquet contract. Embeddings are not written to BEIR, but the Parquet contract is still validated because the same source is used for Qdrant indexing and dense retrieval.

### 2. Write Corpus

Every claim becomes one BEIR corpus document.

This repository evaluates claim-level retrieval, so the corpus unit is a claim rather than a paper, section, or chunk.

### 3. Generate Single-Specificity Queries

The pipeline samples a reproducible subset of claims.

For this phase:

```text
sampled claims -> OpenAI -> generated queries -> one qrel per query
```

Each generated query is expected to target exactly one claim. The LLM response is validated with a strict JSON schema, and generation fails if returned claim IDs do not match the sampled batch.

`llm_claim_batch_size` controls how many sampled claims are sent to OpenAI per request.

### 4. Generate Multi-Relevance Queries

The pipeline uses fixed thematic seed queries.

For this phase:

```text
seed query -> dense retrieval -> top-3 claims -> one query with three qrels
```

OpenAI is not used for multi-relevance. The seed query is written directly to `queries.jsonl`, and the dense top-3 claim IDs become the relevance judgments.

This creates broader queries where multiple documents are intentionally relevant.

### 5. Write Manifest

The manifest records dataset counts, generation parameters, source paths, model name, Qdrant target, and output paths.

It is the audit record for the generated benchmark.

## Output Contract

The generated directory contains:

```text
corpus.jsonl
queries.jsonl
qrels/<split>.tsv
manifest.json
```

Default output:

```text
data/beir/2026-05-17__claims-v1__bge-m3__eval-v1/
```

Default distribution:

| Query type | Queries | Relevant documents per query | Qrels |
| --- | ---: | ---: | ---: |
| single-specificity | 180 | 1 | 180 |
| multi-relevance | 20 | 3 | 60 |
| total | 200 | - | 240 |

`qrels/<split>.tsv` includes one header row in addition to the qrel rows.

## Configuration

BEIR generation defaults live in:

```text
config/beir_generation.yaml
```

Current keys:

| Key | Purpose |
| --- | --- |
| `output_dir` | BEIR dataset output path |
| `total_queries` | total generated query count |
| `single_specificity_count` | single-target query count |
| `multi_relevance_count` | multi-target query count |
| `seed` | reproducible sampling seed |
| `split` | qrels split name, usually `test` |
| `openai_model` | model used for single-specificity generation |
| `llm_temperature` | OpenAI generation temperature |
| `llm_claim_batch_size` | claims sent per OpenAI request |
| `single_prompt_file` | optional external prompt template |

Runtime secrets are not stored in YAML.

Required environment:

```text
OPENAI_API_KEY
```

## Command

```bash
uv run victus-rag eval generate-beir --overwrite
```

Common overrides:

```bash
uv run victus-rag eval generate-beir \
  --output-dir data/beir/custom-eval \
  --total-queries 200 \
  --single-count 180 \
  --multi-count 20 \
  --llm-claim-batch-size 5 \
  --overwrite
```

## Preconditions

For corpus and single-specificity generation:

```text
data/claims_embedded.parquet exists
OPENAI_API_KEY is set
```

For multi-relevance generation:

```text
Qdrant is running
the configured Qdrant collection has been indexed
```

Index Qdrant when needed:

```bash
docker compose up -d qdrant
uv run victus-rag index qdrant --parquet-path data/claims_embedded.parquet
```

## Prompt Contract

Only single-specificity uses an LLM prompt.

The prompt may be replaced with:

```bash
--single-prompt-file path/to/prompt.md
```

Supported placeholder:

```text
{claims_json}
```

The OpenAI response must match the strict schema expected by the generator. The schema maps each sampled claim ID to one generated query.

## Implementation Map

```text
src/eval/beir_generation/
  corpus.py          claim loading
  models.py          generation contracts
  openai_client.py   OpenAI JSON-schema calls
  pipeline.py        orchestration
  prompts.py         prompt templates
  seeds.py           multi-relevance seed queries
  writer.py          BEIR file writing
```

## Validation

Before generation:

```bash
uv run python -m compileall src
uv run victus-rag eval generate-beir --help
```

After generation:

```bash
wc -l <output-dir>/corpus.jsonl
wc -l <output-dir>/queries.jsonl
wc -l <output-dir>/qrels/test.tsv
```

For the default configuration:

```text
queries.jsonl: 200 lines
qrels/test.tsv: 241 lines
```

`qrels/test.tsv` has 240 relevance rows plus one header row.
