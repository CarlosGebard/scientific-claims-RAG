# scientific-claims-rag

Experimental CLI for studying retrieval over a corpus of scientific claims.

The goal of this project is not to build a chatbot. It is meant to become a controlled experimentation platform for comparing retrieval strategies with solid Information Retrieval practices:

* sparse retrieval
* dense retrieval
* offline benchmarking
* BEIR-style evaluation
* full traceability from each result back to the source data

At the current stage, the repository supports a claim-centric sparse baseline and a dense workflow using `BGE-M3` on Qdrant.

## Current status

Implemented:

* `index sparse`, `query sparse`, `eval sparse`
* `index dense`, `query dense`, `eval dense`
* local export to BEIR format
* `eval sparse-beir` and `eval dense-beir`
* active corpus normalized to canonical DOI-based names

Not implemented yet:

* hybrid retrieval
* reranking
* full advanced IR metrics suite
* observability with OpenTelemetry + Phoenix
Current Python dependencies:

* `beir`
* `FlagEmbedding`
* `qdrant-client`
* `torch`
* `transformers<5`

## Quick start

### 1. Inspect the CLI

```bash
./.venv/bin/python cli.py --help
```

### 2. Build and query the sparse baseline

```bash
./.venv/bin/python cli.py index sparse
./.venv/bin/python cli.py query sparse \
  --query "mediterranean diet lower risk metabolic syndrome" \
  --top-k 5
./.venv/bin/python cli.py eval sparse --top-k 5
```

### 3. Start Qdrant for dense retrieval

```bash
docker compose up -d qdrant
docker compose ps
```

## Useful files

* `AGENTS.md`: project vision and implementation order
* `info.md`: repository map and backlog summary
* `docs/runbooks/sparse-retrieval-v1.md`: sparse workflow
* `docs/runbooks/minimal-qdrant-bge-m3.md`: dense workflow with Qdrant
* `docs/adr/`: technical decisions

## Real limitations

* The project is still experimental.
* The dense workflow depends on being able to load `BAAI/bge-m3` correctly.
* If the model is not already cached, the first run requires access to Hugging Face.
* At this stage there is no answer generation layer, only retrieval and evaluation.

## Reasonable next step

Implement hybrid retrieval and expand the IR metrics suite so sparse vs dense comparisons can be analyzed in more depth.
