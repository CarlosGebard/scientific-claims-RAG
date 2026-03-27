# AGENTS.md

## Project Purpose

This project aims to build a **retrieval experimentation CLI** for modern RAG systems, with a strong emphasis on **deep understanding of Information Retrieval (IR)**.

This is NOT just a functional project — it is a **learning and research-oriented system** designed to:

- Understand retrieval at a fundamental level
- Compare retrieval strategies rigorously
- Measure performance using proper IR metrics
- Build a reproducible experimentation framework
- Integrate observability (OpenTelemetry + Phoenix)

---

## Core Philosophy

This project prioritizes:

- Depth over speed
- Observability over black-box behavior
- Metrics over intuition
- Modularity over shortcuts

Every component must be:

- Inspectable
- Replaceable
- Measurable

---

## System Scope

The system must support:

### Retrieval Modes
- Dense retrieval
- Sparse retrieval
- Hybrid retrieval (fusion)
- Hybrid + reranking

### Evaluation
- Query-based evaluation
- Ranking quality measurement
- Retrieval comparison across strategies
- BEIR-compatible dataset export and evaluation for custom retrievers

### Observability
- Full pipeline tracing using OpenTelemetry
- Visualization using Phoenix

### Execution Interface
- CLI-first design
- No UI required at this stage

---

## Project Structure
src/
config.py
cli.py

indexing/
chunking.py
embedder.py
upsert.py

retrieval/
dense.py
sparse.py
hybrid.py
rerank.py

eval/
dataset.py
metrics.py
runner.py

observability/
tracer.py
spans.py

data/
corpus/
eval/

artifacts/
runs/
metrics/


---

## Responsibilities by Module

### indexing/
Responsible for:
- Document loading
- Chunking strategies
- Dense embedding generation
- Sparse representation generation
- Upserting into Qdrant

Must support:
- Metadata storage (doc_id, chunk_id, source, etc.)
- Named vectors (dense + sparse)

---

### retrieval/
Responsible for:
- Query execution

Modes:
- dense: vector search only
- sparse: lexical / sparse vectors
- hybrid: fusion of dense + sparse
- rerank: post-retrieval ranking improvement

Must:
- Return ranked results
- Include scores and metadata
- Be fully testable independently

---

### eval/
Responsible for:
- Loading evaluation datasets
- Running retrieval experiments
- Computing IR metrics
- Exporting BEIR-style datasets from local corpora/relevance data
- Adapting project retrievers into BEIR-compatible evaluation flows

Must support:
- Batch evaluation
- Multiple retrieval strategies
- Multiple k values (e.g., k=5,10,20)
- Reproducible metric artifacts and query-level debugging outputs

---

### observability/
Responsible for:
- OpenTelemetry instrumentation
- Span creation for each pipeline step

Spans should include:
- query text
- mode (dense/sparse/hybrid)
- latency
- retrieved document IDs
- scores
- errors (if any)

Phoenix is used ONLY for:
- visualization
- debugging
- trace inspection

---

### cli.py

Main entry point.

Must expose commands:

- index
- query
- eval
- debug (optional)

CLI must allow:
- selecting retrieval mode
- configuring top-k
- enabling/disabling rerank
- exporting results

---

## Evaluation Philosophy

This project MUST implement **comprehensive IR evaluation**.

The goal is to understand retrieval deeply — not just "does it work".

Evaluation should prefer real benchmark conventions when possible. For local experiments, this includes exporting BEIR-style datasets and evaluating custom retrievers through the real BEIR library instead of mock or approximate metric pipelines.

---

## Required Metrics

The system must implement:

### Core Ranking Metrics

- Recall@k
- Precision@k
- MRR (Mean Reciprocal Rank)
- MAP (Mean Average Precision)
- nDCG@k (Normalized Discounted Cumulative Gain)

---

### Additional Metrics (IMPORTANT)

These are REQUIRED for deeper understanding:

- Hit Rate@k
- R-Precision
- Average Rank of relevant documents
- Coverage (how many queries return at least 1 relevant result)

---

### Advanced / Optional Metrics

- ERR (Expected Reciprocal Rank)
- Rank-Biased Precision (RBP)
- Diversity metrics (if multiple relevant docs exist)
- Latency metrics (p50, p95)

---

## Dataset Format

Evaluation dataset must follow this structure:

```json
{
  "id": "query_001",
  "query": "effects of mediterranean diet on insulin resistance",
  "relevant_doc_ids": ["doc_12", "doc_45"],
  "relevant_chunk_ids": ["chunk_12_3", "chunk_45_1"]
}
Experiment Tracking

Each run must:

Save configuration
Save retrieval outputs
Save computed metrics

Artifacts stored in:

artifacts/runs/
artifacts/metrics/
Development Guidelines
DO:
Keep modules decoupled
Log intermediate outputs
Validate results with metrics
Instrument everything with tracing
Write reusable components
DO NOT:
Hardcode retrieval logic inside CLI
Mix evaluation with retrieval logic
Skip metrics
Treat retrieval as a black box
Implementation Order (STRICT)

Follow this order:

Dense retrieval (baseline)
Sparse retrieval
Hybrid retrieval (fusion)
Evaluation pipeline
Observability (OpenTelemetry + Phoenix)
Reranking layer
Advanced metrics

Do NOT skip steps.

Key Learning Objectives

By completing this project, the developer must understand:

Differences between dense vs sparse retrieval
Tradeoffs of hybrid search
Ranking behavior and scoring functions
How rerankers improve retrieval
How to evaluate IR systems rigorously
How to debug retrieval pipelines using traces
Final Goal

This project should evolve into:

A fully controlled IR experimentation platform
capable of comparing retrieval strategies scientifically
and serving as the foundation for advanced RAG systems.

Notes
Qdrant is used as the vector database
Phoenix is used for observability
The CLI is the primary interface

This is not a demo project.
This is a retrieval research system.
