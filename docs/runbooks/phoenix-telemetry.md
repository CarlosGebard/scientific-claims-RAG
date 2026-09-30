# Phoenix Telemetry Runbook

## Purpose

Run Phoenix locally as an OTLP collector for RAG retrieval audit traces.

## Start Phoenix

```bash
docker compose up -d phoenix
docker compose ps
```

Phoenix UI:

```text
http://localhost:6006
```

OTLP gRPC endpoint:

```text
http://localhost:4317
```

## Trace the evidence API

The API emits a `rag.query` span for every successful `POST /v1/evidence/search`
when its telemetry configuration is enabled. Configure the RAG process with an
OTLP endpoint it can reach:

```yaml
telemetry:
  enabled: true
  service_name: victus-rag
  project_name: victus-rag
  otlp_endpoint: http://phoenix:4317 # RAG and Phoenix on the same Docker network
  dataset_name: canonical-evidence
```

Use `http://localhost:4317` only when the RAG API process runs directly on the
host. The configuration is read from the RAG YAML passed to `victus-rag serve
evidence`; it is not derived from the agent's environment variables. Each span
includes request ID, collection, elapsed time, retrieved document IDs and bounded
evidence content. It never includes the bearer token.

## Emit A Test Trace

```bash
uv run victus-rag query sparse \
  --query "diet metabolic syndrome" \
  --top-k 1 \
  --telemetry \
  --dataset-name claims-v1
```

Expected result:

- CLI returns normal retrieval output.
- Phoenix shows a `rag.query` trace.
- Span attributes include `app.pipeline_stage`, `dataset.name`, and `user.query.length_words`.
- Retrieved documents include full claim text under `retrieval.documents.0.document.content`.

## Troubleshooting

If traces are missing:

```bash
docker compose ps
docker compose logs phoenix --tail 100
curl -I http://localhost:6006
```

If running inside a sandboxed environment, local `localhost:4317` may be blocked.
Run the audited query from the host shell.

Disable telemetry by omitting `--telemetry` or setting:

```yaml
telemetry:
  enabled: false
```

## Ragas retrieval evaluation

Install the optional evaluator dependencies, then run the deterministic ID-based
Ragas evaluation. It writes an ignored JSON artifact under `artifacts/ragas/` and
emits a `rag.eval` span when telemetry is enabled:

```bash
uv sync --extra eval-ragas
uv run --extra eval-ragas victus-rag eval ragas --retriever hybrid --telemetry
```

This initial command does not call an LLM. It evaluates the current ground-truth
document IDs using Ragas context precision and recall.
