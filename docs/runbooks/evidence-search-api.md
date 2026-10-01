# Evidence search API runbook

## Required environment

```bash
export HF_TOKEN='<hugging-face-token>'
export RAG_API_TOKEN='<long-random-service-token>'
```

`RAG_API_TOKEN` is required for every endpoint except `/healthz`. Keep both values
in secret storage or an untracked `.env`; never commit them.

## Start locally

```bash
docker compose up -d qdrant
uv run victus-rag serve evidence --host 127.0.0.1 --port 8080
```

## Query from victus-agent

```bash
curl --request POST http://127.0.0.1:8080/v1/evidence/search \
  --header "Authorization: Bearer $RAG_API_TOKEN" \
  --header 'Content-Type: application/json' \
  --data '{
    "query": "Does creatine supplementation improve strength?",
    "top_k": 8,
    "filters": {
      "organism": ["human"],
      "evidence_type": ["between_group_result"],
      "assertion_type": ["causal_effect"]
    }
  }'
```

Allowed filters are `organism`, `evidence_type`, and `assertion_type`. Filter fields
are ANDed; multiple values in the same field are ORed. `top_k` defaults to 8 and is
limited to 50.

## Corpus statistics

The authenticated statistics endpoint counts the live Qdrant collection. It returns
the number of canonical evidence fragments and distinct `paper_id` values, so its
values change after a successful indexing run without a configuration update:

```bash
curl --header "Authorization: Bearer $RAG_API_TOKEN" \
  http://127.0.0.1:8080/v1/evidence/stats
```

The public landing reads these values through the web backend's
`GET /api/evidence/stats` proxy. Configure the backend with
`VICTUS_RAG_API_URL` and the existing `RAG_API_TOKEN`; never expose either value
to the browser.

## Health checks

```bash
curl http://127.0.0.1:8080/healthz
curl --header "Authorization: Bearer $RAG_API_TOKEN" http://127.0.0.1:8080/readyz
```

`/healthz` checks the process; `/readyz` checks Qdrant and embedding credentials.

## Production boundary

Run the service only in the private network shared by `victus-agent` and
`victus-rag`. If binding beyond loopback, use a private network policy and retain
the bearer token check. Rotate `RAG_API_TOKEN` by replacing the environment value
and restarting the service.
