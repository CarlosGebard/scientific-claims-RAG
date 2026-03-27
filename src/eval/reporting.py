from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_timestamp_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_failure_analysis_rows(
    *,
    queries: dict[str, str],
    qrels: dict[str, dict[str, int]],
    results: dict[str, dict[str, float]],
    top_k: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for query_id, query_text in queries.items():
        ranked = sorted(
            results.get(query_id, {}).items(),
            key=lambda item: item[1],
            reverse=True,
        )
        top_ranked = ranked[:top_k]
        relevant_doc_ids = list(qrels.get(query_id, {}).keys())
        first_relevant_rank = None
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            if doc_id in qrels.get(query_id, {}):
                first_relevant_rank = rank
                break

        rows.append(
            {
                "query_id": query_id,
                "query_text": query_text,
                "relevant_doc_ids": relevant_doc_ids,
                "top_retrieved_doc_ids": [doc_id for doc_id, _ in top_ranked],
                "top_retrieved": [
                    {"doc_id": doc_id, "score": score} for doc_id, score in top_ranked
                ],
                "first_relevant_rank": first_relevant_rank,
            }
        )
    return rows
