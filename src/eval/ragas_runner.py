from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.eval.schemas import EvaluationExample, load_evaluation_examples


SearchFn = Callable[[str, int], dict[str, Any]]


def build_id_evaluation_records(
    *, examples: list[EvaluationExample], search_fn: SearchFn, top_k: int
) -> list[dict[str, Any]]:
    """Build the stable Ragas ID-metric input without requiring Ragas at import time."""
    records: list[dict[str, Any]] = []
    for example in examples:
        payload = search_fn(example.query_text, top_k)
        retrieved_ids = [str(result["external_id"]) for result in payload["results"]]
        records.append(
            {
                "query_id": example.query_id,
                "user_input": example.query_text,
                "retrieved_context_ids": retrieved_ids,
                "reference_context_ids": list(example.relevant_doc_ids),
                "metadata": {
                    "category": example.category,
                    "difficulty": example.difficulty,
                    **example.metadata,
                },
            }
        )
    return records


def evaluate_id_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate retrieval IDs with Ragas; this is deterministic and needs no judge model."""
    try:
        from ragas import SingleTurnSample
        from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Ragas no esta instalado. Ejecuta `uv sync --extra eval-ragas` antes de usar "
            "`victus-rag eval ragas`."
        ) from exc

    precision_metric = IDBasedContextPrecision()
    recall_metric = IDBasedContextRecall()
    per_query: list[dict[str, Any]] = []
    for record in records:
        sample = SingleTurnSample(
            retrieved_context_ids=record["retrieved_context_ids"],
            reference_context_ids=record["reference_context_ids"],
        )
        precision = float(asyncio.run(precision_metric.single_turn_ascore(sample)))
        recall = float(asyncio.run(recall_metric.single_turn_ascore(sample)))
        per_query.append(
            {
                **record,
                "metrics": {
                    "id_context_precision": round(precision, 6),
                    "id_context_recall": round(recall, 6),
                },
            }
        )

    if not per_query:
        raise SystemExit("No hay queries para evaluar con Ragas.")
    return {
        "evaluation_type": "ragas-id-retrieval",
        "query_count": len(per_query),
        "metrics": {
            "id_context_precision": round(
                sum(item["metrics"]["id_context_precision"] for item in per_query) / len(per_query), 6
            ),
            "id_context_recall": round(
                sum(item["metrics"]["id_context_recall"] for item in per_query) / len(per_query), 6
            ),
        },
        "queries": per_query,
    }


def run_ragas_id_evaluation(
    *, eval_path: Path, search_fn: SearchFn, top_k: int, retriever: str
) -> dict[str, Any]:
    payload = evaluate_id_metrics(
        build_id_evaluation_records(
            examples=load_evaluation_examples(eval_path), search_fn=search_fn, top_k=top_k
        )
    )
    payload.update({"eval_path": str(eval_path), "top_k": top_k, "retriever": retriever})
    return payload


def write_ragas_artifact(payload: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    destination = output_dir / f"ragas__{payload['retriever']}__{timestamp}.json"
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return destination
