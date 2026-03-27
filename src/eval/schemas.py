from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def canonicalize_relevant_id(external_id: str) -> str:
    parts = external_id.split("::")
    if len(parts) != 3:
        return external_id

    unit_type, paper_id, local_id = parts
    if "__doi-" in paper_id:
        paper_id = paper_id.split("__", 1)[1]
    return f"{unit_type}::{paper_id}::{local_id}"


@dataclass
class EvaluationExample:
    query_id: str
    query_text: str
    relevant_doc_ids: list[str]
    category: str | None = None
    difficulty: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def load_evaluation_examples(eval_path: Path) -> list[EvaluationExample]:
    payload = json.loads(eval_path.read_text(encoding="utf-8"))
    queries = payload.get("queries", [])
    if not queries:
        raise SystemExit(f"No hay consultas de evaluacion en {eval_path}")

    examples: list[EvaluationExample] = []
    for item in queries:
        query_id = item.get("query_id") or item.get("id")
        query_text = item.get("query") or item.get("query_text")
        relevant_doc_ids = item.get("relevant_doc_ids") or item.get("relevant_ids") or []
        if not query_id or not query_text:
            raise SystemExit(f"Query de evaluacion invalida en {eval_path}: {item}")

        examples.append(
            EvaluationExample(
                query_id=query_id,
                query_text=query_text,
                relevant_doc_ids=[
                    canonicalize_relevant_id(external_id) for external_id in relevant_doc_ids
                ],
                category=item.get("category"),
                difficulty=item.get("difficulty"),
                metadata=item.get("metadata", {}),
            )
        )

    return examples
