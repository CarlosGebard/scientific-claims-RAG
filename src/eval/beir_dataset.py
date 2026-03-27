from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from src.eval.schemas import EvaluationExample, load_evaluation_examples
from src.retrieval.sparse import load_claim_documents


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def export_beir_dataset(
    *,
    data_dir: Path,
    eval_path: Path,
    output_dir: Path,
    split: str = "test",
) -> dict[str, Any]:
    claims = load_claim_documents(data_dir)
    examples = load_evaluation_examples(eval_path)
    claim_ids = {claim.external_id for claim in claims}

    corpus_rows = [
        {
            "_id": claim.external_id,
            "title": claim.support_section or "",
            "text": claim.retrieval_text,
            "metadata": {
                "paper_id": claim.paper_id,
                "claim_index": claim.claim_index,
                "source_path": claim.source_path,
                "source_locator": claim.source_locator,
                "support_section": claim.support_section,
                "evidence_span": claim.evidence_span,
                **claim.metadata,
            },
        }
        for claim in claims
    ]

    query_rows: list[dict[str, str]] = []
    query_metadata_rows: list[dict[str, Any]] = []
    qrels_rows: list[tuple[str, str, int]] = []

    for example in examples:
        relevant_claim_ids = [
            doc_id
            for doc_id in example.relevant_doc_ids
            if doc_id.startswith("claim::") and doc_id in claim_ids
        ]
        if not relevant_claim_ids:
            continue

        query_rows.append({"_id": example.query_id, "text": example.query_text})
        query_metadata_rows.append(
            {
                "_id": example.query_id,
                "category": example.category,
                "difficulty": example.difficulty,
                "metadata": example.metadata,
                "relevant_doc_ids": relevant_claim_ids,
            }
        )
        for doc_id in relevant_claim_ids:
            qrels_rows.append((example.query_id, doc_id, 1))

    corpus_path = output_dir / "corpus.jsonl"
    queries_path = output_dir / "queries.jsonl"
    query_metadata_path = output_dir / "query_metadata.jsonl"
    qrels_path = output_dir / "qrels" / f"{split}.tsv"
    manifest_path = output_dir / "manifest.json"

    write_jsonl(corpus_path, corpus_rows)
    write_jsonl(queries_path, query_rows)
    write_jsonl(query_metadata_path, query_metadata_rows)

    qrels_path.parent.mkdir(parents=True, exist_ok=True)
    with qrels_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["query-id", "corpus-id", "score"])
        writer.writerows(qrels_rows)

    manifest = {
        "dataset_type": "beir-custom-claims",
        "split": split,
        "retrieval_unit": "claim",
        "retrieval_text_field": "claim_text",
        "corpus_size": len(corpus_rows),
        "query_count": len(query_rows),
        "qrels_count": len(qrels_rows),
        "source_eval_path": str(eval_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "output_dir": str(output_dir),
        "split": split,
        "corpus_path": str(corpus_path),
        "queries_path": str(queries_path),
        "qrels_path": str(qrels_path),
        "query_metadata_path": str(query_metadata_path),
        "corpus_size": len(corpus_rows),
        "query_count": len(query_rows),
        "qrels_count": len(qrels_rows),
    }
