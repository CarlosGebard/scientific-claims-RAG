from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path
from typing import Iterable

from src.eval.beir_generation.models import ClaimRecord


class BeirDatasetWriter:
    def __init__(self, output_dir: Path, split: str, overwrite: bool) -> None:
        self.output_dir = output_dir
        self.split = split
        if output_dir.exists() and overwrite:
            shutil.rmtree(output_dir)
        if output_dir.exists() and any(output_dir.iterdir()):
            raise SystemExit(
                f"El directorio de salida ya existe y no esta vacio: {output_dir}. "
                "Usa --overwrite para regenerarlo."
            )
        (output_dir / "qrels").mkdir(parents=True, exist_ok=True)
        self.corpus_path = output_dir / "corpus.jsonl"
        self.queries_path = output_dir / "queries.jsonl"
        self.qrels_path = output_dir / "qrels" / f"{split}.tsv"
        self.manifest_path = output_dir / "manifest.json"
        self.status_path = output_dir / "generation_status.json"

    def write_corpus(self, claims: Iterable[ClaimRecord]) -> int:
        count = 0
        with self.corpus_path.open("w", encoding="utf-8") as handle:
            for claim in claims:
                handle.write(
                    json.dumps(
                        {"_id": claim.id, "title": "", "text": claim.text, "metadata": {}},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                count += 1
        return count

    def open_hot_writers(self):
        queries_handle = self.queries_path.open("w", encoding="utf-8")
        qrels_handle = self.qrels_path.open("w", encoding="utf-8", newline="")
        qrels_writer = csv.writer(qrels_handle, delimiter="\t")
        qrels_writer.writerow(["query-id", "corpus-id", "score"])
        qrels_handle.flush()
        return queries_handle, qrels_handle, qrels_writer

    @staticmethod
    def write_query(handle, query_id: str, text: str) -> None:
        handle.write(json.dumps({"_id": query_id, "text": text}, ensure_ascii=False) + "\n")
        handle.flush()

    @staticmethod
    def write_qrel(writer, handle, query_id: str, corpus_id: str) -> None:
        writer.writerow([query_id, corpus_id, 1])
        handle.flush()

    def write_manifest(self, payload: dict) -> None:
        self.manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def write_status(self, payload: dict) -> None:
        self.status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
