from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq


@dataclass(frozen=True)
class PaperCitation:
    paper_id: str
    title: str
    year: int | None = None
    doi: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {"paper_id": self.paper_id, "title": self.title, "year": self.year, "doi": self.doi}


def build_paper_citations(*, canonical_evidence_path: Path, paper_links_path: Path, paper_metadata_path: Path) -> dict[str, PaperCitation]:
    paper_ids = {str(value) for value in pq.read_table(canonical_evidence_path, columns=["paper_id"]).column("paper_id").to_pylist() if value}
    links = {str(item["paper_id"]): str(item["metadata_id"]) for item in _jsonl(paper_links_path) if item.get("paper_id") and item.get("metadata_id")}
    metadata = {str(item["metadata_id"]): item.get("source_metadata") for item in _jsonl(paper_metadata_path) if item.get("metadata_id")}
    citations: dict[str, PaperCitation] = {}
    missing: list[str] = []
    for paper_id in sorted(paper_ids):
        source = metadata.get(links.get(paper_id, ""))
        title = str(source.get("title") or "").strip() if isinstance(source, dict) else ""
        if not title:
            missing.append(paper_id)
            continue
        citations[paper_id] = PaperCitation(paper_id, title, source.get("year") if isinstance(source.get("year"), int) else None, str(source.get("doi") or "").strip() or None)
    if missing:
        raise ValueError(f"No se pudo resolver una cita con titulo para {len(missing)} papers: {', '.join(missing[:5])}")
    return citations


def write_paper_citations(citations: dict[str, PaperCitation], output_path: Path) -> dict[str, object]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(citation.as_dict(), ensure_ascii=False, sort_keys=True) + "\n" for citation in sorted(citations.values(), key=lambda item: item.paper_id)), encoding="utf-8")
    return {"output": str(output_path), "paper_count": len(citations)}


def load_paper_citations(path: Path) -> dict[str, PaperCitation]:
    citations: dict[str, PaperCitation] = {}
    for item in _jsonl(path):
        paper_id, title = str(item.get("paper_id") or "").strip(), str(item.get("title") or "").strip()
        if not paper_id or not title or paper_id in citations:
            raise ValueError(f"Manifiesto de citas invalido: {path}")
        citations[paper_id] = PaperCitation(paper_id, title, item.get("year") if isinstance(item.get("year"), int) else None, str(item.get("doi") or "").strip() or None)
    return citations


def _jsonl(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"No existe el archivo de citas: {path}")
    return [item for line in path.read_text(encoding="utf-8").splitlines() if line.strip() for item in [json.loads(line)] if isinstance(item, dict)]
