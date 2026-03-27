from __future__ import annotations

import csv
import json
from pathlib import Path

from src.retrieval.sparse import canonical_paper_id_from_path, select_preferred_paths


def export_claims_csv(data_dir: Path, output_path: Path) -> dict[str, int | str]:
    claims_dir = data_dir / "claims"
    claim_paths = select_preferred_paths(sorted(claims_dir.glob("*.claims.json")))

    rows: list[dict[str, str]] = []
    for json_path in claim_paths:
        doi = canonical_paper_id_from_path(json_path)
        items = json.loads(json_path.read_text(encoding="utf-8"))
        for item in items:
            claim_text = item.get("claim_text")
            if not claim_text:
                continue
            rows.append({"doi": doi, "claim_text": claim_text})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["doi", "claim_text"])
        writer.writeheader()
        writer.writerows(rows)

    return {
        "output_path": str(output_path),
        "rows_written": len(rows),
        "papers_processed": len(claim_paths),
    }
