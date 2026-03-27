from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from src.config import DEFAULT_COLLECTION, DEFAULT_QDRANT_URL
from src.indexing.embedder import build_bge_m3_embedder, check_transformers_compatibility
from src.retrieval.sparse import canonical_paper_id_from_path


@dataclass
class ClaimRecord:
    source_file: str
    paper_id: str
    claim_index: int
    claim_text: str
    payload: dict[str, Any]


def load_claim_records(claims_dir: Path, limit: int | None) -> list[ClaimRecord]:
    records: list[ClaimRecord] = []
    for json_path in sorted(claims_dir.glob("*.claims.json")):
        paper_id = canonical_paper_id_from_path(json_path)
        items = json.loads(json_path.read_text(encoding="utf-8"))
        for claim_index, item in enumerate(items):
            claim_text = item.get("claim_text")
            if not claim_text:
                continue
            source_locator = f"{json_path.name}#{claim_index}"
            external_id = f"claim::{paper_id}::{claim_index}"
            records.append(
                ClaimRecord(
                    source_file=json_path.name,
                    paper_id=paper_id,
                    claim_index=claim_index,
                    claim_text=claim_text,
                    payload={
                        "external_id": external_id,
                        "paper_id": paper_id,
                        "source_file": json_path.name,
                        "source_path": str(json_path),
                        "source_locator": source_locator,
                        "claim_index": claim_index,
                        "claim_text": claim_text,
                        "support_section": item.get("support_section"),
                        "evidence_span": item.get("evidence_span"),
                        "metadata": {
                            k: v
                            for k, v in item.items()
                            if k not in {"claim_text", "support_section", "evidence_span"}
                        },
                    },
                )
            )
            if limit is not None and len(records) >= limit:
                return records
    return records


def ensure_collection(
    client: QdrantClient, collection_name: str, vector_size: int, recreate: bool
) -> None:
    if recreate:
        client.recreate_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )
        return

    collections = {item.name for item in client.get_collections().collections}
    if collection_name not in collections:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )


def make_point_id(source_file: str, claim_index: int) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_file}#{claim_index}"))


def index_claims_to_qdrant(
    *,
    claims_dir: Path,
    collection: str = DEFAULT_COLLECTION,
    qdrant_url: str = DEFAULT_QDRANT_URL,
    model_name: str,
    batch_size: int,
    limit: int | None,
    recreate: bool,
    local_files_only: bool,
) -> dict[str, Any]:
    records = load_claim_records(claims_dir, limit)
    if not records:
        raise SystemExit(f"No se encontraron claims con claim_text en {claims_dir}")

    transformers_version = check_transformers_compatibility()
    embedder = build_bge_m3_embedder(model_name, batch_size, local_files_only)
    texts = [record.claim_text for record in records]
    embeddings = embedder.encode_dense(texts)

    vector_size = len(embeddings[0])
    client = QdrantClient(url=qdrant_url)
    ensure_collection(client, collection, vector_size, recreate)

    points = [
        models.PointStruct(
            id=make_point_id(record.source_file, record.claim_index),
            vector=embedding.tolist(),
            payload=record.payload,
        )
        for record, embedding in zip(records, embeddings, strict=True)
    ]

    client.upsert(collection_name=collection, points=points)
    count = client.count(collection_name=collection, exact=True).count

    return {
        "collection": collection,
        "inserted_points": len(points),
        "collection_count": count,
        "vector_size": vector_size,
        "qdrant_url": qdrant_url,
        "embedder_backend": embedder.name,
        "transformers_version": transformers_version,
        "model_name": model_name,
        "claims_dir": str(claims_dir),
    }
