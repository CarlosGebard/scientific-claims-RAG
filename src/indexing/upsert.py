from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from src.config import (
    DEFAULT_CLAIMS_PARQUET_PATH,
    DEFAULT_COLLECTION,
    DEFAULT_QDRANT_URL,
    ParquetContractConfig,
)
from src.indexing.parquet_contract import iter_embedded_records


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int,
    recreate: bool,
    vector_distance: str = "cosine",
) -> None:
    distance = _qdrant_distance(vector_distance)
    if recreate:
        client.recreate_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=distance),
        )
        return

    collections = {item.name for item in client.get_collections().collections}
    if collection_name not in collections:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=vector_size, distance=distance),
        )


def make_point_id(external_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, external_id))


def index_embedded_claims_to_qdrant(
    *,
    parquet_path: Path = DEFAULT_CLAIMS_PARQUET_PATH,
    collection: str = DEFAULT_COLLECTION,
    qdrant_url: str = DEFAULT_QDRANT_URL,
    contract: ParquetContractConfig | None = None,
    batch_size: int = 256,
    limit: int | None = None,
    recreate: bool = False,
    vector_distance: str = "cosine",
) -> dict[str, Any]:
    parquet_contract = contract or ParquetContractConfig()
    client = QdrantClient(url=qdrant_url)
    vector_size: int | None = None
    inserted_points = 0

    for records in iter_embedded_records(
        parquet_path=parquet_path,
        contract=parquet_contract,
        limit=limit,
        batch_size=batch_size,
    ):
        if vector_size is None:
            vector_size = len(records[0].embedding)
            ensure_collection(
                client=client,
                collection_name=collection,
                vector_size=vector_size,
                recreate=recreate,
                vector_distance=vector_distance,
            )

        points = []
        for record in records:
            if len(record.embedding) != vector_size:
                raise SystemExit(
                    "El Parquet contiene embeddings con dimensiones inconsistentes. "
                    f"external_id={record.external_id}, expected={vector_size}, "
                    f"actual={len(record.embedding)}"
                )
            points.append(
                models.PointStruct(
                    id=make_point_id(record.external_id),
                    vector=record.embedding,
                    payload=build_claim_payload(record.external_id, record.text, record.metadata),
                )
            )

        client.upsert(collection_name=collection, points=points)
        inserted_points += len(points)

    if vector_size is None:
        raise SystemExit(f"No se encontraron registros embebidos en {parquet_path}")

    count = client.count(collection_name=collection, exact=True).count
    return {
        "collection": collection,
        "inserted_points": inserted_points,
        "collection_count": count,
        "vector_size": vector_size,
        "qdrant_url": qdrant_url,
        "source": "parquet",
        "parquet_path": str(parquet_path),
        "vector_distance": vector_distance,
    }


def build_claim_payload(
    external_id: str,
    text: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    payload = dict(metadata)
    payload.setdefault("external_id", external_id)
    payload.setdefault("claim_text", text)
    payload.setdefault("source_path", payload.get("source_file", ""))
    payload.setdefault("source_locator", external_id)
    payload.setdefault("paper_id", _paper_id_from_external_id(external_id, payload))
    return payload


def _paper_id_from_external_id(external_id: str, payload: dict[str, Any]) -> str:
    if payload.get("paper_id"):
        return str(payload["paper_id"])
    parts = external_id.split("::")
    if len(parts) >= 3 and parts[0] == "claim":
        return parts[1]
    return str(payload.get("doc_id") or external_id)


def _qdrant_distance(value: str) -> models.Distance:
    normalized = value.lower()
    if normalized == "cosine":
        return models.Distance.COSINE
    if normalized == "dot":
        return models.Distance.DOT
    if normalized in {"euclid", "euclidean", "l2"}:
        return models.Distance.EUCLID
    raise SystemExit(f"Distancia Qdrant no soportada: {value}")
