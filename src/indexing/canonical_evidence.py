from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

import httpx
from qdrant_client import QdrantClient, models
from src.indexing.paper_citations import PaperCitation


REQUIRED_COLUMNS = {
    "canonical_evidence_id",
    "paper_id",
    "evidence_text",
    "evidence_type",
    "source_block_ids",
    "payload",
}


class EmbeddingClient(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class CanonicalEvidenceRecord:
    external_id: str
    paper_id: str
    evidence_text: str
    evidence_type: str
    source_block_ids: list[str]
    payload: dict[str, Any]
    metadata: dict[str, Any]


def iter_canonical_evidence_records(
    parquet_path: Path,
    batch_size: int,
) -> Iterable[list[CanonicalEvidenceRecord]]:
    try:
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit("pyarrow es requerido para leer CanonicalEvidence Parquet.") from exc

    if not parquet_path.exists():
        raise SystemExit(f"No existe el archivo Parquet: {parquet_path}")
    parquet_file = pq.ParquetFile(parquet_path)
    columns = set(parquet_file.schema_arrow.names)
    missing = sorted(REQUIRED_COLUMNS - columns)
    if missing:
        raise SystemExit(
            "El Parquet CanonicalEvidence no cumple el contrato. "
            f"Columnas faltantes: {', '.join(missing)}."
        )

    for batch in parquet_file.iter_batches(batch_size=batch_size):
        records = [parse_canonical_evidence_row(row) for row in batch.to_pylist()]
        if records:
            yield records


def parse_canonical_evidence_row(row: dict[str, Any]) -> CanonicalEvidenceRecord:
    external_id = require_text(row, "canonical_evidence_id")
    paper_id = require_text(row, "paper_id")
    evidence_text = require_text(row, "evidence_text")
    evidence_type = require_text(row, "evidence_type")
    source_block_ids = parse_json_list(row.get("source_block_ids"), "source_block_ids", external_id)
    payload = parse_json_object(row.get("payload"), "payload", external_id)

    metadata = {
        "canonical_evidence_id": external_id,
        "paper_id": paper_id,
        "evidence_type": evidence_type,
        "evidence_role_in_paper": row.get("evidence_role_in_paper"),
        "assertion_type": row.get("assertion_type"),
        "organism": row.get("organism"),
        "effect_direction": row.get("effect_direction"),
        "experiment_map_id": row.get("experiment_map_id"),
        "experiment_scope_id": row.get("experiment_scope_id"),
        "study_id": row.get("study_id"),
        "source_block_ids": source_block_ids,
        "observations": parse_optional_json(row.get("observations"), "observations", external_id),
        "quantitative_data": parse_optional_json(
            row.get("quantitative_data"), "quantitative_data", external_id
        ),
        "population": payload.get("population"),
        "intervention_or_exposure": payload.get("intervention_or_exposure")
        or payload.get("raw_exposure"),
        "comparator": payload.get("comparator"),
        "outcomes": payload.get("outcomes") or payload.get("raw_outcomes"),
        "duration": payload.get("duration"),
        "timepoint": payload.get("timepoint"),
    }
    return CanonicalEvidenceRecord(
        external_id=external_id,
        paper_id=paper_id,
        evidence_text=evidence_text,
        evidence_type=evidence_type,
        source_block_ids=source_block_ids,
        payload=payload,
        metadata={key: value for key, value in metadata.items() if value is not None},
    )


def require_text(row: dict[str, Any], field: str) -> str:
    value = row.get(field)
    if value is None or not str(value).strip():
        raise SystemExit(f"CanonicalEvidence invalida: `{field}` es obligatorio y no puede estar vacio.")
    return str(value).strip()


def parse_json_list(value: Any, field: str, external_id: str) -> list[str]:
    parsed = parse_json(value, field, external_id)
    if not isinstance(parsed, list) or not all(isinstance(item, str) and item for item in parsed):
        raise SystemExit(
            f"CanonicalEvidence invalida: `{field}` debe ser una lista JSON de strings. "
            f"canonical_evidence_id={external_id}"
        )
    return parsed


def parse_json_object(value: Any, field: str, external_id: str) -> dict[str, Any]:
    parsed = parse_json(value, field, external_id)
    if not isinstance(parsed, dict):
        raise SystemExit(
            f"CanonicalEvidence invalida: `{field}` debe ser un objeto JSON. "
            f"canonical_evidence_id={external_id}"
        )
    return parsed


def parse_optional_json(value: Any, field: str, external_id: str) -> Any:
    if value in (None, ""):
        return None
    return parse_json(value, field, external_id)


def parse_json(value: Any, field: str, external_id: str) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"CanonicalEvidence invalida: `{field}` no es JSON valido. "
            f"canonical_evidence_id={external_id}"
        ) from exc


@dataclass(frozen=True)
class HuggingFaceEmbeddingClient:
    endpoint_url: str
    token_env_var: str
    timeout_seconds: float

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.endpoint_url:
            raise SystemExit(
                "Falta evidence.embedding_endpoint_url. Configura la URL del endpoint BGE-M3."
            )
        token = os.environ.get(self.token_env_var)
        if not token:
            raise SystemExit(
                "Falta la credencial del endpoint de embeddings. "
                f"Define la variable de entorno {self.token_env_var}."
            )
        try:
            response = httpx.post(
                self.endpoint_url,
                json={"inputs": texts},
                headers={"Authorization": f"Bearer {token}"},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except Exception as exc:
            raise SystemExit(
                "No se pudo obtener embeddings desde el endpoint configurado. "
                f"Error original: {exc.__class__.__name__}: {exc}"
            ) from exc

        vectors = extract_vectors(response.json())
        if len(vectors) != len(texts):
            raise SystemExit(
                "El endpoint devolvio una cantidad de embeddings distinta a las entradas. "
                f"esperados={len(texts)}, recibidos={len(vectors)}"
            )
        return vectors


@dataclass(frozen=True)
class HuggingFaceInferenceEmbeddingClient:
    token_env_var: str
    model_name: str
    provider: str = "auto"
    timeout_seconds: float = 60.0

    def embed(self, texts: list[str]) -> list[list[float]]:
        token = os.environ.get(self.token_env_var)
        if not token:
            raise SystemExit(
                "Falta la credencial de Hugging Face. "
                f"Define la variable de entorno {self.token_env_var}."
            )
        try:
            from huggingface_hub import InferenceClient

            client = InferenceClient(
                provider=self.provider,
                api_key=token,
                timeout=self.timeout_seconds,
            )
            vectors = client.feature_extraction(
                texts,
                model=self.model_name,
                normalize=True,
            )
            return [[float(value) for value in vector] for vector in vectors.tolist()]
        except SystemExit:
            raise
        except Exception as exc:
            raise SystemExit(
                "No se pudo obtener embeddings desde Hugging Face Inference Providers. "
                f"Error original: {exc.__class__.__name__}: {exc}"
            ) from exc


def extract_vectors(response: Any) -> list[list[float]]:
    candidate = response
    if isinstance(response, dict):
        candidate = response.get("embeddings") or response.get("data")
        if isinstance(candidate, dict):
            candidate = candidate.get("embeddings")
    if not isinstance(candidate, list):
        raise SystemExit("El endpoint no devolvio una lista de embeddings reconocible.")
    if candidate and isinstance(candidate[0], dict):
        candidate = [item.get("embedding") for item in candidate]
    if not all(isinstance(vector, list) and vector for vector in candidate):
        raise SystemExit("El endpoint devolvio un embedding vacio o con formato invalido.")
    try:
        return [[float(value) for value in vector] for vector in candidate]
    except (TypeError, ValueError) as exc:
        raise SystemExit("El endpoint devolvio embeddings no numericos.") from exc


def point_id(external_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, external_id))


def collection_exists(client: QdrantClient, collection: str) -> bool:
    return collection in {item.name for item in client.get_collections().collections}


def ensure_evidence_collection(
    client: QdrantClient,
    collection: str,
    vector_size: int,
    vector_distance: str,
    recreate: bool,
) -> None:
    distance = {"cosine": models.Distance.COSINE, "dot": models.Distance.DOT}.get(
        vector_distance.lower()
    )
    if distance is None:
        raise SystemExit("CanonicalEvidence soporta distancia `cosine` o `dot`.")
    if recreate:
        client.recreate_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=vector_size, distance=distance),
        )
        return
    if not collection_exists(client, collection):
        client.create_collection(
            collection_name=collection,
            vectors_config=models.VectorParams(size=vector_size, distance=distance),
        )
        return
    existing = client.get_collection(collection).config.params.vectors
    existing_size = getattr(existing, "size", None)
    if existing_size != vector_size:
        raise SystemExit(
            "La dimension del endpoint no coincide con la coleccion existente. "
            f"collection={collection}, expected={existing_size}, actual={vector_size}"
        )


def existing_point_ids(client: QdrantClient, collection: str, ids: list[str]) -> set[str]:
    if not collection_exists(client, collection):
        return set()
    points = client.retrieve(collection_name=collection, ids=ids, with_payload=False, with_vectors=False)
    return {str(point.id) for point in points}


def point_payload(record: CanonicalEvidenceRecord, model_name: str, citation: PaperCitation) -> dict[str, Any]:
    return {
        **record.metadata,
        "external_id": record.external_id,
        "unit_type": "canonical_evidence",
        "evidence_text": record.evidence_text,
        "embedding_model_name": model_name,
        "paper_title": citation.title,
        "paper_year": citation.year,
        "paper_doi": citation.doi,
    }


def refresh_canonical_evidence_payloads(
    *,
    parquet_path: Path,
    collection: str,
    qdrant_url: str,
    batch_size: int,
    model_name: str,
    citations: dict[str, PaperCitation],
) -> dict[str, Any]:
    client = QdrantClient(url=qdrant_url)
    if not collection_exists(client, collection):
        raise SystemExit(f"No existe la coleccion CanonicalEvidence: {collection}")

    updated = missing = processed = 0
    for records in iter_canonical_evidence_records(parquet_path, batch_size):
        processed += len(records)
        ids = [point_id(record.external_id) for record in records]
        known = existing_point_ids(client, collection, ids)
        for record, identifier in zip(records, ids):
            if identifier not in known:
                missing += 1
                continue
            client.set_payload(
                collection_name=collection,
                payload=point_payload(record, model_name, _citation_for(record, citations)),
                points=[identifier],
                wait=True,
            )
            updated += 1
    return {
        "collection": collection,
        "source_parquet": str(parquet_path),
        "processed": processed,
        "updated": updated,
        "missing": missing,
    }


def index_canonical_evidence_to_qdrant(
    *,
    parquet_path: Path,
    collection: str,
    qdrant_url: str,
    embedding_client: EmbeddingClient,
    batch_size: int,
    vector_distance: str,
    model_name: str,
    expected_dimension: int,
    recreate: bool = False,
    citations: dict[str, PaperCitation] | None = None,
) -> dict[str, Any]:
    client = QdrantClient(url=qdrant_url)
    inserted = skipped_existing = processed = 0
    collection_initialized = False

    for records in iter_canonical_evidence_records(parquet_path, batch_size):
        processed += len(records)
        ids = [point_id(record.external_id) for record in records]
        known = set() if recreate and not collection_initialized else existing_point_ids(client, collection, ids)
        new_records = [record for record, identifier in zip(records, ids) if identifier not in known]
        skipped_existing += len(records) - len(new_records)
        if not new_records:
            continue

        vectors = embedding_client.embed([record.evidence_text for record in new_records])
        dimension = len(vectors[0])
        if dimension != expected_dimension:
            raise SystemExit(
                "La dimension del embedding no coincide con la configurada. "
                f"expected={expected_dimension}, actual={dimension}"
            )
        if any(len(vector) != dimension for vector in vectors):
            raise SystemExit("El endpoint devolvio embeddings de dimensiones inconsistentes.")
        ensure_evidence_collection(
            client, collection, dimension, vector_distance, recreate and not collection_initialized
        )
        collection_initialized = True
        points = [
            models.PointStruct(
                id=point_id(record.external_id),
                vector=vector,
                payload=point_payload(record, model_name, _citation_for(record, citations or {})),
            )
            for record, vector in zip(new_records, vectors)
        ]
        client.upsert(collection_name=collection, points=points, wait=True)
        inserted += len(points)

    if not collection_initialized and not collection_exists(client, collection):
        raise SystemExit("No se encontraron registros nuevos para crear la coleccion.")
    count = client.count(collection_name=collection, exact=True).count
    return {
        "collection": collection,
        "source_parquet": str(parquet_path),
        "processed": processed,
        "inserted": inserted,
        "skipped_existing": skipped_existing,
        "collection_count": count,
        "qdrant_url": qdrant_url,
        "model_name": model_name,
        "unit_type": "canonical_evidence",
    }


def _citation_for(record: CanonicalEvidenceRecord, citations: dict[str, PaperCitation]) -> PaperCitation:
    citation = citations.get(record.paper_id)
    if citation is None:
        raise SystemExit(f"Falta una cita para paper_id={record.paper_id}")
    return citation
