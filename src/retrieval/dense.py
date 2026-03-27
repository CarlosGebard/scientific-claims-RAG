from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from src.config import (
    DEFAULT_COLLECTION,
    DEFAULT_EMBEDDER_MODEL,
    DEFAULT_QDRANT_URL,
)
from src.indexing.embedder import build_bge_m3_embedder, check_transformers_compatibility
from src.retrieval.sparse import canonical_paper_id_from_path, compute_result_snippet


@dataclass
class DenseRetriever:
    client: QdrantClient
    collection: str
    qdrant_url: str
    model_name: str
    batch_size: int
    local_files_only: bool
    embedder_backend: str
    transformers_version: str
    _encode_dense: Any

    def search(self, query: str, top_k: int) -> dict[str, Any]:
        query_text = query.strip()
        if not query_text:
            raise SystemExit("La consulta dense no puede estar vacia.")

        query_vector = as_vector_list(self._encode_dense([query_text])[0])
        try:
            points = self.client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:
            raise SystemExit(
                "No se pudo consultar Qdrant para dense retrieval. "
                f"Collection={self.collection}, url={self.qdrant_url}. "
                f"Error original: {exc.__class__.__name__}: {exc}"
            ) from exc

        results: list[dict[str, Any]] = []
        for rank, point in enumerate(points, start=1):
            payload = normalize_point_payload(point.payload or {})
            results.append(
                {
                    "rank": rank,
                    "score": round(float(point.score), 6),
                    "external_id": payload["external_id"],
                    "unit_type": "claim",
                    "paper_id": payload["paper_id"],
                    "source_path": payload["source_path"],
                    "source_locator": payload["source_locator"],
                    "snippet": compute_result_snippet(payload["claim_text"]),
                    "claim_text": payload["claim_text"],
                    "support_section": payload.get("support_section"),
                    "evidence_span": payload.get("evidence_span"),
                    "metadata": payload.get("metadata", {}),
                }
            )

        return {
            "query": query_text,
            "top_k": top_k,
            "result_count": len(results),
            "backend": "qdrant-dense",
            "collection": self.collection,
            "model_name": self.model_name,
            "results": results,
        }

    def get_indexed_ids(self) -> set[str]:
        indexed_ids: set[str] = set()
        offset = None

        while True:
            try:
                points, offset = self.client.scroll(
                    collection_name=self.collection,
                    with_payload=True,
                    with_vectors=False,
                    limit=256,
                    offset=offset,
                )
            except Exception as exc:
                raise SystemExit(
                    "No se pudo enumerar la coleccion dense en Qdrant para evaluacion. "
                    f"Collection={self.collection}, url={self.qdrant_url}. "
                    f"Error original: {exc.__class__.__name__}: {exc}"
                ) from exc

            for point in points:
                payload = normalize_point_payload(point.payload or {})
                indexed_ids.add(payload["external_id"])

            if offset is None:
                break

        return indexed_ids


def payload_external_id(payload: dict[str, Any]) -> str:
    external_id = payload.get("external_id")
    if external_id:
        return external_id

    source_file = payload.get("source_file")
    claim_index = payload.get("claim_index")
    if source_file is None or claim_index is None:
        raise SystemExit(
            "El payload dense en Qdrant no contiene `external_id` ni informacion suficiente "
            "para reconstruirlo. Reindexa la coleccion dense con la CLI actual."
        )

    paper_id = canonical_paper_id_from_path(Path(source_file))
    return f"claim::{paper_id}::{claim_index}"


def as_vector_list(vector: Any) -> list[float]:
    if hasattr(vector, "tolist"):
        return vector.tolist()
    return list(vector)


def normalize_point_payload(payload: dict[str, Any]) -> dict[str, Any]:
    source_file = payload.get("source_file", "")
    claim_index = payload.get("claim_index")
    paper_id = payload.get("paper_id") or canonical_paper_id_from_path(Path(source_file))
    source_path = payload.get("source_path") or source_file
    source_locator = payload.get("source_locator") or f"{source_file}#{claim_index}"

    return {
        "external_id": payload_external_id(payload),
        "paper_id": paper_id,
        "source_file": source_file,
        "source_path": source_path,
        "source_locator": source_locator,
        "claim_index": claim_index,
        "claim_text": payload.get("claim_text", ""),
        "support_section": payload.get("support_section"),
        "evidence_span": payload.get("evidence_span"),
        "metadata": payload.get("metadata", {}),
    }


def build_dense_retriever(
    *,
    collection: str = DEFAULT_COLLECTION,
    qdrant_url: str = DEFAULT_QDRANT_URL,
    model_name: str = DEFAULT_EMBEDDER_MODEL,
    batch_size: int,
    local_files_only: bool,
) -> DenseRetriever:
    transformers_version = check_transformers_compatibility()
    embedder = build_bge_m3_embedder(model_name, batch_size, local_files_only)

    return DenseRetriever(
        client=QdrantClient(url=qdrant_url),
        collection=collection,
        qdrant_url=qdrant_url,
        model_name=model_name,
        batch_size=batch_size,
        local_files_only=local_files_only,
        embedder_backend=embedder.name,
        transformers_version=transformers_version,
        _encode_dense=embedder.encode_dense,
    )


def print_search_results(search_payload: dict[str, Any]) -> None:
    print(f"Query: {search_payload['query']}")
    print(f"Backend: {search_payload['backend']}")
    print(f"Collection: {search_payload['collection']}")
    print(f"Model: {search_payload['model_name']}")
    print("")

    if not search_payload["results"]:
        print("No hubo coincidencias para la consulta.")
        return

    for result in search_payload["results"]:
        print(f"[{result['rank']}] {result['external_id']} (score={result['score']})")
        print(f"  source: {result['source_locator']}")
        if result["support_section"]:
            print(f"  support_section: {result['support_section']}")
        print(f"  claim_text: {result['snippet']}")
        if result["evidence_span"]:
            print(
                "  evidence_span: "
                f"{compute_result_snippet(result['evidence_span'], max_chars=180)}"
            )
        print("")
