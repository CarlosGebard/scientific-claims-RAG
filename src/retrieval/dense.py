from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from src.config import DEFAULT_COLLECTION, DEFAULT_QDRANT_URL, AppConfig, load_app_config
from src.retrieval.query_provider import QueryProvider, build_query_provider
from src.retrieval.sparse import canonical_paper_id_from_path, compute_result_snippet


@dataclass
class DenseRetriever:
    client: QdrantClient
    collection: str
    qdrant_url: str
    query_provider: QueryProvider

    @property
    def model_name(self) -> str:
        return self.query_provider.name

    def search(self, query: str, top_k: int, query_id: str | None = None) -> dict[str, Any]:
        query_text = query.strip()
        if not query_text:
            raise SystemExit("La consulta dense no puede estar vacia.")

        query_vector = self.query_provider.embed_query(query_text, query_id=query_id)
        try:
            points = self._search_points(query_vector, top_k)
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
            "query_provider": self.query_provider.name,
            "results": results,
        }

    def _search_points(self, query_vector: list[float], top_k: int) -> list[Any]:
        if hasattr(self.client, "search"):
            return self.client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                limit=top_k,
                with_payload=True,
                with_vectors=False,
            )

        response = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        return response.points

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
        return str(external_id)

    source_file = payload.get("source_file")
    claim_index = payload.get("claim_index")
    if source_file is None or claim_index is None:
        raise SystemExit(
            "El payload dense en Qdrant no contiene `external_id` ni informacion suficiente "
            "para reconstruirlo. Reindexa la coleccion dense desde Parquet."
        )

    paper_id = canonical_paper_id_from_path(Path(str(source_file)))
    return f"claim::{paper_id}::{claim_index}"


def normalize_point_payload(payload: dict[str, Any]) -> dict[str, Any]:
    source_file = str(payload.get("source_file", ""))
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
        "claim_text": payload.get("claim_text") or payload.get("text", ""),
        "support_section": payload.get("support_section"),
        "evidence_span": payload.get("evidence_span"),
        "metadata": payload.get("metadata", {}),
    }


def build_dense_retriever(
    *,
    collection: str = DEFAULT_COLLECTION,
    qdrant_url: str = DEFAULT_QDRANT_URL,
    query_provider: QueryProvider | None = None,
    config: AppConfig | None = None,
) -> DenseRetriever:
    app_config = config or load_app_config()
    return DenseRetriever(
        client=QdrantClient(url=qdrant_url),
        collection=collection,
        qdrant_url=qdrant_url,
        query_provider=query_provider or build_query_provider(app_config),
    )


def print_search_results(search_payload: dict[str, Any]) -> None:
    print(f"Query: {search_payload['query']}")
    print(f"Backend: {search_payload['backend']}")
    print(f"Collection: {search_payload['collection']}")
    print(f"Query provider: {search_payload['query_provider']}")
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
