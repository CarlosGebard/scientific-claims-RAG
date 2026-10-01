from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient, models

from src.indexing.canonical_evidence import EmbeddingClient


ALLOWED_FILTER_FIELDS = {"organism", "evidence_type", "assertion_type"}


class CanonicalEvidenceRetriever:
    def __init__(
        self,
        *,
        qdrant_url: str,
        collection: str,
        embedding_client: EmbeddingClient,
    ) -> None:
        self.client = QdrantClient(url=qdrant_url)
        self.qdrant_url = qdrant_url
        self.collection = collection
        self.embedding_client = embedding_client

    def search(
        self,
        query: str,
        top_k: int,
        filters: dict[str, list[str]] | None = None,
    ) -> dict[str, Any]:
        query_text = query.strip()
        if not query_text:
            raise SystemExit("La consulta de evidencia no puede estar vacia.")
        if top_k <= 0:
            raise SystemExit("top_k debe ser mayor que cero.")
        vector = self.embedding_client.embed([query_text])[0]
        query_filter = build_qdrant_filter(filters)
        try:
            if hasattr(self.client, "search"):
                points = self.client.search(
                    collection_name=self.collection,
                    query_vector=vector,
                    limit=top_k,
                    with_payload=True,
                    with_vectors=False,
                    query_filter=query_filter,
                )
            else:
                points = self.client.query_points(
                    collection_name=self.collection,
                    query=vector,
                    limit=top_k,
                    with_payload=True,
                    with_vectors=False,
                    query_filter=query_filter,
                ).points
        except Exception as exc:
            raise SystemExit(
                "No se pudo consultar Qdrant para CanonicalEvidence. "
                f"Collection={self.collection}, url={self.qdrant_url}. "
                f"Error original: {exc.__class__.__name__}: {exc}"
            ) from exc

        results = []
        for rank, point in enumerate(points, start=1):
            payload = point.payload or {}
            results.append(
                {
                    "rank": rank,
                    "score": round(float(point.score), 6),
                    "external_id": payload.get("external_id"),
                    "unit_type": "canonical_evidence",
                    "paper_id": payload.get("paper_id"),
                    "paper_title": payload.get("paper_title"),
                    "paper_year": payload.get("paper_year"),
                    "paper_doi": payload.get("paper_doi"),
                    "evidence_type": payload.get("evidence_type"),
                    "evidence_text": payload.get("evidence_text", ""),
                    "population": payload.get("population"),
                    "intervention_or_exposure": payload.get("intervention_or_exposure"),
                    "comparator": payload.get("comparator"),
                    "outcomes": payload.get("outcomes"),
                    "duration": payload.get("duration"),
                    "timepoint": payload.get("timepoint"),
                    "source_block_ids": payload.get("source_block_ids", []),
                    "observations": payload.get("observations"),
                    "quantitative_data": payload.get("quantitative_data"),
                    "metadata": {
                        key: value
                        for key, value in payload.items()
                        if key
                        not in {
                            "external_id",
                            "unit_type",
                            "paper_id",
                            "evidence_type",
                            "evidence_text",
                            "population",
                            "intervention_or_exposure",
                            "comparator",
                            "outcomes",
                            "duration",
                            "timepoint",
                            "source_block_ids",
                            "observations",
                            "quantitative_data",
                        }
                    },
                }
            )
        return {
            "query": query_text,
            "top_k": top_k,
            "result_count": len(results),
            "backend": "qdrant-dense",
            "collection": self.collection,
            "unit_type": "canonical_evidence",
            "filters": filters or {},
            "results": results,
        }

    def collection_stats(self) -> dict[str, int | str]:
        paper_ids: set[str] = set()
        offset = None
        try:
            evidence_count = self.client.count(
                collection_name=self.collection,
                exact=True,
            ).count
            while True:
                points, offset = self.client.scroll(
                    collection_name=self.collection,
                    with_payload=["paper_id"],
                    with_vectors=False,
                    limit=256,
                    offset=offset,
                )
                for point in points:
                    paper_id = (point.payload or {}).get("paper_id")
                    if isinstance(paper_id, str) and paper_id:
                        paper_ids.add(paper_id)
                if offset is None:
                    break
        except Exception as exc:
            raise SystemExit(
                "No se pudieron calcular las estadisticas de CanonicalEvidence. "
                f"Collection={self.collection}, url={self.qdrant_url}. "
                f"Error original: {exc.__class__.__name__}: {exc}"
            ) from exc
        return {
            "collection": self.collection,
            "evidence_count": int(evidence_count),
            "paper_count": len(paper_ids),
        }


def build_qdrant_filter(filters: dict[str, list[str]] | None) -> models.Filter | None:
    if not filters:
        return None
    unknown = set(filters) - ALLOWED_FILTER_FIELDS
    if unknown:
        raise ValueError(f"Filtros no soportados: {', '.join(sorted(unknown))}")

    conditions = []
    for field, values in filters.items():
        if not isinstance(values, list) or not values or not all(
            isinstance(value, str) and value.strip() for value in values
        ):
            raise ValueError(f"El filtro `{field}` debe ser una lista no vacia de strings.")
        conditions.append(
            models.FieldCondition(
                key=field,
                match=models.MatchAny(any=[value.strip() for value in values]),
            )
        )
    return models.Filter(must=conditions)
