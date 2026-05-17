from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import (
    AppConfig,
    DEFAULT_COLLECTION,
    DEFAULT_INDEX_PATH,
    DEFAULT_QDRANT_URL,
    load_app_config,
)
from src.retrieval.dense import build_dense_retriever
from src.retrieval.sparse import compute_result_snippet, get_serialized_claims, load_index, search_index


def rrf_score(rank: int, rank_constant: int) -> float:
    return 1.0 / (rank_constant + rank)


@dataclass
class HybridRetriever:
    index_document: dict[str, Any]
    dense_retriever: Any
    rank_constant: int = 60
    candidate_multiplier: int = 3

    def search(self, query: str, top_k: int) -> dict[str, Any]:
        if top_k <= 0:
            raise SystemExit("top_k debe ser mayor que cero para hybrid retrieval.")

        candidate_k = max(top_k, top_k * self.candidate_multiplier)
        sparse_payload = search_index(
            index_document=self.index_document,
            query=query,
            top_k=candidate_k,
        )
        dense_payload = self.dense_retriever.search(query, candidate_k)
        fused_results = fuse_rankings(
            sparse_payload=sparse_payload,
            dense_payload=dense_payload,
            top_k=top_k,
            rank_constant=self.rank_constant,
        )

        return {
            "query": query,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "result_count": len(fused_results),
            "backend": "hybrid-rrf",
            "fusion": {
                "strategy": "rrf",
                "rank_constant": self.rank_constant,
                "candidate_multiplier": self.candidate_multiplier,
            },
            "dense_backend": dense_payload["backend"],
            "dense_collection": dense_payload["collection"],
            "dense_model_name": dense_payload["model_name"],
            "sparse_query_terms": sparse_payload["query_terms"],
            "results": fused_results,
        }

    def get_indexed_ids(self) -> set[str]:
        sparse_ids = {
            claim["external_id"]
            for claim in get_serialized_claims(self.index_document)
            if claim.get("external_id")
        }
        dense_ids = self.dense_retriever.get_indexed_ids()
        return sparse_ids & dense_ids


def fuse_rankings(
    *,
    sparse_payload: dict[str, Any],
    dense_payload: dict[str, Any],
    top_k: int,
    rank_constant: int,
) -> list[dict[str, Any]]:
    fused: dict[str, dict[str, Any]] = {}

    for result in sparse_payload["results"]:
        external_id = result["external_id"]
        entry = fused.setdefault(
            external_id,
            {
                "external_id": external_id,
                "paper_id": result["paper_id"],
                "source_path": result["source_path"],
                "source_locator": result["source_locator"],
                "claim_text": result["claim_text"],
                "snippet": result["snippet"],
                "metadata": result["metadata"],
                "support_section": result["grounding"]["support_section"],
                "evidence_span": result["grounding"]["evidence_span"],
                "context_matches": result["grounding"]["context_matches"],
                "matched_terms": result["matched_terms"],
                "sparse_score": None,
                "sparse_rank": None,
                "sparse_rrf": 0.0,
                "dense_score": None,
                "dense_rank": None,
                "dense_rrf": 0.0,
            },
        )
        entry["sparse_score"] = result["score"]
        entry["sparse_rank"] = result["rank"]
        entry["sparse_rrf"] = round(rrf_score(result["rank"], rank_constant), 8)

    for result in dense_payload["results"]:
        external_id = result["external_id"]
        entry = fused.setdefault(
            external_id,
            {
                "external_id": external_id,
                "paper_id": result["paper_id"],
                "source_path": result["source_path"],
                "source_locator": result["source_locator"],
                "claim_text": result["claim_text"],
                "snippet": result["snippet"],
                "metadata": result["metadata"],
                "support_section": result.get("support_section"),
                "evidence_span": result.get("evidence_span"),
                "context_matches": [],
                "matched_terms": [],
                "sparse_score": None,
                "sparse_rank": None,
                "sparse_rrf": 0.0,
                "dense_score": None,
                "dense_rank": None,
                "dense_rrf": 0.0,
            },
        )
        entry["dense_score"] = result["score"]
        entry["dense_rank"] = result["rank"]
        entry["dense_rrf"] = round(rrf_score(result["rank"], rank_constant), 8)

    ranked = sorted(
        fused.values(),
        key=lambda item: (
            item["sparse_rrf"] + item["dense_rrf"],
            item["dense_rrf"],
            item["sparse_rrf"],
        ),
        reverse=True,
    )

    results: list[dict[str, Any]] = []
    for rank, item in enumerate(ranked[:top_k], start=1):
        fusion_score = round(item["sparse_rrf"] + item["dense_rrf"], 8)
        results.append(
            {
                "rank": rank,
                "score": fusion_score,
                "external_id": item["external_id"],
                "unit_type": "claim",
                "paper_id": item["paper_id"],
                "source_path": item["source_path"],
                "source_locator": item["source_locator"],
                "snippet": item["snippet"],
                "claim_text": item["claim_text"],
                "metadata": item["metadata"],
                "grounding": {
                    "support_section": item["support_section"],
                    "evidence_span": item["evidence_span"],
                    "context_matches": item["context_matches"],
                },
                "matched_terms": item["matched_terms"],
                "component_scores": {
                    "sparse_score": item["sparse_score"],
                    "dense_score": item["dense_score"],
                    "sparse_rank": item["sparse_rank"],
                    "dense_rank": item["dense_rank"],
                    "sparse_rrf": item["sparse_rrf"],
                    "dense_rrf": item["dense_rrf"],
                    "fusion_score": fusion_score,
                },
            }
        )

    return results


def build_hybrid_retriever(
    *,
    index_path: Path = DEFAULT_INDEX_PATH,
    collection: str = DEFAULT_COLLECTION,
    qdrant_url: str = DEFAULT_QDRANT_URL,
    config: AppConfig | None = None,
    rank_constant: int = 60,
    candidate_multiplier: int = 3,
) -> HybridRetriever:
    app_config = config or load_app_config()
    index_document = load_index(index_path)
    dense_retriever = build_dense_retriever(
        collection=collection,
        qdrant_url=qdrant_url,
        config=app_config,
    )
    return HybridRetriever(
        index_document=index_document,
        dense_retriever=dense_retriever,
        rank_constant=rank_constant,
        candidate_multiplier=candidate_multiplier,
    )


def print_search_results(search_payload: dict[str, Any]) -> None:
    print(f"Query: {search_payload['query']}")
    print(f"Backend: {search_payload['backend']}")
    print(f"Fusion: {search_payload['fusion']['strategy']}")
    print(f"Rank constant: {search_payload['fusion']['rank_constant']}")
    print(f"Dense collection: {search_payload['dense_collection']}")
    print(f"Dense model: {search_payload['dense_model_name']}")
    print("")

    if not search_payload["results"]:
        print("No hubo coincidencias para la consulta.")
        return

    for result in search_payload["results"]:
        print(f"[{result['rank']}] {result['external_id']} (fusion_score={result['score']})")
        print(f"  source: {result['source_locator']}")
        if result["grounding"]["support_section"]:
            print(f"  support_section: {result['grounding']['support_section']}")
        print(f"  claim_text: {result['snippet']}")
        scores = result["component_scores"]
        print(
            "  components: "
            f"sparse_rank={scores['sparse_rank']}, dense_rank={scores['dense_rank']}, "
            f"sparse_score={scores['sparse_score']}, dense_score={scores['dense_score']}"
        )
        if result["grounding"]["evidence_span"]:
            print(
                "  evidence_span: "
                f"{compute_result_snippet(result['grounding']['evidence_span'], max_chars=180)}"
            )
        if result["grounding"]["context_matches"]:
            titles = ", ".join(
                context["title"] for context in result["grounding"]["context_matches"]
            )
            print(f"  context_matches: {titles}")
        if result["matched_terms"]:
            print("  matched_terms:")
            for item in result["matched_terms"]:
                print(
                    "    "
                    f"{item['term']} -> tf={item['term_frequency']}, "
                    f"idf={item['idf']}, contribution={item['contribution']}"
                )
        print("")
