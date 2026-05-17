from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from src.eval.schemas import EvaluationExample, load_evaluation_examples
from src.retrieval.sparse import get_serialized_claims, search_index

if TYPE_CHECKING:
    from src.retrieval.dense import DenseRetriever
    from src.retrieval.hybrid import HybridRetriever


SearchFn = Callable[[str, int], dict[str, Any]]


def evaluate_retriever(
    *,
    examples: list[EvaluationExample],
    search_fn: SearchFn,
    indexed_ids: set[str],
    top_k: int,
    evaluation_type: str,
) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    reciprocal_ranks: list[float] = []
    recall_scores: list[float] = []
    hit_scores: list[int] = []

    for example in examples:
        search_payload = search_fn(example.query_text, top_k)
        ranked_ids = [result["external_id"] for result in search_payload["results"]]
        relevant_ids = [
            external_id for external_id in example.relevant_doc_ids if external_id in indexed_ids
        ]
        if not relevant_ids:
            raise SystemExit(
                "La evaluacion actual no tiene claims relevantes compatibles con el "
                f"indice {evaluation_type} para la query {example.query_id}."
            )
        relevant_found = [external_id for external_id in ranked_ids if external_id in relevant_ids]

        first_relevant_rank = None
        for rank, external_id in enumerate(ranked_ids, start=1):
            if external_id in relevant_ids:
                first_relevant_rank = rank
                break

        recall = len(relevant_found) / len(relevant_ids)
        reciprocal_rank = 0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank
        hit = 1 if relevant_found else 0

        recall_scores.append(recall)
        reciprocal_ranks.append(reciprocal_rank)
        hit_scores.append(hit)
        per_query.append(
            {
                "query_id": example.query_id,
                "query": example.query_text,
                "relevant_ids": relevant_ids,
                "retrieved_ids": ranked_ids,
                "relevant_found": relevant_found,
                "first_relevant_rank": first_relevant_rank,
                "recall_at_k": round(recall, 6),
                "reciprocal_rank": round(reciprocal_rank, 6),
                "hit_at_k": hit,
            }
        )

    query_count = len(per_query)
    return {
        "evaluation_type": evaluation_type,
        "top_k": top_k,
        "query_count": query_count,
        "metrics": {
            "hit_rate_at_k": round(sum(hit_scores) / query_count, 6),
            "mean_recall_at_k": round(sum(recall_scores) / query_count, 6),
            "mrr_at_k": round(sum(reciprocal_ranks) / query_count, 6),
        },
        "queries": per_query,
    }


def evaluate_sparse_index(
    index_document: dict[str, Any],
    eval_path,
    top_k: int,
) -> dict[str, Any]:
    examples = load_evaluation_examples(eval_path)
    indexed_ids = {
        claim["external_id"]
        for claim in get_serialized_claims(index_document)
        if claim.get("external_id", "").startswith("claim::")
    }
    payload = evaluate_retriever(
        examples=examples,
        search_fn=lambda query, k: search_index(index_document=index_document, query=query, top_k=k),
        indexed_ids=indexed_ids,
        top_k=top_k,
        evaluation_type="sparse",
    )
    payload["eval_path"] = str(eval_path)
    return payload


def evaluate_dense_retriever(
    retriever: DenseRetriever,
    eval_path,
    top_k: int,
) -> dict[str, Any]:
    examples = load_evaluation_examples(eval_path)
    payload = evaluate_retriever(
        examples=examples,
        search_fn=retriever.search,
        indexed_ids=retriever.get_indexed_ids(),
        top_k=top_k,
        evaluation_type="dense",
    )
    payload["eval_path"] = str(eval_path)
    payload["collection"] = retriever.collection
    payload["qdrant_url"] = retriever.qdrant_url
    payload["model_name"] = retriever.model_name
    return payload


def evaluate_hybrid_retriever(
    retriever: HybridRetriever,
    eval_path,
    top_k: int,
) -> dict[str, Any]:
    examples = load_evaluation_examples(eval_path)
    payload = evaluate_retriever(
        examples=examples,
        search_fn=retriever.search,
        indexed_ids=retriever.get_indexed_ids(),
        top_k=top_k,
        evaluation_type="hybrid",
    )
    payload["eval_path"] = str(eval_path)
    payload["backend"] = "hybrid-rrf"
    payload["fusion"] = {
        "strategy": "rrf",
        "rank_constant": retriever.rank_constant,
        "candidate_multiplier": retriever.candidate_multiplier,
    }
    payload["collection"] = retriever.dense_retriever.collection
    payload["qdrant_url"] = retriever.dense_retriever.qdrant_url
    payload["model_name"] = retriever.dense_retriever.model_name
    return payload


def print_evaluation_results(evaluation_payload: dict[str, Any]) -> None:
    metrics = evaluation_payload["metrics"]
    evaluation_type = evaluation_payload.get("evaluation_type", "unknown")

    print(f"Evaluation type: {evaluation_type}")
    if "eval_path" in evaluation_payload:
        print(f"Evaluation file: {evaluation_payload['eval_path']}")
    if "collection" in evaluation_payload:
        print(f"Collection: {evaluation_payload['collection']}")
    if "model_name" in evaluation_payload:
        print(f"Model: {evaluation_payload['model_name']}")
    print(f"Queries: {evaluation_payload['query_count']}")
    print(f"top_k: {evaluation_payload['top_k']}")
    print(f"hit_rate@k: {metrics['hit_rate_at_k']}")
    print(f"mean_recall@k: {metrics['mean_recall_at_k']}")
    print(f"mrr@k: {metrics['mrr_at_k']}")
    print("")

    for query_result in evaluation_payload["queries"]:
        print(f"{query_result['query_id']}: {query_result['query']}")
        print(f"  relevant_found: {', '.join(query_result['relevant_found']) or 'none'}")
        print(f"  first_relevant_rank: {query_result['first_relevant_rank']}")
        print(f"  recall@k: {query_result['recall_at_k']}")
        print(f"  reciprocal_rank: {query_result['reciprocal_rank']}")
        print("")
