from __future__ import annotations

from pathlib import Path
from typing import Any

from src.eval.beir_adapter import CustomDenseBeirAdapter, CustomSparseBeirAdapter
from src.eval.reporting import (
    build_failure_analysis_rows,
    utc_timestamp_tag,
    write_json,
    write_jsonl,
)
from src.retrieval.dense import build_dense_retriever
from src.retrieval.sparse import load_index


def require_beir():
    try:
        from beir.datasets.data_loader import GenericDataLoader
        from beir.retrieval.evaluation import EvaluateRetrieval
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "La libreria `beir` no esta instalada en este entorno. "
            "Instala la dependencia antes de ejecutar la evaluacion BEIR."
        ) from exc
    return GenericDataLoader, EvaluateRetrieval


def run_beir_evaluation(
    *,
    evaluation_type: str,
    retriever_backend: Any,
    beir_dir: Path,
    split: str,
    k_values: list[int],
    artifacts_dir: Path,
    save_rankings: bool = True,
    save_failure_analysis: bool = True,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    GenericDataLoader, EvaluateRetrieval = require_beir()

    corpus, queries, qrels = GenericDataLoader(data_folder=str(beir_dir)).load(split=split)
    retriever = EvaluateRetrieval(
        retriever_backend,
        k_values=k_values,
        score_function="cos_sim" if evaluation_type == "dense-beir" else "bm25",
    )
    results = retriever.retrieve(corpus, queries)
    ndcg, mean_average_precision, recall, precision = retriever.evaluate(
        qrels,
        results,
        retriever.k_values,
        ignore_identical_ids=False,
    )
    mrr = retriever.evaluate_custom(qrels, results, retriever.k_values, metric="mrr")

    timestamp = utc_timestamp_tag()
    prefix = evaluation_type.replace("-", "_")
    metrics_path = artifacts_dir / "metrics" / f"{prefix}_{timestamp}.json"
    rankings_path = artifacts_dir / "runs" / f"{prefix}_rankings_{timestamp}.json"
    failure_analysis_path = artifacts_dir / "runs" / f"{prefix}_failures_{timestamp}.jsonl"

    metrics_payload = {
        "evaluation_type": evaluation_type,
        "beir_dir": str(beir_dir),
        "split": split,
        "k_values": k_values,
        "query_count": len(queries),
        "corpus_size": len(corpus),
        "metrics": {
            "ndcg": ndcg,
            "map": mean_average_precision,
            "recall": recall,
            "precision": precision,
            "mrr": mrr,
        },
    }
    if metadata:
        metrics_payload.update(metadata)

    write_json(metrics_path, metrics_payload)

    if save_rankings:
        write_json(rankings_path, results)

    if save_failure_analysis:
        failure_rows = build_failure_analysis_rows(
            queries=queries,
            qrels=qrels,
            results=results,
            top_k=max(k_values),
        )
        write_jsonl(failure_analysis_path, failure_rows)

    return {
        "metrics_path": str(metrics_path),
        "rankings_path": str(rankings_path) if save_rankings else None,
        "failure_analysis_path": str(failure_analysis_path) if save_failure_analysis else None,
        "metrics": metrics_payload["metrics"],
        "query_count": len(queries),
        "corpus_size": len(corpus),
    }


def run_sparse_beir_evaluation(
    *,
    index_path: Path,
    beir_dir: Path,
    split: str,
    k_values: list[int],
    artifacts_dir: Path,
    save_rankings: bool = True,
    save_failure_analysis: bool = True,
) -> dict[str, Any]:
    index_document = load_index(index_path)
    return run_beir_evaluation(
        evaluation_type="sparse-beir",
        retriever_backend=CustomSparseBeirAdapter(index_document),
        beir_dir=beir_dir,
        split=split,
        k_values=k_values,
        artifacts_dir=artifacts_dir,
        save_rankings=save_rankings,
        save_failure_analysis=save_failure_analysis,
        metadata={"index_path": str(index_path)},
    )


def run_dense_beir_evaluation(
    *,
    collection: str,
    qdrant_url: str,
    model_name: str,
    batch_size: int,
    local_files_only: bool,
    beir_dir: Path,
    split: str,
    k_values: list[int],
    artifacts_dir: Path,
    save_rankings: bool = True,
    save_failure_analysis: bool = True,
) -> dict[str, Any]:
    retriever = build_dense_retriever(
        collection=collection,
        qdrant_url=qdrant_url,
        model_name=model_name,
        batch_size=batch_size,
        local_files_only=local_files_only,
    )
    return run_beir_evaluation(
        evaluation_type="dense-beir",
        retriever_backend=CustomDenseBeirAdapter(retriever),
        beir_dir=beir_dir,
        split=split,
        k_values=k_values,
        artifacts_dir=artifacts_dir,
        save_rankings=save_rankings,
        save_failure_analysis=save_failure_analysis,
        metadata={
            "collection": collection,
            "qdrant_url": qdrant_url,
            "model_name": model_name,
        },
    )
