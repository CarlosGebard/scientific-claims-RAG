from __future__ import annotations

import random
from datetime import datetime, timezone

from src.config import AppConfig
from src.eval.beir_generation.corpus import load_claim_universe
from src.eval.beir_generation.models import (
    GenerationStats,
    SyntheticBeirConfig,
)
from src.eval.beir_generation.openai_client import OpenAIQueryGenerator
from src.eval.beir_generation.prompts import (
    DEFAULT_SINGLE_PROMPT,
    load_prompt_template,
    render_single_prompt,
)
from src.eval.beir_generation.seeds import MULTI_RELEVANCE_SEED_QUERIES
from src.eval.beir_generation.writer import BeirDatasetWriter
from src.retrieval.dense import build_dense_retriever


def generate_synthetic_beir_dataset(
    *,
    generation_config: SyntheticBeirConfig,
    app_config: AppConfig,
) -> dict:
    _validate_counts(generation_config)
    claims = load_claim_universe(
        generation_config.claims_parquet,
        app_config.parquet_contract,
    )
    if len(claims) < generation_config.single_specificity_count:
        raise SystemExit("No hay suficientes claims para la fase single-specificity.")

    claim_ids = {claim.id for claim in claims}
    writer = BeirDatasetWriter(
        generation_config.output_dir,
        generation_config.split,
        generation_config.overwrite,
    )
    corpus_size = writer.write_corpus(claims)

    llm = OpenAIQueryGenerator(
        model=generation_config.openai_model,
        temperature=generation_config.llm_temperature,
    )
    single_template = load_prompt_template(
        generation_config.single_prompt_file,
        DEFAULT_SINGLE_PROMPT,
    )
    stats = GenerationStats(corpus_size=corpus_size)
    rng = random.Random(generation_config.seed)
    selected_claims = rng.sample(claims, generation_config.single_specificity_count)
    started_at = datetime.now(timezone.utc).isoformat()
    phase = "single_specificity"

    queries_handle, qrels_handle, qrels_writer = writer.open_hot_writers()
    try:
        single_index = 0
        for claim_batch in _chunks(selected_claims, generation_config.llm_claim_batch_size):
            generated_batch = llm.generate_single_batch(
                render_single_prompt(single_template, claim_batch)
            )
            expected_ids = [claim.id for claim in claim_batch]
            generated_by_id = {item.target_id: item for item in generated_batch}
            if set(generated_by_id) != set(expected_ids):
                raise SystemExit(
                    "Respuesta LLM single invalida: IDs generados no coinciden. "
                    f"expected={expected_ids}, actual={list(generated_by_id)}"
                )
            for claim in claim_batch:
                single_index += 1
                query_id = f"q__single__openai__{single_index:04d}"
                generated = generated_by_id[claim.id]
                writer.write_query(queries_handle, query_id, generated.generated_query)
                writer.write_qrel(qrels_writer, qrels_handle, query_id, claim.id)
                stats.query_count += 1
                stats.qrels_count += 1
                stats.single_query_count += 1

        phase = "multi_relevance"
        retriever = build_dense_retriever(
            collection=generation_config.qdrant_collection,
            qdrant_url=generation_config.qdrant_url,
            config=app_config,
        )
        for index, seed_query in enumerate(
            MULTI_RELEVANCE_SEED_QUERIES[: generation_config.multi_relevance_count],
            start=1,
        ):
            query_id = f"q__multi__openai__{index:04d}"
            retrieved = retriever.search(seed_query, top_k=3)["results"]
            target_ids = [item["external_id"] for item in retrieved[:3]]
            if len(target_ids) != 3:
                raise SystemExit(f"Dense retrieval no retorno top-3 para: {seed_query}")
            unknown_ids = [target_id for target_id in target_ids if target_id not in claim_ids]
            if unknown_ids:
                raise SystemExit(f"Dense retrieval retorno IDs fuera del corpus: {unknown_ids}")

            writer.write_query(queries_handle, query_id, seed_query)
            for target_id in target_ids:
                writer.write_qrel(qrels_writer, qrels_handle, query_id, target_id)
                stats.qrels_count += 1
            stats.query_count += 1
            stats.multi_query_count += 1
    except BaseException as exc:
        writer.write_status(
            _build_status(
                status="partial",
                phase=phase,
                started_at=started_at,
                generation_config=generation_config,
                stats=stats,
                writer=writer,
                error=f"{exc.__class__.__name__}: {exc}",
            )
        )
        raise
    finally:
        queries_handle.close()
        qrels_handle.close()

    manifest = _build_status(
        status="success",
        phase="complete",
        started_at=started_at,
        generation_config=generation_config,
        stats=stats,
        writer=writer,
        error=None,
    )
    _validate_final_counts(generation_config, manifest)
    writer.write_manifest(manifest)
    writer.write_status(manifest)
    manifest.update(
        {
            "corpus_path": str(writer.corpus_path),
            "queries_path": str(writer.queries_path),
            "qrels_path": str(writer.qrels_path),
            "manifest_path": str(writer.manifest_path),
            "status_path": str(writer.status_path),
        }
    )
    return manifest


def _validate_counts(config: SyntheticBeirConfig) -> None:
    if config.llm_claim_batch_size <= 0:
        raise SystemExit("llm-claim-batch-size debe ser mayor que cero.")
    if config.single_specificity_count + config.multi_relevance_count != config.total_queries:
        raise SystemExit("single-count + multi-count debe ser igual a total-queries.")
    if config.multi_relevance_count > len(MULTI_RELEVANCE_SEED_QUERIES):
        raise SystemExit("multi-count excede la cantidad de seed queries disponibles.")


def _validate_final_counts(config: SyntheticBeirConfig, manifest: dict) -> None:
    expected_qrels = config.single_specificity_count + (config.multi_relevance_count * 3)
    if manifest["query_count"] != config.total_queries:
        raise SystemExit(f"query_count invalido: {manifest['query_count']}")
    if manifest["qrels_count"] != expected_qrels:
        raise SystemExit(f"qrels_count invalido: {manifest['qrels_count']}")


def _chunks(items: list, size: int):
    for index in range(0, len(items), size):
        yield items[index : index + size]


def _build_status(
    *,
    status: str,
    phase: str,
    started_at: str,
    generation_config: SyntheticBeirConfig,
    stats: GenerationStats,
    writer: BeirDatasetWriter,
    error: str | None,
) -> dict:
    expected_qrels = (
        generation_config.single_specificity_count
        + generation_config.multi_relevance_count * 3
    )
    return {
        "status": status,
        "phase": phase,
        "started_at": started_at,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "dataset_type": "beir-synthetic-claims",
        "split": generation_config.split,
        "corpus_size": stats.corpus_size,
        "query_count": stats.query_count,
        "expected_query_count": generation_config.total_queries,
        "qrels_count": stats.qrels_count,
        "expected_qrels_count": expected_qrels,
        "single_specificity_count": stats.single_query_count,
        "expected_single_specificity_count": generation_config.single_specificity_count,
        "multi_relevance_count": stats.multi_query_count,
        "expected_multi_relevance_count": generation_config.multi_relevance_count,
        "claims_parquet": str(generation_config.claims_parquet),
        "openai_model": generation_config.openai_model,
        "llm_claim_batch_size": generation_config.llm_claim_batch_size,
        "qdrant_collection": generation_config.qdrant_collection,
        "qdrant_url": generation_config.qdrant_url,
        "output_dir": str(generation_config.output_dir),
        "corpus_path": str(writer.corpus_path),
        "queries_path": str(writer.queries_path),
        "qrels_path": str(writer.qrels_path),
        "manifest_path": str(writer.manifest_path),
        "status_path": str(writer.status_path),
        "error": error,
    }
