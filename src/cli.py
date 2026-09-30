from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from src.config import (
    AppConfig,
    DEFAULT_BEIR_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_DIR,
    DEFAULT_EVAL_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_QDRANT_URL,
    load_app_config,
)
from src.eval.runner import (
    evaluate_dense_retriever,
    evaluate_hybrid_retriever,
    evaluate_sparse_index,
    print_evaluation_results,
)
from src.env import load_dotenv
from src.exporters.claims_csv import export_claims_csv
from src.indexing.paper_citations import build_paper_citations, load_paper_citations, write_paper_citations
from src.retrieval.sparse import build_sparse_index, load_index, print_search_results, search_index


INTERACTIVE_OPTIONS = [
    ("1", "Index Sparse", "Construye el indice sparse claim-centric", ["index", "sparse"]),
    ("2", "Index Qdrant", "Indexa claims embebidas desde Parquet en Qdrant", ["index", "qdrant"]),
    ("3", "Query Sparse", "Busca en el indice sparse local", ["query", "sparse"]),
    ("4", "Query Dense", "Busca en Qdrant con QueryProvider configurado", ["query", "dense"]),
    ("5", "Query Hybrid", "Fusiona sparse y dense con RRF", ["query", "hybrid"]),
    ("6", "Eval Sparse", "Corre la evaluacion offline local", ["eval", "sparse"]),
    ("7", "Eval Dense", "Corre la evaluacion offline dense sobre Qdrant", ["eval", "dense"]),
    ("8", "Eval Hybrid", "Corre la evaluacion offline hybrid", ["eval", "hybrid"]),
    ("9", "Generate BEIR", "Genera benchmark BEIR sintetico", ["eval", "generate-beir"]),
    ("10", "Eval Sparse BEIR", "Evalua el sparse retriever con la libreria BEIR", ["eval", "sparse-beir"]),
    ("11", "Eval Dense BEIR", "Evalua el dense retriever con la libreria BEIR", ["eval", "dense-beir"]),
    ("12", "Eval Hybrid BEIR", "Evalua el hybrid retriever con la libreria BEIR", ["eval", "hybrid-beir"]),
    ("13", "Export Claims CSV", "Exporta claims a CSV con doi y claim_text", ["export", "claims-csv"]),
    ("0", "Exit", "Sale sin ejecutar nada", []),
]


def add_telemetry_args(parser: argparse.ArgumentParser, app_config: AppConfig) -> None:
    parser.add_argument(
        "--telemetry",
        action="store_true",
        default=app_config.telemetry.enabled,
        help="Envia trazas OTLP de auditoria RAG al collector configurado.",
    )
    parser.add_argument(
        "--dataset-name",
        default=app_config.telemetry.dataset_name,
        help="Nombre de dataset registrado en dataset.name para telemetria.",
    )


def add_local_embedder_cpu_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Limita hilos CPU del embedder local sentence-transformers.",
    )
    parser.add_argument(
        "--cpu-interop-threads",
        type=int,
        default=None,
        help="Limita hilos de interoperabilidad de PyTorch para el embedder local.",
    )


def build_parser(config: AppConfig | None = None) -> argparse.ArgumentParser:
    app_config = config or load_app_config()
    parser = argparse.ArgumentParser(
        prog="victus-rag",
        description="CLI para experimentacion de retrieval sobre scientific claims.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Archivo YAML de configuracion de la app.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Construye o actualiza indices.")
    index_subparsers = index_parser.add_subparsers(dest="index_mode", required=True)

    sparse_index_parser = index_subparsers.add_parser(
        "sparse",
        help="Construye el indice sparse BM25 local.",
    )
    sparse_index_parser.add_argument(
        "--data-dir",
        type=Path,
        default=app_config.paths.data_dir,
        help="Directorio raiz de datos del proyecto.",
    )
    sparse_index_parser.add_argument(
        "--index-path",
        type=Path,
        default=app_config.paths.sparse_index_path,
        help="Ruta de salida para el indice sparse.",
    )

    qdrant_index_parser = index_subparsers.add_parser(
        "qdrant",
        help="Ingiere claims ya embebidas desde Parquet y hace upsert en Qdrant.",
    )
    qdrant_index_parser.add_argument(
        "--parquet-path",
        type=Path,
        default=app_config.dense.claims_parquet_path,
        help="Archivo Parquet con columnas configuradas en parquet_contract.",
    )
    qdrant_index_parser.add_argument(
        "--collection",
        default=app_config.qdrant.collection,
        help="Nombre de la coleccion en Qdrant.",
    )
    qdrant_index_parser.add_argument(
        "--qdrant-url",
        default=app_config.qdrant.url,
        help="URL base de Qdrant.",
    )
    qdrant_index_parser.add_argument(
        "--batch-size",
        type=int,
        default=app_config.dense.batch_size,
        help="Tamano de batch para leer/upsert desde Parquet.",
    )
    qdrant_index_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita la cantidad de claims procesados para pruebas rapidas.",
    )
    qdrant_index_parser.add_argument(
        "--recreate",
        action="store_true",
        help="Elimina y recrea la coleccion antes de insertar puntos.",
    )
    qdrant_index_parser.add_argument(
        "--vector-distance",
        default=app_config.dense.vector_distance,
        choices=["cosine", "dot", "euclid", "euclidean", "l2"],
        help="Distancia vectorial de la coleccion Qdrant.",
    )

    evidence_index_parser = index_subparsers.add_parser(
        "canonical-evidence",
        help="Embebe CanonicalEvidence e indexa incrementalmente en Qdrant.",
    )
    evidence_index_parser.add_argument("--parquet-path", type=Path, default=app_config.evidence.source_parquet_path)
    evidence_index_parser.add_argument("--paper-citations-path", type=Path, default=app_config.evidence.paper_citations_path)
    evidence_index_parser.add_argument("--collection", default=app_config.evidence.collection)
    evidence_index_parser.add_argument("--qdrant-url", default=app_config.qdrant.url)
    evidence_index_parser.add_argument("--embedding-endpoint-url", default=app_config.evidence.embedding_endpoint_url)
    evidence_index_parser.add_argument(
        "--embedding-provider",
        choices=["endpoint", "huggingface-inference"],
        default=app_config.evidence.embedding_provider.lower().replace("_", "-"),
    )
    evidence_index_parser.add_argument("--inference-provider", default=app_config.evidence.inference_provider)
    evidence_index_parser.add_argument("--token-env-var", default=app_config.evidence.token_env_var)
    evidence_index_parser.add_argument("--batch-size", type=int, default=app_config.evidence.batch_size)
    evidence_index_parser.add_argument("--timeout-seconds", type=float, default=app_config.evidence.timeout_seconds)
    evidence_index_parser.add_argument("--model-name", default=app_config.evidence.model_name)
    evidence_index_parser.add_argument("--recreate", action="store_true")
    evidence_index_parser.add_argument(
        "--refresh-existing-payload",
        action="store_true",
        help="Actualiza el payload de IDs existentes sin volver a generar embeddings.",
    )

    query_parser = subparsers.add_parser("query", help="Ejecuta consultas de retrieval.")
    query_subparsers = query_parser.add_subparsers(dest="query_mode", required=True)

    sparse_query_parser = query_subparsers.add_parser(
        "sparse",
        help="Ejecuta una consulta sobre el indice sparse local.",
    )
    sparse_query_parser.add_argument(
        "--index-path",
        type=Path,
        default=app_config.paths.sparse_index_path,
        help="Ruta del indice sparse previamente construido.",
    )
    sparse_query_parser.add_argument(
        "--query",
        required=True,
        help="Consulta libre a recuperar.",
    )
    sparse_query_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Cantidad maxima de resultados a mostrar.",
    )
    sparse_query_parser.add_argument(
        "--json",
        action="store_true",
        help="Imprime la salida en JSON.",
    )
    add_telemetry_args(sparse_query_parser, app_config)

    dense_query_parser = query_subparsers.add_parser(
        "dense",
        help="Ejecuta una consulta dense sobre Qdrant usando QueryProvider.",
    )
    dense_query_parser.add_argument(
        "--query",
        required=True,
        help="Consulta libre a recuperar.",
    )
    dense_query_parser.add_argument(
        "--collection",
        default=app_config.qdrant.collection,
        help="Nombre de la coleccion en Qdrant.",
    )
    dense_query_parser.add_argument(
        "--qdrant-url",
        default=app_config.qdrant.url,
        help="URL base de Qdrant.",
    )
    dense_query_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Cantidad maxima de resultados a mostrar.",
    )
    dense_query_parser.add_argument(
        "--json",
        action="store_true",
        help="Imprime la salida en JSON.",
    )
    add_telemetry_args(dense_query_parser, app_config)
    add_local_embedder_cpu_args(dense_query_parser)

    evidence_query_parser = query_subparsers.add_parser(
        "canonical-evidence",
        help="Busca CanonicalEvidence en Qdrant usando el endpoint configurado.",
    )
    evidence_query_parser.add_argument("--query", required=True)
    evidence_query_parser.add_argument("--collection", default=app_config.evidence.collection)
    evidence_query_parser.add_argument("--qdrant-url", default=app_config.qdrant.url)
    evidence_query_parser.add_argument("--embedding-endpoint-url", default=app_config.evidence.embedding_endpoint_url)
    evidence_query_parser.add_argument(
        "--embedding-provider",
        choices=["endpoint", "huggingface-inference"],
        default=app_config.evidence.embedding_provider.lower().replace("_", "-"),
    )
    evidence_query_parser.add_argument("--inference-provider", default=app_config.evidence.inference_provider)
    evidence_query_parser.add_argument("--token-env-var", default=app_config.evidence.token_env_var)
    evidence_query_parser.add_argument("--timeout-seconds", type=float, default=app_config.evidence.timeout_seconds)
    evidence_query_parser.add_argument("--top-k", type=int, default=5)
    evidence_query_parser.add_argument("--json", action="store_true")

    serve_parser = subparsers.add_parser("serve", help="Inicia servicios HTTP de victus-rag.")
    serve_subparsers = serve_parser.add_subparsers(dest="serve_mode", required=True)
    evidence_serve_parser = serve_subparsers.add_parser(
        "evidence", help="Expone POST /v1/evidence/search para victus-agent."
    )
    evidence_serve_parser.add_argument("--host", default=app_config.evidence_api.host)
    evidence_serve_parser.add_argument("--port", type=int, default=app_config.evidence_api.port)

    hybrid_query_parser = query_subparsers.add_parser(
        "hybrid",
        help="Fusiona sparse y dense con Reciprocal Rank Fusion.",
    )
    hybrid_query_parser.add_argument(
        "--index-path",
        type=Path,
        default=app_config.paths.sparse_index_path,
        help="Ruta del indice sparse previamente construido.",
    )
    hybrid_query_parser.add_argument(
        "--query",
        required=True,
        help="Consulta libre a recuperar.",
    )
    hybrid_query_parser.add_argument(
        "--collection",
        default=app_config.qdrant.collection,
        help="Nombre de la coleccion en Qdrant.",
    )
    hybrid_query_parser.add_argument(
        "--qdrant-url",
        default=app_config.qdrant.url,
        help="URL base de Qdrant.",
    )
    hybrid_query_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Cantidad maxima de resultados a mostrar.",
    )
    hybrid_query_parser.add_argument(
        "--rank-constant",
        type=int,
        default=60,
        help="Constante k del algoritmo RRF.",
    )
    hybrid_query_parser.add_argument(
        "--candidate-multiplier",
        type=int,
        default=3,
        help="Multiplica top-k para ampliar el pool de candidatos antes de fusionar.",
    )
    hybrid_query_parser.add_argument(
        "--json",
        action="store_true",
        help="Imprime la salida en JSON.",
    )
    add_telemetry_args(hybrid_query_parser, app_config)
    add_local_embedder_cpu_args(hybrid_query_parser)

    eval_parser = subparsers.add_parser("eval", help="Corre evaluaciones offline.")
    eval_subparsers = eval_parser.add_subparsers(dest="eval_mode", required=True)

    sparse_eval_parser = eval_subparsers.add_parser(
        "sparse",
        help="Evalua el indice sparse con el dataset offline actual.",
    )
    sparse_eval_parser.add_argument(
        "--index-path",
        type=Path,
        default=app_config.paths.sparse_index_path,
        help="Ruta del indice sparse previamente construido.",
    )
    sparse_eval_parser.add_argument(
        "--eval-path",
        type=Path,
        default=app_config.paths.eval_path,
        help="Archivo JSON con consultas de evaluacion.",
    )
    sparse_eval_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Profundidad de corte para metricas.",
    )

    dense_eval_parser = eval_subparsers.add_parser(
        "dense",
        help="Evalua dense retrieval sobre Qdrant con el dataset offline actual.",
    )
    dense_eval_parser.add_argument(
        "--eval-path",
        type=Path,
        default=app_config.paths.eval_path,
        help="Archivo JSON con consultas de evaluacion.",
    )
    dense_eval_parser.add_argument(
        "--collection",
        default=app_config.qdrant.collection,
        help="Nombre de la coleccion en Qdrant.",
    )
    dense_eval_parser.add_argument(
        "--qdrant-url",
        default=app_config.qdrant.url,
        help="URL base de Qdrant.",
    )
    dense_eval_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Profundidad de corte para metricas.",
    )

    hybrid_eval_parser = eval_subparsers.add_parser(
        "hybrid",
        help="Evalua hybrid retrieval sobre sparse local + dense Qdrant.",
    )
    hybrid_eval_parser.add_argument(
        "--index-path",
        type=Path,
        default=app_config.paths.sparse_index_path,
        help="Ruta del indice sparse previamente construido.",
    )
    hybrid_eval_parser.add_argument(
        "--eval-path",
        type=Path,
        default=app_config.paths.eval_path,
        help="Archivo JSON con consultas de evaluacion.",
    )
    hybrid_eval_parser.add_argument(
        "--collection",
        default=app_config.qdrant.collection,
        help="Nombre de la coleccion en Qdrant.",
    )
    hybrid_eval_parser.add_argument(
        "--qdrant-url",
        default=app_config.qdrant.url,
        help="URL base de Qdrant.",
    )
    hybrid_eval_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Profundidad de corte para metricas.",
    )
    hybrid_eval_parser.add_argument(
        "--rank-constant",
        type=int,
        default=60,
        help="Constante k del algoritmo RRF.",
    )
    hybrid_eval_parser.add_argument(
        "--candidate-multiplier",
        type=int,
        default=3,
        help="Multiplica top-k para ampliar el pool de candidatos antes de fusionar.",
    )

    ragas_eval_parser = eval_subparsers.add_parser(
        "ragas",
        help="Evalua retrieval por IDs con Ragas y guarda un artefacto reproducible.",
    )
    ragas_eval_parser.add_argument("--retriever", choices=["sparse", "dense", "hybrid"], default="hybrid")
    ragas_eval_parser.add_argument("--index-path", type=Path, default=app_config.paths.sparse_index_path)
    ragas_eval_parser.add_argument("--eval-path", type=Path, default=app_config.paths.eval_path)
    ragas_eval_parser.add_argument("--collection", default=app_config.qdrant.collection)
    ragas_eval_parser.add_argument("--qdrant-url", default=app_config.qdrant.url)
    ragas_eval_parser.add_argument("--top-k", type=int, default=5)
    ragas_eval_parser.add_argument("--rank-constant", type=int, default=60)
    ragas_eval_parser.add_argument("--candidate-multiplier", type=int, default=3)
    ragas_eval_parser.add_argument(
        "--artifacts-dir", type=Path, default=app_config.paths.artifacts_dir / "ragas"
    )
    add_telemetry_args(ragas_eval_parser, app_config)

    generate_beir_parser = eval_subparsers.add_parser(
        "generate-beir",
        help="Genera un benchmark BEIR sintetico desde claims Parquet y OpenAI.",
    )
    generate_beir_parser.add_argument(
        "--claims-parquet",
        type=Path,
        default=app_config.dense.claims_parquet_path,
        help="Archivo Parquet con claims embebidas.",
    )
    generate_beir_parser.add_argument(
        "--output-dir",
        type=Path,
        default=app_config.beir_generation.output_dir,
        help="Directorio de salida BEIR.",
    )
    generate_beir_parser.add_argument(
        "--total-queries",
        type=int,
        default=app_config.beir_generation.total_queries,
        help="Cantidad total de queries sinteticas.",
    )
    generate_beir_parser.add_argument(
        "--single-count",
        type=int,
        default=app_config.beir_generation.single_specificity_count,
        help="Cantidad de queries single-specificity.",
    )
    generate_beir_parser.add_argument(
        "--multi-count",
        type=int,
        default=app_config.beir_generation.multi_relevance_count,
        help="Cantidad de queries multi-relevance.",
    )
    generate_beir_parser.add_argument(
        "--seed",
        type=int,
        default=app_config.beir_generation.seed,
        help="Semilla de sampling reproducible.",
    )
    generate_beir_parser.add_argument(
        "--openai-model",
        default=app_config.beir_generation.openai_model,
        help="Modelo OpenAI para generar queries.",
    )
    generate_beir_parser.add_argument(
        "--llm-temperature",
        type=float,
        default=app_config.beir_generation.llm_temperature,
        help="Temperatura del modelo generador.",
    )
    generate_beir_parser.add_argument(
        "--llm-claim-batch-size",
        type=int,
        default=app_config.beir_generation.llm_claim_batch_size,
        help="Cantidad de claims single-specificity enviadas por llamada al LLM.",
    )
    generate_beir_parser.add_argument(
        "--single-prompt-file",
        type=Path,
        default=app_config.beir_generation.single_prompt_file,
        help="Plantilla de prompt para single-specificity.",
    )
    generate_beir_parser.add_argument(
        "--collection",
        default=app_config.qdrant.collection,
        help="Coleccion Qdrant para recuperar top-3 multi-relevance.",
    )
    generate_beir_parser.add_argument(
        "--qdrant-url",
        default=app_config.qdrant.url,
        help="URL base de Qdrant.",
    )
    generate_beir_parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Borra el output dir existente antes de regenerar.",
    )

    sparse_beir_eval_parser = eval_subparsers.add_parser(
        "sparse-beir",
        help="Ejecuta evaluacion BEIR real usando el retriever sparse custom.",
    )
    sparse_beir_eval_parser.add_argument(
        "--index-path",
        type=Path,
        default=app_config.paths.sparse_index_path,
        help="Ruta del indice sparse previamente construido.",
    )
    sparse_beir_eval_parser.add_argument(
        "--beir-dir",
        type=Path,
        default=app_config.beir_generation.output_dir,
        help="Directorio del dataset exportado en formato BEIR.",
    )
    sparse_beir_eval_parser.add_argument(
        "--split",
        default="test",
        help="Split de evaluacion a cargar desde qrels.",
    )
    sparse_beir_eval_parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10],
        help="Lista de cortes k para metricas BEIR.",
    )
    sparse_beir_eval_parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=app_config.paths.artifacts_dir,
        help="Directorio raiz para guardar metricas y artefactos.",
    )
    sparse_beir_eval_parser.add_argument(
        "--no-rankings",
        action="store_true",
        help="No guardar el archivo de rankings por query.",
    )
    sparse_beir_eval_parser.add_argument(
        "--no-failure-analysis",
        action="store_true",
        help="No guardar el archivo de failure analysis.",
    )

    dense_beir_eval_parser = eval_subparsers.add_parser(
        "dense-beir",
        help="Ejecuta evaluacion BEIR real usando el retriever dense sobre Qdrant.",
    )
    dense_beir_eval_parser.add_argument(
        "--beir-dir",
        type=Path,
        default=app_config.beir_generation.output_dir,
        help="Directorio del dataset exportado en formato BEIR.",
    )
    dense_beir_eval_parser.add_argument(
        "--collection",
        default=app_config.qdrant.collection,
        help="Nombre de la coleccion en Qdrant.",
    )
    dense_beir_eval_parser.add_argument(
        "--qdrant-url",
        default=app_config.qdrant.url,
        help="URL base de Qdrant.",
    )
    dense_beir_eval_parser.add_argument(
        "--split",
        default="test",
        help="Split de evaluacion a cargar desde qrels.",
    )
    dense_beir_eval_parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10],
        help="Lista de cortes k para metricas BEIR.",
    )
    dense_beir_eval_parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=app_config.paths.artifacts_dir,
        help="Directorio raiz para guardar metricas y artefactos.",
    )
    dense_beir_eval_parser.add_argument(
        "--no-rankings",
        action="store_true",
        help="No guardar el archivo de rankings por query.",
    )
    dense_beir_eval_parser.add_argument(
        "--no-failure-analysis",
        action="store_true",
        help="No guardar el archivo de failure analysis.",
    )

    hybrid_beir_eval_parser = eval_subparsers.add_parser(
        "hybrid-beir",
        help="Ejecuta evaluacion BEIR real usando el retriever hybrid.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--index-path",
        type=Path,
        default=app_config.paths.sparse_index_path,
        help="Ruta del indice sparse previamente construido.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--beir-dir",
        type=Path,
        default=app_config.beir_generation.output_dir,
        help="Directorio del dataset exportado en formato BEIR.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--collection",
        default=app_config.qdrant.collection,
        help="Nombre de la coleccion en Qdrant.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--qdrant-url",
        default=app_config.qdrant.url,
        help="URL base de Qdrant.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--split",
        default="test",
        help="Split de evaluacion a cargar desde qrels.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[1, 3, 5, 10],
        help="Lista de cortes k para metricas BEIR.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=app_config.paths.artifacts_dir,
        help="Directorio raiz para guardar metricas y artefactos.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--rank-constant",
        type=int,
        default=60,
        help="Constante k del algoritmo RRF.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--candidate-multiplier",
        type=int,
        default=3,
        help="Multiplica top-k para ampliar el pool de candidatos antes de fusionar.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--no-rankings",
        action="store_true",
        help="No guardar el archivo de rankings por query.",
    )
    hybrid_beir_eval_parser.add_argument(
        "--no-failure-analysis",
        action="store_true",
        help="No guardar el archivo de failure analysis.",
    )

    export_parser = subparsers.add_parser("export", help="Exporta artefactos derivados.")
    export_subparsers = export_parser.add_subparsers(dest="export_mode", required=True)

    claims_csv_parser = export_subparsers.add_parser(
        "claims-csv",
        help="Exporta todas las claims a un CSV con doi y claim_text.",
    )
    claims_csv_parser.add_argument(
        "--data-dir",
        type=Path,
        default=app_config.paths.data_dir,
        help="Directorio raiz de datos del proyecto.",
    )
    citations_parser = export_subparsers.add_parser("paper-citations", help="Construye citas legibles para CanonicalEvidence.")
    citations_parser.add_argument("--canonical-evidence-path", type=Path, default=app_config.evidence.source_parquet_path)
    citations_parser.add_argument("--paper-links-path", type=Path, required=True)
    citations_parser.add_argument("--paper-metadata-path", type=Path, required=True)
    citations_parser.add_argument("--output", type=Path, default=app_config.evidence.paper_citations_path)
    claims_csv_parser.add_argument(
        "--output",
        type=Path,
        default=app_config.paths.data_dir / "claims.csv",
        help="Ruta de salida del CSV.",
    )

    return parser


def command_index_sparse(args: argparse.Namespace) -> None:
    payload = build_sparse_index(data_dir=args.data_dir, index_path=args.index_path)
    print(json.dumps(payload, indent=2))


def command_index_qdrant(args: argparse.Namespace) -> None:
    from src.indexing.upsert import index_embedded_claims_to_qdrant

    payload = index_embedded_claims_to_qdrant(
        parquet_path=args.parquet_path,
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        contract=args.app_config.parquet_contract,
        batch_size=args.batch_size,
        limit=args.limit,
        recreate=args.recreate,
        vector_distance=args.vector_distance,
    )
    print(json.dumps(payload, indent=2))


def command_index_canonical_evidence(args: argparse.Namespace) -> None:
    from src.indexing.canonical_evidence import (
        index_canonical_evidence_to_qdrant,
        refresh_canonical_evidence_payloads,
    )
    citations = load_paper_citations(args.paper_citations_path)

    if args.refresh_existing_payload:
        payload = refresh_canonical_evidence_payloads(
            parquet_path=args.parquet_path,
            collection=args.collection,
            qdrant_url=args.qdrant_url,
            batch_size=args.batch_size,
            model_name=args.model_name,
            citations=citations,
        )
        print(json.dumps(payload, indent=2))
        return

    payload = index_canonical_evidence_to_qdrant(
        parquet_path=args.parquet_path,
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        embedding_client=build_evidence_embedding_client(args),
        batch_size=args.batch_size,
        vector_distance=args.app_config.evidence.vector_distance,
        model_name=args.model_name,
        expected_dimension=args.app_config.evidence.expected_dimension,
        recreate=args.recreate,
        citations=citations,
    )
    print(json.dumps(payload, indent=2))


def command_query_sparse(args: argparse.Namespace) -> None:
    from src.telemetry.otlp import build_retrieval_telemetry

    index_document = load_index(args.index_path)
    telemetry = build_retrieval_telemetry(
        replace(args.app_config.telemetry, dataset_name=args.dataset_name),
        force_enabled=args.telemetry,
    )
    with telemetry.trace_retrieval(
        query=args.query,
        backend="sparse-bm25",
        top_k=args.top_k,
        pipeline_stage="retrieval.sparse",
    ) as span:
        payload = search_index(index_document=index_document, query=args.query, top_k=args.top_k)
        telemetry.record_payload(span, payload)
    telemetry.flush()
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    print_search_results(payload)


def command_query_dense(args: argparse.Namespace) -> None:
    from src.retrieval.dense import (
        build_dense_retriever,
        print_search_results as print_dense_results,
    )
    from src.telemetry.otlp import build_retrieval_telemetry

    app_config = app_config_with_local_cpu_overrides(args)
    retriever = build_dense_retriever(
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        config=app_config,
    )
    telemetry = build_retrieval_telemetry(
        replace(app_config.telemetry, dataset_name=args.dataset_name),
        force_enabled=args.telemetry,
    )
    with telemetry.trace_retrieval(
        query=args.query,
        backend="qdrant-dense",
        top_k=args.top_k,
        pipeline_stage="retrieval.dense",
    ) as span:
        payload = retriever.search(query=args.query, top_k=args.top_k)
        telemetry.record_payload(span, payload)
    telemetry.flush()
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    print_dense_results(payload)


def command_query_canonical_evidence(args: argparse.Namespace) -> None:
    from src.retrieval.evidence import CanonicalEvidenceRetriever

    payload = CanonicalEvidenceRetriever(
        qdrant_url=args.qdrant_url,
        collection=args.collection,
        embedding_client=build_evidence_embedding_client(args),
    ).search(args.query, args.top_k)
    print(json.dumps(payload, indent=2))


def command_serve_evidence(args: argparse.Namespace) -> None:
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise SystemExit("uvicorn es requerido para iniciar el servicio HTTP.") from exc
    from src.api.app import create_app

    uvicorn.run(create_app(args.app_config), host=args.host, port=args.port)


def build_evidence_embedding_client(args: argparse.Namespace):
    from src.indexing.canonical_evidence import (
        HuggingFaceEmbeddingClient,
        HuggingFaceInferenceEmbeddingClient,
    )

    if args.embedding_provider == "endpoint":
        return HuggingFaceEmbeddingClient(
            args.embedding_endpoint_url,
            args.token_env_var,
            args.timeout_seconds,
        )
    return HuggingFaceInferenceEmbeddingClient(
        token_env_var=args.token_env_var,
        model_name=args.model_name if hasattr(args, "model_name") else args.app_config.evidence.model_name,
        provider=args.inference_provider,
        timeout_seconds=args.timeout_seconds,
    )


def command_query_hybrid(args: argparse.Namespace) -> None:
    from src.retrieval.hybrid import (
        build_hybrid_retriever,
        print_search_results as print_hybrid_results,
    )
    from src.telemetry.otlp import build_retrieval_telemetry

    app_config = app_config_with_local_cpu_overrides(args)
    retriever = build_hybrid_retriever(
        index_path=args.index_path,
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        config=app_config,
        rank_constant=args.rank_constant,
        candidate_multiplier=args.candidate_multiplier,
    )
    telemetry = build_retrieval_telemetry(
        replace(app_config.telemetry, dataset_name=args.dataset_name),
        force_enabled=args.telemetry,
    )
    with telemetry.trace_retrieval(
        query=args.query,
        backend="hybrid-rrf",
        top_k=args.top_k,
        pipeline_stage="retrieval.hybrid",
    ) as span:
        payload = retriever.search(query=args.query, top_k=args.top_k)
        telemetry.record_payload(span, payload)
    telemetry.flush()
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    print_hybrid_results(payload)


def command_eval_sparse(args: argparse.Namespace) -> None:
    index_document = load_index(args.index_path)
    payload = evaluate_sparse_index(
        index_document=index_document,
        eval_path=args.eval_path,
        top_k=args.top_k,
    )
    print_evaluation_results(payload)


def command_eval_dense(args: argparse.Namespace) -> None:
    from src.retrieval.dense import build_dense_retriever

    retriever = build_dense_retriever(
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        config=args.app_config,
    )
    payload = evaluate_dense_retriever(
        retriever=retriever,
        eval_path=args.eval_path,
        top_k=args.top_k,
    )
    print_evaluation_results(payload)


def command_eval_hybrid(args: argparse.Namespace) -> None:
    from src.retrieval.hybrid import build_hybrid_retriever

    retriever = build_hybrid_retriever(
        index_path=args.index_path,
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        config=args.app_config,
        rank_constant=args.rank_constant,
        candidate_multiplier=args.candidate_multiplier,
    )
    payload = evaluate_hybrid_retriever(
        retriever=retriever,
        eval_path=args.eval_path,
        top_k=args.top_k,
    )
    print_evaluation_results(payload)


def command_eval_ragas(args: argparse.Namespace) -> None:
    from src.eval.ragas_runner import run_ragas_id_evaluation, write_ragas_artifact
    from src.telemetry.otlp import build_retrieval_telemetry

    if args.top_k <= 0:
        raise SystemExit("--top-k debe ser mayor que cero.")
    if args.retriever == "sparse":
        index_document = load_index(args.index_path)
        search_fn = lambda query, top_k: search_index(index_document, query, top_k)
    elif args.retriever == "dense":
        from src.retrieval.dense import build_dense_retriever

        retriever = build_dense_retriever(
            collection=args.collection,
            qdrant_url=args.qdrant_url,
            config=args.app_config,
        )
        search_fn = retriever.search
    else:
        from src.retrieval.hybrid import build_hybrid_retriever

        retriever = build_hybrid_retriever(
            index_path=args.index_path,
            collection=args.collection,
            qdrant_url=args.qdrant_url,
            config=args.app_config,
            rank_constant=args.rank_constant,
            candidate_multiplier=args.candidate_multiplier,
        )
        search_fn = retriever.search

    telemetry = build_retrieval_telemetry(
        replace(args.app_config.telemetry, dataset_name=args.dataset_name), force_enabled=args.telemetry
    )
    with telemetry.trace_evaluation(
        evaluation_type="ragas-id-retrieval", retriever=args.retriever, top_k=args.top_k
    ) as span:
        payload = run_ragas_id_evaluation(
            eval_path=args.eval_path,
            search_fn=search_fn,
            top_k=args.top_k,
            retriever=args.retriever,
        )
        telemetry.record_evaluation(span, payload)
    telemetry.flush()
    artifact_path = write_ragas_artifact(payload, args.artifacts_dir)
    payload["artifact_path"] = str(artifact_path)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def command_eval_generate_beir(args: argparse.Namespace) -> None:
    from src.eval.beir_generation.models import SyntheticBeirConfig
    from src.eval.beir_generation.pipeline import generate_synthetic_beir_dataset

    payload = generate_synthetic_beir_dataset(
        generation_config=SyntheticBeirConfig(
            claims_parquet=args.claims_parquet,
            output_dir=args.output_dir,
            total_queries=args.total_queries,
            single_specificity_count=args.single_count,
            multi_relevance_count=args.multi_count,
            seed=args.seed,
            openai_model=args.openai_model,
            llm_temperature=args.llm_temperature,
            llm_claim_batch_size=args.llm_claim_batch_size,
            single_prompt_file=args.single_prompt_file,
            overwrite=args.overwrite,
            qdrant_collection=args.collection,
            qdrant_url=args.qdrant_url,
        ),
        app_config=args.app_config,
    )
    print(json.dumps(payload, indent=2))


def command_eval_sparse_beir(args: argparse.Namespace) -> None:
    from src.eval.beir_runner import run_sparse_beir_evaluation

    payload = run_sparse_beir_evaluation(
        index_path=args.index_path,
        beir_dir=args.beir_dir,
        split=args.split,
        k_values=args.k_values,
        artifacts_dir=args.artifacts_dir,
        save_rankings=not args.no_rankings,
        save_failure_analysis=not args.no_failure_analysis,
    )
    print(json.dumps(payload, indent=2))


def command_eval_dense_beir(args: argparse.Namespace) -> None:
    from src.eval.beir_runner import run_dense_beir_evaluation

    payload = run_dense_beir_evaluation(
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        config=args.app_config,
        beir_dir=args.beir_dir,
        split=args.split,
        k_values=args.k_values,
        artifacts_dir=args.artifacts_dir,
        save_rankings=not args.no_rankings,
        save_failure_analysis=not args.no_failure_analysis,
    )
    print(json.dumps(payload, indent=2))


def command_eval_hybrid_beir(args: argparse.Namespace) -> None:
    from src.eval.beir_runner import run_hybrid_beir_evaluation

    payload = run_hybrid_beir_evaluation(
        index_path=args.index_path,
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        config=args.app_config,
        beir_dir=args.beir_dir,
        split=args.split,
        k_values=args.k_values,
        artifacts_dir=args.artifacts_dir,
        rank_constant=args.rank_constant,
        candidate_multiplier=args.candidate_multiplier,
        save_rankings=not args.no_rankings,
        save_failure_analysis=not args.no_failure_analysis,
    )
    print(json.dumps(payload, indent=2))


def command_export_claims_csv(args: argparse.Namespace) -> None:
    payload = export_claims_csv(data_dir=args.data_dir, output_path=args.output)
    print(json.dumps(payload, indent=2))


def command_export_paper_citations(args: argparse.Namespace) -> None:
    citations = build_paper_citations(canonical_evidence_path=args.canonical_evidence_path, paper_links_path=args.paper_links_path, paper_metadata_path=args.paper_metadata_path)
    print(json.dumps(write_paper_citations(citations, args.output), indent=2))


def app_config_with_local_cpu_overrides(args: argparse.Namespace) -> AppConfig:
    cpu_threads = getattr(args, "cpu_threads", None)
    cpu_interop_threads = getattr(args, "cpu_interop_threads", None)
    if cpu_threads is None and cpu_interop_threads is None:
        return args.app_config
    if cpu_threads is not None and cpu_threads <= 0:
        raise SystemExit("--cpu-threads debe ser mayor que cero.")
    if cpu_interop_threads is not None and cpu_interop_threads <= 0:
        raise SystemExit("--cpu-interop-threads debe ser mayor que cero.")

    local = args.app_config.query_provider.local
    return replace(
        args.app_config,
        query_provider=replace(
            args.app_config.query_provider,
            local=replace(
                local,
                cpu_threads=cpu_threads if cpu_threads is not None else local.cpu_threads,
                cpu_interop_threads=(
                    cpu_interop_threads
                    if cpu_interop_threads is not None
                    else local.cpu_interop_threads
                ),
            ),
        ),
    )


def dispatch(args: argparse.Namespace) -> None:
    if args.command == "index" and args.index_mode == "sparse":
        command_index_sparse(args)
        return
    if args.command == "index" and args.index_mode == "qdrant":
        command_index_qdrant(args)
        return

    if args.command == "index" and args.index_mode == "canonical-evidence":
        command_index_canonical_evidence(args)
        return
    if args.command == "query" and args.query_mode == "sparse":
        command_query_sparse(args)
        return
    if args.command == "query" and args.query_mode == "dense":
        command_query_dense(args)
        return

    if args.command == "query" and args.query_mode == "canonical-evidence":
        command_query_canonical_evidence(args)
        return
    if args.command == "query" and args.query_mode == "hybrid":
        command_query_hybrid(args)
        return
    if args.command == "serve" and args.serve_mode == "evidence":
        command_serve_evidence(args)
        return
    if args.command == "eval" and args.eval_mode == "sparse":
        command_eval_sparse(args)
        return
    if args.command == "eval" and args.eval_mode == "dense":
        command_eval_dense(args)
        return
    if args.command == "eval" and args.eval_mode == "hybrid":
        command_eval_hybrid(args)
        return
    if args.command == "eval" and args.eval_mode == "ragas":
        command_eval_ragas(args)
        return
    if args.command == "eval" and args.eval_mode == "generate-beir":
        command_eval_generate_beir(args)
        return
    if args.command == "eval" and args.eval_mode == "sparse-beir":
        command_eval_sparse_beir(args)
        return
    if args.command == "eval" and args.eval_mode == "dense-beir":
        command_eval_dense_beir(args)
        return
    if args.command == "eval" and args.eval_mode == "hybrid-beir":
        command_eval_hybrid_beir(args)
        return
    if args.command == "export" and args.export_mode == "claims-csv":
        command_export_claims_csv(args)
        return
    if args.command == "export" and args.export_mode == "paper-citations":
        command_export_paper_citations(args)
        return
    raise SystemExit("Combinacion de comando no soportada.")


def prompt_value(prompt: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    value = input(f"{prompt}{suffix}: ").strip()
    if not value and default is not None:
        return default
    return value


def prompt_args_for_option(option_key: str) -> list[str]:
    if option_key == "1":
        data_dir = prompt_value("Data dir", str(DEFAULT_DATA_DIR))
        index_path = prompt_value("Index path", str(DEFAULT_INDEX_PATH))
        return ["index", "sparse", "--data-dir", data_dir, "--index-path", index_path]

    if option_key == "2":
        parquet_path = prompt_value("Claims Parquet", "data/claims_embedded.parquet")
        collection = prompt_value("Collection", DEFAULT_COLLECTION)
        qdrant_url = prompt_value("Qdrant URL", DEFAULT_QDRANT_URL)
        limit = prompt_value("Limit (blank = all)", "")
        args = [
            "index",
            "qdrant",
            "--parquet-path",
            parquet_path,
            "--collection",
            collection,
            "--qdrant-url",
            qdrant_url,
        ]
        if limit:
            args.extend(["--limit", limit])
        recreate = prompt_value("Recreate collection? (y/N)", "n").lower()
        if recreate == "y":
            args.append("--recreate")
        return args

    if option_key == "3":
        index_path = prompt_value("Index path", str(DEFAULT_INDEX_PATH))
        query = prompt_value("Query text")
        top_k = prompt_value("Top-k", "5")
        as_json = prompt_value("Output JSON? (y/N)", "n").lower()
        args = [
            "query",
            "sparse",
            "--index-path",
            index_path,
            "--query",
            query,
            "--top-k",
            top_k,
        ]
        if as_json == "y":
            args.append("--json")
        return args

    if option_key == "4":
        query = prompt_value("Query text")
        collection = prompt_value("Collection", DEFAULT_COLLECTION)
        qdrant_url = prompt_value("Qdrant URL", DEFAULT_QDRANT_URL)
        top_k = prompt_value("Top-k", "5")
        as_json = prompt_value("Output JSON? (y/N)", "n").lower()
        args = [
            "query",
            "dense",
            "--query",
            query,
            "--collection",
            collection,
            "--qdrant-url",
            qdrant_url,
            "--top-k",
            top_k,
        ]
        if as_json == "y":
            args.append("--json")
        return args

    if option_key == "5":
        index_path = prompt_value("Index path", str(DEFAULT_INDEX_PATH))
        query = prompt_value("Query text")
        collection = prompt_value("Collection", DEFAULT_COLLECTION)
        qdrant_url = prompt_value("Qdrant URL", DEFAULT_QDRANT_URL)
        top_k = prompt_value("Top-k", "5")
        rank_constant = prompt_value("RRF rank constant", "60")
        args = [
            "query",
            "hybrid",
            "--index-path",
            index_path,
            "--query",
            query,
            "--collection",
            collection,
            "--qdrant-url",
            qdrant_url,
            "--top-k",
            top_k,
            "--rank-constant",
            rank_constant,
        ]
        as_json = prompt_value("Output JSON? (y/N)", "n").lower()
        if as_json == "y":
            args.append("--json")
        return args

    if option_key == "6":
        index_path = prompt_value("Index path", str(DEFAULT_INDEX_PATH))
        eval_path = prompt_value("Eval path", str(DEFAULT_EVAL_PATH))
        top_k = prompt_value("Top-k", "5")
        return [
            "eval",
            "sparse",
            "--index-path",
            index_path,
            "--eval-path",
            eval_path,
            "--top-k",
            top_k,
        ]

    if option_key == "7":
        eval_path = prompt_value("Eval path", str(DEFAULT_EVAL_PATH))
        collection = prompt_value("Collection", DEFAULT_COLLECTION)
        qdrant_url = prompt_value("Qdrant URL", DEFAULT_QDRANT_URL)
        top_k = prompt_value("Top-k", "5")
        return [
            "eval",
            "dense",
            "--eval-path",
            eval_path,
            "--collection",
            collection,
            "--qdrant-url",
            qdrant_url,
            "--top-k",
            top_k,
        ]

    if option_key == "8":
        index_path = prompt_value("Index path", str(DEFAULT_INDEX_PATH))
        eval_path = prompt_value("Eval path", str(DEFAULT_EVAL_PATH))
        collection = prompt_value("Collection", DEFAULT_COLLECTION)
        qdrant_url = prompt_value("Qdrant URL", DEFAULT_QDRANT_URL)
        top_k = prompt_value("Top-k", "5")
        rank_constant = prompt_value("RRF rank constant", "60")
        return [
            "eval",
            "hybrid",
            "--index-path",
            index_path,
            "--eval-path",
            eval_path,
            "--collection",
            collection,
            "--qdrant-url",
            qdrant_url,
            "--top-k",
            top_k,
            "--rank-constant",
            rank_constant,
        ]

    if option_key == "9":
        output_dir = prompt_value(
            "BEIR output dir",
            "data/beir/2026-05-17__claims-v1__bge-m3__eval-v1",
        )
        return ["eval", "generate-beir", "--output-dir", output_dir]

    if option_key == "10":
        index_path = prompt_value("Index path", str(DEFAULT_INDEX_PATH))
        beir_dir = prompt_value("BEIR dir", str(DEFAULT_BEIR_DIR))
        k_values = prompt_value("k-values (space separated)", "1 3 5 10")
        return [
            "eval",
            "sparse-beir",
            "--index-path",
            index_path,
            "--beir-dir",
            beir_dir,
            "--k-values",
            *k_values.split(),
        ]

    if option_key == "11":
        beir_dir = prompt_value("BEIR dir", str(DEFAULT_BEIR_DIR))
        collection = prompt_value("Collection", DEFAULT_COLLECTION)
        qdrant_url = prompt_value("Qdrant URL", DEFAULT_QDRANT_URL)
        k_values = prompt_value("k-values (space separated)", "1 3 5 10")
        return [
            "eval",
            "dense-beir",
            "--beir-dir",
            beir_dir,
            "--collection",
            collection,
            "--qdrant-url",
            qdrant_url,
            "--k-values",
            *k_values.split(),
        ]

    if option_key == "12":
        index_path = prompt_value("Index path", str(DEFAULT_INDEX_PATH))
        beir_dir = prompt_value("BEIR dir", str(DEFAULT_BEIR_DIR))
        collection = prompt_value("Collection", DEFAULT_COLLECTION)
        qdrant_url = prompt_value("Qdrant URL", DEFAULT_QDRANT_URL)
        rank_constant = prompt_value("RRF rank constant", "60")
        k_values = prompt_value("k-values (space separated)", "1 3 5 10")
        return [
            "eval",
            "hybrid-beir",
            "--index-path",
            index_path,
            "--beir-dir",
            beir_dir,
            "--collection",
            collection,
            "--qdrant-url",
            qdrant_url,
            "--rank-constant",
            rank_constant,
            "--k-values",
            *k_values.split(),
        ]

    if option_key == "13":
        data_dir = prompt_value("Data dir", str(DEFAULT_DATA_DIR))
        output = prompt_value("CSV output", str(DEFAULT_DATA_DIR / "claims.csv"))
        return ["export", "claims-csv", "--data-dir", data_dir, "--output", output]

    return []


def run_interactive_menu(parser: argparse.ArgumentParser) -> None:
    print("")
    print("| # | Option | Description |")
    print("|---|--------|-------------|")
    for key, label, description, _ in INTERACTIVE_OPTIONS:
        print(f"| {key} | {label} | {description} |")
    print("")

    selection = prompt_value("Choose an option", "0")
    if selection == "0":
        print("Exit.")
        return

    valid_options = {key for key, _, _, _ in INTERACTIVE_OPTIONS}
    if selection not in valid_options:
        raise SystemExit(f"Opcion invalida: {selection}")

    argv = prompt_args_for_option(selection)
    if not argv:
        print("Exit.")
        return

    args = parser.parse_args(argv)
    args.app_config = getattr(parser, "app_config")
    dispatch(args)


def main() -> None:
    load_dotenv()
    config_path = DEFAULT_CONFIG_PATH
    argv = sys.argv[1:]
    if "--config" in argv:
        index = argv.index("--config")
        if index + 1 >= len(argv):
            raise SystemExit("--config requiere una ruta YAML.")
        config_path = Path(argv[index + 1])
        argv = argv[:index] + argv[index + 2 :]

    app_config = load_app_config(config_path)
    parser = build_parser(app_config)
    parser.app_config = app_config  # type: ignore[attr-defined]
    if not argv:
        run_interactive_menu(parser)
        return

    args = parser.parse_args(argv)
    args.app_config = app_config
    dispatch(args)
