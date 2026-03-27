from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_BEIR_DIR,
    DEFAULT_CLAIMS_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_DATA_DIR,
    DEFAULT_EMBEDDER_MODEL,
    DEFAULT_EVAL_PATH,
    DEFAULT_INDEX_PATH,
    DEFAULT_QDRANT_URL,
)
from src.eval.beir_dataset import export_beir_dataset
from src.eval.beir_runner import run_dense_beir_evaluation, run_sparse_beir_evaluation
from src.eval.runner import (
    evaluate_dense_retriever,
    evaluate_sparse_index,
    print_evaluation_results,
)
from src.exporters.claims_csv import export_claims_csv
from src.retrieval.dense import build_dense_retriever, print_search_results as print_dense_results
from src.indexing.upsert import index_claims_to_qdrant
from src.retrieval.sparse import build_sparse_index, load_index, print_search_results, search_index


INTERACTIVE_OPTIONS = [
    ("1", "Index Sparse", "Construye el indice sparse claim-centric", ["index", "sparse"]),
    ("2", "Index Dense", "Indexa claims con BGE-M3 en Qdrant", ["index", "dense"]),
    ("3", "Query Sparse", "Busca en el indice sparse local", ["query", "sparse"]),
    ("4", "Query Dense", "Busca en Qdrant con embeddings BGE-M3", ["query", "dense"]),
    ("5", "Eval Sparse", "Corre la evaluacion offline local", ["eval", "sparse"]),
    ("6", "Eval Dense", "Corre la evaluacion offline dense sobre Qdrant", ["eval", "dense"]),
    ("7", "Export BEIR", "Exporta el dataset local en formato BEIR", ["eval", "export-beir"]),
    ("8", "Eval Sparse BEIR", "Evalua el sparse retriever con la libreria BEIR", ["eval", "sparse-beir"]),
    ("9", "Eval Dense BEIR", "Evalua el dense retriever con la libreria BEIR", ["eval", "dense-beir"]),
    ("10", "Export Claims CSV", "Exporta claims a CSV con doi y claim_text", ["export", "claims-csv"]),
    ("0", "Exit", "Sale sin ejecutar nada", []),
]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CLI inicial para experimentacion de retrieval sobre scientific claims."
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
        default=DEFAULT_DATA_DIR,
        help="Directorio raiz de datos del proyecto.",
    )
    sparse_index_parser.add_argument(
        "--index-path",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="Ruta de salida para el indice sparse.",
    )

    dense_index_parser = index_subparsers.add_parser(
        "dense",
        help="Genera embeddings BGE-M3 de claims y hace upsert en Qdrant.",
    )
    dense_index_parser.add_argument(
        "--claims-dir",
        type=Path,
        default=DEFAULT_CLAIMS_DIR,
        help="Directorio con archivos *.claims.json.",
    )
    dense_index_parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help="Nombre de la coleccion en Qdrant.",
    )
    dense_index_parser.add_argument(
        "--qdrant-url",
        default=DEFAULT_QDRANT_URL,
        help="URL base de Qdrant.",
    )
    dense_index_parser.add_argument(
        "--model-name",
        default=DEFAULT_EMBEDDER_MODEL,
        help="Modelo de embeddings a cargar.",
    )
    dense_index_parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Tamano de batch para encode.",
    )
    dense_index_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limita la cantidad de claims procesados para pruebas rapidas.",
    )
    dense_index_parser.add_argument(
        "--recreate",
        action="store_true",
        help="Elimina y recrea la coleccion antes de insertar puntos.",
    )
    dense_index_parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Fuerza la carga del modelo solo desde cache local de Hugging Face.",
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
        default=DEFAULT_INDEX_PATH,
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

    dense_query_parser = query_subparsers.add_parser(
        "dense",
        help="Ejecuta una consulta dense sobre Qdrant usando BGE-M3.",
    )
    dense_query_parser.add_argument(
        "--query",
        required=True,
        help="Consulta libre a recuperar.",
    )
    dense_query_parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help="Nombre de la coleccion en Qdrant.",
    )
    dense_query_parser.add_argument(
        "--qdrant-url",
        default=DEFAULT_QDRANT_URL,
        help="URL base de Qdrant.",
    )
    dense_query_parser.add_argument(
        "--model-name",
        default=DEFAULT_EMBEDDER_MODEL,
        help="Modelo de embeddings a cargar.",
    )
    dense_query_parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Tamano de batch para encode.",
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
    dense_query_parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Fuerza la carga del modelo solo desde cache local de Hugging Face.",
    )

    eval_parser = subparsers.add_parser("eval", help="Corre evaluaciones offline.")
    eval_subparsers = eval_parser.add_subparsers(dest="eval_mode", required=True)

    sparse_eval_parser = eval_subparsers.add_parser(
        "sparse",
        help="Evalua el indice sparse con el dataset offline actual.",
    )
    sparse_eval_parser.add_argument(
        "--index-path",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="Ruta del indice sparse previamente construido.",
    )
    sparse_eval_parser.add_argument(
        "--eval-path",
        type=Path,
        default=DEFAULT_EVAL_PATH,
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
        default=DEFAULT_EVAL_PATH,
        help="Archivo JSON con consultas de evaluacion.",
    )
    dense_eval_parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help="Nombre de la coleccion en Qdrant.",
    )
    dense_eval_parser.add_argument(
        "--qdrant-url",
        default=DEFAULT_QDRANT_URL,
        help="URL base de Qdrant.",
    )
    dense_eval_parser.add_argument(
        "--model-name",
        default=DEFAULT_EMBEDDER_MODEL,
        help="Modelo de embeddings a cargar.",
    )
    dense_eval_parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Tamano de batch para encode.",
    )
    dense_eval_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Profundidad de corte para metricas.",
    )
    dense_eval_parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Fuerza la carga del modelo solo desde cache local de Hugging Face.",
    )

    export_beir_parser = eval_subparsers.add_parser(
        "export-beir",
        help="Exporta un dataset local en formato BEIR a partir de claims y relevancias.",
    )
    export_beir_parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directorio raiz de datos del proyecto.",
    )
    export_beir_parser.add_argument(
        "--eval-path",
        type=Path,
        default=DEFAULT_EVAL_PATH,
        help="Archivo JSON local con queries y relevancias.",
    )
    export_beir_parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_BEIR_DIR,
        help="Directorio de salida del dataset BEIR.",
    )
    export_beir_parser.add_argument(
        "--split",
        default="test",
        help="Split de qrels a exportar.",
    )

    sparse_beir_eval_parser = eval_subparsers.add_parser(
        "sparse-beir",
        help="Ejecuta evaluacion BEIR real usando el retriever sparse custom.",
    )
    sparse_beir_eval_parser.add_argument(
        "--index-path",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="Ruta del indice sparse previamente construido.",
    )
    sparse_beir_eval_parser.add_argument(
        "--beir-dir",
        type=Path,
        default=DEFAULT_BEIR_DIR,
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
        default=DEFAULT_ARTIFACTS_DIR,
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
        default=DEFAULT_BEIR_DIR,
        help="Directorio del dataset exportado en formato BEIR.",
    )
    dense_beir_eval_parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help="Nombre de la coleccion en Qdrant.",
    )
    dense_beir_eval_parser.add_argument(
        "--qdrant-url",
        default=DEFAULT_QDRANT_URL,
        help="URL base de Qdrant.",
    )
    dense_beir_eval_parser.add_argument(
        "--model-name",
        default=DEFAULT_EMBEDDER_MODEL,
        help="Modelo de embeddings a cargar.",
    )
    dense_beir_eval_parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Tamano de batch para encode.",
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
        default=DEFAULT_ARTIFACTS_DIR,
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
    dense_beir_eval_parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Fuerza la carga del modelo solo desde cache local de Hugging Face.",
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
        default=DEFAULT_DATA_DIR,
        help="Directorio raiz de datos del proyecto.",
    )
    claims_csv_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_DATA_DIR / "claims.csv",
        help="Ruta de salida del CSV.",
    )

    return parser


def command_index_sparse(args: argparse.Namespace) -> None:
    payload = build_sparse_index(data_dir=args.data_dir, index_path=args.index_path)
    print(json.dumps(payload, indent=2))


def command_index_dense(args: argparse.Namespace) -> None:
    payload = index_claims_to_qdrant(
        claims_dir=args.claims_dir,
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        model_name=args.model_name,
        batch_size=args.batch_size,
        limit=args.limit,
        recreate=args.recreate,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(payload, indent=2))


def command_query_sparse(args: argparse.Namespace) -> None:
    index_document = load_index(args.index_path)
    payload = search_index(index_document=index_document, query=args.query, top_k=args.top_k)
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    print_search_results(payload)


def command_query_dense(args: argparse.Namespace) -> None:
    retriever = build_dense_retriever(
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        model_name=args.model_name,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
    )
    payload = retriever.search(query=args.query, top_k=args.top_k)
    if args.json:
        print(json.dumps(payload, indent=2))
        return
    print_dense_results(payload)


def command_eval_sparse(args: argparse.Namespace) -> None:
    index_document = load_index(args.index_path)
    payload = evaluate_sparse_index(
        index_document=index_document,
        eval_path=args.eval_path,
        top_k=args.top_k,
    )
    print_evaluation_results(payload)


def command_eval_dense(args: argparse.Namespace) -> None:
    retriever = build_dense_retriever(
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        model_name=args.model_name,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
    )
    payload = evaluate_dense_retriever(
        retriever=retriever,
        eval_path=args.eval_path,
        top_k=args.top_k,
    )
    print_evaluation_results(payload)


def command_eval_export_beir(args: argparse.Namespace) -> None:
    payload = export_beir_dataset(
        data_dir=args.data_dir,
        eval_path=args.eval_path,
        output_dir=args.output_dir,
        split=args.split,
    )
    print(json.dumps(payload, indent=2))


def command_eval_sparse_beir(args: argparse.Namespace) -> None:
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
    payload = run_dense_beir_evaluation(
        collection=args.collection,
        qdrant_url=args.qdrant_url,
        model_name=args.model_name,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
        beir_dir=args.beir_dir,
        split=args.split,
        k_values=args.k_values,
        artifacts_dir=args.artifacts_dir,
        save_rankings=not args.no_rankings,
        save_failure_analysis=not args.no_failure_analysis,
    )
    print(json.dumps(payload, indent=2))


def command_export_claims_csv(args: argparse.Namespace) -> None:
    payload = export_claims_csv(data_dir=args.data_dir, output_path=args.output)
    print(json.dumps(payload, indent=2))


def dispatch(args: argparse.Namespace) -> None:
    if args.command == "index" and args.index_mode == "sparse":
        command_index_sparse(args)
        return
    if args.command == "index" and args.index_mode == "dense":
        command_index_dense(args)
        return
    if args.command == "query" and args.query_mode == "sparse":
        command_query_sparse(args)
        return
    if args.command == "query" and args.query_mode == "dense":
        command_query_dense(args)
        return
    if args.command == "eval" and args.eval_mode == "sparse":
        command_eval_sparse(args)
        return
    if args.command == "eval" and args.eval_mode == "dense":
        command_eval_dense(args)
        return
    if args.command == "eval" and args.eval_mode == "export-beir":
        command_eval_export_beir(args)
        return
    if args.command == "eval" and args.eval_mode == "sparse-beir":
        command_eval_sparse_beir(args)
        return
    if args.command == "eval" and args.eval_mode == "dense-beir":
        command_eval_dense_beir(args)
        return
    if args.command == "export" and args.export_mode == "claims-csv":
        command_export_claims_csv(args)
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
        claims_dir = prompt_value("Claims dir", str(DEFAULT_CLAIMS_DIR))
        collection = prompt_value("Collection", DEFAULT_COLLECTION)
        qdrant_url = prompt_value("Qdrant URL", DEFAULT_QDRANT_URL)
        limit = prompt_value("Limit (blank = all)", "")
        args = [
            "index",
            "dense",
            "--claims-dir",
            claims_dir,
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

    if option_key == "6":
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

    if option_key == "7":
        data_dir = prompt_value("Data dir", str(DEFAULT_DATA_DIR))
        eval_path = prompt_value("Eval path", str(DEFAULT_EVAL_PATH))
        output_dir = prompt_value("BEIR output dir", str(DEFAULT_BEIR_DIR))
        split = prompt_value("Split", "test")
        return [
            "eval",
            "export-beir",
            "--data-dir",
            data_dir,
            "--eval-path",
            eval_path,
            "--output-dir",
            output_dir,
            "--split",
            split,
        ]

    if option_key == "8":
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

    if option_key == "9":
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

    if option_key == "10":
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
    dispatch(args)


def main() -> None:
    parser = build_parser()
    if len(sys.argv) == 1:
        run_interactive_menu(parser)
        return

    args = parser.parse_args()
    dispatch(args)
