from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG_PATH = Path("config/default.yaml")
DEFAULT_BEIR_GENERATION_CONFIG_PATH = Path("config/beir_generation.yaml")

DEFAULT_DATA_DIR = Path("data")
DEFAULT_CLAIMS_DIR = DEFAULT_DATA_DIR / "claims"
DEFAULT_INDEX_PATH = DEFAULT_DATA_DIR / "indexes" / "sparse_retrieval_v1.json"
DEFAULT_EVAL_PATH = DEFAULT_DATA_DIR / "eval" / "sparse_retrieval_v1_queries.json"
DEFAULT_BEIR_DIR = DEFAULT_DATA_DIR / "beir" / "claims_sparse_v1"
DEFAULT_ARTIFACTS_DIR = Path("artifacts")
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION = "claims_bge_m3"
DEFAULT_CLAIMS_PARQUET_PATH = DEFAULT_DATA_DIR / "claims_embedded.parquet"
DEFAULT_QUERIES_PARQUET_PATH = DEFAULT_DATA_DIR / "queries_embedded.parquet"
DEFAULT_LOCAL_MODEL_NAME = "BAAI/bge-m3"
DEFAULT_BEIR_GENERATION_DIR = DEFAULT_DATA_DIR / "beir" / "2026-05-17__claims-v1__bge-m3__eval-v1"


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path = DEFAULT_DATA_DIR
    claims_dir: Path = DEFAULT_CLAIMS_DIR
    sparse_index_path: Path = DEFAULT_INDEX_PATH
    eval_path: Path = DEFAULT_EVAL_PATH
    beir_dir: Path = DEFAULT_BEIR_DIR
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR


@dataclass(frozen=True)
class QdrantConfig:
    url: str = DEFAULT_QDRANT_URL
    collection: str = DEFAULT_COLLECTION


@dataclass(frozen=True)
class DenseConfig:
    claims_parquet_path: Path = DEFAULT_CLAIMS_PARQUET_PATH
    queries_parquet_path: Path = DEFAULT_QUERIES_PARQUET_PATH
    vector_distance: str = "cosine"
    batch_size: int = 256


@dataclass(frozen=True)
class ParquetContractConfig:
    id_column: str = "claim_id"
    text_column: str = "claim_text"
    embedding_column: str = "embedding"
    metadata_column: str = ""


@dataclass(frozen=True)
class HTTPProviderConfig:
    url: str = "http://localhost:8000/embed"
    timeout_seconds: float = 30.0
    headers: dict[str, str] = field(default_factory=dict)
    text_field: str = "input"


@dataclass(frozen=True)
class ParquetProviderConfig:
    path: Path = DEFAULT_QUERIES_PARQUET_PATH
    id_column: str = "id"
    text_column: str = "text"
    embedding_column: str = "embedding"
    metadata_column: str = ""


@dataclass(frozen=True)
class LocalProviderConfig:
    model_name: str = DEFAULT_LOCAL_MODEL_NAME
    device: str = "cpu"
    batch_size: int = 16
    normalize_embeddings: bool = True


@dataclass(frozen=True)
class QueryProviderConfig:
    mode: str = "LOCAL_SENTENCE_TRANSFORMERS"
    http: HTTPProviderConfig = field(default_factory=HTTPProviderConfig)
    local: LocalProviderConfig = field(default_factory=LocalProviderConfig)
    parquet: ParquetProviderConfig = field(default_factory=ParquetProviderConfig)


@dataclass(frozen=True)
class BeirGenerationConfig:
    output_dir: Path = DEFAULT_BEIR_GENERATION_DIR
    total_queries: int = 200
    single_specificity_count: int = 180
    multi_relevance_count: int = 20
    seed: int = 42
    split: str = "test"
    openai_model: str = "gpt-4o-2024-08-06"
    llm_temperature: float = 0.2
    llm_claim_batch_size: int = 5
    single_prompt_file: Path | None = None


@dataclass(frozen=True)
class AppConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    qdrant: QdrantConfig = field(default_factory=QdrantConfig)
    dense: DenseConfig = field(default_factory=DenseConfig)
    parquet_contract: ParquetContractConfig = field(default_factory=ParquetContractConfig)
    query_provider: QueryProviderConfig = field(default_factory=QueryProviderConfig)
    beir_generation: BeirGenerationConfig = field(default_factory=BeirGenerationConfig)
    config_path: Path | None = None


def _path(value: Any, default: Path) -> Path:
    if value is None:
        return default
    return Path(str(value))


def _mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise SystemExit("La configuracion YAML debe usar objetos/mappings en cada seccion.")
    return value


def _optional_path(value: Any) -> Path | None:
    if value in (None, ""):
        return None
    return Path(str(value))


def load_app_config(path: Path | str | None = None) -> AppConfig:
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if config_path.exists():
        loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        raw = _mapping(loaded)
    elif path is not None:
        raise SystemExit(f"No existe el archivo de configuracion: {config_path}")

    paths_raw = _mapping(raw.get("paths"))
    qdrant_raw = _mapping(raw.get("qdrant"))
    dense_raw = _mapping(raw.get("dense"))
    contract_raw = _mapping(raw.get("parquet_contract"))
    provider_raw = _mapping(raw.get("query_provider"))
    beir_generation_raw = load_beir_generation_raw(raw.get("beir_generation"))
    http_raw = _mapping(provider_raw.get("http"))
    local_raw = _mapping(provider_raw.get("local"))
    provider_parquet_raw = _mapping(provider_raw.get("parquet"))

    paths = PathsConfig(
        data_dir=_path(paths_raw.get("data_dir"), DEFAULT_DATA_DIR),
        claims_dir=_path(paths_raw.get("claims_dir"), DEFAULT_CLAIMS_DIR),
        sparse_index_path=_path(paths_raw.get("sparse_index_path"), DEFAULT_INDEX_PATH),
        eval_path=_path(paths_raw.get("eval_path"), DEFAULT_EVAL_PATH),
        beir_dir=_path(paths_raw.get("beir_dir"), DEFAULT_BEIR_DIR),
        artifacts_dir=_path(paths_raw.get("artifacts_dir"), DEFAULT_ARTIFACTS_DIR),
    )
    dense = DenseConfig(
        claims_parquet_path=_path(
            dense_raw.get("claims_parquet_path"), DEFAULT_CLAIMS_PARQUET_PATH
        ),
        queries_parquet_path=_path(
            dense_raw.get("queries_parquet_path"), DEFAULT_QUERIES_PARQUET_PATH
        ),
        vector_distance=str(dense_raw.get("vector_distance", "cosine")),
        batch_size=int(dense_raw.get("batch_size", 256)),
    )
    provider = QueryProviderConfig(
        mode=str(provider_raw.get("mode", "LOCAL_SENTENCE_TRANSFORMERS")).upper(),
        http=HTTPProviderConfig(
            url=str(http_raw.get("url", "http://localhost:8000/embed")),
            timeout_seconds=float(http_raw.get("timeout_seconds", 30.0)),
            headers={str(k): str(v) for k, v in _mapping(http_raw.get("headers")).items()},
            text_field=str(http_raw.get("text_field", "input")),
        ),
        local=LocalProviderConfig(
            model_name=str(local_raw.get("model_name", DEFAULT_LOCAL_MODEL_NAME)),
            device=str(local_raw.get("device", "cpu")),
            batch_size=int(local_raw.get("batch_size", 16)),
            normalize_embeddings=bool(local_raw.get("normalize_embeddings", True)),
        ),
        parquet=ParquetProviderConfig(
            path=_path(
                provider_parquet_raw.get("path"),
                dense.queries_parquet_path,
            ),
            id_column=str(provider_parquet_raw.get("id_column", "id")),
            text_column=str(provider_parquet_raw.get("text_column", "text")),
            embedding_column=str(provider_parquet_raw.get("embedding_column", "embedding")),
            metadata_column=str(provider_parquet_raw.get("metadata_column", "")),
        ),
    )

    return AppConfig(
        paths=paths,
        qdrant=QdrantConfig(
            url=str(qdrant_raw.get("url", DEFAULT_QDRANT_URL)),
            collection=str(qdrant_raw.get("collection", DEFAULT_COLLECTION)),
        ),
        dense=dense,
        parquet_contract=ParquetContractConfig(
            id_column=str(contract_raw.get("id_column", "claim_id")),
            text_column=str(contract_raw.get("text_column", "claim_text")),
            embedding_column=str(contract_raw.get("embedding_column", "embedding")),
            metadata_column=str(contract_raw.get("metadata_column", "")),
        ),
        query_provider=provider,
        beir_generation=BeirGenerationConfig(
            output_dir=_path(
                beir_generation_raw.get("output_dir"),
                DEFAULT_BEIR_GENERATION_DIR,
            ),
            total_queries=int(beir_generation_raw.get("total_queries", 200)),
            single_specificity_count=int(
                beir_generation_raw.get("single_specificity_count", 180)
            ),
            multi_relevance_count=int(beir_generation_raw.get("multi_relevance_count", 20)),
            seed=int(beir_generation_raw.get("seed", 42)),
            split=str(beir_generation_raw.get("split", "test")),
            openai_model=str(beir_generation_raw.get("openai_model", "gpt-4o-2024-08-06")),
            llm_temperature=float(beir_generation_raw.get("llm_temperature", 0.2)),
            llm_claim_batch_size=int(beir_generation_raw.get("llm_claim_batch_size", 5)),
            single_prompt_file=_optional_path(beir_generation_raw.get("single_prompt_file")),
        ),
        config_path=config_path if config_path.exists() else None,
    )


def load_beir_generation_raw(inline_config: Any = None) -> dict[str, Any]:
    if inline_config is not None:
        return _mapping(inline_config)
    if not DEFAULT_BEIR_GENERATION_CONFIG_PATH.exists():
        return {}
    loaded = yaml.safe_load(DEFAULT_BEIR_GENERATION_CONFIG_PATH.read_text(encoding="utf-8"))
    return _mapping(loaded)
