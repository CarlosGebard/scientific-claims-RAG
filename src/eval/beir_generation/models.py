from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_OUTPUT_DIR = Path("data/beir/2026-05-17__claims-v1__bge-m3__eval-v1")
DEFAULT_TOTAL_QUERIES = 200
DEFAULT_SINGLE_SPECIFICITY_COUNT = 180
DEFAULT_MULTI_RELEVANCE_COUNT = 20
DEFAULT_OPENAI_MODEL = "gpt-4o-2024-08-06"


@dataclass(frozen=True)
class ClaimRecord:
    id: str
    text: str


@dataclass(frozen=True)
class RetrievedDocument:
    id: str
    text: str


@dataclass(frozen=True)
class SyntheticBeirConfig:
    claims_parquet: Path
    output_dir: Path = DEFAULT_OUTPUT_DIR
    total_queries: int = DEFAULT_TOTAL_QUERIES
    single_specificity_count: int = DEFAULT_SINGLE_SPECIFICITY_COUNT
    multi_relevance_count: int = DEFAULT_MULTI_RELEVANCE_COUNT
    seed: int = 42
    split: str = "test"
    openai_model: str = DEFAULT_OPENAI_MODEL
    llm_temperature: float = 0.2
    llm_claim_batch_size: int = 5
    single_prompt_file: Path | None = None
    overwrite: bool = False
    qdrant_collection: str = "claims_bge_m3"
    qdrant_url: str = "http://localhost:6333"


@dataclass(frozen=True)
class GeneratedSingleQuery:
    target_id: str
    generated_query: str


@dataclass(frozen=True)
class GeneratedMultiQuery:
    target_ids: list[str]
    generated_query: str


@dataclass
class GenerationStats:
    corpus_size: int = 0
    query_count: int = 0
    qrels_count: int = 0
    single_query_count: int = 0
    multi_query_count: int = 0
    output_paths: dict[str, str] = field(default_factory=dict)
