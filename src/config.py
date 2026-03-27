from __future__ import annotations

from pathlib import Path


DEFAULT_DATA_DIR = Path("data")
DEFAULT_CLAIMS_DIR = DEFAULT_DATA_DIR / "claims"
DEFAULT_INDEX_PATH = DEFAULT_DATA_DIR / "indexes" / "sparse_retrieval_v1.json"
DEFAULT_EVAL_PATH = DEFAULT_DATA_DIR / "eval" / "sparse_retrieval_v1_queries.json"
DEFAULT_BEIR_DIR = DEFAULT_DATA_DIR / "beir" / "claims_sparse_v1"
DEFAULT_ARTIFACTS_DIR = Path("artifacts")
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION = "claims_bge_m3"
DEFAULT_EMBEDDER_MODEL = "BAAI/bge-m3"
