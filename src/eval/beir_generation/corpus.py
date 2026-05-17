from __future__ import annotations

from pathlib import Path

from src.config import ParquetContractConfig
from src.indexing.parquet_contract import require_pyarrow, validate_embedded_parquet_schema
from src.eval.beir_generation.models import ClaimRecord


def load_claim_universe(
    parquet_path: Path,
    contract: ParquetContractConfig,
) -> list[ClaimRecord]:
    _, pq = require_pyarrow()
    validate_embedded_parquet_schema(parquet_path, contract)
    table = pq.read_table(
        parquet_path,
        columns=[contract.id_column, contract.text_column],
    )
    claims = [
        ClaimRecord(
            id=str(row[contract.id_column]),
            text=str(row[contract.text_column]),
        )
        for row in table.to_pylist()
        if row.get(contract.id_column) and row.get(contract.text_column)
    ]
    if not claims:
        raise SystemExit(f"No se encontraron claims validas en {parquet_path}")
    return claims

