from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.config import ParquetContractConfig


@dataclass(frozen=True)
class EmbeddedRecord:
    external_id: str
    text: str
    embedding: list[float]
    metadata: dict[str, Any]


def require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "La dependencia `pyarrow` es requerida para leer Parquet embebido. "
            "Instala el entorno con `uv sync` o ejecuta con `uv run`."
        ) from exc
    return pa, pq


def expected_claim_schema(contract: ParquetContractConfig):
    pa, _ = require_pyarrow()
    fields = [
        pa.field(contract.id_column, pa.string(), nullable=False),
        pa.field(contract.text_column, pa.string(), nullable=False),
        pa.field(contract.embedding_column, pa.list_(pa.float32()), nullable=False),
    ]
    if contract.metadata_column:
        fields.append(pa.field(contract.metadata_column, pa.struct([]), nullable=True))
    return pa.schema(fields)


def validate_embedded_parquet_schema(
    parquet_path: Path,
    contract: ParquetContractConfig,
) -> None:
    pa, pq = require_pyarrow()
    if not parquet_path.exists():
        raise SystemExit(f"No existe el archivo Parquet: {parquet_path}")

    schema = pq.ParquetFile(parquet_path).schema_arrow
    fields = {field.name: field for field in schema}
    required = [
        contract.id_column,
        contract.text_column,
        contract.embedding_column,
    ]
    if contract.metadata_column:
        required.append(contract.metadata_column)
    missing = [name for name in required if name not in fields]
    if missing:
        raise SystemExit(
            f"El Parquet {parquet_path} no cumple el contrato. "
            f"Columnas faltantes: {', '.join(missing)}."
        )

    if not _is_string_type(pa, fields[contract.id_column].type):
        raise SystemExit(f"La columna `{contract.id_column}` debe ser string.")
    if not _is_string_type(pa, fields[contract.text_column].type):
        raise SystemExit(f"La columna `{contract.text_column}` debe ser string.")

    embedding_type = fields[contract.embedding_column].type
    valid_embedding = pa.types.is_list(embedding_type) and (
        pa.types.is_float32(embedding_type.value_type)
        or pa.types.is_float64(embedding_type.value_type)
    )
    if not valid_embedding:
        raise SystemExit(
            f"La columna `{contract.embedding_column}` debe ser list<float32> o list<float64>."
        )

    if contract.metadata_column:
        metadata_type = fields[contract.metadata_column].type
        if not pa.types.is_struct(metadata_type):
            raise SystemExit(f"La columna `{contract.metadata_column}` debe ser struct.")


def _is_string_type(pa: Any, value: Any) -> bool:
    return pa.types.is_string(value) or pa.types.is_large_string(value)


def _metadata_to_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "as_py"):
        converted = value.as_py()
        return converted if isinstance(converted, dict) else {}
    return {}


def iter_embedded_records(
    parquet_path: Path,
    contract: ParquetContractConfig,
    limit: int | None = None,
    batch_size: int = 256,
) -> Iterable[list[EmbeddedRecord]]:
    _, pq = require_pyarrow()
    validate_embedded_parquet_schema(parquet_path, contract)
    parquet_file = pq.ParquetFile(parquet_path)
    emitted = 0
    columns = None
    if contract.metadata_column:
        columns = [
            contract.id_column,
            contract.text_column,
            contract.embedding_column,
            contract.metadata_column,
        ]

    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=columns):
        rows = batch.to_pylist()
        records: list[EmbeddedRecord] = []
        for row in rows:
            if limit is not None and emitted >= limit:
                break
            embedding = row[contract.embedding_column]
            if not embedding:
                raise SystemExit(
                    f"Registro sin embedding valido en {parquet_path}: "
                    f"{row.get(contract.id_column)}"
                )
            metadata = _metadata_to_dict(row.get(contract.metadata_column))
            if not contract.metadata_column:
                metadata = {
                    key: value
                    for key, value in row.items()
                    if key not in {
                        contract.id_column,
                        contract.text_column,
                        contract.embedding_column,
                    }
                }
            records.append(
                EmbeddedRecord(
                    external_id=str(row[contract.id_column]),
                    text=str(row[contract.text_column]),
                    embedding=[float(value) for value in embedding],
                    metadata=metadata,
                )
            )
            emitted += 1
        if records:
            yield records
        if limit is not None and emitted >= limit:
            break
