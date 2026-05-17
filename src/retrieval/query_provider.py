from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from src.config import AppConfig, ParquetContractConfig, QueryProviderConfig
from src.indexing.parquet_contract import (
    iter_embedded_records,
    validate_embedded_parquet_schema,
)


class QueryProvider(ABC):
    name: str

    @abstractmethod
    def embed_query(self, query: str, query_id: str | None = None) -> list[float]:
        """Return one dense vector for a query string."""


@dataclass
class HTTPQueryProvider(QueryProvider):
    url: str
    timeout_seconds: float = 30.0
    headers: dict[str, str] | None = None
    text_field: str = "input"
    name: str = "online-http"

    def embed_query(self, query: str, query_id: str | None = None) -> list[float]:
        payload: dict[str, Any] = {self.text_field: query}
        if query_id is not None:
            payload["id"] = query_id

        try:
            response = httpx.post(
                self.url,
                json=payload,
                headers=self.headers or {},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            raise SystemExit(
                "No se pudo obtener embedding de query via HTTP. "
                f"Provider={self.url}. Error original: {exc.__class__.__name__}: {exc}"
            ) from exc

        embedding = _extract_embedding(data)
        if not embedding:
            raise SystemExit(f"El provider HTTP no retorno un embedding valido: {self.url}")
        return embedding


class ParquetQueryProvider(QueryProvider):
    name = "offline-parquet"

    def __init__(
        self,
        parquet_path: Path,
        contract: ParquetContractConfig,
        batch_size: int = 512,
    ) -> None:
        validate_embedded_parquet_schema(parquet_path, contract)
        self.parquet_path = parquet_path
        self.contract = contract
        self._by_id: dict[str, list[float]] = {}
        self._by_text: dict[str, list[float]] = {}
        for records in iter_embedded_records(
            parquet_path=parquet_path,
            contract=contract,
            batch_size=batch_size,
        ):
            for record in records:
                self._by_id[record.external_id] = record.embedding
                self._by_text[record.text.strip()] = record.embedding

    def embed_query(self, query: str, query_id: str | None = None) -> list[float]:
        if query_id and query_id in self._by_id:
            return self._by_id[query_id]

        query_text = query.strip()
        if query_text in self._by_text:
            return self._by_text[query_text]

        raise SystemExit(
            "No se encontro embedding offline para la query. "
            f"query_id={query_id or 'n/a'}, parquet={self.parquet_path}"
        )


@dataclass
class LocalSentenceTransformersQueryProvider(QueryProvider):
    model_name: str = "BAAI/bge-m3"
    device: str = "cpu"
    batch_size: int = 16
    normalize_embeddings: bool = True
    name: str = "local-sentence-transformers"

    def __post_init__(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:
            raise SystemExit(
                "La dependencia `sentence-transformers` es requerida para "
                "LOCAL_SENTENCE_TRANSFORMERS. Ejecuta `uv sync`."
            ) from exc

        try:
            self._model = SentenceTransformer(self.model_name, device=self.device)
        except Exception as exc:
            raise SystemExit(
                "No se pudo cargar el modelo local de embeddings. "
                f"model={self.model_name}, device={self.device}. "
                f"Error original: {exc.__class__.__name__}: {exc}"
            ) from exc

    def embed_query(self, query: str, query_id: str | None = None) -> list[float]:
        try:
            embedding = self._model.encode(
                [query],
                batch_size=self.batch_size,
                normalize_embeddings=self.normalize_embeddings,
                convert_to_numpy=True,
                show_progress_bar=False,
            )[0]
        except Exception as exc:
            raise SystemExit(
                "No se pudo generar embedding local para la query. "
                f"Error original: {exc.__class__.__name__}: {exc}"
            ) from exc
        return embedding.astype("float32").tolist()


def build_query_provider(config: AppConfig) -> QueryProvider:
    provider = config.query_provider
    return build_query_provider_from_config(provider, config.parquet_contract)


def build_query_provider_from_config(
    provider: QueryProviderConfig,
    contract: ParquetContractConfig,
) -> QueryProvider:
    mode = provider.mode.upper()
    if mode == "ONLINE_HTTP":
        return HTTPQueryProvider(
            url=provider.http.url,
            timeout_seconds=provider.http.timeout_seconds,
            headers=provider.http.headers,
            text_field=provider.http.text_field,
        )
    if mode == "LOCAL_SENTENCE_TRANSFORMERS":
        return LocalSentenceTransformersQueryProvider(
            model_name=provider.local.model_name,
            device=provider.local.device,
            batch_size=provider.local.batch_size,
            normalize_embeddings=provider.local.normalize_embeddings,
        )
    if mode == "OFFLINE_PARQUET":
        query_contract = ParquetContractConfig(
            id_column=provider.parquet.id_column,
            text_column=provider.parquet.text_column,
            embedding_column=provider.parquet.embedding_column,
            metadata_column=provider.parquet.metadata_column,
        )
        return ParquetQueryProvider(
            parquet_path=provider.parquet.path,
            contract=query_contract,
        )
    raise SystemExit(
        "Modo de query_provider no soportado. "
        "Usa ONLINE_HTTP, LOCAL_SENTENCE_TRANSFORMERS u OFFLINE_PARQUET."
    )


def _extract_embedding(data: Any) -> list[float]:
    if isinstance(data, dict):
        if isinstance(data.get("embedding"), list):
            return [float(value) for value in data["embedding"]]
        if isinstance(data.get("vector"), list):
            return [float(value) for value in data["vector"]]
        items = data.get("data")
        if isinstance(items, list) and items:
            first = items[0]
            if isinstance(first, dict) and isinstance(first.get("embedding"), list):
                return [float(value) for value in first["embedding"]]
    if isinstance(data, list):
        return [float(value) for value in data]
    return []
