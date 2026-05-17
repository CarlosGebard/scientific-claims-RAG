from __future__ import annotations

from typing import TYPE_CHECKING, Any

from src.retrieval.sparse import get_serialized_claims, search_index

if TYPE_CHECKING:
    from src.retrieval.dense import DenseRetriever
    from src.retrieval.hybrid import HybridRetriever

try:
    from beir.retrieval.search.base import BaseSearch
except ModuleNotFoundError:  # pragma: no cover - exercised only without dependency installed
    class BaseSearch:  # type: ignore[no-redef]
        pass


class CustomSparseBeirAdapter(BaseSearch):
    """Adapts the local sparse BM25 JSON index to the BEIR BaseSearch contract."""

    def __init__(self, index_document: dict[str, Any]):
        self.index_document = index_document
        self.indexed_ids = {
            claim["external_id"] for claim in get_serialized_claims(index_document)
        }

    def search(
        self,
        corpus: dict[str, dict[str, str]],
        queries: dict[str, str],
        top_k: int,
        score_function: str | None = None,
        **kwargs,
    ) -> dict[str, dict[str, float]]:
        allowed_doc_ids = set(corpus.keys()) & self.indexed_ids
        results: dict[str, dict[str, float]] = {}

        for query_id, query_text in queries.items():
            search_payload = search_index(
                index_document=self.index_document,
                query=query_text,
                top_k=top_k,
            )
            results[query_id] = {
                result["external_id"]: float(result["score"])
                for result in search_payload["results"]
                if result["external_id"] in allowed_doc_ids
            }

        return results

    def encode(self, corpus, queries, **kwargs) -> None:
        raise NotImplementedError("El adaptador sparse BEIR no usa embeddings.")

    def search_from_files(self, query_embeddings_file, corpus_embeddings_files, top_k, **kwargs):
        raise NotImplementedError("El adaptador sparse BEIR no usa embeddings serializados.")


class CustomDenseBeirAdapter(BaseSearch):
    """Adapts the Qdrant dense retriever to the BEIR BaseSearch contract."""

    def __init__(self, retriever: DenseRetriever):
        self.retriever = retriever
        self.indexed_ids = retriever.get_indexed_ids()

    def search(
        self,
        corpus: dict[str, dict[str, str]],
        queries: dict[str, str],
        top_k: int,
        score_function: str | None = None,
        **kwargs,
    ) -> dict[str, dict[str, float]]:
        allowed_doc_ids = set(corpus.keys()) & self.indexed_ids
        results: dict[str, dict[str, float]] = {}

        for query_id, query_text in queries.items():
            search_payload = self.retriever.search(query_text, top_k)
            results[query_id] = {
                result["external_id"]: float(result["score"])
                for result in search_payload["results"]
                if result["external_id"] in allowed_doc_ids
            }

        return results

    def encode(self, corpus, queries, **kwargs) -> None:
        raise NotImplementedError("El adaptador dense BEIR no expone embeddings serializados.")

    def search_from_files(self, query_embeddings_file, corpus_embeddings_files, top_k, **kwargs):
        raise NotImplementedError("El adaptador dense BEIR no usa embeddings serializados.")


class CustomHybridBeirAdapter(BaseSearch):
    """Adapts the hybrid sparse+dense retriever to the BEIR BaseSearch contract."""

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        self.indexed_ids = retriever.get_indexed_ids()

    def search(
        self,
        corpus: dict[str, dict[str, str]],
        queries: dict[str, str],
        top_k: int,
        score_function: str | None = None,
        **kwargs,
    ) -> dict[str, dict[str, float]]:
        allowed_doc_ids = set(corpus.keys()) & self.indexed_ids
        results: dict[str, dict[str, float]] = {}

        for query_id, query_text in queries.items():
            search_payload = self.retriever.search(query_text, top_k)
            results[query_id] = {
                result["external_id"]: float(result["score"])
                for result in search_payload["results"]
                if result["external_id"] in allowed_doc_ids
            }

        return results

    def encode(self, corpus, queries, **kwargs) -> None:
        raise NotImplementedError("El adaptador hybrid BEIR no expone embeddings serializados.")

    def search_from_files(self, query_embeddings_file, corpus_embeddings_files, top_k, **kwargs):
        raise NotImplementedError("El adaptador hybrid BEIR no usa embeddings serializados.")
