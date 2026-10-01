from __future__ import annotations

import asyncio
import hmac
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status

from src.api.models import (
    EvidenceSearchRequest,
    EvidenceSearchResponse,
    EvidenceSearchResult,
    EvidenceCorpusStats,
    RetrievedEvidence,
    SearchMetadata,
)
from src.config import AppConfig, load_app_config
from src.indexing.canonical_evidence import HuggingFaceInferenceEmbeddingClient
from src.retrieval.evidence import CanonicalEvidenceRetriever
from src.telemetry.otlp import build_retrieval_telemetry


def create_app(config: AppConfig | None = None) -> FastAPI:
    app_config = config or load_app_config()
    telemetry = build_retrieval_telemetry(app_config.telemetry)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        telemetry.flush()

    app = FastAPI(
        title="victus-rag",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )
    app.state.telemetry = telemetry

    async def require_bearer(request: Request) -> None:
        expected = os.environ.get(app_config.evidence_api.token_env_var)
        header = request.headers.get("Authorization", "")
        supplied = header.removeprefix("Bearer ") if header.startswith("Bearer ") else ""
        if not expected or not supplied or not hmac.compare_digest(supplied, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )

    def build_retriever() -> CanonicalEvidenceRetriever:
        return CanonicalEvidenceRetriever(
            qdrant_url=app_config.qdrant.url,
            collection=app_config.evidence.collection,
            embedding_client=HuggingFaceInferenceEmbeddingClient(
                token_env_var=app_config.evidence.token_env_var,
                model_name=app_config.evidence.model_name,
                provider=app_config.evidence.inference_provider,
                timeout_seconds=app_config.evidence.timeout_seconds,
            ),
        )

    app.state.retriever_factory = build_retriever

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", dependencies=[Depends(require_bearer)])
    async def readyz() -> dict[str, str]:
        try:
            app.state.retriever_factory().client.get_collection(app_config.evidence.collection)
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Qdrant unavailable") from exc
        if not os.environ.get(app_config.evidence.token_env_var):
            raise HTTPException(status_code=503, detail="Embedding provider unavailable")
        return {"status": "ready"}

    @app.post(
        "/v1/evidence/search",
        response_model=EvidenceSearchResponse,
        dependencies=[Depends(require_bearer)],
    )
    async def search_evidence(body: EvidenceSearchRequest) -> EvidenceSearchResponse:
        if body.top_k > app_config.evidence_api.max_top_k:
            raise HTTPException(
                status_code=422,
                detail=f"top_k must be <= {app_config.evidence_api.max_top_k}",
            )
        request_id = f"ret_{uuid.uuid4().hex}"
        started = time.perf_counter()
        try:
            with app.state.telemetry.trace_retrieval(
                query=body.query,
                backend="qdrant-dense",
                top_k=body.top_k,
                pipeline_stage="retrieval.evidence_api",
            ) as span:
                payload = await asyncio.to_thread(
                    app.state.retriever_factory().search,
                    query=body.query,
                    top_k=body.top_k,
                    filters=body.filters.as_dict() if body.filters else None,
                )
                app.state.telemetry.record_payload(span, payload)
                _set_span_attribute(span, "retrieval.request_id", request_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except SystemExit as exc:
            raise HTTPException(status_code=503, detail="Retrieval backend unavailable") from exc

        results = [
            EvidenceSearchResult(
                rank=result["rank"],
                score=result["score"],
                evidence=RetrievedEvidence(
                    canonical_evidence_id=result["external_id"],
                    paper_id=result["paper_id"],
                    paper_title=result.get("paper_title"),
                    paper_year=result.get("paper_year"),
                    paper_doi=result.get("paper_doi"),
                    experiment_map_id=result["metadata"].get("experiment_map_id"),
                    experiment_scope_id=result["metadata"].get("experiment_scope_id"),
                    evidence_text=result["evidence_text"],
                    evidence_type=result["evidence_type"],
                    evidence_role_in_paper=result["metadata"].get("evidence_role_in_paper"),
                    assertion_type=result["metadata"].get("assertion_type"),
                    organism=result["metadata"].get("organism"),
                    population=result["population"],
                    intervention_or_exposure=result["intervention_or_exposure"],
                    comparator=result["comparator"],
                    outcomes=result["outcomes"],
                    duration=result["duration"],
                    timepoint=result["timepoint"],
                    quantitative_data=result["quantitative_data"],
                    source_block_ids=result["source_block_ids"],
                    observations=result["observations"],
                ),
            )
            for result in payload["results"]
        ]
        took_ms = round((time.perf_counter() - started) * 1000)
        _set_span_attribute(span, "retrieval.took_ms", took_ms)
        return EvidenceSearchResponse(
            request_id=request_id,
            results=results,
            metadata=SearchMetadata(
                index_version=app_config.evidence.collection,
                took_ms=took_ms,
            ),
        )

    @app.get(
        "/v1/evidence/stats",
        response_model=EvidenceCorpusStats,
        dependencies=[Depends(require_bearer)],
    )
    async def evidence_stats() -> EvidenceCorpusStats:
        try:
            payload = await asyncio.to_thread(
                app.state.retriever_factory().collection_stats,
            )
        except SystemExit as exc:
            raise HTTPException(status_code=503, detail="Evidence index unavailable") from exc
        return EvidenceCorpusStats.model_validate(payload)

    return app


def _set_span_attribute(span: Any, key: str, value: str | int) -> None:
    if span is not None and hasattr(span, "set_attribute"):
        span.set_attribute(key, value)
