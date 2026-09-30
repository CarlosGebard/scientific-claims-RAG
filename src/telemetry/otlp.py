from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

from src.config import TelemetryConfig


@dataclass(frozen=True)
class RetrievalTelemetry:
    config: TelemetryConfig
    enabled: bool
    tracer: Any | None = None
    provider: Any | None = None

    def trace_retrieval(
        self,
        *,
        query: str,
        backend: str,
        top_k: int,
        pipeline_stage: str = "retrieval",
    ) -> Any:
        if not self.enabled or self.tracer is None:
            return nullcontext()

        return self.tracer.start_as_current_span(
            "rag.query",
            attributes={
                "app.pipeline_stage": pipeline_stage,
                "dataset.name": self.config.dataset_name,
                "user.query.length_words": count_words(query),
                "input.value": query,
                "openinference.span.kind": "RETRIEVER",
                "retrieval.backend": backend,
                "retrieval.top_k": top_k,
            },
        )

    def record_payload(self, span: Any, payload: dict[str, Any]) -> None:
        if not self.enabled or span is None or not hasattr(span, "set_attribute"):
            return

        results = payload.get("results", [])
        span.set_attribute("retrieval.result_count", int(payload.get("result_count", len(results))))
        span.set_attribute("retrieval.backend", str(payload.get("backend", "sparse-bm25")))
        if payload.get("collection"):
            span.set_attribute("retrieval.collection", str(payload["collection"]))
        if payload.get("query_provider"):
            span.set_attribute("retrieval.query_provider", str(payload["query_provider"]))
        if payload.get("dense_model_name"):
            span.set_attribute("retrieval.dense_model_name", str(payload["dense_model_name"]))

        for index, result in enumerate(results[: self.config.max_documents]):
            prefix = f"retrieval.documents.{index}.document"
            span.set_attribute(f"{prefix}.rank", int(result["rank"]))
            span.set_attribute(f"{prefix}.score", float(result["score"]))
            span.set_attribute(f"{prefix}.id", str(result["external_id"]))
            span.set_attribute(
                f"{prefix}.content",
                str(result.get("claim_text", result.get("evidence_text", ""))),
            )
            source_locator = result.get("source_locator")
            if source_locator is None:
                source_locator = ",".join(str(item) for item in result.get("source_block_ids", []))
            span.set_attribute(f"{prefix}.source_locator", str(source_locator))
            span.set_attribute(f"{prefix}.metadata", json.dumps(result.get("metadata", {})))

            grounding = result.get("grounding") or {}
            if not grounding and "support_section" in result:
                grounding = {
                    "support_section": result.get("support_section"),
                    "evidence_span": result.get("evidence_span"),
                }
            span.set_attribute(f"{prefix}.grounding", json.dumps(grounding, default=str))

    def trace_evaluation(
        self,
        *,
        evaluation_type: str,
        retriever: str,
        top_k: int,
    ) -> Any:
        if not self.enabled or self.tracer is None:
            return nullcontext()
        return self.tracer.start_as_current_span(
            "rag.eval",
            attributes={
                "app.pipeline_stage": "evaluation.ragas",
                "dataset.name": self.config.dataset_name,
                "evaluation.type": evaluation_type,
                "retrieval.backend": retriever,
                "retrieval.top_k": top_k,
            },
        )

    def record_evaluation(self, span: Any, payload: dict[str, Any]) -> None:
        if not self.enabled or span is None or not hasattr(span, "set_attribute"):
            return
        span.set_attribute("evaluation.query_count", int(payload["query_count"]))
        for name, value in payload["metrics"].items():
            span.set_attribute(f"evaluation.{name}", float(value))

    def flush(self) -> None:
        if self.provider is None:
            return
        self.provider.force_flush(timeout_millis=5000)


def build_retrieval_telemetry(
    config: TelemetryConfig,
    *,
    force_enabled: bool = False,
) -> RetrievalTelemetry:
    enabled = force_enabled or config.enabled
    if not enabled:
        return RetrievalTelemetry(config=config, enabled=False)

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "OpenTelemetry no esta instalado. Ejecuta `uv sync` para instalar las dependencias."
        ) from exc

    resource = Resource.create(
        {
            "service.name": config.service_name,
            "openinference.project.name": config.project_name,
        }
    )
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=config.otlp_endpoint, insecure=True)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return RetrievalTelemetry(
        config=config,
        enabled=True,
        tracer=trace.get_tracer(config.service_name),
        provider=provider,
    )


def count_words(text: str) -> int:
    return len([word for word in text.strip().split() if word])
