from __future__ import annotations

import os
import unittest
from dataclasses import replace

import httpx

from src.api.app import create_app
from src.config import EvidenceAPIConfig, TelemetryConfig, load_app_config
from src.telemetry.otlp import RetrievalTelemetry


class FakeRetriever:
    def collection_stats(self):
        return {
            "collection": "canonical_evidence_bge_m3_v1",
            "evidence_count": 12,
            "paper_count": 3,
        }

    def search(self, query: str, top_k: int, filters: dict[str, list[str]] | None = None):
        return {
            "results": [
                {
                    "rank": 1,
                    "score": 0.9,
                    "external_id": "canonical_evidence_1",
                    "paper_id": "paper_1",
                    "paper_title": "Creatine and strength",
                    "evidence_text": "Creatine improved strength.",
                    "evidence_type": "between_group_result",
                    "population": "adult humans",
                    "intervention_or_exposure": "creatine",
                    "comparator": "placebo",
                    "outcomes": ["strength"],
                    "duration": "8 weeks",
                    "timepoint": "8 weeks",
                    "source_block_ids": ["paper_1:b1"],
                    "observations": [],
                    "quantitative_data": {"summary": "p < 0.05"},
                    "metadata": {
                        "experiment_map_id": "map_1",
                        "experiment_scope_id": "scope_1",
                        "evidence_role_in_paper": "primary_result",
                        "assertion_type": "causal_effect",
                        "organism": "human",
                    },
                }
            ]
        }


class FakeSpan:
    def __init__(self) -> None:
        self.attributes: dict[str, object] = {}

    def set_attribute(self, key: str, value: object) -> None:
        self.attributes[key] = value


class FakeTelemetry:
    def __init__(self) -> None:
        self.trace_calls: list[dict[str, object]] = []
        self.payloads: list[dict[str, object]] = []
        self.span = FakeSpan()

    def trace_retrieval(self, **kwargs):
        self.trace_calls.append(kwargs)
        return _SpanContext(self.span)

    def record_payload(self, span, payload: dict[str, object]) -> None:
        self.payloads.append(payload)


class _SpanContext:
    def __init__(self, span: FakeSpan) -> None:
        self.span = span

    def __enter__(self) -> FakeSpan:
        return self.span

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None


class EvidenceAPITests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        os.environ["RAG_API_TOKEN"] = "test-token"
        config = replace(load_app_config(), evidence_api=EvidenceAPIConfig(max_top_k=10))
        self.app = create_app(config)
        self.app.state.retriever_factory = lambda: FakeRetriever()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test")

    async def asyncTearDown(self) -> None:
        await self.client.aclose()

    async def test_requires_bearer_token(self) -> None:
        response = await self.client.post("/v1/evidence/search", json={"query": "creatine"})
        self.assertEqual(response.status_code, 401)

    async def test_returns_retrieved_evidence_contract(self) -> None:
        response = await self.client.post(
            "/v1/evidence/search",
            headers={"Authorization": "Bearer test-token"},
            json={
                "query": "Does creatine improve strength?",
                "top_k": 8,
                "filters": {"organism": ["human"]},
            },
        )
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["request_id"].startswith("ret_"))
        evidence = body["results"][0]["evidence"]
        self.assertEqual(evidence["canonical_evidence_id"], "canonical_evidence_1")
        self.assertEqual(evidence["paper_title"], "Creatine and strength")
        self.assertEqual(evidence["intervention_or_exposure"], "creatine")
        self.assertEqual(body["metadata"]["retrieval_pipeline"], "dense_bge_m3_v1")

    async def test_returns_live_corpus_counts(self) -> None:
        response = await self.client.get(
            "/v1/evidence/stats",
            headers={"Authorization": "Bearer test-token"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "collection": "canonical_evidence_bge_m3_v1",
                "evidence_count": 12,
                "paper_count": 3,
            },
        )

    async def test_records_evidence_api_retrieval_trace(self) -> None:
        telemetry = FakeTelemetry()
        self.app.state.telemetry = telemetry

        response = await self.client.post(
            "/v1/evidence/search",
            headers={"Authorization": "Bearer test-token"},
            json={"query": "Does creatine improve strength?", "top_k": 1},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            telemetry.trace_calls,
            [
                {
                    "query": "Does creatine improve strength?",
                    "backend": "qdrant-dense",
                    "top_k": 1,
                    "pipeline_stage": "retrieval.evidence_api",
                }
            ],
        )
        self.assertEqual(len(telemetry.payloads), 1)
        self.assertGreaterEqual(telemetry.span.attributes["retrieval.took_ms"], 0)
        self.assertTrue(str(telemetry.span.attributes["retrieval.request_id"]).startswith("ret_"))

    def test_telemetry_records_canonical_evidence_content(self) -> None:
        span = FakeSpan()
        telemetry = RetrievalTelemetry(config=TelemetryConfig(), enabled=True)

        telemetry.record_payload(
            span,
            {
                "backend": "qdrant-dense",
                "collection": "canonical_evidence_bge_m3_v1",
                "results": [
                    {
                        "rank": 1,
                        "score": 0.9,
                        "external_id": "canonical_evidence_1",
                        "evidence_text": "Creatine improved strength.",
                        "source_block_ids": ["paper_1:b1"],
                        "metadata": {},
                    }
                ],
            },
        )

        self.assertEqual(
            span.attributes["retrieval.documents.0.document.content"],
            "Creatine improved strength.",
        )
        self.assertEqual(
            span.attributes["retrieval.documents.0.document.source_locator"], "paper_1:b1"
        )

    async def test_rejects_unknown_filter_and_large_top_k(self) -> None:
        headers = {"Authorization": "Bearer test-token"}
        invalid_filter = await self.client.post(
            "/v1/evidence/search",
            headers=headers,
            json={"query": "creatine", "filters": {"paper_id": ["paper_1"]}},
        )
        self.assertEqual(invalid_filter.status_code, 422)
        large_top_k = await self.client.post(
            "/v1/evidence/search",
            headers=headers,
            json={"query": "creatine", "top_k": 11},
        )
        self.assertEqual(large_top_k.status_code, 422)


if __name__ == "__main__":
    unittest.main()
