from __future__ import annotations

import unittest

from qdrant_client import QdrantClient, models

from src.indexing.canonical_evidence import (
    ensure_evidence_collection,
    existing_point_ids,
    extract_vectors,
    parse_canonical_evidence_row,
    point_id,
)
from src.indexing.paper_citations import PaperCitation


class CanonicalEvidenceTests(unittest.TestCase):
    def test_parses_payload_metadata(self) -> None:
        record = parse_canonical_evidence_row(
            {
                "canonical_evidence_id": "canonical_evidence_1",
                "paper_id": "paper_1",
                "evidence_text": "Diet reduced body weight.",
                "evidence_type": "between_group_result",
                "source_block_ids": '["paper_1:b1"]',
                "observations": '[]',
                "quantitative_data": '{"summary":"p = 0.01"}',
                "payload": '{"population":"adults","outcomes":["body weight"]}',
            }
        )
        self.assertEqual(record.metadata["population"], "adults")
        self.assertEqual(record.metadata["outcomes"], ["body weight"])
        self.assertEqual(record.source_block_ids, ["paper_1:b1"])

    def test_extract_vectors_accepts_hf_shapes(self) -> None:
        self.assertEqual(extract_vectors([[1, 2]]), [[1.0, 2.0]])
        self.assertEqual(
            extract_vectors({"data": [{"embedding": [1, 2]}]}), [[1.0, 2.0]]
        )

    def test_existing_points_are_found_by_deterministic_id(self) -> None:
        client = QdrantClient(":memory:")
        collection = "evidence_test"
        ensure_evidence_collection(client, collection, 2, "cosine", recreate=False)
        identifier = point_id("canonical_evidence_1")
        client.upsert(
            collection_name=collection,
            points=[models.PointStruct(id=identifier, vector=[1.0, 0.0], payload={})],
        )
        self.assertEqual(existing_point_ids(client, collection, [identifier]), {identifier})

    def test_citation_payload_is_required(self) -> None:
        from src.indexing.canonical_evidence import point_payload
        record = parse_canonical_evidence_row({"canonical_evidence_id":"e1","paper_id":"p1","evidence_text":"text","evidence_type":"other","source_block_ids":"[]","payload":"{}"})
        self.assertEqual(point_payload(record, "model", PaperCitation("p1", "Paper title"))["paper_title"], "Paper title")


if __name__ == "__main__":
    unittest.main()
