from __future__ import annotations

import unittest

from src.eval.ragas_runner import build_id_evaluation_records
from src.eval.schemas import EvaluationExample


class RagasRunnerTests(unittest.TestCase):
    def test_builds_id_records_from_current_evaluation_contract(self) -> None:
        records = build_id_evaluation_records(
            examples=[
                EvaluationExample(
                    query_id="q-1",
                    query_text="Does creatine improve strength?",
                    relevant_doc_ids=["claim::paper::1"],
                    difficulty="easy",
                )
            ],
            search_fn=lambda query, top_k: {"results": [{"external_id": "claim::paper::1"}]},
            top_k=5,
        )
        self.assertEqual(records[0]["retrieved_context_ids"], ["claim::paper::1"])
        self.assertEqual(records[0]["reference_context_ids"], ["claim::paper::1"])
        self.assertEqual(records[0]["metadata"]["difficulty"], "easy")
