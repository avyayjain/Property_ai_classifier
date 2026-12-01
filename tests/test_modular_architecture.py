"""
Unit tests for Property AI modular layers and loose coupling.

Verifies:
1. Ingestion layer isolation.
2. Safeguard engine isolation.
3. Pipeline orchestration with dependency injection (mock components).
"""

from __future__ import annotations

import unittest
from typing import Any

from property_ai.ingestion import document_ingestion
from property_ai.pipeline.document_pipeline import (
    DocumentReviewPipeline,
    consolidate_candidates,
    unique_join,
)
from property_ai.safeguards import document_safeguards


class ModularSafeguardTests(unittest.TestCase):
    def test_manual_detection_in_modular_engine(self):
        sample = ["User manual for Delhi property tax portal"]
        self.assertTrue(document_safeguards.detect_manual_or_guide(sample))

    def test_template_detection_in_modular_engine(self):
        sample = ["Model draft for sale deed: Vendor: _____ Vendee: _____ ..... ..... ..... ..... ..... ....."]
        detected, markers = document_safeguards.detect_document_template(sample)
        self.assertTrue(detected)
        self.assertIn("model draft", markers)

    def test_safeguard_engine_evaluate_and_apply(self):
        report = {
            "document_status": "candidate_for_manual_review",
            "document_level_safeguard": "none",
            "general_candidate_fields": [{"field": "test_field"}],
            "pages": [{"candidate_fields": [{"field": "test_field"}]}],
        }
        res = document_safeguards.DocumentSafeguardEngine.evaluate_and_apply(
            report, ["Operating manual for property registry"]
        )
        self.assertEqual(res["document_level_safeguard"], "instructional_manual_detected")
        self.assertEqual(res["general_candidate_fields"], [])


class LooseCouplingPipelineTests(unittest.TestCase):
    def test_pipeline_with_mock_ingestion_and_classifiers(self):
        """Verify the pipeline can run using dependency-injected mock components."""
        # Mock Ingestor returns 1 synthetic page
        def mock_ingest(pdf_bytes: bytes) -> list[dict[str, Any]]:
            return [
                {
                    "page_number": 1,
                    "text": "Sale Deed between Vendor Amit and Vendee Priya. Property PROP-001. Consideration 50,00,000.",
                    "extraction_method": "mock_layer",
                }
            ]

        import numpy as np
        import torch

        # Mock Baseline
        class MockBaseline:
            def predict(self, texts):
                return ["sale_deed"]

            def predict_proba(self, texts):
                return np.array([[0.1, 0.1, 0.8, 0.0]])

            @property
            def classes_(self):
                return ["encumbrance_certificate", "other_or_unknown", "sale_deed", "property_tax_receipt"]

        # Mock Transformer
        class MockTransformer:
            def __call__(self, **kwargs):
                return type("Outputs", (), {"logits": torch.tensor([[5.0, 0.0, 0.0, 0.0]])})()

            def eval(self):
                pass

            def to(self, device):
                return self

            config = type("Config", (), {"num_labels": 4, "id2label": {
                0: "sale_deed", 1: "property_tax_receipt", 2: "encumbrance_certificate", 3: "other_or_unknown"
            }})()

        class MockTokenizer:
            def __call__(self, *args, **kwargs):
                return {
                    "input_ids": torch.zeros((1, 10), dtype=torch.long),
                    "attention_mask": torch.ones((1, 10), dtype=torch.long),
                }

        pipeline = DocumentReviewPipeline(
            ingest_fn=mock_ingest,
            baseline_loader=lambda: MockBaseline(),
            transformer_loader=lambda: (
                MockTokenizer(),
                MockTransformer(),
                "cpu",
                {0: "sale_deed", 1: "property_tax_receipt", 2: "encumbrance_certificate", 3: "other_or_unknown"},
            ),
        )

        report = pipeline.process_pdf("test_deed.pdf", b"%PDF-dummy")
        self.assertEqual(report["source_file"], "test_deed.pdf")
        self.assertIn("pages", report)
        self.assertEqual(report["pages"][0]["extraction_method"], "mock_layer")

    def test_consolidate_candidates_deduplication(self):
        report = {
            "general_candidate_fields": [
                {"field": "seller_name_candidate", "candidate_value": "John Doe", "page_number": 1, "evidence": "Seller: John Doe"},
            ],
            "sale_deed_candidate_fields": [
                {"field": "seller_name_candidate", "candidate_value": "John Doe", "page_number": 1, "evidence": "Vendor: John Doe"},
            ],
        }
        rows = consolidate_candidates(report)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["candidate_value"], "John Doe")
        self.assertIn("general_candidate_fields | sale_deed_candidate_fields", rows[0]["sources"])


if __name__ == "__main__":
    unittest.main()
