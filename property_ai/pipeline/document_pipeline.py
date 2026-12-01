"""
Document Review Pipeline & Orchestration Layer for Property AI.

Coordinates text extraction, dual-model classification, candidate field
extraction, safeguard evaluation, and candidate consolidation.
Decoupled from Streamlit UI for headless, CLI, or API operation.
"""

from __future__ import annotations

import csv
import hashlib
import io
from pathlib import Path
from typing import Any, Callable

from property_ai.classification import predict_document as classifier
from property_ai.extraction import property_ai_review as review
from property_ai.ingestion import document_ingestion
from property_ai.safeguards import document_safeguards


def unique_join(values: list[str], separator: str = " | ") -> str:
    """Join unique non-empty string values maintaining first occurrence order."""
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        value = str(value or "").strip()
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            output.append(value)
    return separator.join(output)


def consolidate_candidates(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Combine identical field/value/page candidates from both extractors."""
    grouped: dict[tuple[int, str, str], dict[str, Any]] = {}
    sources = [
        ("general_candidate_fields", "general_context_regex"),
        ("sale_deed_candidate_fields", "sale_deed_extractor.py"),
    ]

    for list_name, source_name in sources:
        candidates = report.get(list_name, []) or []
        for candidate in candidates:
            field = str(candidate.get("field", "unknown_field"))
            value = str(candidate.get("candidate_value", "") or "").strip()
            page_number = int(candidate.get("page_number", 0) or 0)
            if not value:
                continue

            key = (page_number, field.casefold(), value.casefold())
            row = grouped.get(key)
            if row is None:
                row = {
                    "candidate_id": hashlib.sha1(
                        "|".join(map(str, key)).encode("utf-8")
                    ).hexdigest()[:12],
                    "field": field,
                    "candidate_value": value,
                    "page_number": page_number,
                    "sources": [],
                    "methods": [],
                    "evidence": [],
                    "extractor_notes": [],
                }
                grouped[key] = row
            row["sources"].append(list_name)
            row["methods"].append(str(candidate.get("method", source_name) or source_name))
            evidence = str(candidate.get("evidence", "") or "").strip()
            note = str(candidate.get("review_note", "") or "").strip()
            if evidence:
                row["evidence"].append(evidence)
            if note:
                row["extractor_notes"].append(note)

    rows = list(grouped.values())
    rows.sort(
        key=lambda row: (
            row["page_number"],
            row["field"],
            row["candidate_value"].casefold(),
        )
    )
    for row in rows:
        row["sources"] = unique_join(row["sources"])
        row["methods"] = unique_join(row["methods"])
        row["evidence"] = unique_join(row["evidence"], separator="\n---\n")
        row["extractor_notes"] = unique_join(row["extractor_notes"])
    return rows


def create_review_csv(rows: list[dict[str, Any]]) -> str:
    """Convert human-review decision rows into CSV text."""
    if not rows:
        return ""
    buffer = io.StringIO(newline="")
    fieldnames = [
        "source_file",
        "document_sha256",
        "candidate_id",
        "page_number",
        "field",
        "original_candidate_value",
        "review_status",
        "corrected_value",
        "reviewer_note",
        "sources",
        "methods",
        "evidence",
        "reviewed_at_utc",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


class DocumentReviewPipeline:
    """Loose-coupled document screening pipeline orchestrator."""

    def __init__(
        self,
        ingest_fn: Callable[[bytes], list[dict[str, Any]]] | None = None,
        baseline_loader: Callable[[], Any] | None = None,
        transformer_loader: Callable[[], Any] | None = None,
    ):
        self.ingest_fn = ingest_fn or document_ingestion.extract_pdf_pages
        self.baseline_loader = baseline_loader or classifier.load_baseline
        self.transformer_loader = transformer_loader or classifier.load_transformer

    def process_pdf(self, uploaded_name: str, pdf_bytes: bytes) -> dict[str, Any]:
        """Execute end-to-end extraction, classification, and safeguard screening."""
        pdf_pages = self.ingest_fn(pdf_bytes)
        readable_pages = [p for p in pdf_pages if str(p.get("text", "")).strip()]
        if not readable_pages:
            raise ValueError(
                "No readable text was found in this PDF. Check that it is not blank, "
                "password-protected, or a damaged file, and verify Tesseract OCR."
            )

        # Load models
        baseline_model = self.baseline_loader()
        tokenizer, transformer_model, device, label_mapping = self.transformer_loader()

        page_results: list[dict[str, Any]] = []
        general_candidates: list[dict[str, Any]] = []
        sale_deed_candidates: list[dict[str, Any]] = []
        sale_deed_pages: list[int] = []

        for page_data in readable_pages:
            page_number = int(page_data.get("page_number", len(page_results) + 1))
            page_text = str(page_data.get("text", "") or "")

            prediction = classifier.classify_page(
                page_text,
                baseline_model,
                tokenizer,
                transformer_model,
                device,
                label_mapping,
            )

            baseline_label = review.get_baseline_label(prediction)
            baseline_score = review.get_baseline_score(prediction)
            bert_label = review.get_bert_label(prediction)
            bert_score = review.get_bert_score(prediction)
            classifier_status = review.get_classifier_status(prediction)
            explanation = review.explain_page_prediction(
                baseline_label,
                bert_label,
                classifier_status,
            )

            general_page_candidates = review.extract_candidates_from_page(
                page_text, page_number
            )
            general_candidates.extend(general_page_candidates)

            sale_deed_attempted = (
                baseline_label == "sale_deed" or bert_label == "sale_deed"
            )
            specialised_page_candidates: list[dict[str, Any]] = []
            if sale_deed_attempted:
                sale_deed_pages.append(page_number)
                specialised_page_candidates = review.extract_sale_deed_candidates_from_page(
                    page_text,
                    page_number,
                )
                sale_deed_candidates.extend(specialised_page_candidates)

            page_results.append(
                {
                    "page_number": page_number,
                    "extraction_method": page_data.get("extraction_method", "unknown"),
                    "word_count": len(page_text.split()),
                    "prediction": prediction,
                    "baseline_label": baseline_label,
                    "baseline_score": baseline_score,
                    "bert_label": bert_label,
                    "bert_score": bert_score,
                    "models_agree": baseline_label == bert_label,
                    "classifier_status": classifier_status,
                    "page_explanation": explanation,
                    "candidate_fields": general_page_candidates,
                    "sale_deed_extraction_attempted": sale_deed_attempted,
                    "sale_deed_candidate_fields": specialised_page_candidates,
                    "text": page_text,
                }
            )

        decision = review.classify_document_type(page_results)
        full_texts = [str(page.get("text", "") or "") for page in pdf_pages]

        report: dict[str, Any] = {
            "source_file": uploaded_name,
            "document_sha256": hashlib.sha256(pdf_bytes).hexdigest(),
            "document_status": decision.get("document_status", "unknown_or_needs_review"),
            "document_level_safeguard": "none",
            "reason": decision.get("reason", "Review required."),
            "agreed_document_type": decision.get("agreed_document_type"),
            "agreed_type_candidates": decision.get("agreed_type_candidates", []),
            "suggestions_passing_review_rules": decision.get(
                "suggestions_passing_review_rules", []
            ),
            "acceptance_rules_passed": bool(decision.get("acceptance_rules_passed", False)),
            "general_candidate_fields": general_candidates,
            "sale_deed_extraction_attempted": bool(sale_deed_pages),
            "sale_deed_pages": sale_deed_pages,
            "sale_deed_candidate_fields": sale_deed_candidates,
            "pages": page_results,
            "limitations": list(getattr(review, "LIMITATIONS", [])),
        }

        return document_safeguards.DocumentSafeguardEngine.evaluate_and_apply(
            report, full_texts
        )


# Global default pipeline instance
_default_pipeline = DocumentReviewPipeline()


def build_report(uploaded_name: str, pdf_bytes: bytes) -> dict[str, Any]:
    """Functional convenience entry point for building a document report."""
    return _default_pipeline.process_pdf(uploaded_name, pdf_bytes)
