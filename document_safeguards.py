"""
Document-level safeguards for Property AI.

Identifies instructional manuals, blank form templates, and synthetic
test documents, applying conservative candidate suppression.
"""

from __future__ import annotations

import re
from typing import Any


def detect_document_template(
    page_texts: list[str],
) -> tuple[bool, list[str]]:
    """Detect explicit template indicators or strongly blank deed forms.

    A single word such as ``specimen`` is intentionally not enough: some
    populated synthetic test documents may contain that word in a disclaimer.
    """
    combined_text = "\n".join(
        str(text or "") for text in page_texts
    ).casefold()

    explicit_markers = (
        "model draft",
        "template",
        "sample document",
        "sample receipt",
        "illustrative only",
        "for illustration only",
        "may be customized according to",
        "blank form",
        "not for execution",
    )
    detected_markers = [
        marker for marker in explicit_markers
        if marker in combined_text
    ]

    # Repeated blank placeholders are supporting evidence only and are used
    # only with sale-deed context, not as a general-purpose rejection rule.
    placeholders = re.findall(r"\.{5,}|…{3,}|_{5,}", combined_text)
    sale_deed_context = (
        "sale deed" in combined_text
        and ("vendor" in combined_text or "vendee" in combined_text)
    )
    if (
        not detected_markers
        and sale_deed_context
        and len(placeholders) >= 8
    ):
        detected_markers.append("repeated_blank_placeholders")

    return bool(detected_markers), detected_markers


def detect_synthetic_document(
    page_texts: list[str],
) -> tuple[bool, list[str]]:
    """Detect explicit test-only or fictional-document wording."""
    combined_text = "\n".join(
        str(text or "") for text in page_texts
    ).casefold()

    markers = (
        "synthetic test",
        "synthetic document",
        "fictional data",
        "for software testing only",
        "not an official record",
        "no legal effect",
        "invented names",
    )
    detected_markers = [
        marker for marker in markers
        if marker in combined_text
    ]
    return bool(detected_markers), detected_markers


def detect_manual_or_guide(page_texts: list[str]) -> bool:
    """Conservative document-level safeguard for obvious instruction manuals."""
    combined = "\n".join(page_texts).casefold()
    phrases = (
        "user manual",
        "instruction manual",
        "operating manual",
        "technical manual",
        "service manual",
        "user guide",
        "how-to guide",
        "how to use this manual",
    )
    return any(phrase in combined for phrase in phrases)


def apply_document_safeguards(
    report: dict[str, Any],
    *,
    manual_detected: bool,
    template_detected: bool,
    template_markers: list[str],
    synthetic_detected: bool,
    synthetic_markers: list[str],
) -> dict[str, Any]:
    """Apply document-level safeguards to a completed review report.

    Manuals and blank templates have extracted candidates suppressed.
    Explicit synthetic documents retain candidates for software testing,
    but are not accepted as evidence of a real transaction.
    """
    def suppress_candidates(page_count_key: str) -> None:
        general = report.get("general_candidate_fields", []) or []
        deed = report.get("sale_deed_candidate_fields", []) or []
        report["suppressed_candidate_count"] = len(general) + len(deed)
        report["general_candidate_fields"] = []
        report["sale_deed_candidate_fields"] = []

        for page in report.get("pages", []) or []:
            page_general = page.get("candidate_fields", []) or []
            page_deed = page.get("sale_deed_candidate_fields", []) or []
            page[page_count_key] = len(page_general) + len(page_deed)
            page["candidate_fields"] = []
            page["sale_deed_candidate_fields"] = []

    # Priority 1: instructional manuals and guides.
    if manual_detected:
        report["document_status"] = "unknown_or_needs_review"
        report["document_level_safeguard"] = "instructional_manual_detected"
        report["reason"] = (
            "Instructional or manual wording was detected. "
            "Page-level predictions remain visible, but the overall "
            "document type is unresolved."
        )
        report["agreed_document_type"] = None
        report["agreed_type_candidates"] = []
        report["suggestions_passing_review_rules"] = []
        report["acceptance_rules_passed"] = False
        suppress_candidates("suppressed_manual_candidate_count")
        return report

    # Priority 2: blank templates.
    if template_detected:
        markers = ", ".join(template_markers) or "template indicators"
        report["document_status"] = "unknown_or_needs_review"
        report["document_level_safeguard"] = "document_template_detected"
        report["reason"] = (
            "Template or repeated blank-field indicators were detected: "
            f"{markers}. The overall document remains unresolved. "
            "Do not treat extracted values as completed transaction details."
        )
        report["agreed_document_type"] = None
        report["agreed_type_candidates"] = []
        report["suggestions_passing_review_rules"] = []
        report["acceptance_rules_passed"] = False
        suppress_candidates("suppressed_template_candidate_count")
        return report

    # Priority 3: populated synthetic test documents. Keep extracted values
    # for software testing, but never accept them as genuine property records.
    if synthetic_detected:
        markers = ", ".join(synthetic_markers) or "synthetic-document indicators"
        report["document_status"] = "unknown_or_needs_review"
        report["document_level_safeguard"] = "synthetic_test_document_detected"
        report["reason"] = (
            "Explicit synthetic or test-only wording was detected: "
            f"{markers}. Candidate fields are retained for software testing "
            "only. This document is not evidence of a real property transaction."
        )
        report["agreed_document_type"] = None
        report["agreed_type_candidates"] = []
        report["suggestions_passing_review_rules"] = []
        report["acceptance_rules_passed"] = False
        return report

    return report


class DocumentSafeguardEngine:
    """Encapsulates safeguard checks and report suppression logic."""

    @staticmethod
    def evaluate_and_apply(
        report: dict[str, Any],
        page_texts: list[str],
    ) -> dict[str, Any]:
        """Run all safeguards against page texts and apply outcome to report."""
        manual_detected = detect_manual_or_guide(page_texts)
        template_detected, template_markers = detect_document_template(page_texts)
        synthetic_detected, synthetic_markers = detect_synthetic_document(page_texts)

        return apply_document_safeguards(
            report,
            manual_detected=manual_detected,
            template_detected=template_detected,
            template_markers=template_markers,
            synthetic_detected=synthetic_detected,
            synthetic_markers=synthetic_markers,
        )
