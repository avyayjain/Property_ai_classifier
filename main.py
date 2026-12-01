from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF
import pytesseract
import streamlit as st
from PIL import Image

from property_ai.bundle.document_bundle import compare_document_bundle
from property_ai.classification import predict_document as classifier
from property_ai.extraction import property_ai_review as review
from property_ai.ingestion import document_ingestion
from property_ai.pipeline import document_pipeline


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "review_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REVIEW_STATUSES = ["needs_review", "confirmed", "corrected", "unresolved"]
SUPPORTED_TYPES = {"sale_deed", "property_tax_receipt", "encumbrance_certificate"}

# If Tesseract is installed in the standard Windows location, configure it.
# You can override this by setting the TESSERACT_CMD environment variable.
tesseract_override = os.environ.get("TESSERACT_CMD", "").strip()
if tesseract_override and Path(tesseract_override).exists():
    pytesseract.pytesseract.tesseract_cmd = tesseract_override
else:
    standard_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if standard_tesseract.exists():
        pytesseract.pytesseract.tesseract_cmd = str(standard_tesseract)


# ---------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------
def safe_filename(value: str, max_length: int = 80) -> str:
    """Make a user-supplied file name safe for local output files."""
    stem = Path(value or "uploaded_document").stem
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return (stem or "uploaded_document")[:max_length]


def unique_join(values: list[str], separator: str = " | ") -> str:
    output: list[str] = []
    seen: set[str] = set()
    for value in values:
        value = str(value or "").strip()
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            output.append(value)
    return separator.join(output)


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


def extract_pdf_pages(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Read text from every PDF page; OCR pages with little/no embedded text."""
    return document_ingestion.extract_pdf_pages(pdf_bytes)


def get_value(data: dict, key: str, default: Any = "") -> Any:
    value = data.get(key, default)
    return default if value is None else value


def apply_document_safeguards(
    report: dict,
    *,
    manual_detected: bool,
    template_detected: bool,
    template_markers: list[str],
    synthetic_detected: bool,
    synthetic_markers: list[str],
) -> dict:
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


@st.cache_resource(show_spinner="Loading classification models...")
def load_cached_models():
    """Load baseline and transformer models once across Streamlit reruns."""
    baseline = classifier.load_baseline()
    transformer_bundle = classifier.load_transformer()
    return baseline, transformer_bundle


def build_report(uploaded_name: str, pdf_bytes: bytes) -> dict[str, Any]:
    """Classify pages and extract review-only candidate values."""
    baseline_model, (tokenizer, transformer_model, device, label_mapping) = load_cached_models()
    pipeline = document_pipeline.DocumentReviewPipeline(
        baseline_loader=lambda: baseline_model,
        transformer_loader=lambda: (tokenizer, transformer_model, device, label_mapping),
    )
    return pipeline.process_pdf(uploaded_name, pdf_bytes)


def consolidate_candidates(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Combine identical field/value/page candidates from both extractors."""
    return document_pipeline.consolidate_candidates(report)


def create_review_csv(rows: list[dict[str, Any]]) -> str:
    """Convert human-review decisions to CSV text."""
    return document_pipeline.create_review_csv(rows)


def run_app():
    # ---------------------------------------------------------------------
    # Streamlit interface
    # ---------------------------------------------------------------------
    st.set_page_config(page_title="Property AI Document Review", page_icon="🏠", layout="wide")
    st.title("Property AI — Document Review")
    st.caption(
        "Experimental document classification and candidate extraction. "
        "Every extracted value must be checked against the original PDF."
    )

    with st.sidebar:
        st.subheader("Current capabilities")
        st.write("• PDF text-layer extraction with OCR fallback")
        st.write("• TF-IDF baseline + BERT-Tiny classification")
        st.write("• General and sale-deed candidate extraction")
        st.write("• Human review decisions saved to CSV")
        st.warning(
            "This app does not verify title, ownership, authenticity, registration validity, "
            "encumbrance status, or legal validity. Do not upload sensitive documents to a "
            "publicly exposed instance."
        )

    uploaded_files = st.file_uploader(
        "Upload one or more property documents (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload a document bundle to compare extracted candidate values. Each value remains unverified.",
    )

    if not uploaded_files:
        st.info("Upload one or more PDFs to start the review.")
        st.stop()
        return

    tab_labels = [f"{index + 1}. {safe_filename(file.name)}" for index, file in enumerate(uploaded_files)]
    if not tab_labels:
        return

    bundle_reports: list[dict[str, Any]] = []
    tabs = st.tabs(tab_labels)

    for file_index, (uploaded_file, tab) in enumerate(zip(uploaded_files, tabs), start=1):
        with tab:
            pdf_bytes = uploaded_file.getvalue()
            document_hash = hashlib.sha256(pdf_bytes).hexdigest()
            # Include index so duplicate copies of the same PDF get unique widget keys.
            review_key = f"{document_hash[:12]}_{file_index}"

            with st.spinner(f"Processing {uploaded_file.name}: reading pages, classifying, and extracting candidates..."):
                try:
                    report = build_report(uploaded_file.name, pdf_bytes)
                    bundle_reports.append({"source_file": uploaded_file.name, "report": report})
                except Exception as exc:
                    st.error(f"Document processing failed for {uploaded_file.name}: {exc}")
                    st.exception(exc)
                    continue

            # Save the machine-generated report separately from human decisions.
            report_path = OUTPUT_DIR / f"{safe_filename(uploaded_file.name)}_{review_key}_review.json"
            report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

            st.subheader("Document-level result")
            col1, col2, col3 = st.columns(3)
            col1.metric("Overall status", str(report.get("document_status", "unknown_or_needs_review")))
            col2.metric("Agreed type", str(report.get("agreed_document_type") or "Unresolved"))
            col3.metric("Pages processed", len(report.get("pages", [])))
            st.write(report.get("reason", "No explanation returned."))
            if report.get("document_level_safeguard") != "none":
                st.warning(f"Document safeguard triggered: {report['document_level_safeguard']}")

            st.subheader("Page-level classification")
            page_summary = []
            for page_result in report.get("pages", []):
                page_summary.append(
                    {
                        "Page": page_result.get("page_number"),
                        "Text extraction": page_result.get("extraction_method"),
                        "Words": page_result.get("word_count"),
                        "TF-IDF label": page_result.get("baseline_label"),
                        "TF-IDF score": page_result.get("baseline_score"),
                        "BERT label": page_result.get("bert_label"),
                        "BERT score": page_result.get("bert_score"),
                        "Models agree": page_result.get("models_agree"),
                        "Page status": page_result.get("classifier_status"),
                    }
                )
            if page_summary:
                st.dataframe(page_summary, width="stretch", hide_index=True)
            else:
                st.warning("No page-level classification results are available.")

            st.download_button(
                "Download machine-generated review JSON",
                data=json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8"),
                file_name=f"{safe_filename(uploaded_file.name)}_review.json",
                mime="application/json",
            )

            st.subheader("Consolidated candidate fields")
            candidates = consolidate_candidates(report)
            if not candidates:
                st.info("No candidate fields were extracted. This does not mean the document contains none.")
            else:
                st.write(
                    "Matching values from the general and specialised extractors are combined into one row. "
                    "The AI value remains unchanged; any correction is stored separately."
                )
                display_rows = [
                    {
                        "Page": row["page_number"],
                        "Field": row["field"],
                        "AI candidate": row["candidate_value"],
                        "Extractors": row["methods"],
                        "Consolidated from": row["sources"],
                    }
                    for row in candidates
                ]
                st.dataframe(display_rows, width="stretch", hide_index=True)

                st.subheader("Human-based decisions")
                st.write(
                    "Check the PDF itself before choosing `confirmed`. Select `corrected` only when you "
                    "can enter a value supported by the source document. Use `unresolved` when the evidence "
                    "is unclear and `needs_review` when you have not finished checking."
                )

                with st.form(f"human_review_form_{review_key}"):
                    submitted_decisions: list[dict[str, Any]] = []
                    for index, candidate in enumerate(candidates):
                        widget_prefix = f"{review_key}_{candidate['candidate_id']}"
                        st.markdown(f"#### {index + 1}. {candidate['field']} — page {candidate['page_number']}")
                        st.write(f"**AI candidate:** `{candidate['candidate_value']}`")
                        st.caption(f"Extractors: {candidate['methods']} | Sources: {candidate['sources']}")
                        with st.expander("View evidence and extractor notes", expanded=False):
                            st.text(candidate["evidence"] or "No evidence snippet was returned.")
                            if candidate["extractor_notes"]:
                                st.caption(candidate["extractor_notes"])

                        left, middle, right = st.columns([1, 1.4, 2])
                        with left:
                            status = st.selectbox(
                                "Review status",
                                options=REVIEW_STATUSES,
                                index=0,
                                key=f"status_{widget_prefix}",
                            )
                        with middle:
                            corrected_value = st.text_input(
                                "Corrected value (only if corrected)",
                                key=f"corrected_{widget_prefix}",
                            )
                        with right:
                            reviewer_note = st.text_input(
                                "Reviewer note",
                                key=f"note_{widget_prefix}",
                            )

                        submitted_decisions.append(
                            {
                                "source_file": uploaded_file.name,
                                "document_sha256": document_hash,
                                "candidate_id": candidate["candidate_id"],
                                "page_number": candidate["page_number"],
                                "field": candidate["field"],
                                "original_candidate_value": candidate["candidate_value"],
                                "review_status": status,
                                "corrected_value": corrected_value.strip(),
                                "reviewer_note": reviewer_note.strip(),
                                "sources": candidate["sources"],
                                "methods": candidate["methods"],
                                "evidence": candidate["evidence"],
                                "reviewed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            }
                        )
                        st.divider()

                    submitted = st.form_submit_button("Save human-review decisions", type="primary")

                if submitted:
                    invalid_rows = [
                        row for row in submitted_decisions
                        if row["review_status"] == "corrected" and not row["corrected_value"]
                    ]
                    if invalid_rows:
                        st.error(
                            "For every row marked `corrected`, enter a corrected value. "
                            "No decisions were saved; amend those rows and submit again."
                        )
                    else:
                        csv_text = create_review_csv(submitted_decisions)
                        decisions_path = OUTPUT_DIR / f"{safe_filename(uploaded_file.name)}_{review_key}_human_review.csv"
                        decisions_path.write_text(csv_text, encoding="utf-8-sig", newline="")
                        st.session_state[f"saved_csv_{review_key}"] = csv_text
                        st.session_state[f"saved_path_{review_key}"] = str(decisions_path)
                        st.success(f"Human-review decisions saved to: {decisions_path}")

                saved_csv = st.session_state.get(f"saved_csv_{review_key}")
                if saved_csv:
                    st.download_button(
                        "Download human-review decisions (CSV)",
                        data=saved_csv.encode("utf-8-sig"),
                        file_name=f"{safe_filename(uploaded_file.name)}_human_review.csv",
                        mime="text/csv",
                        key=f"download_review_{review_key}",
                    )

            with st.expander("Extracted page text", expanded=False):
                for page_result in report.get("pages", []):
                    st.markdown(f"**Page {page_result.get('page_number')}** — {page_result.get('extraction_method')}")
                    st.text_area(
                        f"OCR/text page {page_result.get('page_number')}",
                        value=str(page_result.get("text", "") or ""),
                        height=180,
                        key=f"page_text_{review_key}_{page_result.get('page_number')}",
                    )

            with st.expander("Limitations", expanded=False):
                for limitation in report.get("limitations", []):
                    st.write(f"• {limitation}")

            st.caption(
                "Human-review decisions are saved separately from model output. The review CSV records "
                "decisions for the current submission; this version does not automatically reload prior "
                "CSV decisions into the form on a new app session."
            )

    if len(bundle_reports) > 1:
        st.subheader("Cross-document consistency review")
        st.caption(
            "These checks compare extracted candidate values only. A match does not establish truth, "
            "and a difference is a prompt for human review—not a legal conclusion."
        )
        comparison_rows = compare_document_bundle(bundle_reports)
        if comparison_rows:
            st.dataframe(comparison_rows, width="stretch", hide_index=True)
            if any(row["status"] == "potential_discrepancy" for row in comparison_rows):
                st.warning("Potential inconsistencies were found. Inspect the cited source pages before making any decision.")
            else:
                st.info("No differences were detected among the compared fields. Missing fields are not treated as matches.")
        else:
            st.info("No comparable candidate fields were found in at least two documents.")
    else:
        st.info("Upload at least two documents to run cross-document consistency checks.")



if __name__ == "__main__":
    import sys
    from streamlit.runtime import exists as streamlit_runtime_exists
    if streamlit_runtime_exists():
        run_app()
    else:
        from streamlit.web import cli as stcli
        sys.exit(stcli.main(["run", str(Path(__file__).resolve())] + sys.argv[1:]))
