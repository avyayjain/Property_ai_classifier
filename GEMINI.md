# GEMINI.md — AI System Guide for Property AI

## Project Overview

**Property AI** is an AI-assisted document screening prototype designed to help reviewers inspect residential property document bundles in India (initial target: Delhi). It processes document bundles—such as Sale Deeds, Property Tax Receipts, and Encumbrance Certificates—extracts candidate information, flags cross-document discrepancies (e.g., mismatched property IDs, inconsistent dates, or divergent purchase consideration values), and presents findings for human verification.

> [!IMPORTANT]
> **Property AI is a screening aid, NOT a legal verification system.**
> - It does NOT establish title, legal ownership, authenticity, registration validity, or encumbrance freedom.
> - Extracted fields are strictly **candidates**, never verified facts.
> - Discrepancies flagged across documents are review cues for human inspectors, never automated legal conclusions.

---

## Non-Negotiable Engineering Principles

1. **Human-in-the-Loop Safeguard**:
   Every pipeline decision ends with a human reviewer. The tool never makes autonomous legal or ownership judgments.
2. **Model Disagreement as Signal**:
   When the dual document classifiers (TF-IDF baseline vs. fine-tuned BERT-Tiny) disagree on document type, the document **must be marked `needs_review` with agreed document type set to `Unresolved`**. Never pick the higher confidence score or hide classifier ambiguity.
3. **No Field Conflation**:
   Field types must never be compared across semantic boundaries. For example, a Property Identifier (`PROP-100`) must never be compared against an Assessment/Tax Identifier (`TAX-100`).
4. **Current Scope vs. Future Scope**:
   - **Current Implementation**: Digital PDF extraction (PyMuPDF), Tesseract OCR fallback, dual-model classification (TF-IDF + `prajjwal1/bert-tiny`), contextual candidate extraction, cross-document comparison (`document_bundle.py`), document safeguards, and Streamlit UI.
   - **Future Scope (Deferred)**: Multilingual / handwriting OCR benchmarking (Indra OCR), missing-document transaction checklist, blockchain permissioned hash storage. Do not implement future-scope items unless explicitly instructed.
5. **Synthetic Data Reality**:
   The current models and tests are developed and validated against synthetic documents (lab setting, TRL 3–4). Never claim production-level real-world accuracy without empirical benchmark evidence on authorized real-world records.

---

## Repository Structure & Core Modules

```text
Property_ai_classifier/
├── main.py                     # Streamlit web application & review UI
├── document_bundle.py          # Cross-document comparison & bundle consistency
├── property_ai_review.py       # Candidate field extraction & rule engine
├── sale_deed_extractor.py      # Specialised regex & pattern extractor for sale deeds
├── predict_document.py         # Dual classifier interface (TF-IDF & BERT-Tiny)
├── ocr_pipeline.py             # OCR fallback & text extraction orchestration
├── test_document_bundle.py     # Bundle comparison unit tests (6 standard test cases)
├── test_document_safeguards.py # Document-level safeguard regression tests
├── test_pdf_pipeline_smoke.py  # PDF ingestion smoke tests
├── test_property_ai_extraction.py # Candidate field extraction tests
├── test_synthetic_ocr_robustness.py # Tesseract degradation evaluation
├── packages.txt                # Streamlit Cloud system dependencies (tesseract-ocr)
├── requirements.txt            # Python dependencies
└── pytest.ini                  # Pytest test discovery configuration
```

---

## Key Developer & Agent Workflows

### 1. Environment Setup
```powershell
# Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 2. Running Test Suite
Always run pytest using the project virtual environment:
```powershell
& ".\.venv\Scripts\python.exe" -m pytest
```
All 62 tests across bundle comparison, document safeguards, candidate extraction, and OCR robustness should pass.

### 3. Launching Streamlit UI
```powershell
& ".\.venv\Scripts\streamlit.exe" run main.py
```

### 4. Tesseract OCR Configuration
If Tesseract is installed in a non-standard location on Windows, configure the environment variable:
```powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
```
On Debian/Ubuntu or Streamlit Community Cloud, `packages.txt` provides `tesseract-ocr` via `apt-get` (saved in UTF-8 without BOM).

---

## Guidance for Code Modifications

- **Preserve Documentation Integrity**: Maintain existing docstrings, boundary checks, and conservative limitations.
- **Maintain Decoupling**: Keep bundle comparison logic in [document_bundle.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/document_bundle.py) and extraction logic in [property_ai_review.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/property_ai_review.py); do not duplicate core logic into [main.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/main.py).
- **Type Annotations**: Always include `from __future__ import annotations` in Python modules to support clean type hints across Python 3.9 and 3.10+.
