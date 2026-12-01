# SPEC.md — Property AI System Specification

## 1. System Vision & Context

**Property AI** is an automated screening assistant designed to review residential property document bundles in India, with an initial regional focus on Delhi. 

Property transfers in India involve substantial paper documentation across multiple agencies. While the government's Digital India Land Records Modernization Programme (DILRMP) has digitized a high percentage of rural and urban land records, digitized scans are not automatically validated against each other. In practice, a registered deed records a transaction but is not a state-guaranteed title, requiring buyers and lawyers to manually audit earlier deeds, encumbrance certificates, and tax receipts.

Property AI provides automated extraction, classification, and cross-document comparison to help human reviewers detect discrepancies—such as divergent property IDs, mismatched party names, or contradictory consideration amounts—before legal execution.

---

## 2. Scope & Boundaries

### In-Scope (Current Implementation)
- **Document Formats**: Single and multi-page digital PDFs and image-only scanned PDFs.
- **Document Classes**:
  1. `sale_deed`: Conveyance / sale deeds executed between vendor and vendee.
  2. `property_tax_receipt`: Municipal assessment and tax payment receipts (e.g. MCD).
  3. `encumbrance_certificate`: Sub-registrar non-encumbrance / encumbrance statements.
  4. `other_or_unknown`: Out-of-scope or unclassifiable documents.
- **Pipeline Operations**:
  - Embedded text extraction with OCR fallback.
  - Dual-model page classification (TF-IDF baseline + PyTorch BERT-Tiny).
  - Document-level classification with model disagreement safeguard.
  - Contextual candidate extraction (dates, names, addresses, IDs, amounts).
  - Cross-document bundle consistency checking.
  - Document safeguards for instructional guides and blank templates.
  - Human review interactive UI and CSV/JSON export.

### Explicitly Out-of-Scope (Non-Goals & Future Scope)
- **Title Guarantee / Legal Verification**: The system does NOT determine legal ownership, validity of registration, or authenticity of seals and signatures.
- **Fraud Detection**: The system does not authenticate anti-counterfeiting features or detect forged papers.
- **Future Scope (Deferred per Case Study Section 8)**:
  - *Multilingual & Handwriting OCR*: Benchmarking Indra OCR vs Tesseract.
  - *Missing-Document Checklist*: Enforcing legal checklists per transaction type.
  - *Blockchain Ledger*: Storing document hashes on a permissioned distributed ledger.

---

## 3. Functional Requirements

### FR1: Ingestion & Text Extraction
- The system must accept one or more PDF files via upload.
- For each page, the system must attempt digital text extraction using PyMuPDF (`fitz`).
- If a page contains $< 8$ words, the system must render the page to a PNG image at $2.0\times$ matrix scaling and perform OCR using Tesseract (`pytesseract.image_to_string`, config `--psm 3`, language `eng`).
- The system must record the `extraction_method` per page (`pdf_text_layer` vs `tesseract_ocr`).

### FR2: Dual-Model Page Classification
- Each readable page must be classified independently by:
  1. A TF-IDF vectorizer + classifier pipeline.
  2. A fine-tuned `prajjwal1/bert-tiny` transformer model.
- Each model outputs a predicted class label and a confidence score.

### FR3: Model Disagreement Safeguard
- If TF-IDF and BERT-Tiny predict different classes on any page:
  - Document status must be set to `unknown_or_needs_review`.
  - Agreed document type must be set to `None`.
  - The system must display `Unresolved (Models Disagree)` to the user.
- The system must **never** pick the model with the higher confidence score when they disagree.

### FR4: Candidate Field Extraction
- Extracted values must be explicitly designated as **candidate fields**.
- Extract general candidates using contextual boundary regex:
  - `property_address_candidate`, `property_identifier_candidate`, `assessment_identifier_candidate`
  - `seller_name_candidate`, `buyer_name_candidate`, `owner_name_candidate`
  - `execution_date_candidate`, `registration_date_candidate`
  - `sale_consideration_candidate`, `tax_amount_candidate`, `total_paid_candidate`
- For pages classified as `sale_deed`, execute specialized extraction via [sale_deed_extractor.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/property_ai/extraction/sale_deed_extractor.py).
- Each candidate must retain: `field`, `candidate_value`, `page_number`, `evidence`, and `review_note`.

### FR5: Cross-Document Bundle Consistency Review
- The system must group extracted candidates across the bundle by semantic equivalence:
  - `property_address`: addresses, premises
  - `property_identifier`: plot numbers, property IDs
  - `assessment_identifier`: municipal assessment numbers, tax IDs
  - `seller_name`, `buyer_name`, `owner_or_taxpayer_name`
  - `execution_date`, `sale_consideration`, `tax_amount`, `total_paid`
- **Field Isolation**: `property_identifier` and `assessment_identifier` must never be conflated or cross-compared.
- **Normalisation**: Strip non-alphanumeric characters and lowercase before comparison (`_normalise_comparison_value`).
- **Status Assignment**:
  - `candidate_values_match`: Identical normalized values across all reporting documents.
  - `potential_discrepancy`: Two or more distinct normalized values found across documents or multiple conflicting values within a single document.
- Missing values in one document must NOT be assumed to match or mismatch; they simply do not participate in pairwise comparison.

### FR6: Document-Level Safeguards
- **Manual / Guide Detection**: Documents containing phrases such as "user manual" or "instruction manual" are flagged `instructional_manual_detected`, and candidate fields are suppressed.
- **Template Detection**: Documents containing markers such as "model draft", "blank form", or repeated blank placeholders (`_____`, `.....`) are flagged `document_template_detected`, and candidate fields are suppressed.
- **Synthetic Document Detection**: Documents containing explicit test markers ("synthetic document", "fictional data") are flagged `synthetic_test_document_detected`; candidates are retained for testing but flagged as non-genuine records.

### FR7: Interactive UI & Review Export
- Web interface implemented in Streamlit ([main.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/main.py)).
- Reviewers can view page-by-page extractions, model predictions, bundle discrepancies, and assign review decisions (`confirmed`, `corrected`, `needs_review`, `unresolved`).
- Export review decisions as standard CSV and JSON.

---

## 4. Data Schemas

### 4.1 Bundle Consistency Result Schema
```json
{
  "check": "property_identifier",
  "status": "potential_discrepancy",
  "documents": "sale_deed.pdf | tax_receipt.pdf",
  "candidate_values": "sale_deed.pdf: PROP-100 / tax_receipt.pdf: PROP-200",
  "review_note": "Candidate values differ across documents or within a document. Check the original pages; this is not a legal conclusion."
}
```

### 4.2 Review CSV Export Format
Columns:
- `source_file`: File name of the source PDF
- `document_sha256`: SHA-256 hash of the input document
- `candidate_id`: 12-character unique identifier for candidate instance
- `page_number`: Page index where candidate was extracted
- `field`: Semantic field name
- `original_candidate_value`: Raw extracted string
- `review_status`: Decision (`needs_review`, `confirmed`, `corrected`, `unresolved`)
- `corrected_value`: Reviewer's updated value
- `reviewer_note`: Notes entered by the human reviewer
- `sources`: Extractor origin (`general_candidate_fields` vs `sale_deed_candidate_fields`)
- `methods`: Extraction method applied
- `evidence`: Text snippet surrounding the extraction
- `reviewed_at_utc`: ISO 8601 UTC timestamp

---

## 5. Verification & Test Metrics

- **Unit and Integration Test Suite**: 62 automated tests passing under `pytest`.
- **Target Metrics (Lab Setting / TRL 3–4)**:
  - Synthetic bundle consistency: 100% detection of seeded conflicting identifiers.
  - Safeguard activation: 100% suppression on known manual/template markers.
  - OCR degradation robustness: Tested across clean, medium, and severe degradation fixtures.
