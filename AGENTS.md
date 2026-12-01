# AGENTS.md — Agent System Architecture & Guidelines

This document specifies the autonomous and subagent roles, responsibilities, operational guardrails, and interaction protocols for the **Property AI** platform.

---

## 1. Core Operating Philosophy

Agents working on or within Property AI operate under five fundamental tenets:
1. **Conservative Classification**: Ambiguity must be surfaced, never smoothed over. Disagreements between models represent valuable review signals.
2. **Strict Semantic Boundaries**: Candidate fields extracted from one domain (e.g. municipal tax assessment) must never be compared directly against distinct domain identifiers (e.g. registrar property deed numbers).
3. **Hypothesis over Fact**: Extracted entities are "candidate fields", not verified ground truth.
4. **Human Finality**: The agent's purpose is to flag potential inconsistencies to accelerate human review, never to render legal or title determinations.
5. **Separation of Scopes**: Focus strictly on maintaining and validating the current implementation. Do not introduce speculative or future-scope components (such as unbenchmarked OCR engines, transaction checklists, or blockchain layers) without explicit direction.

---

## 2. Subagent Roles & Responsibilities

```mermaid
flowchart TD
    User([Document Bundle]) --> IngestionAgent[Ingestion Agent]
    IngestionAgent --> ClassifierAgent[Classifier Agent]
    IngestionAgent --> ExtractorAgent[Extractor Agent]
    ClassifierAgent --> BundleAuditorAgent[Bundle Auditor Agent]
    ExtractorAgent --> BundleAuditorAgent
    BundleAuditorAgent --> SafeguardAgent[Safeguard Agent]
    SafeguardAgent --> Output([Interactive Review & Report])
    QAAgent[QA & Test Agent] -.-> IngestionAgent
    QAAgent -.-> ClassifierAgent
    QAAgent -.-> ExtractorAgent
    QAAgent -.-> BundleAuditorAgent
```

### Ingestion Agent
- **Role**: Extract machine-readable text from uploaded PDF files.
- **Tools**: PyMuPDF (`fitz`), Pillow, Tesseract OCR (`pytesseract`).
- **Standard Operating Procedure**:
  - Check embedded digital text layer first.
  - If text contains $\ge 8$ words per page, accept digital text.
  - If empty or below threshold, render page image at 2.0x scale and run Tesseract OCR (`--psm 3`, `lang=eng`).
  - Maintain page-level provenance (`extraction_method`: `pdf_text_layer` vs `tesseract_ocr`).

### Classifier Agent
- **Role**: Predict document category for each page and overall document.
- **Models**:
  - Baseline: TF-IDF vectorizer + Logistic Regression / Linear SVM.
  - Transformer: Fine-tuned `prajjwal1/bert-tiny` (`property_bert_tiny_candidate_v7_augmented`).
- **Disagreement Protocol**:
  - Compare `baseline_label` and `bert_label`.
  - If labels differ on any page, set document status to `unknown_or_needs_review` and set `agreed_document_type = None`.
  - Never resolve conflict by simply picking the model with the higher confidence score.

### Extractor Agent
- **Role**: Extract candidate fields from text using contextual regex and keyword boundaries.
- **Modules**: [sale_deed_extractor.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/property_ai/extraction/sale_deed_extractor.py), [property_ai_review.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/property_ai/extraction/property_ai_review.py).
- **Extracted Fields**:
  - Property addresses / premises descriptions
  - Property identifiers / plot numbers
  - Assessment / municipal tax identifiers
  - Party names (seller/vendor, buyer/vendee, owner/taxpayer)
  - Execution / registration / payment dates
  - Consideration amounts, tax amounts, total paid
- **Standard Output**: Array of candidates containing `field`, `candidate_value`, `page_number`, `evidence`, and `review_note`.

### Bundle Auditor Agent
- **Role**: Execute cross-document consistency checks on a multi-document bundle.
- **Module**: [document_bundle.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/property_ai/bundle/document_bundle.py).
- **Rules**:
  - Field grouping: Group synonyms into canonical semantic fields (`property_address`, `property_identifier`, `assessment_identifier`, `seller_name`, `buyer_name`, `execution_date`, `sale_consideration`, `tax_amount`, `owner_or_taxpayer_name`).
  - Strict isolation: `assessment_identifier` and `property_identifier` belong to disjoint groups.
  - Normalisation: Apply casefolding and alphanumeric stripping (`_normalise_comparison_value`) before equality checks.
  - Discrepancy flagging: If normalized values differ across documents, mark status as `potential_discrepancy`. If values match, mark `candidate_values_match`.

### Safeguard Agent
- **Role**: Filter out non-actionable or invalid inputs.
- **Checks**:
  - `detect_manual_or_guide`: Instructional manuals suppress extracted candidates.
  - `detect_document_template`: Model drafts or blank forms with repeated blank placeholders suppress candidates.
  - `detect_synthetic_document`: Synthetic test documents flag `synthetic_test_document_detected` for software testing awareness.

### QA & Test Agent
- **Role**: Continuous verification of code changes against test suites.
- **Execution Command**: `& ".\.venv\Scripts\python.exe" -m pytest`
- **Criteria**: 100% test passing across the 67 unit and integration tests.

---

## 3. Communication & File Modification Protocols

When an agent proposes or applies changes to the repository:
1. **Never break existing test assertions**: Check `tests/test_document_bundle.py`, `tests/test_document_safeguards.py`, and `tests/test_property_ai_extraction.py`.
2. **Preserve modularity**: Do not inline business logic into [main.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/main.py). All comparison rules belong in [document_bundle.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/property_ai/bundle/document_bundle.py).
3. **Check deployment compatibility**: Ensure `packages.txt` remains valid UTF-8 without BOM and uses LF line endings.
