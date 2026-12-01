# ARCHITECTURE.md — System Architecture & Design

This document details the architectural design, layered structure, data flows, and decision-making logic of **Property AI**, reflecting Section 9 and Figures 1, 2, and 4 of the project case study.

---

## 1. Five-Layer Modular Architecture

Property AI is organized into five decoupled layers. Each layer encapsulates a single stage of the review pipeline and can be swapped or modified independently.

```mermaid
flowchart TD
    subgraph L1["Layer 1: Presentation & UI"]
        UI["main.py (Streamlit Web Interface)"]
        Export["document_pipeline.py (CSV / JSON Exporter)"]
    end

    subgraph L2["Layer 2: Ingestion & Text Extraction"]
        Ingest["document_ingestion.py (PyMuPDF & Tesseract Fallback)"]
    end

    subgraph L3["Layer 3: Document Classification"]
        Classifier["predict_document.py (TF-IDF & BERT-Tiny Dual Classifier)"]
        DisagreementSafeguard["Disagreement Engine (needs_review safeguard)"]
    end

    subgraph L4["Layer 4: Candidate Information Extraction & Safeguards"]
        GeneralExtractor["Contextual Regex Extractor (property_ai_review.py)"]
        SaleDeedExtractor["Specialized Sale Deed Extractor (sale_deed_extractor.py)"]
        DocSafeguards["document_safeguards.py (Manuals / Templates / Synthetics)"]
        PipelineEngine["document_pipeline.py (Pipeline Orchestrator)"]
    end

    subgraph L5["Layer 5: Cross-Document Bundle Review"]
        BundleEngine["document_bundle.py (Cross-Doc Bundle Comparison)"]
        ConsistencyEngine["cross_document_consistency.py (Report Comparison)"]
        FieldNormalizer["Field-Specific Normalizer & Discrepancy Flagger"]
    end

    UI --> PyMuPDF
    UI --> OCR
    PyMuPDF --> TFIDF
    PyMuPDF --> BERTTiny
    OCR --> TFIDF
    OCR --> BERTTiny
    TFIDF --> DisagreementSafeguard
    BERTTiny --> DisagreementSafeguard
    DisagreementSafeguard --> GeneralExtractor
    DisagreementSafeguard --> SaleDeedExtractor
    GeneralExtractor --> DocSafeguards
    SaleDeedExtractor --> DocSafeguards
    DocSafeguards --> BundleEngine
    BundleEngine --> FieldNormalizer
    FieldNormalizer --> UI
    FieldNormalizer --> Export
```

---

## 2. Pipeline Execution Flow

When a user uploads a document bundle into the Streamlit application:

```mermaid
flowchart TD
    Start([Upload PDF Documents]) --> ReadPage[For Each Page: Check Embedded Text]
    ReadPage --> DecisionText{Word count >= 8?}
    DecisionText -- Yes --> DigitalPath[Accept PyMuPDF Text Layer]
    DecisionText -- No --> ScanPath[Render Page Image @ 2.0x Matrix -> Run Tesseract OCR]
    DigitalPath --> Classify[Dual Classification: TF-IDF & BERT-Tiny]
    ScanPath --> Classify
    Classify --> CheckDisagreement{Models Agree on Category?}
    CheckDisagreement -- No --> MarkUnresolved[Mark needs_review / Agreed Type: Unresolved]
    CheckDisagreement -- Yes --> ExtractGeneral[Extract Contextual Candidate Fields]
    MarkUnresolved --> ExtractGeneral
    ExtractGeneral --> CheckSaleDeed{Sale Deed Identified?}
    CheckSaleDeed -- Yes --> ExtractSpecialized[Execute sale_deed_extractor.py]
    CheckSaleDeed -- No --> ApplySafeguards[Evaluate Safeguards: Manuals, Templates, Synthetics]
    ExtractSpecialized --> ApplySafeguards
    ApplySafeguards --> BundleComparison[Cross-Document Bundle Comparison: document_bundle.py]
    BundleComparison --> OutputUI([Interactive Review UI & CSV/JSON Export])
```

---

## 3. The Model Disagreement Safeguard

A cornerstone of Property AI's design is the refusal to resolve machine learning classification ambiguity with confidence thresholds:

```mermaid
flowchart TD
    PageText[Page Document Text] --> M1[TF-IDF Classifier]
    PageText --> M2[BERT-Tiny Transformer]
    M1 --> L1[Label 1 + Score 1]
    M2 --> L2[Label 2 + Score 2]
    L1 --> Comp{Label 1 == Label 2?}
    L2 --> Comp
    Comp -- Yes (Supported Type) --> Accepted[Candidate for Manual Review]
    Comp -- No (Disagreement) --> Fallback[Mark needs_review<br/>Agreed Type: Unresolved<br/>Flag for Human Inspection]
    Comp -- Both other_or_unknown --> Unknown[Document Status: unknown_or_needs_review]
```

### Rationale:
In legal-adjacent domains, confidence scores are uncalibrated probabilities. If Model A predicts `sale_deed` (confidence 0.62) and Model B predicts `encumbrance_certificate` (confidence 0.74), arbitrarily accepting Model B conceals critical uncertainty. Surfacing the disagreement as `Unresolved` directs human attention where it is most needed.

---

## 4. Cross-Document Consistency Engine (`document_bundle.py`)

The bundle comparison layer operates across all parsed documents in an uploaded set:

### Field Group Definitions:
- `property_address`: Maps `property_address_candidate`, `property_address`, `premises_candidate`.
- `property_identifier`: Maps `property_identifier_candidate`, `property_identifier`.
- `assessment_identifier`: Maps `assessment_identifier_candidate`, `assessment_identifier`.
- `seller_name`, `buyer_name`, `owner_or_taxpayer_name`.
- `execution_date`, `sale_consideration`, `tax_amount`, `total_paid`.

### Comparison Logic:
1. **Field Isolation**: `property_identifier` and `assessment_identifier` are kept strictly separated to avoid comparing plot numbers with municipal tax IDs.
2. **Normalisation**: Spacing, hyphens, and casing are stripped (`re.sub(r"[^a-z0-9]+", "", str(val).casefold())`). For example, `PROP-100` and `prop-100` normalize to `prop100` and match.
3. **Discrepancy Evaluation**:
   - If a normalized value differs between documents, or if multiple distinct candidates appear for the same field within one document, the status is flagged as `potential_discrepancy`.
   - If only one document has the field, no assumption is made (missing field $\neq$ mismatch).
   - If all normalized values match across all documents possessing the field, the status is flagged as `candidate_values_match`.

---

## 5. Technology Readiness Level (TRL) & Attributes

- **Technology Readiness Level (Mankins 1995)**: **TRL 3 to 4**.
  - Components have been built and tested in a laboratory environment using synthetic datasets.
  - The pipeline has not yet been validated on real, legally binding Indian property deeds.
- **Rotolo et al. (2015) Attributes**:
  - *Radical Novelty*: Low to moderate. OCR, TF-IDF, and BERT are established technologies; applying multi-stage cross-document consistency auditing to Indian property bundles is novel.
  - *Fast Growth & Impact*: Untested at scale; high potential value in reducing manual title diligence overhead.
  - *Ambiguity & Uncertainty*: High, due to downstream OCR noise on Indian paperwork, complex layout variants, and lack of real-world annotated evaluation sets.
