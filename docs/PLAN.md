# PLAN.md — Project Roadmap, Implementation Status & Verification

This document outlines the engineering phases, current verification status, resolved bugs, and strict separation between the **Current Implementation** and **Future Scope**.

---

## 1. Project Implementation Status

| Milestone | Stage Description | Status | Verification Evidence |
| :--- | :--- | :--- | :--- |
| **M1: Text Extraction** | PyMuPDF text layer extraction with Tesseract OCR fallback | **Complete** | [test_pdf_pipeline_smoke.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/tests/test_pdf_pipeline_smoke.py) (3 tests pass) |
| **M2: OCR Robustness** | Tesseract OCR evaluation on synthetic degraded images | **Complete** | [test_synthetic_ocr_robustness.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/tests/test_synthetic_ocr_robustness.py) (8 tests pass) |
| **M3: Dual Classification** | TF-IDF baseline + fine-tuned BERT-Tiny with disagreement rule | **Complete** | [predict_document.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/property_ai/classification/predict_document.py), [property_ai_review.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/property_ai/extraction/property_ai_review.py) |
| **M4: Candidate Extraction** | Contextual regex + Sale Deed specialist extraction | **Complete** | [test_property_ai_extraction.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/tests/test_property_ai_extraction.py) (24 tests pass) |
| **M5: Safeguard Engine** | Detection & suppression of manuals, templates, and synthetic markers | **Complete** | [test_document_safeguards.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/tests/test_document_safeguards.py) (10 tests pass) |
| **M6: Bundle Consistency** | Cross-document consistency checking & field isolation | **Complete** | [test_document_bundle.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/tests/test_document_bundle.py) (6 tests pass), [test_cross_document_consistency.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/tests/test_cross_document_consistency.py) (11 tests pass) |
| **M7: Interactive UI** | Streamlit multi-file review app with CSV/JSON export | **Complete** | [main.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/main.py) |
| **M8: Deployment & CI Fixes**| UTF-8 BOM removal, test discovery config, Python 3.9+ compatibility | **Complete** | `packages.txt`, `pytest.ini`, `property_ai/bundle/cross_document_consistency.py` |

---

## 2. Recent Implementation Fixes (Verified)

### Fix 1: UTF-8 BOM in `packages.txt` (Streamlit Cloud Deployment)
- **Problem**: In Section 5 of the case study, Streamlit Community Cloud failed to install Tesseract OCR with `Unable to locate package`. The file contained an invisible UTF-8 Byte Order Mark (`\xef\xbb\xbf`) and CRLF line endings, causing `apt-get` on Debian/Ubuntu to fail.
- **Action**: Rewrote [packages.txt](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/packages.txt) as pure UTF-8 without BOM with standard LF endings (`tesseract-ocr\n`).

### Fix 2: Architectural Decoupling of Bundle Comparison
- **Problem**: In Section 4 and Section 9 of the case study, comparison logic was moved out of `main.py` into `document_bundle.py`. However, `main.py` retained a duplicated inline copy of `compare_document_bundle`.
- **Action**: Refactored [main.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/main.py) to import `from property_ai.bundle.document_bundle import compare_document_bundle` directly and removed the redundant inline functions.

### Fix 3: Cross-Document Consistency Typing Compatibility
- **Problem**: [cross_document_consistency.py](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/property_ai/bundle/cross_document_consistency.py) used PEP 604 type unions (`int | None = None`) without `from __future__ import annotations`, causing `TypeError: unsupported operand type(s) for |` on Python versions prior to 3.10.
- **Action**: Added `from __future__ import annotations` to the module header, ensuring compatibility across Python 3.9 and 3.10+.

### Fix 4: Pytest Discovery Configuration
- **Problem**: Running `pytest` encountered collection conflicts with historical backup directories (`refactor_backup_20261023_043943`).
- **Action**: Created [pytest.ini](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/pytest.ini) with `norecursedirs = archive refactor_backup_* .venv venv build dist`, `testpaths = tests`, and `pythonpath = .`, allowing standard test invocation `pytest` to execute all 67 tests cleanly.

---

## 3. Test Verification Suite

All 67 unit and integration tests execute successfully:
```text
tests/test_cross_document_consistency.py ...........                     [ 16%]
tests/test_document_bundle.py ......                                     [ 25%]
tests/test_document_safeguards.py ..........                             [ 40%]
tests/test_modular_architecture.py .....                                 [ 47%]
tests/test_pdf_pipeline_smoke.py ...                                     [ 52%]
tests/test_property_ai_extraction.py ........................            [ 88%]
tests/test_synthetic_ocr_robustness.py ........                          [100%]
============================= 67 passed in 10.28s =============================
```

---

## 4. Future Scope (Explicitly Deferred per Case Study Section 8)

The following items are defined in Section 8 of the case study as **Future Scope** and are **NOT** part of the current active code implementation:

1. **Multilingual & Handwriting OCR (Indra OCR Benchmarking)**:
   - *Goal*: Benchmark Tesseract against Datalab's Indra OCR (layout-aware, ONNX/CPU) on authorized handwritten and Indian regional language samples.
   - *Current Status*: Not integrated or benchmarked. Tesseract remains the active engine.
2. **Missing-Document Checklist Engine**:
   - *Goal*: Transaction-type specific document checklists (e.g., Delhi residential flat transfer checklist) to verify bundle completeness.
   - *Current Status*: The current system compares documents present in the bundle; it does not check for absent required document classes.
3. **Permissioned Blockchain Fingerprinting**:
   - *Goal*: Store cryptographic SHA-256 fingerprints of verified documents on a permissioned distributed ledger with off-chain document storage.
   - *Current Status*: Unassessed legal fit and TRL; deferred.
4. **Real-World Document Validation**:
   - *Goal*: Assemble independently labeled real Delhi transfer bundles partitioned by template to test real-world generalization.
