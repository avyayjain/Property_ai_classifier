# DEMO_GUIDE.md — Step-by-Step Live Presentation & Demo Script

This guide provides a complete, step-by-step runbook for presenting and demonstrating **Property AI** live—including exact commands, which synthetic PDF files to upload, exact expected outputs, and presenter talking points.

---

## 1. Pre-Demo Preparation (2 Minutes Before Presenting)

### Step 1: Launch the Application
From the project root (`Property_ai_classifier`), start the Streamlit app using **any** of these methods:
- **Via `uv` (recommended)**:
  ```powershell
  uv run streamlit run main.py
  ```
- **Via Windows one-click launcher**:
  ```cmd
  .\run.bat
  ```
- **Via virtual environment directly**:
  ```powershell
  & ".\.venv\Scripts\streamlit.exe" run main.py
  ```

### Step 2: Open the Browser & Verify Ready State
- Open `http://localhost:8501` in your browser.
- Confirm the title **`Property AI — Document Review`** and the left sidebar showing:
  - Current capabilities (PDF text-layer + OCR fallback, TF-IDF + BERT-Tiny, candidate extraction, CSV review export).
  - The legal screening disclaimer warning.
- Keep a file explorer window open to these two folders so you can drag-and-drop files quickly during the demo:
  1. `synthetic_pdf_dataset/pdfs/`
  2. `test_fixtures/ocr/`

---

## 2. How to Frame the Presentation (60-Second Opening)

- **The Problem**: Buying a flat in Delhi requires verifying a stack of paper—a Sale Deed, a Property Tax Receipt, and an Encumbrance Certificate. A registered deed is not a state-guaranteed title, and fatigued reviewers can easily miss a mismatched property ID or purchase amount across pages.
- **What Property AI Does**:
  - Reads digital PDFs directly (`PyMuPDF`) and falls back to `Tesseract OCR` for scans.
  - Classifies each page using two independent models (**TF-IDF baseline** + **fine-tuned BERT-Tiny**).
  - Surfaces **disagreement** (`Unresolved` / `needs_review`) instead of hiding uncertainty behind confidence scores.
  - Extracts **candidate fields** with exact source evidence and runs **cross-document bundle checks**.
- **Critical Boundary**: Emphasize immediately that **Property AI is a screening aid, NOT a legal verification tool**—all outputs are candidates for human review, validated on synthetic data (TRL 3–4).

---

## 3. Live Demo Walkthrough (Step-by-Step)

### Part A: Upload a 3-Document Property Bundle

1. **Action**: Click **`Browse files`** (or drag-and-drop) in the Streamlit uploader and select these **3 files together** from `synthetic_pdf_dataset/pdfs/`:
   - `synthetic_pdf_dataset/pdfs/SALE_DEED_001.pdf`
   - `synthetic_pdf_dataset/pdfs/PROPERTY_TAX_RECEIPT_001.pdf`
   - `synthetic_pdf_dataset/pdfs/ENCUMBRANCE_CERTIFICATE_001.pdf`
2. **Wait ~2–4 seconds** for initial model caching and processing. Three tabs will appear:
   - `1. SALE_DEED_001`
   - `2. PROPERTY_TAX_RECEIPT_001`
   - `3. ENCUMBRANCE_CERTIFICATE_001`

---

### Part B: Inspect Tab 1 — `SALE_DEED_001.pdf` (Safeguards + Dual Classification)

1. **Point to `Document-level result`**:
   - **Expected Output**:
     - `Overall status`: `unknown_or_needs_review`
     - `Agreed type`: `Unresolved`
     - `Pages processed`: `1`
     - Warning banner: **`Document safeguard triggered: synthetic_test_document_detected`**
   - **Talking Point**: *"Notice that even though both models agree this is a Sale Deed, the document-level safeguard detected explicit synthetic test markers (`SYNTHETIC TEST - NOT OFFICIAL`) and prevented the system from accepting it as an official real-world deed, while still retaining candidates for testing."*

2. **Point to `Page-level classification` table**:
   - **Expected Output**:
     - `Text extraction`: `pdf_text_layer` (`89` words) — *skipped unnecessary OCR!*
     - `TF-IDF label`: `sale_deed` (`0.8162`)
     - `BERT label`: `sale_deed` (`0.9628`)
     - `Models agree`: `True`
     - `Page status`: `candidate_for_manual_review`
   - **Talking Point**: *"Both our classical baseline (TF-IDF) and our lightweight neural model (BERT-Tiny) run independently. If they ever disagree on a page, the app flags `needs_review` and refuses to guess by picking the higher score."*

3. **Point to `Consolidated candidate fields` table**:
   - **Expected Output**:
     - `execution_date_candidate`: `08 January 2022`
     - `property_identifier_candidate`: `TEST-PROP-00001`
     - `sale_consideration_candidate`: `Rs. 2,502,163`
   - **Show `Download machine-generated review JSON`**:
     - Mention that the machine report is automatically saved to `review_output/` and can be downloaded as JSON with SHA-256 provenance.

---

### Part C: Demonstrate Human-in-the-Loop Review (`Human-based decisions`)

1. **Action**: Scroll down inside Tab 1 (`SALE_DEED_001`) or Tab 2 (`PROPERTY_TAX_RECEIPT_001`) to **`Human-based decisions`**.
2. **Expand `"View evidence and extractor notes"`** on any candidate (e.g., `sale_consideration_candidate` = `Rs. 2,502,163`):
   - **Talking Point**: *"Every extracted value is called a candidate and carries the exact surrounding text snippet and page number so the reviewer can verify it against the original PDF."*
3. **Action**: Perform a live audit action:
   - Change **`Review status`** on one field to `confirmed`.
   - Change **`Review status`** on another field to `corrected`, enter a value in **`Corrected value`**, and add a **`Reviewer note`** (e.g., `"Verified against clause 2"`).
   - *(Tip: Mention the built-in validation rule—if you select `corrected` without typing a corrected value, the app blocks saving and shows an error!)*
4. **Click `Save human-review decisions`**:
   - **Expected Output**:
     - Green confirmation: `Human-review decisions saved to: ...\review_output\..._human_review.csv`
     - A **`Download human-review decisions (CSV)`** button appears.
   - **Talking Point**: *"Human decisions are saved in a separate CSV file alongside the original AI candidate—the AI output is never overwritten."*

---

### Part D: Inspect Tab 2 (`PROPERTY_TAX_RECEIPT_001.pdf`) & Tab 3 (`ENCUMBRANCE_CERTIFICATE_001.pdf`)

1. **Click Tab 2 (`2. PROPERTY_TAX_RECEIPT_001`)**:
   - **Expected Output**:
     - `TF-IDF`: `property_tax_receipt` (`0.978`), `BERT`: `property_tax_receipt` (`0.9732`), `Models agree`: `True`.
     - Extracted candidates include **both**:
       - `assessment_identifier_candidate`: `ASM-00013`
       - `property_identifier_candidate`: `TEST-PROP-00013`
       - `payer_name_candidate`: `Diya Sharma`
       - `property_address_candidate`: `Flat 874, Demo Apartments, Illustration Road, Noida, Uttar Pradesh`
       - `tax_amount_candidate`: `INR 25,066`, `total_amount_paid_candidate`: `Rs. 25,566`
2. **Click Tab 3 (`3. ENCUMBRANCE_CERTIFICATE_001`)**:
   - **Expected Output**:
     - `TF-IDF`: `encumbrance_certificate` (`0.792`), `BERT`: `encumbrance_certificate` (`0.9525`), `Models agree`: `True`.
     - Extracted candidates: `applicant_name_candidate`: `Reyansh Bansal`, `property_address_candidate`: `Flat 301, Sample Enclave...`, `property_identifier_candidate`: `TEST-PROP-00025`.

---

### Part E: Cross-Document Consistency Review (The Finale)

1. **Action**: Scroll down below the tabs to **`Cross-document consistency review`**.
2. **Expected Output**:
   - A table appears with **2 `potential_discrepancy` rows**:
     1. **`property_address`** (`potential_discrepancy`):
        - `ENCUMBRANCE_CERTIFICATE_001.pdf`: `Flat 301, Sample Enclave, Demo Park, New Delhi, Uttar Pradesh`
        - `PROPERTY_TAX_RECEIPT_001.pdf`: `Flat 874, Demo Apartments, Illustration Road, Noida, Uttar Pradesh`
     2. **`property_identifier`** (`potential_discrepancy`):
        - `ENCUMBRANCE_CERTIFICATE_001.pdf`: `TEST-PROP-00025`
        - `PROPERTY_TAX_RECEIPT_001.pdf`: `TEST-PROP-00013`
        - `SALE_DEED_001.pdf`: `TEST-PROP-00001`
   - Warning banner: **`Potential inconsistencies were found. Inspect the cited source pages before making any decision.`**
3. **Key Highlight Talking Point (No Field Conflation)**:
   - *"Look closely at what is NOT flagged as a conflict: `ASM-00013` (Municipal Tax Assessment ID) from the tax receipt was **never** compared against `TEST-PROP-00001` (Registrar Property ID) from the sale deed. Strict semantic isolation prevents false alarms across different legal domains."*
   - *"Also notice that `SALE_DEED_001.pdf` didn't have a matching address extracted for `property_address`, and our engine did NOT assume it matched or failed—missing fields are ignored during comparison."*

---

## 4. Optional Bonus Demos (If Audience Asks)

### Bonus Demo 1: Scanned PDF Fallback (`Tesseract OCR`) & Out-of-Scope Handling
1. **Action**: Clear the uploader (`X`) and upload these 2 files:
   - `test_fixtures/ocr/synthetic_maintenance_notice_degraded.pdf` (image-only degraded scan)
   - `synthetic_pdf_dataset/pdfs/OTHER_OR_UNKNOWN_001.pdf` (a water utility bill)
2. **Expected Output**:
   - For `synthetic_maintenance_notice_degraded.pdf`:
     - `Text extraction` shows **`tesseract_ocr`** (`138` words) — proving PyMuPDF automatically fell back to Tesseract OCR at `2.0x` scale because there was no embedded text layer.
     - Both models predict **`other_or_unknown`** (`TF-IDF: 0.6014`, `BERT: 0.9743`).
   - For `OTHER_OR_UNKNOWN_001.pdf`:
     - Both models predict **`other_or_unknown`** (`TF-IDF: 0.4999`, `BERT: 0.9395`), showing the classifier rejects out-of-scope bills instead of forcing them into Sale Deed or Tax Receipt categories.

### Bonus Demo 2: Automated Test Suite & Loose Coupling Proof (Terminal)
Run the automated test suite live in your terminal:
```powershell
uv run --no-sync pytest
```
*(or `& ".\.venv\Scripts\python.exe" -m pytest`)*
- **Expected Output**: **`67 passed`** in ~11–15 seconds across:
  - `test_modular_architecture.py` (dependency injection with mock ingestors & models)
  - `test_document_bundle.py` (6 cross-document consistency rules)
  - `test_document_safeguards.py` (manual/template suppression)
  - `test_property_ai_extraction.py` & `test_synthetic_ocr_robustness.py` (extraction & OCR noise resilience)

---

## 5. Anticipated Audience Q&A Cheat Sheet

- **Q: Why did the app mark `SALE_DEED_001.pdf` as `Unresolved` when both models agreed it was a `sale_deed`?**
  - **A**: Because our synthetic fixtures carry explicit disclaimers (`SYNTHETIC TEST - NOT OFFICIAL`). The Document Safeguard Layer (`document_safeguards.py`) intentionally prevents any test copy, blank template, or user manual from being accepted as verified transaction evidence.
- **Q: Why use BERT-Tiny and TF-IDF instead of GPT-4 or Qwen?**
  - **A**: Hardware constraints (CPU-only deployment without GPUs), data privacy (local offline inference with `local_files_only=True`), and zero-hallucination reliability. Furthermore, pairing two distinct model families allows us to treat **model disagreement** as an explicit safety signal.
- **Q: Does this work on handwritten Hindi or Urdu property deeds?**
  - **A**: No—this is a current limitation (TRL 3–4). Tesseract targets clean printed English text. Benchmarking layout-aware multilingual/handwriting OCR (such as Indra OCR) on authorized real-world samples is defined in our **Future Scope** (`PLAN.md`).
- **Q: How does this differ from a legal title check?**
  - **A**: Property AI never determines ownership, authenticity, or legal validity. It only accelerates human screening by surfacing candidate fields and cross-document discrepancies with cited page evidence.
