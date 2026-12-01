# Property AI — Document Screening Assistant

**Property AI** is an AI-assisted document screening prototype designed to help reviewers inspect residential property document bundles in India (initial target: Delhi). It processes document bundles—such as Sale Deeds, Property Tax Receipts, and Encumbrance Certificates—extracts candidate information, flags cross-document discrepancies, and presents findings for human verification.

> [!IMPORTANT]
> **Property AI is a screening aid, NOT a legal verification system.**
> - It does NOT establish title, legal ownership, authenticity, registration validity, or encumbrance freedom.
> - Extracted fields are strictly **candidates**, never verified facts.
> - Flagged discrepancies across documents are cues for human inspectors, never automated legal conclusions.

---

## ⚡ Quickstart (Zero-Configuration Setup)

Choose the setup method that best fits your workflow:

### Option 1: Instant Run with Astral `uv` (Recommended — 1 Command)

If you have [`uv`](https://astral.sh/uv) installed, you can launch the app instantly without manually creating virtual environments or managing dependencies:

```bash
uv run streamlit run main.py
```
*`uv` automatically resolves dependencies from `pyproject.toml`, sets up the environment, and launches the web app in your browser.*

---

### Option 2: One-Click Launch Scripts

Clone the repository and run the automated launcher:

- **Windows**: Double-click `run.bat` or run:
  ```cmd
  .\run.bat
  ```
- **macOS / Linux**:
  ```bash
  chmod +x run.sh
  ./run.sh
  ```
*These scripts automatically detect `uv` or Python, create `.venv`, install required packages, and start Streamlit.*

---

### Option 3: Traditional `pip` + `venv` Setup

If you prefer standard Python virtual environments:

#### Windows (PowerShell)
```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit
streamlit run main.py
```

#### macOS / Linux
```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Streamlit
streamlit run main.py
```

---

## 🔍 Optional: Tesseract OCR Setup

Property AI extracts digital PDF text layers directly using PyMuPDF **without needing Tesseract**. Tesseract OCR is only required as a fallback when processing scanned, image-only pages.

If you need OCR for scanned PDFs:
- **Windows**: Download the installer from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki) or install via Winget:
  ```powershell
  winget install UB-Mannheim.TesseractOCR
  ```
- **macOS**:
  ```bash
  brew install tesseract
  ```
- **Ubuntu / Debian**:
  ```bash
  sudo apt-get install tesseract-ocr
  ```

*If Tesseract is installed in a non-standard location on Windows, configure the path with:*
```powershell
$env:TESSERACT_CMD = "C:\Path\To\Tesseract-OCR\tesseract.exe"
```

---

## 🧪 Running the Test Suite

The repository includes a comprehensive regression and validation test suite (**67 automated tests**):

With `uv`:
```bash
uv run pytest
```

With standard virtual environment activated:
```bash
pytest
```

To run focused modules:
```powershell
pytest test_modular_architecture.py    # Test decoupled architecture & dependency injection
pytest test_document_bundle.py         # Test 6 cross-document consistency rules
pytest test_document_safeguards.py     # Test template & manual detection safeguards
pytest test_property_ai_extraction.py  # Test candidate extraction patterns
pytest test_synthetic_ocr_robustness.py# Test OCR degradation robustness
```

---

## 🏗️ 5-Layer Modular Architecture

Property AI follows a loosely coupled, layered design where each stage can be inspected, tested, or swapped independently:

```mermaid
flowchart TD
    subgraph L1["Layer 1: Presentation & UI"]
        UI["main.py (Streamlit Web Interface)"]
    end

    subgraph L2["Layer 2: Ingestion & Text Extraction"]
        Ingest["document_ingestion.py (PyMuPDF + Tesseract Fallback)"]
    end

    subgraph L3["Layer 3: Document Classification"]
        Classifier["predict_document.py (TF-IDF & BERT-Tiny Dual Classifier)"]
    end

    subgraph L4["Layer 4: Extraction & Safeguards"]
        Pipeline["document_pipeline.py (Pipeline Orchestrator)"]
        Extractors["property_ai_review.py & sale_deed_extractor.py"]
        Safeguards["document_safeguards.py (Manuals / Templates / Synthetics)"]
    end

    subgraph L5["Layer 5: Bundle Consistency Audit"]
        Bundle["document_bundle.py (Cross-Doc Bundle Comparison)"]
        Consistency["cross_document_consistency.py (Report Comparison)"]
    end

    UI --> Pipeline
    Pipeline --> Ingest
    Pipeline --> Classifier
    Pipeline --> Extractors
    Pipeline --> Safeguards
    UI --> Bundle
```

### Core Non-Negotiable Rules
1. **Human-in-the-Loop Safeguard**: Automated findings are candidate review cues, never legal determinations.
2. **Model Disagreement as Signal**: When dual classifiers (TF-IDF baseline vs. fine-tuned BERT-Tiny) disagree on document type, the document is marked `needs_review` with agreed type `Unresolved`. Never pick higher confidence.
3. **No Field Conflation**: Field types are never compared across semantic boundaries (e.g. Property Identifier vs. Municipal Tax Assessment ID).

---

## 📁 Repository Structure

```text
Property_ai_classifier/
├── main.py                     # Streamlit web application & review UI
├── document_pipeline.py        # Decoupled pipeline orchestrator (CLI/UI agnostic)
├── document_ingestion.py       # PyMuPDF text layer & Tesseract OCR fallback
├── document_safeguards.py      # Safeguards for manuals, templates, & synthetics
├── document_bundle.py          # Cross-document consistency & bundle audits
├── property_ai_review.py       # Candidate field extraction & rule engine
├── sale_deed_extractor.py      # Specialist regex extractor for conveyance deeds
├── predict_document.py         # Dual-model classifier interface
├── pyproject.toml              # Modern Python project configuration (PEP 621 / uv)
├── requirements.txt            # Python dependencies
├── packages.txt                # Streamlit Cloud system dependencies (LF line endings)
├── run.bat                     # One-click launcher for Windows
├── run.sh                      # One-click launcher for Linux/macOS
├── pytest.ini                  # Pytest configuration
├── test_*.py                   # Automated test suite (67 tests)
└── archive/                    # Archived historical diagnostics & legacy data (gitignored)
```

---

## 📖 System Documentation

Detailed architectural and design specifications are provided in the repository:
- **[ARCHITECTURE.md](ARCHITECTURE.md)**: 5-layer decoupled design, Mermaid flows, and TRL 3–4 assessment.
- **[SPEC.md](SPEC.md)**: System functional requirements (FR1–FR7) and data schemas.
- **[PLAN.md](PLAN.md)**: Project implementation roadmap and future scope demarcation.
- **[AGENTS.md](AGENTS.md)**: Autonomous agent roles, operational guardrails, and protocols.
- **[SKILL.md](SKILL.md)**: Operational developer skills and runbooks.
- **[GEMINI.md](GEMINI.md)**: Core AI system guidelines and engineering principles.

---

## ⚖️ Disclaimer

Property AI is an experimental document-screening prototype developed for research and educational purposes. It does not provide legal advice and does not certify property ownership, title authenticity, registration validity, or encumbrance-free status. Always conduct independent verification with qualified legal counsel and authorized registrar records.
