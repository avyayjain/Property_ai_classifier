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
pytest tests/test_modular_architecture.py    # Test decoupled architecture & dependency injection
pytest tests/test_document_bundle.py         # Test 6 cross-document consistency rules
pytest tests/test_document_safeguards.py     # Test template & manual detection safeguards
pytest tests/test_property_ai_extraction.py  # Test candidate extraction patterns
pytest tests/test_synthetic_ocr_robustness.py# Test OCR degradation robustness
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

## 🛠️ Technology Stack, Rationale, Benefits & Tradeoffs (Presentation Summary)

> See **[docs/TECH_STACK.md](docs/TECH_STACK.md)** for the full deep-dive technical specification.

### 1. Presentation Layer — Streamlit (`streamlit`)
- **What it does**: Renders the multi-PDF uploader, tabbed page viewer, model disagreement flags, and human-review CSV/JSON exporters (`main.py`), while caching models (`@st.cache_resource`).
- **Why used**: Rapidly delivers an interactive Python-native review interface without building a separate React/FastAPI stack.
- **Benefits**:
  - Fast UI iteration directly in Python.
  - Built-in caching prevents repetitive model reloads.
  - Native hosting support on Streamlit Community Cloud.
- **Tradeoffs**:
  - Less flexible UI/routing control than a dedicated frontend framework.
  - Free cloud tier resource caps constrain heavy concurrent usage.

### 2. Ingestion & OCR — PyMuPDF (`pymupdf`) + Tesseract (`pytesseract`) + Pillow (`PIL`)
- **What it does**: Extracts embedded digital PDF text first via PyMuPDF; renders sparse/scanned pages (`< 8` words) at `2.0x` scale and runs Tesseract OCR (`--psm 3`, `eng`) as fallback (`property_ai/ingestion/document_ingestion.py`).
- **Why used**: Skips wasteful OCR on digital PDFs while providing a free, CPU-friendly OCR fallback for scanned pages without needing a GPU.
- **Benefits**:
  - Instant, lossless extraction on digital PDFs via PyMuPDF.
  - Offline CPU execution for Tesseract with clean layer isolation (swappable for Indra OCR later).
- **Tradeoffs**:
  - PyMuPDF uses AGPL-3.0 (commercial license needed for closed-source commercial products).
  - Tesseract struggles with handwritten deeds, poor scans, and non-English scripts; character confusions (`I` vs `1`) can propagate downstream.

### 3. Classical Baseline Classifier — `scikit-learn` (TF-IDF + Logistic Regression)
- **What it does**: Vectorizes page text using unigrams/bigrams (`TfidfVectorizer`) and predicts document classes (`LogisticRegression`) as a fast baseline (`property_ai/classification/predict_document.py`).
- **Why used**: Establishes an interpretable benchmark to judge the neural model against and serves as an independent voter for the Model Disagreement Safeguard.
- **Benefits**:
  - Trains in seconds on CPU with a tiny memory footprint.
  - High sensitivity to explicit legal/tax keywords.
- **Tradeoffs**:
  - Lacks deep semantic context beyond word/n-gram frequencies.
  - Output scores are uncalibrated probabilities and can overfit synthetic templates.

### 4. Neural Transformer Classifier — PyTorch (`torch`), Hugging Face `transformers`, `safetensors` (`prajjwal1/bert-tiny`)
- **What it does**: Runs local inference (`local_files_only=True`) using a fine-tuned lightweight BERT-Tiny model (`property_bert_tiny_candidate_v7_augmented`) up to 512 tokens.
- **Why used**: Hardware limits prevented fine-tuning large LLMs (e.g., Qwen/Gemma); BERT-Tiny fits on standard CPUs and repositories (~17 MB weights).
- **Benefits**:
  - Captures broader contextual phrasing than TF-IDF while running on CPU.
  - Pairs with TF-IDF to surface uncertainty (`Unresolved`) whenever the models disagree.
- **Tradeoffs**:
  - 512-token cap truncates long deeds; lower capacity than large LLMs or layout-aware transformers.
  - Trained on synthetic templates only—real-world generalization is unverified.
  - PyTorch + Transformers increase installation footprint (~150+ MB).

### 5. Candidate Extraction, Safeguards & Comparison — Python `re` & Modular Rule Engine
- **What it does**: Extracts candidate fields + source evidence (`property_ai/extraction/property_ai_review.py`, `property_ai/extraction/sale_deed_extractor.py`), suppresses manuals/blank templates (`property_ai/safeguards/document_safeguards.py`), and normalizes/compares bundle values (`property_ai/bundle/document_bundle.py`).
- **Why used**: Guarantees deterministic, zero-hallucination extraction with exact page provenance and strict domain isolation (never conflating Property IDs with Tax IDs).
- **Benefits**:
  - 100% auditable—every candidate links to an exact source snippet.
  - Loosely coupled via `property_ai/pipeline/document_pipeline.py` dependency injection.
- **Tradeoffs**:
  - Regex rules can be brittle on unseen document layouts or heavy OCR noise.
  - Requires manual rule expansion for states outside Delhi.

### 6. Data, Provenance & Testing — `pandas`, `numpy`, `csv`/`json`, `hashlib`, `pytest`
- **What it does**: Manages training splits (`pandas`/`numpy`), computes SHA-256 document hashes (`hashlib`), exports CSV/JSON audit logs, and runs 67 automated regression tests (`pytest`).
- **Why used**: Standard Python tooling for reproducible data handling, audit trails, and continuous verification of safety rules.
- **Benefits**:
  - Portable audit outputs and 100% automated regression checks in ~12 seconds.
- **Tradeoffs**:
  - Local file outputs (`review_output/`) are designed for single-user prototyping, not multi-tenant database storage.

### 7. Packaging & Cloud Deployment — Astral `uv`, `pyproject.toml`, `run.bat`/`run.sh`, Streamlit Cloud (`packages.txt` + `.gitattributes`)
- **What it does**: Enables single-command/one-click local startup (`uv` / launchers) and provisions `tesseract-ocr` on Linux cloud containers with enforced `LF` line endings.
- **Why used**: Eliminates manual environment setup friction and prevents Windows `CRLF`/BOM bugs from breaking Linux `apt-get` builds.
- **Benefits**:
  - Instant setup after `git clone` and automatic cloud redeployment on push.
- **Tradeoffs**:
  - Requires keeping `pyproject.toml` and `requirements.txt` in sync; public cloud deployments must never process sensitive real deeds.

### 8. File-by-File Code Walkthrough (Which Tech Powers Which File)
- **`main.py`** (`streamlit`, `hashlib`, `json`, `streamlit.web.cli`):
  - Renders the web UI, caches models across reruns (`@st.cache_resource`), orchestrates uploads into tabs, renders review editors/downloads, and auto-delegates `python main.py` to `streamlit run`.
- **`property_ai/pipeline/document_pipeline.py`** (Pure Python DI, `hashlib`, `csv`, `io`):
  - Decouples the end-to-end screening workflow from Streamlit via `DocumentReviewPipeline`, consolidates duplicate candidates across extractors, and serializes review CSV exports.
- **`property_ai/ingestion/document_ingestion.py`** (`pymupdf`, `pytesseract`, `PIL`):
  - Reads digital PDF text layers via PyMuPDF (`>= 8` words/page) and falls back to `2.0x` rendered PNGs + Tesseract OCR (`--psm 3`) on scanned pages.
- **`property_ai/classification/predict_document.py`** (`scikit-learn`, `torch`, `transformers`, `safetensors`, `pandas`):
  - Loads training splits from `data/synthetic_property_documents_v7_long.csv`, fits/caches TF-IDF + Logistic Regression, loads local `bert-tiny` weights, and flags `needs_review` if models disagree.
- **`property_ai/extraction/property_ai_review.py` & `sale_deed_extractor.py`** (Python `re`, `json`):
  - Run contextual boundary regex extraction for addresses, IDs, dates, parties, and amounts with source `evidence`, plus document-level disagreement aggregation (`classify_document_type`).
- **`property_ai/safeguards/document_safeguards.py`** (Python `re`):
  - Detects instructional manuals, blank form templates (`_____`, `.....`), and synthetic test markers to suppress non-actionable candidates.
- **`property_ai/bundle/document_bundle.py` & `cross_document_consistency.py`** (Python `re`, `json`, `argparse`):
  - Normalizes extracted candidates across multiple PDFs (`_normalise_comparison_value`), isolates Property IDs from Assessment/Tax IDs, and flags `potential_discrepancy` vs `candidate_values_match`.
- **`scripts/` (`ocr_pipeline.py`, `extract_document_text.py`, `download_property_document_samples.py`)** (`pymupdf`, `pytesseract`, `PIL`, `urllib`):
  - Provide standalone CLI OCR utilities (contrast preprocessing / 300 DPI OCR) and official Delhi reference sample downloaders.
- **`tests/test_*.py` & `pytest.ini`** (`pytest`, `unittest`, `ast`, `pymupdf`, `numpy`, `torch`):
  - Run 67 automated tests covering modular dependency injection, bundle consistency, safeguards, PDF/OCR smoke pipelines, extraction rules, and OCR degradation.
- **`pyproject.toml`, `uv.lock`, `run.bat`, `run.sh`, `packages.txt`, `.gitattributes`** (`uv`, Batch/Bash, `apt-get`, Git):
  - Manage reproducible dependencies, one-click local execution, and Linux `tesseract-ocr` cloud provisioning with enforced `LF` line endings.

---

## 📁 Repository Structure

```text
Property_ai_classifier/
├── main.py                                         # Streamlit web application & review UI (root entry point)
├── property_ai/                                    # Core modular application package
│   ├── paths.py                                    # Centralized repo/model/data/output paths
│   ├── ingestion/document_ingestion.py             # PyMuPDF text layer & Tesseract OCR fallback
│   ├── classification/predict_document.py          # Dual-model classifier interface (TF-IDF + BERT-Tiny)
│   ├── extraction/                                 # Candidate field extraction & sale-deed extractors
│   │   ├── property_ai_review.py
│   │   └── sale_deed_extractor.py
│   ├── safeguards/document_safeguards.py           # Safeguards for manuals, templates, & synthetics
│   ├── pipeline/document_pipeline.py               # Decoupled pipeline orchestrator (CLI/UI agnostic)
│   └── bundle/                                     # Cross-document consistency & bundle audits
│       ├── document_bundle.py
│       └── cross_document_consistency.py
├── scripts/                                        # Standalone CLI utilities & smoke runners
├── tests/                                          # Automated test suite (67 tests)
├── data/                                           # Synthetic sample text fixtures & training CSV
├── docs/                                           # Architecture, spec, plan, demo & tech documentation
├── pyproject.toml                                  # Modern Python project configuration (PEP 621 / uv)
├── requirements.txt                                # Python dependencies
├── packages.txt                                    # Streamlit Cloud system dependencies (LF line endings)
├── .gitattributes                                  # Enforces LF line endings on packages.txt
├── run.bat                                         # One-click launcher for Windows
├── run.sh                                          # One-click launcher for Linux/macOS
├── pytest.ini                                      # Pytest configuration
└── archive/                                        # Archived historical diagnostics & legacy data (gitignored)
```

---

## 📖 System Documentation

Detailed architectural and design specifications are provided in the repository:
- **[docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md)**: Step-by-step live demo script, exact sample files, expected outputs, and presenter Q&A.
- **[docs/TECH_STACK.md](docs/TECH_STACK.md)**: Complete presentation breakdown of all technologies, roles, benefits, and tradeoffs.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: 5-layer decoupled design, Mermaid flows, and TRL 3–4 assessment.
- **[docs/SPEC.md](docs/SPEC.md)**: System functional requirements (FR1–FR7) and data schemas.
- **[docs/PLAN.md](docs/PLAN.md)**: Project implementation roadmap and future scope demarcation.
- **[AGENTS.md](AGENTS.md)**: Autonomous agent roles, operational guardrails, and protocols.
- **[docs/SKILL.md](docs/SKILL.md)**: Operational developer skills and runbooks.
- **[GEMINI.md](GEMINI.md)**: Core AI system guidelines and engineering principles.

---

## ⚖️ Disclaimer

Property AI is an experimental document-screening prototype developed for research and educational purposes. It does not provide legal advice and does not certify property ownership, title authenticity, registration validity, or encumbrance-free status. Always conduct independent verification with qualified legal counsel and authorized registrar records.
