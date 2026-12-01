# TECH_STACK.md — Technology Stack, Rationale, Benefits & Tradeoffs

This document provides a presentation-ready breakdown of every technology used in **Property AI**, detailing **what it does**, **why it was chosen**, its **benefits**, and its **tradeoffs**.

---

## 1. Presentation & User Interface Layer

### Streamlit (`streamlit`)
- **What it is doing**:
  - Renders the multi-document upload interface, tabbed document inspection views, page classification metrics, and interactive human-review tables in `main.py`.
  - Manages session caching (`@st.cache_resource`) so ML models load once per server lifecycle instead of on every UI interaction.
  - Provides one-click downloads for JSON reports and human-audited CSV logs.
- **Why it was used**:
  - Allows rapid prototyping of a Python-native, interactive data and ML review UI without building a separate React/Vue frontend and REST backend.
- **Benefits**:
  - Fast iteration from Python pipeline code to an interactive browser app.
  - Built-in widgets for file uploads, tabs, dataframes, status metrics, and downloads.
  - Direct deployment compatibility with Streamlit Community Cloud.
- **Tradeoffs**:
  - Script re-execution model requires careful caching (`@st.cache_resource`) to prevent redundant model reloads.
  - Less customizable UI layout and state routing compared to a full-stack React + FastAPI application.
  - Resource limits on free cloud tiers constrain heavy concurrent multi-user workloads.

---

## 2. Document Ingestion & OCR Layer

### PyMuPDF (`pymupdf` / `fitz`)
- **What it is doing**:
  - Opens uploaded PDF byte streams directly in memory (`document_ingestion.py`).
  - Extracts embedded digital text layers page by page (`get_text("text")`).
  - Renders image-only or sparse pages (`< 8` words) into high-resolution PNG bitmaps (`2.0x` matrix scale) for OCR fallback.
- **Why it was used**:
  - Running OCR on digital PDFs wastes CPU time and introduces avoidable character errors; PyMuPDF reads digital text instantaneously and accurately while also serving as the PDF rasterizer when scans are encountered.
- **Benefits**:
  - Very fast C-backed PDF parsing and rendering with zero external system binary dependencies for digital PDFs.
  - Preserves page-level provenance (`pdf_text_layer` vs. `tesseract_ocr`).
  - Dual-purpose tool (handles both text extraction and image rasterization).
- **Tradeoffs**:
  - AGPL-3.0 open-source licensing requires commercial licensing for proprietary closed-source commercial redistribution.
  - Embedded text extraction can occasionally scramble reading order on complex multi-column tables.

### Tesseract OCR (`pytesseract`) & Pillow (`PIL`)
- **What it is doing**:
  - Pillow converts rendered PDF page pixmaps into RGB images in memory.
  - Tesseract (`--psm 3`, `lang="eng"`) extracts text from scanned or image-only PDF pages as a fallback when embedded text has fewer than 8 words.
- **Why it was used**:
  - Free, open-source, widely supported on CPU-only hardware, and deployable on Linux cloud containers via `packages.txt` without requiring a GPU.
- **Benefits**:
  - Runs completely offline on standard CPUs with minimal memory overhead.
  - Proven baseline for clean printed English documents.
  - Decoupled behind `document_ingestion.py`, making it easy to swap or benchmark against other engines (e.g., Indra OCR in future scope).
- **Tradeoffs**:
  - Primarily designed for clean, printed English text; struggles with handwritten annotations, rubber stamps, skewed scans, and Indian regional scripts.
  - OCR character confusions (e.g., `I` vs `1`, `O` vs `0`) propagate downstream and can trigger false-positive bundle discrepancies.
  - Requires a system-level binary (`tesseract-ocr` on Linux, `tesseract.exe` on Windows) outside `pip`.

---

## 3. Document Classification Layer

### scikit-learn (`TfidfVectorizer` + `LogisticRegression`)
- **What it is doing**:
  - Acts as the **classical machine learning baseline** in `predict_document.py`.
  - Converts page text into unigram/bigram TF-IDF features (`ngram_range=(1, 2)`, `sublinear_tf=True`) and predicts probabilities across 4 classes (`sale_deed`, `property_tax_receipt`, `encumbrance_certificate`, `other_or_unknown`).
- **Why it was used**:
  - Provides a fast, cheap, and interpretable reference benchmark to evaluate the neural transformer against, and serves as the second independent voter in the Model Disagreement Safeguard.
- **Benefits**:
  - Trains in seconds on CPU using the template-grouped training split (`3,840` synthetic rows).
  - Strong keyword sensitivity for explicit Indian property terms (e.g., "Vendor", "Vendee", "Property Tax Receipt").
  - Zero GPU requirement and tiny memory footprint.
- **Tradeoffs**:
  - Bag-of-words / n-gram representation lacks semantic or structural understanding beyond word frequencies.
  - Vulnerable to overfitting on synthetic template phrasing if real-world vocabulary varies.
  - Output probabilities are uncalibrated scores, not true statistical likelihoods.

### PyTorch (`torch`), Hugging Face `transformers` & `safetensors` (`prajjwal1/bert-tiny`)
- **What it is doing**:
  - Loads the locally stored, fine-tuned **BERT-Tiny** transformer (`property_bert_tiny_candidate_v7_augmented`) using `local_files_only=True` and `safetensors` weights.
  - Tokenizes up to 512 tokens per window and runs inference (`torch.inference_mode()`) to produce a second independent document-type prediction and confidence score.
- **Why it was used**:
  - Hardware constraints (no access to multi-GPU clusters for fine-tuning large LLMs like Qwen or Gemma) required a compact transformer that could be fine-tuned and served quickly on CPU.
- **Benefits**:
  - Tiny footprint (~17 MB model weights), enabling fast CPU inference and straightforward GitHub/cloud hosting.
  - Captures contextual word relationships better than TF-IDF alone.
  - Pairs with TF-IDF to power the **Model Disagreement Safeguard** (marking documents `needs_review` / `Unresolved` whenever the two models disagree).
- **Tradeoffs**:
  - 512-token input limit truncates longer multi-paragraph deed pages unless windowed diagnostics are inspected.
  - Smaller representational capacity than larger language models or layout-aware document transformers (e.g., LayoutLM).
  - Trained exclusively on synthetic templates; high synthetic test accuracy does not prove real-world generalization.
  - PyTorch + Transformers add significant installation size (~150+ MB) to the environment.

---

## 4. Candidate Extraction, Safeguards & Orchestration Layer

### Python Regular Expressions (`re`) & Rule-Based Context Boundaries
- **What it is doing**:
  - Powers general contextual candidate extraction (`property_ai_review.py`), specialized conveyance extraction (`sale_deed_extractor.py`), document-level safeguards (`document_safeguards.py`), and cross-document alphanumeric normalization (`document_bundle.py`).
  - Extracts candidate addresses, property IDs, assessment/tax IDs, party names, execution dates, and financial amounts alongside surrounding text `evidence`.
- **Why it was used**:
  - Deterministic, transparent, zero-hallucination extraction that attaches exact page numbers and text snippets so human reviewers can verify every extracted candidate against the source PDF.
- **Benefits**:
  - 100% deterministic and auditable—every candidate maps directly to an explicit pattern and source snippet.
  - Enforces **strict semantic isolation** (e.g., never comparing `property_identifier` against `assessment_identifier`).
  - Safeguard rules immediately suppress candidates on manuals and blank templates (`_____`, `.....`).
- **Tradeoffs**:
  - Brittle against unexpected document layouts, unconventional phrasing, or heavy OCR distortion.
  - Requires manual pattern engineering for new document types or non-Delhi state formats.
  - Cannot infer implicit relationships the way a generative LLM might (though it also avoids LLM hallucination).

### Decoupled Modular Architecture (`document_pipeline.py` & `document_bundle.py`)
- **What it is doing**:
  - Separates ingestion (`document_ingestion.py`), safeguards (`document_safeguards.py`), pipeline orchestration (`document_pipeline.py`), and bundle comparison (`document_bundle.py`) from the Streamlit UI (`main.py`).
  - Uses dependency injection (`DocumentReviewPipeline`) so mock ingestors or mock models can be swapped in cleanly.
- **Why it was used**:
  - Earlier versions embedded comparison logic inside `main.py`, forcing tests to parse `main.py` via Python AST. Decoupling makes every layer independently testable and reusable across CLI, API, or web UIs.
- **Benefits**:
  - Loose coupling allows replacing Tesseract or BERT-Tiny without altering UI or bundle comparison code.
  - Enables fast unit testing with mock dependencies.
- **Tradeoffs**:
  - Slightly more files and module boundaries to navigate compared to a single monolithic script.

---

## 5. Data Handling, Provenance & Export Layer

### `pandas`, `numpy`, `csv`, `json`, & `hashlib`
- **What it is doing**:
  - `pandas` & `numpy`: Load template-grouped CSV splits (`synthetic_property_documents_v7_long.csv`) for baseline training and handle probability arrays.
  - `hashlib`: Generates SHA-256 document fingerprints for audit traceability and SHA-1 candidate IDs for review tracking.
  - `json` & `csv`: Serialize automated review reports (`review_output/`) and human review decision exports.
- **Why it was used**:
  - Standard, zero-friction Python ecosystem tools for tabular ML workflows and portable, human-readable audit exports.
- **Benefits**:
  - Portable CSV/JSON outputs open cleanly in Excel, Python, or downstream compliance systems.
  - SHA-256 hashing gives every processed file a deterministic identifier without modifying the original PDF.
- **Tradeoffs**:
  - Storing JSON review outputs locally on disk (`review_output/`) is suitable for a prototype, not a multi-tenant production database.

---

## 6. Testing, Packaging & Deployment Layer

### `pytest` & `unittest`
- **What it is doing**:
  - Executes 67 automated tests covering modular dependency injection, cross-document consistency rules, safeguard suppression, PDF/OCR smoke tests, candidate extraction, and OCR degradation robustness.
- **Why it was used**:
  - Ensures code refactoring or regex tweaks never silently break core safety guarantees (such as field isolation or model disagreement handling).
- **Benefits**:
  - Fast verification (~11–17 seconds for all 67 tests) configured via `pytest.ini` to ignore archived scratch files.
  - High confidence when modifying rules or UI code.
- **Tradeoffs**:
  - Tests validate synthetic fixtures and known templates, not real-world Indian registrar documents.

### Astral `uv`, `pyproject.toml`, `requirements.txt`, `run.bat` & `run.sh`
- **What it is doing**:
  - `pyproject.toml` + `uv.lock`: Define PEP 621 project metadata and pinned dependencies for instant `uv run` execution.
  - `run.bat` / `run.sh`: Auto-detect `uv` or Python `.venv`, install requirements if missing, and launch Streamlit in one command/click.
- **Why it was used**:
  - Eliminates manual environment setup friction for anyone cloning the repository from GitHub.
- **Benefits**:
  - Single-command startup (`uv run streamlit run main.py`) or double-click launch (`run.bat`).
  - Reproducible dependency resolution across Windows, macOS, and Linux.
- **Tradeoffs**:
  - Requires keeping `requirements.txt` (used by Streamlit Cloud) and `pyproject.toml` synchronized when adding packages.

### Streamlit Community Cloud, `packages.txt` & `.gitattributes`
- **What it is doing**:
  - `packages.txt` provisions the Linux system dependency `tesseract-ocr` via `apt-get` on Streamlit Cloud.
  - `.gitattributes` enforces Unix `LF` line endings on `packages.txt` without a UTF-8 BOM.
- **Why it was used**:
  - Enables free, zero-server cloud hosting of the interactive prototype for demos and case-study evaluation.
- **Benefits**:
  - Zero infrastructure management; automatic redeployment on GitHub push.
  - `.gitattributes` prevents Windows `CRLF` or BOM issues that previously caused `apt-get` failures (`Unable to locate package`).
- **Tradeoffs**:
  - Public cloud instances must never be used with real/sensitive property records due to privacy and retention limits.
  - Cold-start CPU/RAM constraints on shared cloud containers.

---

## 7. File-by-File Code Walkthrough & Technology Mapping

Follow the codebase in **end-to-end execution order**, showing exactly which technologies power each file and what the code is doing at every step:

### Step 1: Entry Point & Interactive UI — `main.py`
- **Technologies Used**: `streamlit` (`@st.cache_resource`, `st.file_uploader`, `st.tabs`, `st.dataframe`), `hashlib`, `json`, `pathlib`, `streamlit.web.cli`.
- **What the code is doing**:
  - Configures the Streamlit page layout, disclaimer sidebar, and multi-PDF file uploader inside `run_app()`.
  - Caches the TF-IDF baseline and BERT-Tiny transformer once across reruns using `load_cached_models()`.
  - Sends each uploaded PDF to `document_pipeline.DocumentReviewPipeline` via `build_report()`.
  - Writes machine-generated JSON reports to `review_output/`, renders page classification metrics, and lets reviewers confirm/correct extracted candidates and download CSV/JSON exports.
  - Calls `document_bundle.compare_document_bundle()` when 2+ PDFs are uploaded to display cross-document consistency flags.
  - Automatically delegates to `streamlit.web.cli` if launched directly via `python main.py` instead of `streamlit run main.py`.

### Step 2: Pipeline Orchestrator — `document_pipeline.py`
- **Technologies Used**: Pure Python (`Callable` dependency injection, `hashlib`, `csv`, `io`).
- **What the code is doing**:
  - Defines `DocumentReviewPipeline` with injectable `ingest_fn`, `baseline_loader`, and `transformer_loader` hooks so the entire pipeline runs decoupled from Streamlit.
  - Loops through every readable page, invokes `predict_document.classify_page()`, runs both extractors (`property_ai_review` + `sale_deed_extractor`), and builds the structured document report with SHA-256 provenance.
  - Passes the completed report to `document_safeguards.DocumentSafeguardEngine.evaluate_and_apply()`.
  - Provides `consolidate_candidates()` (deduplicating identical candidate values by page/field with SHA-1 `candidate_id`) and `create_review_csv()` for human audit exports.

### Step 3: PDF Text & OCR Ingestion — `document_ingestion.py`
- **Technologies Used**: `pymupdf` (`fitz`), `pytesseract`, `PIL` (`Pillow`), `io`, `os`, `pathlib`.
- **What the code is doing**:
  - Configures `pytesseract.pytesseract.tesseract_cmd` from `TESSERACT_CMD` env var or default Windows installation path (`configure_tesseract()`).
  - Opens PDF bytes in memory via `pymupdf.open(stream=pdf_bytes, filetype="pdf")`.
  - Checks embedded text word count per page: if `>= 8` words, accepts digital text (`pdf_text_layer`).
  - If `< 8` words, renders the page to a `2.0x` PNG pixmap via PyMuPDF, loads it into Pillow RGB, and runs `pytesseract.image_to_string(..., lang="eng", config="--psm 3")` (`tesseract_ocr`).
  - Exposes both `extract_pdf_pages()` and configurable class `PDFIngestor`.

### Step 4: Dual-Model Classification — `predict_document.py`
- **Technologies Used**: `scikit-learn` (`TfidfVectorizer`, `LogisticRegression`, `Pipeline`), `torch`, `transformers` (`AutoTokenizer`, `AutoModelForSequenceClassification`), `safetensors`, `pandas`, `json`.
- **What the code is doing**:
  - `load_v7_training_data()` reads `model_comparison_v7/split_metadata.json` and loads only the 48 training templates (`3,840` rows) from `synthetic_property_documents_v7_long.csv` to prevent test-template leakage.
  - `load_baseline()` fits (and caches in `_BASELINE_CACHE`) a scikit-learn TF-IDF (`ngram_range=(1, 2)`, `sublinear_tf=True`) + Logistic Regression pipeline.
  - `load_transformer()` loads (and caches in `_TRANSFORMER_CACHE`) the local fine-tuned `prajjwal1/bert-tiny` weights from `property_bert_tiny_candidate_v7_augmented/` using `local_files_only=True`.
  - `classify_page()` runs both models independently on page text (512-token truncation for BERT-Tiny), enforces `MIN_BASELINE_SCORE` / `MIN_BERT_SCORE` (`0.60`), and marks `status = "needs_review"` if TF-IDF and BERT-Tiny disagree.

### Step 5: Contextual Extraction & Document Review Rules — `property_ai_review.py` & `sale_deed_extractor.py`
- **Technologies Used**: Python `re` (regular expressions with contextual stop-boundaries), `json`, `pathlib`.
- **What the code is doing**:
  - `property_ai_review.py`:
    - `extract_candidates_from_page()` scans normalized page text using `FIELD_LABELS` and `FIELD_STOP` boundary regexes to extract addresses, property IDs, assessment IDs, party names, dates, and tax amounts alongside surrounding `evidence` snippets.
    - `classify_document_type()` aggregates page-level predictions across a multi-page PDF and enforces the **Model Disagreement Safeguard** (`agreed_document_type = None` and `unknown_or_needs_review` whenever any page disagrees).
  - `sale_deed_extractor.py`:
    - Runs when either classifier predicts `sale_deed`.
    - Applies conveyance-specific regex (`DATE_PATTERN`, `MONEY_PATTERN`, vendor/vendee/consideration/registration cues) to extract specialized sale deed candidate fields.

### Step 6: Document-Level Safeguards — `document_safeguards.py`
- **Technologies Used**: Python `re`.
- **What the code is doing**:
  - `detect_manual_or_guide()`: Scans for instructional phrases (`"user manual"`, `"instruction manual"`, etc.) and suppresses all extracted candidates.
  - `detect_document_template()`: Detects blank model drafts (`"model draft"`, `"blank form"`, or `>= 8` repeated `_____` / `.....` placeholders in sale deed context) and suppresses extracted candidates.
  - `detect_synthetic_document()`: Flags explicit test-only wording (`"synthetic test"`, `"fictional data"`, `"for software testing only"`) so candidates remain testable while the document is blocked from being treated as real evidence.
  - `DocumentSafeguardEngine.evaluate_and_apply()` enforces strict priority order (1. Manual -> 2. Template -> 3. Synthetic).

### Step 7: Cross-Document Consistency Audit — `document_bundle.py` & `cross_document_consistency.py`
- **Technologies Used**: Python `re`, `json`, `argparse`, `datetime`, `pathlib`.
- **What the code is doing**:
  - `document_bundle.py`:
    - Maps extractor field names into disjoint semantic groups (`property_address`, `property_identifier`, `assessment_identifier`, `seller_name`, `buyer_name`, `execution_date`, `sale_consideration`, `tax_amount`, `owner_or_taxpayer_name`).
    - Normalizes values via `_normalise_comparison_value()` (casefolding + stripping punctuation/spaces) so `PROP-100` matches `prop-100`.
    - Strictly isolates `property_identifier` from `assessment_identifier` so registrar deed IDs and municipal tax IDs are never conflated.
    - Outputs `candidate_values_match` or `potential_discrepancy` (ignoring missing fields rather than assuming matches).
  - `cross_document_consistency.py`:
    - CLI-capable report comparator that reads saved JSON reviews from `review_output/` and checks cross-document field alignment across Sale Deed, Tax Receipt, and Encumbrance Certificate reports.

### Step 8: Standalone Ingestion & Reference Utilities — `ocr_pipeline.py`, `extract_document_text.py`, `download_property_document_samples.py`
- **Technologies Used**: `pymupdf`, `pytesseract`, `PIL` (`ImageOps`, `ImageEnhance`), `urllib.request`, `csv`, `hashlib`.
- **What the code is doing**:
  - `ocr_pipeline.py`: Standalone CLI utility with Pillow grayscale/contrast (`1.5x`) preprocessing for interactive OCR extraction of PDFs and image files (`.png`, `.jpg`, `.tiff`, etc.).
  - `extract_document_text.py`: Standalone CLI script demonstrating PyMuPDF's native `get_textpage_ocr()` integration at 300 DPI.
  - `download_property_document_samples.py`: Downloads official public Delhi reference PDFs (model sale deed & MCD property tax manual) and builds a SHA-256 manifest CSV for reference/template testing.

### Step 9: Automated Test Suite (67 Tests) — `test_*.py` & `pytest.ini`
- **Technologies Used**: `pytest`, `unittest`, `ast`, `pymupdf`, `numpy`, `torch` (mocked in modular tests).
- **What each test file is verifying**:
  - `test_modular_architecture.py`: Validates `DocumentSafeguardEngine` isolation and dependency injection of mock ingestors/classifiers into `DocumentReviewPipeline`.
  - `test_document_bundle.py`: Verifies the 6 core cross-document bundle rules (conflicts, matches, absent fields, intra-document conflicts, ID isolation, empty inputs).
  - `test_cross_document_consistency.py`: Tests report-level JSON cross-document checks and normalization edge cases.
  - `test_document_safeguards.py`: Tests manual, blank template, and synthetic-document suppression rules.
  - `test_pdf_pipeline_smoke.py`: Creates in-memory digital and image-only PDFs via PyMuPDF and verifies end-to-end ingestion and pipeline execution.
  - `test_property_ai_extraction.py`: Validates candidate extraction accuracy across synthetic deeds, tax receipts, encumbrance certificates, and OCR JSON outputs.
  - `test_synthetic_ocr_robustness.py`: Evaluates regex extractor resilience against clean, medium, and severe OCR degradation text.
  - `test_sample_document_extraction.py` & `test_synthetic_extraction_smoke.py`: Smoke checks on sample/synthetic document collections.

### Step 10: Packaging, One-Click Launchers & Deployment — `pyproject.toml`, `requirements.txt`, `uv.lock`, `run.bat`, `run.sh`, `packages.txt`, `.gitattributes`, `.gitignore`
- **Technologies Used**: Astral `uv` (PEP 621), Windows Batch (`run.bat`), Bash (`run.sh`), Debian `apt` (`packages.txt`), Git (`gitattributes` / `gitignore`).
- **What these files are doing**:
  - `pyproject.toml` & `uv.lock`: Lock and resolve Python dependencies cleanly for instant `uv run streamlit run main.py` or `uv run pytest`.
  - `run.bat` / `run.sh`: Provide zero-config, one-click startup on Windows/macOS/Linux (preferring `uv`, falling back to `.venv` + `pip`).
  - `packages.txt` & `.gitattributes`: Ensure Streamlit Community Cloud installs `tesseract-ocr` cleanly with Unix `LF` line endings and zero BOM.
  - `.gitignore`: Keeps `.venv/`, generated outputs (`review_output/`), and archived legacy scripts (`archive/`) out of Git.

