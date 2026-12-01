# SKILL.md — Operational Skills & Developer Runbook

This runbook documents operational procedures, testing workflows, and debugging capabilities for AI agents and developers working on **Property AI**.

---

## 1. Skill: Running the Test Suite

Always execute tests using the project virtual environment (`.venv`).

### Full Test Suite Run
```powershell
& ".\.venv\Scripts\python.exe" -m pytest
```
*Expected Output*: `62 passed` in ~10–14 seconds.

### Targeted Module Testing
Run specific test modules when modifying components:
```powershell
# Cross-document consistency unit tests (6 standard tests)
& ".\.venv\Scripts\python.exe" -m pytest tests/test_document_bundle.py

# Document safeguards (manuals, templates, synthetic markers)
& ".\.venv\Scripts\python.exe" -m pytest tests/test_document_safeguards.py

# Candidate extraction rules
& ".\.venv\Scripts\python.exe" -m pytest tests/test_property_ai_extraction.py

# PDF text layer & ingestion smoke tests
& ".\.venv\Scripts\python.exe" -m pytest tests/test_pdf_pipeline_smoke.py

# OCR robustness & degradation tests
& ".\.venv\Scripts\python.exe" -m pytest tests/test_synthetic_ocr_robustness.py
```

---

## 2. Skill: Launching & Operating the Streamlit Review UI

### Launch Local Server
```powershell
& ".\.venv\Scripts\streamlit.exe" run main.py
```
By default, the server runs on `http://localhost:8501`.

### Configure Tesseract Path (Windows)
If Tesseract is not installed in `C:\Program Files\Tesseract-OCR\tesseract.exe`, set the environment variable prior to launch:
```powershell
$env:TESSERACT_CMD = "C:\CustomPath\Tesseract-OCR\tesseract.exe"
& ".\.venv\Scripts\streamlit.exe" run main.py
```

### Headless Execution
To start Streamlit without opening a browser window:
```powershell
& ".\.venv\Scripts\streamlit.exe" run main.py --server.headless true
```

---

## 3. Skill: Programmatic Bundle Consistency Auditing

To compare documents programmatically without launching the UI:

```python
from property_ai.bundle.document_bundle import compare_document_bundle

bundle_reports = [
    {
        "source_file": "sale_deed.pdf",
        "report": {
            "sale_deed_candidate_fields": [
                {"field": "property_identifier_candidate", "candidate_value": "PROP-DEL-101"},
                {"field": "sale_consideration_candidate", "candidate_value": "50,00,000"}
            ]
        }
    },
    {
        "source_file": "tax_receipt.pdf",
        "report": {
            "general_candidate_fields": [
                {"field": "property_identifier_candidate", "candidate_value": "PROP-DEL-101"},
                {"field": "assessment_identifier_candidate", "candidate_value": "MCD-TAX-889"}
            ]
        }
    }
]

comparison_results = compare_document_bundle(bundle_reports)
for item in comparison_results:
    print(f"[{item['status']}] {item['check']}: {item['candidate_values']}")
```

---

## 4. Skill: Evaluating OCR Robustness & Metrics

Property AI includes synthetic degradation fixtures in `test_fixtures/ocr/` to evaluate Character Error Rate (CER) and Word Error Rate (WER):

### Run Synthetic OCR Evaluation
```powershell
& ".\.venv\Scripts\python.exe" -m pytest tests/test_synthetic_ocr_robustness.py
```
This evaluates extraction robustness across clean, medium, and severe OCR degradation scenarios.

---

## 5. Skill: Streamlit Cloud Deployment Verification

Before pushing updates to GitHub or deploying to Streamlit Community Cloud:

1. **Verify `packages.txt` Encoding**:
   `packages.txt` must NOT contain a UTF-8 BOM (`\xef\xbb\xbf`) or CRLF line endings.
   ```powershell
   python -c "with open('packages.txt', 'rb') as f: data = f.read(); assert not data.startswith(b'\xef\xbb\xbf'), 'BOM detected!'; print('Clean packages.txt:', data)"
   ```
2. **Verify Dependency Lock**:
   Confirm all packages in [requirements.txt](file:///C:/Users/avyay/Documents/code%20folder/Property_ai_classifier/requirements.txt) install without version conflicts:
   ```powershell
   & ".\.venv\Scripts\python.exe" -m pip check
   ```

---

## 6. Skill: Evaluating Classification Disagreement

To inspect predictions from both the TF-IDF baseline and BERT-Tiny transformer on arbitrary text:

```python
from property_ai.classification import predict_document as classifier
from property_ai.extraction import property_ai_review as review

# Load models
baseline_model = classifier.load_baseline()
tokenizer, transformer_model, device, label_mapping = classifier.load_transformer()

sample_text = "This deed of absolute sale executed on this 15th day of July between vendor and vendee..."

# Classify page
prediction = classifier.classify_page(
    sample_text, baseline_model, tokenizer, transformer_model, device, label_mapping
)

baseline_label = review.get_baseline_label(prediction)
bert_label = review.get_bert_label(prediction)
status = review.get_classifier_status(prediction)

print(f"TF-IDF: {baseline_label} | BERT-Tiny: {bert_label} | Status: {status}")
if baseline_label != bert_label:
    print("Safeguard triggered: Document marked needs_review (Unresolved)")
```
