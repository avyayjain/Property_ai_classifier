"""Centralized repository path definitions for Property AI."""

from __future__ import annotations

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
SAMPLES_DIR = DATA_DIR / "samples"
OUTPUT_DIR = PROJECT_DIR / "review_output"
OCR_OUTPUT_DIR = PROJECT_DIR / "ocr_output"
MODEL_DIR = PROJECT_DIR / "property_bert_tiny_candidate_v7_augmented"
SPLIT_METADATA_PATH = PROJECT_DIR / "model_comparison_v7" / "split_metadata.json"
