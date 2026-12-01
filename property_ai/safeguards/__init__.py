"""Document-level safeguards layer."""

from __future__ import annotations

from property_ai.safeguards.document_safeguards import (
    DocumentSafeguardEngine,
    apply_document_safeguards,
    detect_document_template,
    detect_manual_or_guide,
    detect_synthetic_document,
)

__all__ = [
    "DocumentSafeguardEngine",
    "apply_document_safeguards",
    "detect_document_template",
    "detect_manual_or_guide",
    "detect_synthetic_document",
]
