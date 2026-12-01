"""Document ingestion and OCR fallback layer."""

from __future__ import annotations

from property_ai.ingestion.document_ingestion import (
    PDFIngestor,
    configure_tesseract,
    extract_pdf_pages,
)

__all__ = ["PDFIngestor", "configure_tesseract", "extract_pdf_pages"]
