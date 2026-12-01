"""
Document Ingestion & Text Extraction Layer for Property AI.

Extracts text from digital PDFs via PyMuPDF (fitz), with automatic
Tesseract OCR fallback for scanned pages.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF
import pytesseract
from PIL import Image


def configure_tesseract(custom_cmd: str | None = None) -> str | None:
    """Configure pytesseract command path from argument, env var, or Windows standard."""
    tesseract_override = (custom_cmd or os.environ.get("TESSERACT_CMD", "")).strip()
    if tesseract_override and Path(tesseract_override).exists():
        pytesseract.pytesseract.tesseract_cmd = tesseract_override
        return tesseract_override

    standard_tesseract = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
    if standard_tesseract.exists():
        pytesseract.pytesseract.tesseract_cmd = str(standard_tesseract)
        return str(standard_tesseract)

    return getattr(pytesseract.pytesseract, "tesseract_cmd", None)


# Run default configuration check on import
configure_tesseract()


def extract_pdf_pages(
    pdf_bytes: bytes,
    min_words_for_digital: int = 8,
    render_scale: float = 2.0,
    ocr_lang: str = "eng",
    ocr_config: str = "--psm 3",
) -> list[dict[str, Any]]:
    """Read text from every PDF page; OCR pages with little/no embedded text.

    Args:
        pdf_bytes: Raw bytes of the uploaded PDF file.
        min_words_for_digital: Threshold above which embedded text is accepted.
        render_scale: Matrix scaling for rendering scanned pages for OCR.
        ocr_lang: Language parameter for Tesseract OCR.
        ocr_config: Configuration flags for Tesseract OCR.

    Returns:
        List of dicts with page_number, text, and extraction_method.
    """
    result: list[dict[str, Any]] = []
    document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        for page_index, pdf_page in enumerate(document, start=1):
            embedded_text = (pdf_page.get_text("text") or "").strip()
            if len(embedded_text.split()) >= min_words_for_digital:
                result.append(
                    {
                        "page_number": page_index,
                        "text": embedded_text,
                        "extraction_method": "pdf_text_layer",
                    }
                )
                continue

            try:
                pixmap = pdf_page.get_pixmap(
                    matrix=pymupdf.Matrix(render_scale, render_scale),
                    alpha=False,
                )
                image_bytes = pixmap.tobytes("png")
                image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                ocr_text = (
                    pytesseract.image_to_string(image, lang=ocr_lang, config=ocr_config) or ""
                ).strip()
                method = "tesseract_ocr"

                if len(ocr_text.split()) < len(embedded_text.split()):
                    # Retain a small existing text layer if OCR produced even less text.
                    text = embedded_text or ocr_text
                    method = "pdf_text_layer" if embedded_text else "tesseract_ocr"
                else:
                    text = ocr_text or embedded_text
                    if not ocr_text and embedded_text:
                        method = "pdf_text_layer"

                result.append(
                    {
                        "page_number": page_index,
                        "text": text,
                        "extraction_method": method,
                    }
                )
            except pytesseract.TesseractNotFoundError as exc:
                if embedded_text:
                    result.append(
                        {
                            "page_number": page_index,
                            "text": embedded_text,
                            "extraction_method": "pdf_text_layer",
                        }
                    )
                else:
                    raise RuntimeError(
                        "Tesseract was not found. Install Tesseract OCR or set "
                        "the TESSERACT_CMD environment variable to the full path "
                        "of tesseract.exe."
                    ) from exc
    finally:
        document.close()
    return result


class PDFIngestor:
    """Configurable PDF ingestor for dependency injection."""

    def __init__(
        self,
        min_words_for_digital: int = 8,
        render_scale: float = 2.0,
        ocr_lang: str = "eng",
        ocr_config: str = "--psm 3",
    ):
        self.min_words_for_digital = min_words_for_digital
        self.render_scale = render_scale
        self.ocr_lang = ocr_lang
        self.ocr_config = ocr_config

    def ingest(self, pdf_bytes: bytes) -> list[dict[str, Any]]:
        return extract_pdf_pages(
            pdf_bytes,
            min_words_for_digital=self.min_words_for_digital,
            render_scale=self.render_scale,
            ocr_lang=self.ocr_lang,
            ocr_config=self.ocr_config,
        )
