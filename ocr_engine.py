"""Module 1+2: PDF ingestion, page classification, OCR/text extraction.

Native (digital) pages -> pdfplumber.
Scanned pages -> Surya OCR (local HF model, loaded once, reused).
"""
from __future__ import annotations
import re
from typing import List
import pdfplumber
from dotenv import load_dotenv

from models import DocumentPage

load_dotenv()
MIN_NATIVE_CHARS = 20  # below this -> treat page as scanned

_surya_predictor = None  # lazy singleton, loaded once


def _get_surya_predictor():
    """Load Surya OCR model from local HF cache. Loaded once, reused."""
    global _surya_predictor
    if _surya_predictor is None:
        from surya.recognition import RecognitionPredictor

        rec = RecognitionPredictor()
        _surya_predictor = rec
    return _surya_predictor


def _strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text).strip()


def _is_native_text_sufficient(text: str) -> bool:
    return bool(text) and len(text.strip()) >= MIN_NATIVE_CHARS


def _extract_native(page) -> str:
    return page.extract_text() or ""


def _extract_native_words(page) -> List[dict]:
    return [
        {"text": w["text"], "x0": w["x0"], "x1": w["x1"],
            "top": w["top"], "bottom": w["bottom"]}
        for w in page.extract_words()
    ]


def _rasterize_page(pdfplumber_page, dpi: int = 200):
    """PIL image of page, for OCR fallback."""
    pil_img = pdfplumber_page.to_image(resolution=dpi).original
    return pil_img


def _ocr_page_with_surya(pil_img) -> tuple[str, List[dict]]:
    """OCR fallback via Surya. Requires vllm or llama-server backend.

    Raises ImportError if the inference backend is not available with a
    helpful message about setup.
    """
    try:
        rec = _get_surya_predictor()
        predictions = rec([pil_img], full_page=True)
    except Exception as e:
        error_msg = str(e)
        if "llama-server binary not found" in error_msg or "llama.cpp" in error_msg:
            raise ImportError(
                "Surya OCR backend (llama.cpp or vllm) is not installed.\n"
                "To use scanned PDFs, install one of:\n"
                "  1. llama.cpp: https://github.com/ggml-org/llama.cpp/releases\n"
                "  2. vllm: pip install vllm\n"
                "Or use PDFs with native (selectable) text instead.\n"
                f"Original error: {error_msg}"
            ) from e
        raise

    result = predictions[0]
    lines_text = [
        _strip_html(block.html)
        for block in result.blocks
        if not block.skipped and block.html
    ]
    full_text = "\n".join([line for line in lines_text if line])
    words = [
        {
            "text": _strip_html(block.html),
            "x0": block.bbox[0], "top": block.bbox[1],
            "x1": block.bbox[2], "bottom": block.bbox[3],
        }
        for block in result.blocks
        if not block.skipped and block.html
    ]
    return full_text, words


def ingest_pdf(pdf_path: str, max_pages: int = 3) -> List[DocumentPage]:
    """Module 1+2 entrypoint. Native text if avail, else Surya OCR fallback.
    Handles rotated pages via pdfplumber page.rotation autocorrection.
    """
    pages: List[DocumentPage] = []
    with pdfplumber.open(pdf_path) as pdf:
        n = min(max_pages, len(pdf.pages))
        for i in range(n):
            p = pdf.pages[i]
            native_text = _extract_native(p)

            if _is_native_text_sufficient(native_text):
                pages.append(DocumentPage(
                    page_number=i + 1,
                    raw_text=native_text,
                    is_scanned=False,
                    words=_extract_native_words(p),
                ))
            else:
                img = _rasterize_page(p)
                ocr_text, ocr_words = _ocr_page_with_surya(img)
                pages.append(DocumentPage(
                    page_number=i + 1,
                    raw_text=ocr_text,
                    is_scanned=True,
                    words=ocr_words,
                ))
    return pages
