"""Core logic for the PDF Q&A demo. Everything except drawing the UI."""

import io

from pypdf import PdfReader

MAX_PDF_MB = 10
MAX_PAGES = 100
MAX_QUESTIONS_PER_SESSION = 10
MAX_QUESTIONS_PER_DAY = 40
MAX_QUESTION_CHARS = 500
MIN_SCORE = 0.25
TOP_K = 5
CHUNK_WORDS = 380   # word-based approximation of the study's 512 tokens
OVERLAP_WORDS = 95  # word-based approximation of the study's 128 tokens


class PdfError(Exception):
    """Raised for an unusable upload. The message is safe to show a visitor."""


def extract_pages(data: bytes) -> list[tuple[int, str]]:
    """Return (page_number, text) for each page with text, 1-based."""
    if len(data) > MAX_PDF_MB * 1024 * 1024:
        raise PdfError(f"This file is too large. The limit is {MAX_PDF_MB:g} MB.")
    try:
        reader = PdfReader(io.BytesIO(data))
        encrypted = reader.is_encrypted
    except Exception:
        raise PdfError("This doesn't look like a valid PDF file.") from None
    if encrypted:
        raise PdfError("This PDF is password-protected. Please upload an unlocked copy.")
    try:
        page_count = len(reader.pages)
    except Exception:
        raise PdfError("This doesn't look like a valid PDF file.") from None
    if page_count > MAX_PAGES:
        raise PdfError(f"This PDF has more than {MAX_PAGES} pages, which is the demo's limit.")

    pages = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:
            text = ""
        if text:
            pages.append((number, text))
    if not pages:
        raise PdfError("This PDF has no selectable text. It looks scanned, so the demo can't read it.")
    return pages
