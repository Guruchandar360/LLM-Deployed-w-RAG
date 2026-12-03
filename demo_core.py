"""Core logic for the PDF Q&A demo. Everything except drawing the UI."""

import io
from dataclasses import dataclass
from typing import Protocol

import numpy as np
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


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int


def chunk_pages(
    pages: list[tuple[int, str]],
    chunk_words: int = CHUNK_WORDS,
    overlap: int = OVERLAP_WORDS,
) -> list[Chunk]:
    """Split each page into overlapping word windows. Chunks never cross pages."""
    if not 0 <= overlap < chunk_words:
        raise ValueError("overlap must be at least 0 and smaller than chunk_words")
    step = chunk_words - overlap
    chunks = []
    for page, text in pages:
        words = text.split()
        start = 0
        while start < len(words):
            chunks.append(Chunk(" ".join(words[start:start + chunk_words]), page))
            if start + chunk_words >= len(words):
                break
            start += step
    return chunks


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedder:
    """MiniLM on ONNX via fastembed. Imported lazily so tests never load it."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.embed(texts)), dtype="float32")


@dataclass(frozen=True)
class Hit:
    text: str
    page: int
    score: float


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


class PdfIndex:
    """In-memory cosine-similarity index over one document's chunks."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray, embedder: Embedder) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.embedder = embedder

    @classmethod
    def build(cls, pages: list[tuple[int, str]], embedder: Embedder) -> "PdfIndex":
        chunks = chunk_pages(pages)
        vectors = _normalize(embedder.embed([c.text for c in chunks]))
        return cls(chunks, vectors, embedder)

    def search(self, query: str, top_k: int = TOP_K, min_score: float = MIN_SCORE) -> list[Hit]:
        q = _normalize(self.embedder.embed([query])[0])
        scores = self.vectors @ q
        order = np.argsort(-scores, kind="stable")
        hits = [
            Hit(self.chunks[i].text, self.chunks[i].page, float(scores[i]))
            for i in order
            if scores[i] >= min_score
        ]
        return hits[:top_k]
