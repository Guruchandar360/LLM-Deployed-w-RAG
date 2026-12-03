import re

import numpy as np
from fpdf import FPDF

DIM = 256


def make_pdf(pages: list[str]) -> bytes:
    """One PDF page per string; an empty string gives a blank page."""
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


class FakeEmbedder:
    """Bag-of-words embedder: each new lowercase word gets the next free column."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), DIM), dtype="float32")
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                col = self.vocab.setdefault(word, len(self.vocab))
                if col >= DIM:
                    raise ValueError("FakeEmbedder vocabulary is full")
                out[row, col] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


def encrypt_pdf(data: bytes, pw: str) -> bytes:
    import io

    from pypdf import PdfReader, PdfWriter

    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(data)))
    writer.encrypt(pw)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()
