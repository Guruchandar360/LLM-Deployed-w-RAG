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


# --- Streamlit AppTest support ---------------------------------------------

import pytest  # noqa: E402


class FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self.size = len(data)
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class AppEnv:
    """Handles tests use to steer the app: the current upload and provider calls."""

    def __init__(self) -> None:
        self.upload: FakeUpload | None = None
        self.answer = "Thirty days (p. 1)."
        self.calls: list[str] = []

    def fake_call(self, provider, messages):
        self.calls.append(provider.name)
        return self.answer


@pytest.fixture(autouse=True)
def app_env(monkeypatch):
    import streamlit as st

    import demo_core

    env = AppEnv()
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: env.upload)
    monkeypatch.setattr(demo_core, "FastEmbedder", FakeEmbedder)
    monkeypatch.setattr(demo_core, "call_provider", env.fake_call)
    for var in ("CLOUDFLARE_WORKERS_AI_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "OPENROUTER_API_KEY", "DEMO_VIDEO_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "x")
    st.cache_resource.clear()
    yield env
    st.cache_resource.clear()
