import io

import numpy as np
import pytest
from pypdf import PdfReader

import demo_core as core
from conftest import FakeEmbedder, encrypt_pdf, make_pdf
from demo_core import PdfError, extract_pages


def test_make_pdf_has_one_page_per_string():
    assert len(PdfReader(io.BytesIO(make_pdf(["a", "b"]))).pages) == 2


def test_fake_embedder_is_deterministic_and_overlap_aware():
    v = FakeEmbedder().embed([
        "refund policy allows returns",
        "refund policy allows returns",
        "quantum chromodynamics lattice",
        "refund policy allows returns quickly",
    ])
    assert v.dtype == np.float32 and v.shape == (4, 256)
    assert float(v[0] @ v[1]) == pytest.approx(1.0)
    assert float(v[0] @ v[2]) < 0.2
    assert float(v[0] @ v[3]) > 0.5


# --- Task 1: PDF ingestion -------------------------------------------------

def test_extract_pages_returns_numbered_text():
    assert extract_pages(make_pdf(["alpha beta", "gamma delta"])) == [(1, "alpha beta"), (2, "gamma delta")]


def test_blank_pages_are_skipped_but_numbering_kept():
    assert extract_pages(make_pdf(["alpha", "", "gamma"])) == [(1, "alpha"), (3, "gamma")]


def test_garbage_bytes_raise_pdferror():
    with pytest.raises(PdfError, match="valid PDF"):
        extract_pages(b"not a pdf")


def test_oversize_file_raises(monkeypatch):
    monkeypatch.setattr(core, "MAX_PDF_MB", 0.0001)
    with pytest.raises(PdfError, match="too large"):
        extract_pages(make_pdf(["x"]))


def test_too_many_pages_raises(monkeypatch):
    monkeypatch.setattr(core, "MAX_PAGES", 2)
    with pytest.raises(PdfError, match="more than 2 pages"):
        extract_pages(make_pdf(["a", "b", "c"]))


def test_encrypted_pdf_raises():
    with pytest.raises(PdfError, match="password"):
        extract_pages(encrypt_pdf(make_pdf(["secret"]), "pw"))


def test_scanned_pdf_raises():
    with pytest.raises(PdfError, match="no selectable text"):
        extract_pages(make_pdf(["", ""]))
