import io

import numpy as np
import pytest
from pypdf import PdfReader

from conftest import FakeEmbedder, make_pdf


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
