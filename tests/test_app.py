from pathlib import Path

from streamlit.testing.v1 import AppTest

import demo_core as core
from conftest import FakeUpload, make_pdf

APP = str(Path(__file__).resolve().parent.parent / "demo_app.py")
REFUND_PDF = make_pdf(["refund policy allows returns within thirty days"])


def _app():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def _ask(at, question):
    at.chat_input[0].set_value(question).run()
    assert not at.exception
    return at


def _assistant_text(at):
    return [m.markdown[0].value for m in at.chat_message if m.name == "assistant"]


def test_renders_notice_and_disables_chat_before_upload():
    at = _app()
    assert at.info[0].value == core.NOTICE
    assert at.chat_input[0].disabled is True


def test_invalid_pdf_shows_friendly_error(app_env):
    app_env.upload = FakeUpload("junk.pdf", b"junk")
    at = _app()
    assert "valid PDF" in at.error[0].value


def test_question_shows_answer_and_sources(app_env):
    app_env.upload = FakeUpload("a.pdf", REFUND_PDF)
    at = _ask(_app(), "refund policy")
    assert app_env.answer in _assistant_text(at)
    assert at.expander[0].label == "Sources"
    assert at.caption[0].value == "Questions left: 9"


def test_session_limit_message(app_env):
    app_env.upload = FakeUpload("a.pdf", REFUND_PDF)
    at = _app()
    at.session_state["asked"] = 10
    _ask(at, "refund policy")
    assert any("10 questions" in t for t in _assistant_text(at))
    assert app_env.calls == []


def test_capacity_message_includes_video_link(app_env, monkeypatch):
    monkeypatch.setenv("DEMO_VIDEO_URL", "https://example.com/v")
    monkeypatch.setattr(core, "MAX_QUESTIONS_PER_DAY", 0)
    app_env.upload = FakeUpload("a.pdf", REFUND_PDF)
    at = _ask(_app(), "refund policy")
    texts = _assistant_text(at)
    assert any(core.CAPACITY_TEXT in t and "https://example.com/v" in t for t in texts)


def test_new_upload_does_not_reset_question_count(app_env):
    app_env.upload = FakeUpload("a.pdf", REFUND_PDF)
    at = _app()
    _ask(at, "refund policy")
    _ask(at, "refund returns")
    assert at.caption[0].value == "Questions left: 8"

    app_env.upload = FakeUpload("b.pdf", make_pdf(["shipping takes five business days"]))
    at.run()
    assert at.caption[0].value == "Questions left: 8"
    assert _assistant_text(at) == []

    app_env.answer = "Five business days (p. 1)."
    _ask(at, "shipping days")
    assert "Five business days (p. 1)." in _assistant_text(at)
    assert at.caption[0].value == "Questions left: 7"


def test_page_question_sources_show_no_score(app_env):
    app_env.upload = FakeUpload("a.pdf", make_pdf(["refund policy", "shipping takes five days"]))
    at = _ask(_app(), "what is on page 2")
    body = " ".join(m.value for m in at.expander[0].markdown)
    assert "Page 2" in body and "score" not in body
