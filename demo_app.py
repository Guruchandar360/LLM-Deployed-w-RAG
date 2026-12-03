"""Streamlit UI for the PDF Q&A demo. All logic lives in demo_core."""

import os

import streamlit as st

import demo_core as core


def load_settings() -> dict[str, str]:
    """Streamlit secrets, overridden by environment variables. A missing secrets file is fine."""
    settings: dict[str, str] = {}
    try:
        settings.update({k: str(v) for k, v in st.secrets.items()})
    except Exception:
        pass
    settings.update(os.environ)
    return settings


@st.cache_resource
def get_embedder():
    return core.FastEmbedder()


@st.cache_resource
def get_counter():
    return core.DailyCounter(core.MAX_QUESTIONS_PER_DAY)


def with_video(text: str, video_url: str) -> str:
    return f"{text} [Watch the video]({video_url})" if video_url else text


st.set_page_config(page_title="PDF Q&A Demo", page_icon="📄")
settings = load_settings()
video_url = settings.get("DEMO_VIDEO_URL", "").strip()

state = st.session_state
state.setdefault("index", None)
state.setdefault("file_key", None)
state.setdefault("upload_error", None)
state.setdefault("history", [])
state.setdefault("asked", 0)
state.setdefault("pending", None)  # a question waiting for its answer

st.title("Ask your PDF")
st.info(core.NOTICE)
if video_url:
    st.markdown(f"[Watch the 2-minute video]({video_url})")

uploaded = st.file_uploader(
    f"Upload a PDF (up to {core.MAX_PDF_MB} MB, {core.MAX_PAGES} pages)", type="pdf"
)
file_key = f"{uploaded.name}:{uploaded.size}" if uploaded is not None else None
if file_key != state.file_key:
    state.file_key = file_key
    state.history = []  # a new document starts a new chat; the question count stays
    state.pending = None
    state.index = None
    state.upload_error = None
    if uploaded is not None:
        with st.spinner("Reading and indexing your PDF..."):
            try:
                pages = core.extract_pages(uploaded.getvalue())
                state.index = core.PdfIndex.build(pages, get_embedder())
            except core.PdfError as exc:
                state.upload_error = str(exc)

if state.upload_error:
    st.error(state.upload_error)



def render_body(message: dict) -> None:
    st.markdown(message["content"])
    if message["hits"]:
        with st.expander("Sources"):
            for hit in message["hits"]:
                score = f" (score {hit.score:.2f})" if hit.score > 0 else ""
                st.markdown(f"**Page {hit.page}**{score}")
                st.text(core.snippet(hit))


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        render_body(message)


def questions_left() -> str:
    return f"Questions left: {max(0, core.MAX_QUESTIONS_PER_SESSION - state.asked)}"


# The count sits above the chat, but is only final after a new question is
# answered, so draw it into a placeholder and fill it in at the end.
count_slot = st.empty()
count_slot.caption(questions_left())
for message in state.history:
    render_message(message)

# While a question is pending the chat box is disabled, so a second question
# can't interrupt the run that is fetching the first answer.
question = st.chat_input(
    "Ask a question about your PDF",
    disabled=state.index is None or state.pending is not None,
)
if question and state.index is not None and state.pending is None:
    state.history.append({"role": "user", "content": question, "hits": []})
    state.pending = question
    st.rerun()  # redraw with the question shown and the chat box locked

if state.pending is not None and state.index is not None:
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = core.ask(
                state.pending,
                state.index,
                core.providers_from_env(settings),
                get_counter(),
                state.asked,
            )
    if result.status not in (core.SESSION_LIMIT, core.AT_CAPACITY, core.INVALID):
        state.asked += 1
    text = result.text
    if result.status in (core.AT_CAPACITY, core.UNAVAILABLE):
        text = with_video(text, video_url)
    state.history.append({"role": "assistant", "content": text, "hits": result.hits})
    state.pending = None
    st.rerun()  # redraw with the answer in place and the chat box unlocked

count_slot.caption(questions_left())
