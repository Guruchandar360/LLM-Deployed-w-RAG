# PDF Q&A Demo

Upload a PDF, ask questions in plain English, and get answers grounded in the document, with page citations and the source passages shown under each answer. The app splits the PDF into overlapping passages, finds the ones most similar to your question with a small embedding model (MiniLM), and asks a hosted LLM to answer only from those passages. If the document doesn't contain the answer, it says "I couldn't find that in this document." instead of guessing. It also handles whole-document summaries ("summarize the pdf") and page questions ("what is on page 30"), and falls back across three free AI providers (Groq, Cloudflare Workers AI, OpenRouter) if one is down.

**Live demo:** https://pdf-to-rag.streamlit.app/

> Demo only. Don't upload confidential documents. Your PDF text and questions are sent to a third-party AI provider.

## Limits

- 10 MB per PDF
- 100 pages per PDF
- 10 questions per session
- 40 questions per day for the whole app

The app runs on Streamlit Community Cloud's free tier, so it sleeps after about 12 hours idle and the first visitor waits about a minute while it wakes up.

## Run it locally

Requires Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`, then fill in your keys. At least one provider is needed; leave the others empty. The file is git-ignored, so your keys stay on your machine.

```bash
streamlit run demo_app.py
```

To check your keys without opening the app, run `python smoke_test.py`. It prints `PASS` or `FAIL` for each configured provider.

## Accuracy

The accuracy figures (Hit@5 0.9833 on a 200-question campus set, 0.7367 on SciFact) come from my separate RAG study in [LLM-Project](https://github.com/Guruchandar360/LLM-Project), not from this demo.
