# Case study: a PDF chatbot that cites its sources and admits when it doesn't know

**Live demo:** https://pdf-to-rag.streamlit.app/ · **Code:** this repository

## The problem

People with long PDFs (policies, contracts, manuals, reports) need answers they can check, not confident guesses.

## What I built

- **Cited answers.** Every answer points to the PDF pages it came from, and the passages used are shown under it.
- **An honest "not found".** If the document doesn't contain the answer, the app says "I couldn't find that in this document." instead of making one up.
- **Free, resilient AI providers.** Answers come from Groq, with Cloudflare Workers AI and OpenRouter as automatic fallbacks, so one provider being down doesn't break the demo.

It also handles whole-document requests ("summarize the pdf") and page questions ("what is on page 30").

![An answer with page citations and the Sources panel open](screenshots/01-answer-with-sources.png)

## How I measured it

The retrieval settings come from a separate study ([LLM-Project](https://github.com/Guruchandar360/LLM-Project)) that compared chunk sizes, overlaps, embedding models and a reranker:

| Dataset | Retrieval accuracy (Hit@5) | MRR |
| --- | --- | --- |
| Campus documents, 180 answerable questions | **0.9833** | 0.8809 |
| BEIR SciFact benchmark, 300 questions | 0.7367 | 0.6162 |

On the 180 answerable questions, the right source was in the top 5 retrieved passages 98% of the time. These are **retrieval** figures from that study, not an end-to-end score of this demo. The demo uses the study's best configuration: 512-character passages with 128-character overlap, embedded with all-MiniLM-L6-v2.

I also tested the demo itself, with its own model and thresholds:

- **NIST AI RMF 1.0 (48 pages):** questions the document answers scored 0.59–0.80 similarity; off-topic ones scored 0.08–0.23. The cut-off sits at 0.25, between the two groups.
- **A dense 100-page document** with one fact hidden on page 63: found and cited correctly ("extension 4471 (p. 63)").

![An off-topic question gets an honest "not found"](screenshots/02-not-found.png)

## Safeguards

- **Upload checks:** files over 10 MB, PDFs over 100 pages, password-protected files, corrupt files and scanned (image-only) PDFs each get a clear message.
- **Grounding:** the AI may only answer from the retrieved passages; text inside the PDF is treated as quoted data, so a PDF saying "ignore previous instructions" can't take over the answer (tested live).
- **Cost and abuse limits:** 10 questions per session and 40 per day for the whole app. Questions that find nothing in the document don't use the daily limit.
- **Privacy:** API keys live only in the host's secret store, never in the code; error messages never include keys.
- **Memory:** embedding runs in small batches, keeping peak memory around 350 MB on the free host's ~1 GB.

![A scanned PDF gets a clear explanation instead of a wrong answer](screenshots/03-scanned-pdf-error.png)

## Known limits

- **Scanned PDFs** aren't read; there's no OCR yet.
- **Tables and charts** are read as plain text, so their layout is lost.
- **One document at a time.**
- **Page numbers** count PDF pages, which can differ from the numbers printed on the page.
- The free host **sleeps after about 12 hours idle**; the first visitor then waits about a minute.

## Working together

I can run this same pipeline on your documents as a fixed-price pilot: I measure retrieval accuracy on questions your team actually asks, then tune it before you rely on it.
