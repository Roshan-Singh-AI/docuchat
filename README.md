# DocuChat — Chat with your contracts (and any PDF)

**Upload a contract, ask "what's the notice period for termination?", and get an
answer that's grounded in — and cited back to — the exact clause.** No "the AI
said so, trust me": every answer points at the exact chunks it came from, so you
(or your legal team) can check it against the source text.

Contracts are the ideal use case: they're long, dense, and full of buried
clauses — *"What are the payment terms?"*, *"What's the liability cap?"*, *"How
much notice do I need to give to terminate?"* — that a person has to hunt for
page by page. DocuChat turns that into a question. It works on any PDF/text, but
the bundled sample is a **Master Services Agreement** so the demo reads like a
real business use case.

This is a deliberately *small, honest* RAG demo. It does one thing — question
answering over a **single document** — and shows the whole pipeline in readable
code: load → chunk → embed → retrieve top-k → answer with citations via Groq.

> Sibling project: [rag-eval-harness](../rag-eval-harness) — that one *measures*
> RAG quality; this one *is* a minimal RAG app. Same philosophy: tiny, runnable
> for anyone who clones it, and defensible in an interview.

---

## Why this exists

"I built a RAG chatbot" is table stakes in 2026. What makes a demo defensible is
being able to (a) explain every stage of the pipeline in your own words and
(b) show that the answer is grounded, not hallucinated. DocuChat is built for
exactly that conversation: the core library is a few hundred lines, the UI is
thin, and the answer always ships with its sources.

It also **degrades gracefully**, the way a portfolio project has to if you want
people to actually run it:

- **No API key?** It still retrieves and shows the most relevant passages —
  generation is just skipped, with a clear note.
- **No `sentence-transformers` installed?** It falls back to a zero-dependency
  hashing retriever so the app and tests run with only the standard library.

## Architecture

```
                upload .pdf / .txt   (or the bundled data/sample.txt)
                          │
                          ▼
                 ┌──────────────────┐
                 │ loader.py        │  pypdf text extraction (or read .txt)
                 └──────────────────┘
                          │  plain text
                          ▼
                 ┌──────────────────┐
                 │ chunker.py       │  ~600-char windows, 100-char overlap
                 └──────────────────┘
                          │  list[Chunk]  (text + char span)
                          ▼
                 ┌───────────────────────────────────────────┐
                 │ index.py                                    │
                 │   • EmbeddingIndex  (all-MiniLM-L6-v2)      │
                 │   • HashingIndex    (zero-dep fallback)     │
                 └───────────────────────────────────────────┘
                          │  index.search(question, k)
                          ▼
                 ┌──────────────────┐        ┌───────────────────────────┐
                 │ rag.py           │───────▶│ llm.py  (Groq, cited answer)│
                 │ retrieve top-k   │        │ or graceful no-key fallback │
                 │ number sources   │        └───────────────────────────┘
                 └──────────────────┘
                          │  RAGAnswer(answer, sources[])
                          ▼
                     app.py (Streamlit)  →  answer + expandable citations
```

## Quickstart

```bash
# Using uv (the fast, modern Python package manager) — recommended:
uv run --extra ui --extra embeddings streamlit run app.py

# ...or plain pip + streamlit:
pip install -e '.[ui,embeddings]'
streamlit run app.py
```

Then in the browser:

1. Pick a document in the sidebar — upload a PDF/.txt, or tick **"use the
   bundled sample document"** (a sample Master Services Agreement) to try it
   instantly.
2. Type a question (e.g. *"What is the notice period for termination?"* or
   *"What are the payment terms?"*).
3. Read the answer, then expand the **Sources** to see the exact clause it cited.

**No Groq key?** It still runs — you'll get the top retrieved passages with a
note that generation is disabled. Set a key to get a synthesized, cited answer:

```bash
cp .env.example .env      # then paste your key from console.groq.com/keys
```

## What the screen looks like

There's no screenshot committed (keeping the repo text-only), but here's what
you see: a title bar "📄 DocuChat", a left sidebar to choose a document and view
status (Generation: enabled/disabled, which retriever is active), a main pane
with a question box and a **k** slider, then the **Answer** rendered as Markdown
with inline citations like `[1]`, and a **Sources** section of expandable panels
— one per retrieved chunk, each labeled with its citation number, chunk id,
character span, and retrieval score.

## Real data — CUAD contracts

The repo ships a small **fictional** sample contract (`data/sample.txt`, a made-up
Master Services Agreement between "Acme Corporation" and "Vendor Solutions LLC")
so the demo runs with **zero setup and no downloads**. It is a sample, not legal
advice.

To try the pipeline on *real* contracts, DocuChat can ingest
[**CUAD** — the Contract Understanding Atticus Dataset](https://huggingface.co/datasets/theatticusproject/cuad),
the standard **public** dataset for contract understanding: ~500 real commercial
contracts with expert legal annotations, released by
[The Atticus Project](https://www.atticusprojectai.org/cuad) under CC-BY-4.0.

```bash
pip install '.[cuad]'                          # optional; pulls in `datasets`
python scripts/load_cuad.py --count 3 --out-dir data/cuad
```

That writes a few genuine CUAD contracts out as `.txt` files (the same format
the loader and the Streamlit uploader already accept); then upload one in the
sidebar and ask it questions. Honest scope: this only **ingests CUAD contracts
for Q&A** — it does not train or evaluate on CUAD's annotations, and the dataset
files are **not** downloaded or committed by default (`data/cuad/` is
gitignored). The `datasets` dependency and CUAD path are optional; nothing here
is needed to run the demo or the (offline) tests.

## Configuration

Copy `.env.example` to `.env` and fill in your values:

```
GROQ_API_KEY="..."                    # from console.groq.com/keys
GROQ_MODEL="llama-3.3-70b-versatile"  # any current Groq model
HTTP_PROXY="http://localhost:3128"    # optional — corporate proxy
HTTPS_PROXY="http://localhost:3128"   # optional — corporate proxy
EMBEDDING_MODEL="all-MiniLM-L6-v2"    # local embedding model
```

`.env` is gitignored. **Never commit real keys.**

## Development / tests

The tests run **offline** — no model download, no API key — by using the
zero-dependency hashing retriever.

```bash
# with uv:
uv run --extra dev pytest -v

# or plain:
pip install pytest pypdf
PYTHONPATH=. python -m pytest tests/ -v
```

`tests/test_chunker.py` pins chunk count + overlap correctness;
`tests/test_index.py` checks that a keyword query retrieves the chunk that
contains that keyword.

## Honest scope (read this before an interview)

- This is a **single-document** demo, not a multi-document knowledge base. No
  persistence — the index lives in memory for the session.
- The vector index is a brute-force in-memory scan, not a real ANN store
  (FAISS/pgvector). Fine for one document; you'd swap it out at scale.
- `pypdf` extracts a text layer only — **it does not OCR scanned PDFs.**
- Chunking is by **character count**, not tokens (dependency-free and
  deterministic; close enough for a demo).
- There are **no answer-quality metrics here on purpose** — that's the sibling
  `rag-eval-harness`'s job. This repo is the app; that one is the eval.

See [`DECISIONS.md`](DECISIONS.md) for *why* behind each choice, and
[`docs/STUDY_GUIDE.md`](docs/STUDY_GUIDE.md) to learn it cold for interviews.

## License

MIT — see [LICENSE](LICENSE).
