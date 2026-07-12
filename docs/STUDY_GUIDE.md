# Study guide — know this project cold

**Read this, then read the code with it open.** The goal is not to memorize
answers — it's to actually understand the project so that when an interviewer
digs in, you're explaining something you understand, not reciting. The whole
core library is a few hundred lines; you can genuinely learn all of it in an
afternoon.

If you get a question you don't know: say *"I didn't implement that part — here's
how I'd approach it."* That answer beats a confident wrong one every time.

---

## 30-second pitch (say this out loud until it's natural)

> "DocuChat is a small RAG app — you upload a PDF, ask a question, and it answers
> using only that document, with citations back to the exact chunks it used. The
> pipeline is the standard one: extract text, split it into overlapping chunks,
> embed them, retrieve the top-k most similar chunks for your question, and hand
> those to an LLM on Groq with a prompt that forces it to answer only from the
> context and cite its sources. The point of the citations is groundedness — you
> can check every claim against the source, so it's not just a chatbot you have
> to trust."

---

## The one diagram to internalize

Document → chunk into overlapping windows → embed each chunk → (at query time)
embed the question, find the top-k most similar chunks → put those chunks in the
prompt, numbered → LLM answers using only them, citing the numbers → show the
answer plus the source chunks.

If you understand *that data flow*, you understand the project.

---

## Core concepts, explained simply (be able to say each in one breath)

**RAG (Retrieval-Augmented Generation).** Instead of trusting the model's memory,
you fetch relevant documents at query time and put them in the prompt so the
model answers from real source text. Reduces hallucination and lets you cite
sources.

**Chunking.** Splitting a long document into smaller passages so retrieval can
target the relevant part instead of the whole document, and so you only send the
relevant slices to the (finite, paid) LLM context.

**Overlap.** Sharing some characters between neighboring chunks so a sentence
that sits on a boundary isn't cut in half and lost to retrieval.

**Embeddings.** A model maps text to a vector so that passages with similar
*meaning* land close together in vector space. You retrieve by similarity
(cosine). This is what lets you match a question to a passage that uses
different words but means the same thing.

**Cosine similarity.** The cosine of the angle between two vectors — 1.0 means
same direction (very similar), 0 means unrelated. Because we normalize the
vectors, cosine is just their dot product.

**Top-k retrieval.** Return the k most similar chunks. Bigger k = more context
(more recall, more tokens, more chance of distracting junk); smaller k = tighter,
cheaper, but risks missing the answer. It's the main knob, exposed as a slider.

**Citations / groundedness.** The answer references the numbered chunks it used
(`[1]`, `[2]`). This is what makes RAG defensible: every claim is traceable to a
source passage instead of asserted on faith.

**Temperature 0.** Makes the LLM (near-)deterministic — same question + same
context → same answer. Good for demos and debugging.

**Graceful degradation.** The app must run for whoever clones it. So: no key →
still retrieve and show passages, skip generation; no embedding model → fall back
to a zero-dependency hashing retriever. Say so honestly; don't fake it.

---

## File-by-file (what each does and the line to look at)

- **`docuchat/loader.py`** — file → plain text. `.txt` is a read; `.pdf` uses
  `pypdf`, page by page. *Interviewer note:* pypdf reads a text layer only — no
  OCR for scanned PDFs.

- **`docuchat/chunker.py`** — the design-decision file. `chunk_text` slides a
  ~600-char window with ~100-char overlap, snapping to whitespace so words
  aren't cut. Each `Chunk` records its character span, which is what makes
  citations honest. *Read this first — it's the most likely deep-dive.*

- **`docuchat/index.py`** — the retriever. Two classes with one interface,
  `.search(query, k) -> list[(Chunk, score)]`: `EmbeddingIndex`
  (sentence-transformers + cosine, the real one) and `HashingIndex` (zero-dep
  fallback, uses a stable djb2 hash so it's reproducible). `build_index` picks
  the best available.

- **`docuchat/rag.py`** — the orchestrator. Retrieve top-k → number the chunks →
  either call Groq for a cited answer, or (no key) return the top passage with a
  disabled-generation note. Always returns the `Source` list so the UI can show
  citations either way.

- **`docuchat/llm.py`** — the only module that calls Groq. Builds the client
  (with proxy support via a custom httpx client), holds the strict system prompt
  ("answer only from context, cite the chunks, say so if it's not there").

- **`docuchat/config.py`** — loads settings from `.env` (key, model, proxy,
  embedding model). `generation_enabled` is the flag the rest of the code checks
  before trying to call Groq. No secrets in code.

- **`app.py`** — Streamlit UI. Upload/sample → cached index build → question →
  answer + expandable source panels. Thin on purpose; all logic is in the library.

- **`tests/`** — offline tests (hashing fallback, no key, no download):
  `test_chunker.py` (count + overlap correctness), `test_index.py` (keyword
  query retrieves the chunk containing the keyword).

---

## Likely interview questions + honest answers

**Q: Walk me through the project.**
Use the 30-second pitch, then trace the data-flow diagram above.

**Q: How do you chunk, and why those numbers?**
~600-char windows with ~100-char overlap, snapped to word boundaries. Big enough
to be a self-contained paragraph, small enough to be a precise retrieval target;
the overlap keeps boundary-straddling sentences whole. They're tunable constants,
not magic — I'd tune per corpus. (Then open `chunker.py`.)

**Q: Why character-based chunking instead of tokens?**
Dependency-free, deterministic, easy to test, and character length tracks token
length closely enough for a demo. Against a hard token budget I'd use the model's
real tokenizer. (Stated openly in DECISIONS.md — don't oversell it.)

**Q: How does retrieval work?**
Embed every chunk into a normalized vector; embed the question the same way;
rank chunks by cosine similarity (= dot product, since vectors are normalized);
return the top k. For one document that's a fast brute-force scan — no ANN index
needed at this scale.

**Q: What's the hashing fallback and why is it there?**
A zero-dependency stand-in: hash tokens into a bag-of-words vector, rank by
cosine. It's honestly weak — only matches shared words, not meaning — but it lets
the app and tests run with just the standard library, no model download, no key.
The real retriever is `EmbeddingIndex`; judge the project on that. (And I use a
*stable* hash, not Python's randomized `hash()`, so tests are reproducible.)

**Q: How do the citations actually work / how do you stop hallucination?**
Retrieved chunks are numbered and put in the prompt; the system prompt forces the
model to answer only from that context, cite the numbers it used, and say "I
couldn't find that in the document" otherwise. `rag.py` returns the source chunks
so the UI can show them. It's not a *guarantee* against hallucination — a
determined model can still drift — which is exactly why the sibling
`rag-eval-harness` exists to measure faithfulness.

**Q: What happens with no API key?**
It doesn't crash or fake an answer. Retrieval still runs and the UI shows the
most relevant passages with a note that generation is disabled. Set a key to get
a synthesized, cited answer.

**Q: Why Groq? Why temperature 0?**
Fast, cheap, OpenAI-compatible SDK; model id is configurable and defaults to a
production model (`llama-3.3-70b-versatile`). Temperature 0 for reproducible
answers when demoing/debugging.

**Q: What are the limitations?** (Answering this well signals maturity.)
Single document, no persistence, in-memory brute-force index, no OCR for scanned
PDFs, character (not token) chunking, and no answer-quality metrics here (that's
the sibling project). All listed in `DECISIONS.md`.

**Q: How would you take this to production?**
Multi-document ingestion with a persistent vector store (FAISS/pgvector) behind
the same `.search` interface; token-based chunking; an OCR path for scanned PDFs;
streaming responses in the UI; and wire it to `rag-eval-harness` to track
retrieval + faithfulness metrics as a regression gate on every change.

**Q: How does this relate to the eval harness?**
This is the *application*; that is the *measurement*. They share a philosophy
(small, honest, runs anywhere, graceful fallback) and a retriever interface
shape. In a real setup, DocuChat's retriever would be the thing the harness
scores.

---

## What to be able to DO live (not just say)

1. Run `PYTHONPATH=. python -m pytest tests/ -v` and explain one test.
2. Run the app (`streamlit run app.py`), load the sample contract, ask a
   question (e.g. *"What is the notice period for termination?"*), and read an
   answer + its citations out loud.
3. Open `chunker.py` and explain the sliding window + overlap on a tiny example.
4. Open `index.py` and explain cosine similarity and why the vectors are
   normalized.

If you can do those four things, you understand this project as well as anyone
who wrote it. That's the honest bar — clear it and the "did you really build
this?" question answers itself.
