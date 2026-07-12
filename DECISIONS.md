# Design decisions

Hiring managers read this file to see *how you think*, not just what you built.
Every choice here is one you should be able to defend in an interview.

## Why a separate core library (`docuchat/`) from the UI (`app.py`)?

The retrieval-and-answer logic should not depend on Streamlit. Keeping
`docuchat/` framework-free means it's unit-testable without spinning up a web
server, reusable from a CLI or notebook, and easy to reason about. `app.py` is a
thin presentation layer — if you deleted it, the library would still work and
still be tested. This is the same separation that lets the sibling eval harness
plug into "any retriever."

## Why chunk size ~600 characters with ~100 character overlap?

Chunking trades two failure modes against each other. Chunks that are **too
large** dilute the retrieval signal (the one relevant sentence is buried among
paragraphs of unrelated text, and you burn context tokens) and blur citations.
Chunks that are **too small** lose the surrounding context a passage needs to be
interpretable on its own. For prose, a few hundred characters is roughly a
paragraph (~100–150 words), which is a natural unit of meaning — big enough to
stand alone, small enough to be precise.

The **overlap** exists for one concrete reason: a sentence that answers the
question might straddle a chunk boundary. Without overlap, it gets cut in half
and neither chunk retrieves well. ~100 characters (a sentence or two) is enough
to keep boundary-straddling content whole in at least one chunk, without
inflating the index much. These are defaults, not laws — they're constants at
the top of `chunker.py` and should be tuned per corpus (code, tables, and legal
text all want different values).

## Why chunk by characters, not tokens?

Token-accurate chunking needs a tokenizer (a model-specific dependency and,
often, a download). Character chunking is **dependency-free, deterministic, and
trivially testable** — and character length correlates closely enough with token
length that for a demo it's a fine proxy. I state this trade-off openly rather
than pretending it's token-exact. In production against a strict context budget,
I'd switch to the model's real tokenizer.

## Why snap chunk boundaries to whitespace?

Slicing purely by character index cuts words in half ("…the powerhouse of the
ce" | "ll…"), which hurts both retrieval (broken tokens) and citation
readability. So the chunker backs up to the last space within the window before
cutting — but only if that doesn't shrink the chunk below half size, so we never
create tiny fragments. Small touch, real quality improvement.

## Why citations at all?

Citations are the entire point of RAG over a raw chatbot. They turn "trust the
model" into "here's the source, check it." Concretely: the prompt forces the
model to cite the numbered chunks it used, and `rag.py` returns the `Source`
list alongside the answer so the UI can *always* show the underlying passages —
even in the no-key fallback. A grounded, checkable answer is what makes the
system defensible; an uncited answer is just a nicer-sounding hallucination.

## Why real embeddings *and* a hashing fallback?

Portfolio projects must **run for whoever clones them**. A demo that needs a paid
key and a ~100 MB model download often just doesn't get run. So the index
degrades gracefully:

- `EmbeddingIndex` — real semantic search with `sentence-transformers`
  (all-MiniLM-L6-v2, local, CPU-friendly). Matches meaning, not just words. This
  is what you'd actually deploy.
- `HashingIndex` — a zero-dependency "poor-man's embedding" (hash tokens into a
  bag-of-words vector, rank by cosine). It's honestly **not good** — it only
  matches shared words, not synonyms — but it means the app, the tests, and CI
  all run with the standard library alone. The README and code comments are
  explicit that it's a stand-in, not the real retriever.

One detail worth mentioning in an interview: the hashing index uses a **stable
djb2 hash**, not Python's built-in `hash()`, because the built-in is randomized
per process (`PYTHONHASHSEED`) and would make retrieval non-reproducible across
runs — which would make the tests flaky.

## Why an in-memory brute-force index instead of FAISS / a vector DB?

For a single document (tens to low-hundreds of chunks), a linear cosine scan is
instant and has zero infrastructure. Adding FAISS or pgvector would be
resume-driven complexity that this project's scope doesn't justify. The honest
answer to "how would you scale it?" is: swap `index.py` for an ANN store and add
a persistence layer — the `.search(query, k)` interface stays the same.

## Why Groq for generation?

Fast, cheap inference and an OpenAI-compatible SDK. The model id is configurable
via `.env`; I default to `llama-3.3-70b-versatile` (a *production* Groq model,
not a preview one) so behavior is stable. Generation runs at **temperature 0**
so the same question over the same context gives a repeatable answer — important
when you're demoing or debugging. Proxy support (custom `httpx` client) is there
for corporate networks, matching the sibling project's pattern.

## Why does it still work with no API key?

Retrieval and generation are separable, and only generation needs Groq. If
there's no key, `rag.py` returns the top retrieved passage(s) with a clear "LLM
generation is disabled" note instead of crashing or faking an answer. You lose
synthesis, not the demo. Honesty over polish.

## Known limitations (on purpose)

- **Single document, no persistence.** The index is rebuilt per session and held
  in memory. Multi-doc + a persistent store is the obvious next step, not a
  hidden gap.
- **No OCR.** `pypdf` reads a text layer only; scanned/image PDFs come back
  empty. A real product would add an OCR path (e.g. Tesseract) for those.
- **No answer-quality evaluation here.** Faithfulness/relevance scoring is
  deliberately *out of scope* — that's what the sibling `rag-eval-harness` is
  for. This repo is the application; that one is the measurement.
- **Character chunking is approximate** vs. true token budgets (see above).
- **The hashing fallback is intentionally weak** — it's a "runs anywhere"
  stand-in, and the docs say so. Judge the project on `EmbeddingIndex`.
