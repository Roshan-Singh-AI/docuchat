"""
DocuChat — Streamlit UI.

A thin presentation layer over the `docuchat` core library. It does exactly
three things:

  1. Get a document (upload a PDF/TXT, or use the bundled sample).
  2. Build the index once and cache it (so we don't re-embed on every question).
  3. Take a question -> call rag.answer_question -> show the answer + expandable
     source citations.

All the real logic lives in docuchat/ so it can be tested without Streamlit.
Run with:  uv run streamlit run app.py   (or: streamlit run app.py)
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from docuchat.chunker import CHUNK_OVERLAP, CHUNK_SIZE, chunk_text
from docuchat.config import load_config
from docuchat.index import build_index
from docuchat.loader import load_pdf_bytes, load_text
from docuchat.rag import answer_question

SAMPLE_PATH = Path(__file__).parent / "data" / "sample.txt"

st.set_page_config(page_title="DocuChat — Chat with your PDFs", page_icon="📄")


@st.cache_resource(show_spinner="Building index (chunk + embed)…")
def _build_cached_index(text: str, model_name: str):
    """Chunk the text and build a retriever. Cached on (text, model) so we only
    do the expensive embedding work once per document, not per question.

    Returns (index, chunks) so the UI can report how many chunks were made.
    """
    chunks = chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    index = build_index(chunks, model_name=model_name)
    return index, chunks


def _load_source_text() -> tuple[str | None, str]:
    """Sidebar: let the user upload a file or fall back to the bundled sample.

    Returns (text, label). text is None if nothing is loaded yet.
    """
    st.sidebar.header("1. Choose a document")
    uploaded = st.sidebar.file_uploader(
        "Upload a PDF or .txt file", type=["pdf", "txt"]
    )
    use_sample = st.sidebar.checkbox(
        "Or use the bundled sample document", value=uploaded is None
    )

    if uploaded is not None:
        data = uploaded.getvalue()
        if uploaded.name.lower().endswith(".pdf"):
            return load_pdf_bytes(data), uploaded.name
        return data.decode("utf-8", errors="replace"), uploaded.name

    if use_sample and SAMPLE_PATH.exists():
        return load_text(SAMPLE_PATH), "sample.txt (bundled)"

    return None, ""


def main() -> None:
    st.title("📄 DocuChat — Chat with your PDFs")
    st.caption(
        "Upload a document, ask a question, get an answer grounded in — and "
        "cited back to — the source text. A focused single-document RAG demo."
    )

    cfg = load_config()
    text, label = _load_source_text()

    # Honest status about what's actually active in this environment.
    with st.sidebar:
        st.header("Status")
        st.write(
            "**Generation:** "
            + ("Groq enabled ✅" if cfg.generation_enabled else "disabled (no key) ⚠️")
        )
        if not cfg.generation_enabled:
            st.info(
                "No `GROQ_API_KEY` set — the app still retrieves and cites "
                "passages, it just won't synthesize an answer. Add a key to "
                "`.env` to enable generation.",
                icon="ℹ️",
            )

    if not text:
        st.warning("Load a document from the sidebar to begin.")
        return

    index, chunks = _build_cached_index(text, cfg.embedding_model)
    retriever_name = type(index).__name__
    st.success(
        f"Loaded **{label}** — {len(chunks)} chunks, "
        f"retriever: `{retriever_name}`"
        + (
            "  (zero-dependency fallback — install `sentence-transformers` "
            "for real semantic search)"
            if retriever_name == "HashingIndex"
            else ""
        )
    )

    st.header("2. Ask a question")
    question = st.text_input(
        "Your question about the document",
        placeholder="e.g. What is the notice period for termination?",
    )
    k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=8, value=4)

    if not question:
        return

    with st.spinner("Retrieving and answering…"):
        result = answer_question(cfg, index, question, k=k)

    st.header("Answer")
    st.markdown(result.answer)

    st.subheader("Sources")
    st.caption(
        "Each source is a retrieved chunk. Citations like [1] in the answer "
        "map to these numbers."
    )
    for src in result.sources:
        with st.expander(
            f"[{src.citation}] chunk #{src.chunk.chunk_id} "
            f"(chars {src.chunk.start}–{src.chunk.end}, score {src.score:.3f})"
        ):
            st.write(src.chunk.text)


if __name__ == "__main__":
    main()
