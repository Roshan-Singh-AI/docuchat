"""
RAG — tie retrieval and generation together into one answer.

This is the orchestrator. Given a built index and a question, it:

  1. Retrieves the top-k most relevant chunks (index.search).
  2. Numbers them [1], [2], ... so they can be cited.
  3. Asks Groq to answer using ONLY those chunks, citing the numbers
     (llm.generate_answer) — OR, if there's no API key, returns the retrieved
     chunks with a clear note that generation is disabled.

Either way the caller gets the SOURCES back, so the UI can always show
citations. Retrieval works with no key and no heavy model (hashing fallback);
generation is the only part that needs Groq. That separation is intentional and
mirrors the sibling rag-eval-harness (retrieval and generation fail separately,
so we keep them separable).
"""

from __future__ import annotations

from dataclasses import dataclass

from .chunker import Chunk
from .config import Config
from .llm import generate_answer


@dataclass
class Source:
    """One cited chunk in a RAG answer.

    citation : the 1-based number shown in the answer (matches "[1]", "[2]").
    chunk    : the underlying Chunk (text + character span in the source doc).
    score    : retrieval similarity score (higher = more relevant).
    """

    citation: int
    chunk: Chunk
    score: float


@dataclass
class RAGAnswer:
    """The full result of a question: the answer text plus its sources."""

    question: str
    answer: str
    sources: list[Source]
    generation_enabled: bool  # False when we had no key and returned raw chunks


def answer_question(
    cfg: Config,
    index,
    question: str,
    k: int = 4,
) -> RAGAnswer:
    """Retrieve, then generate a cited answer (or fall back gracefully).

    Args:
        cfg: loaded Config (holds key/model/proxy).
        index: anything with `.search(query, k) -> list[(Chunk, score)]`
               (EmbeddingIndex or HashingIndex from index.py).
        question: the user's question.
        k: how many chunks to retrieve and feed to the model.

    Returns:
        A RAGAnswer with the answer text and the cited Source list.
    """
    hits = index.search(question, k=k)

    # Build 1-based citations and the Source list up front — needed in BOTH the
    # generation path and the no-key fallback path.
    sources = [
        Source(citation=i + 1, chunk=chunk, score=score)
        for i, (chunk, score) in enumerate(hits)
    ]

    if not sources:
        return RAGAnswer(
            question=question,
            answer="The document appears to be empty — nothing to search.",
            sources=[],
            generation_enabled=cfg.generation_enabled,
        )

    if not cfg.generation_enabled:
        # No API key: don't pretend to answer. Return the retrieved passages so
        # the demo is still useful and honest ("here's what I found; set a key
        # to have it summarized into an answer").
        return RAGAnswer(
            question=question,
            answer=_fallback_answer(sources),
            sources=sources,
            generation_enabled=False,
        )

    numbered = [(s.citation, s.chunk.text) for s in sources]
    answer_text = generate_answer(cfg, question, numbered)
    return RAGAnswer(
        question=question,
        answer=answer_text,
        sources=sources,
        generation_enabled=True,
    )


def _fallback_answer(sources: list[Source]) -> str:
    """Compose the no-key response: a note + the top retrieved passages.

    We show the single best passage inline so the user gets an immediate,
    honest result; the rest are available as expandable citations in the UI.
    """
    top = sources[0]
    return (
        "**LLM generation is disabled** (no `GROQ_API_KEY` set). "
        "Showing the most relevant passage retrieved from the document instead. "
        "Set a Groq API key in `.env` to get a synthesized, cited answer.\n\n"
        f"> {top.chunk.text}\n\n"
        f"— from source [{top.citation}]"
    )
