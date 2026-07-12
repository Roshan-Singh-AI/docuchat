"""
Chunker — split a document into overlapping character windows.

Why chunk at all? Two reasons:
  1. Retrieval works better on focused passages than on a whole document — a
     query matches a paragraph, not a 40-page PDF.
  2. LLM context is finite and costs tokens; we only want to send the relevant
     slices, not everything.

Design choice (defended in DECISIONS.md):
  - CHUNK_SIZE ~= 600 characters (roughly a paragraph, ~100-150 words).
  - CHUNK_OVERLAP ~= 100 characters, so a sentence that straddles a boundary
    still lands whole inside at least one chunk. Without overlap, the exact
    passage that answers a question can get cut in half and retrieved poorly.

We chunk by CHARACTER count, not tokens, on purpose: it's dependency-free
(no tokenizer download), deterministic, and easy to reason about and test.
Character length correlates closely enough with token length for a demo, and
it keeps the whole library runnable offline. This trade-off is stated openly
rather than hidden.

A chunk carries its own metadata (index + character span) so the RAG layer can
build honest citations back to the source text.
"""

from __future__ import annotations

from dataclasses import dataclass

# Defaults chosen for prose PDFs/plain text. Tune per corpus; see DECISIONS.md.
CHUNK_SIZE = 600
CHUNK_OVERLAP = 100


@dataclass
class Chunk:
    """One retrievable passage plus where it came from.

    chunk_id : stable index (0, 1, 2, ...) used as the citation label.
    text     : the passage itself.
    start    : character offset of this chunk in the original document.
    end      : character offset (exclusive) where this chunk ends.
    """

    chunk_id: int
    text: str
    start: int
    end: int


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """Split `text` into overlapping character windows.

    The window advances by (chunk_size - overlap) each step, so consecutive
    chunks share `overlap` characters. We snap the END of each window to the
    nearest whitespace when possible, so we don't slice through the middle of a
    word — this keeps chunks readable and improves both retrieval and citations.

    Args:
        text: the full document text.
        chunk_size: target max characters per chunk (must be > 0).
        overlap: characters shared between consecutive chunks (0 <= overlap < chunk_size).

    Returns:
        A list of Chunk objects in document order. Empty input -> empty list.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap  # how far the window slides each iteration
    start = 0
    n = len(text)

    while start < n:
        end = min(start + chunk_size, n)

        # Try not to cut a word in half: if we're not at the very end, back up
        # to the last whitespace within this window. Only do this if it doesn't
        # shrink the chunk to less than half — otherwise we'd make tiny chunks.
        if end < n:
            window = text[start:end]
            last_space = window.rfind(" ")
            if last_space > chunk_size // 2:
                end = start + last_space

        piece = text[start:end].strip()
        if piece:
            chunks.append(
                Chunk(chunk_id=len(chunks), text=piece, start=start, end=end)
            )

        if end >= n:
            break
        # Advance by `step`, but never past the end we just settled on, so the
        # requested overlap is preserved relative to the (possibly snapped) end.
        start = max(end - overlap, start + step)

    return chunks
