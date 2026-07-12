"""
Index — a tiny in-memory vector store over the document's chunks.

A retriever takes a query and returns the most relevant chunks (best first).
DocuChat ships two, sharing one interface, in increasing order of realism:

  1. EmbeddingIndex  — sentence-transformers (all-MiniLM-L6-v2) + cosine.
                       Real semantic search: matches meaning, not just words.
  2. HashingIndex    — a zero-dependency "poor-man's embedding" fallback.
                       Hashes tokens into a fixed-size bag-of-words vector and
                       ranks by cosine. NOT good — it's here so the app, the
                       tests, and CI ALWAYS run with only the standard library,
                       no 100 MB model download, no network.

The interface is one method: `.search(query, k) -> list[(Chunk, score)]`.

`build_index()` picks EmbeddingIndex if sentence-transformers is importable,
otherwise HashingIndex — the same graceful-degradation idea as the sibling
rag-eval-harness. The README/DECISIONS are explicit that the hashing index is
a stand-in, not the real retriever.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict

from .chunker import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase and split into alphanumeric tokens. Shared by both indexes."""
    return _TOKEN_RE.findall(text.lower())


# --------------------------------------------------------------------------- #
# 1. Embedding index — the real semantic retriever (optional dependency)
# --------------------------------------------------------------------------- #
class EmbeddingIndex:
    """Dense retrieval with sentence-transformers + cosine similarity.

    Uses a small local model (all-MiniLM-L6-v2) by default — no paid API, runs
    on CPU. Embeddings are normalized, so cosine similarity is just a dot
    product. This is the retriever you actually want in a real deployment.

    Requires: pip install sentence-transformers numpy
    """

    def __init__(self, chunks: list[Chunk], model_name: str = "all-MiniLM-L6-v2"):
        try:
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ImportError(
                "EmbeddingIndex needs `sentence-transformers` and `numpy`.\n"
                "Install them (pip install '.[embeddings]'), or use HashingIndex "
                "for a dependency-free run."
            ) from exc

        self._np = np
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        emb = self.model.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.embeddings = np.asarray(emb, dtype="float32")

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q = self.model.encode([query], normalize_embeddings=True)
        # cosine == dot product because both sides are unit-normalized
        sims = (self.embeddings @ self._np.asarray(q, dtype="float32").T).ravel()
        order = sims.argsort()[::-1][:k]
        return [(self.chunks[i], float(sims[i])) for i in order]


# --------------------------------------------------------------------------- #
# 2. Hashing index — zero-dependency fallback (always runs)
# --------------------------------------------------------------------------- #
class HashingIndex:
    """A tiny "poor-man's embedding": hash each token into a fixed-size
    bag-of-words vector and rank chunks by cosine similarity.

    NOT semantic — it can't match synonyms or paraphrases, only shared words.
    It exists so the app, tests, and CI run end-to-end with only the Python
    standard library (no model download, no network, no API key). The docs are
    honest that this is a demo fallback, not the real system.

    Determinism note: Python's built-in hash() is randomized per process
    (PYTHONHASHSEED). We hash with a stable helper instead, so the same text
    always maps to the same vector — important for reproducible tests.
    """

    def __init__(self, chunks: list[Chunk], dim: int = 1024):
        self.dim = dim
        self.chunks = chunks
        self.vectors = [self._vectorize(c.text) for c in chunks]

    @staticmethod
    def _stable_hash(token: str) -> int:
        """A small, deterministic string hash (djb2). Avoids relying on the
        randomized built-in hash() so results are reproducible across runs."""
        h = 5381
        for ch in token:
            h = ((h << 5) + h + ord(ch)) & 0xFFFFFFFF
        return h

    def _vectorize(self, text: str) -> dict[int, float]:
        vec: dict[int, float] = defaultdict(float)
        for tok in tokenize(text):
            vec[self._stable_hash(tok) % self.dim] += 1.0
        # L2-normalize so cosine similarity is a plain dot product.
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {i: v / norm for i, v in vec.items()}

    @staticmethod
    def _cosine(a: dict[int, float], b: dict[int, float]) -> float:
        # iterate the smaller sparse vector for speed; both are unit-normalized
        small, big = (a, b) if len(a) < len(b) else (b, a)
        return sum(v * big.get(i, 0.0) for i, v in small.items())

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q = self._vectorize(query)
        scored = [
            (self._cosine(q, vec), chunk)
            for vec, chunk in zip(self.vectors, self.chunks)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(chunk, float(score)) for score, chunk in scored[:k]]


# --------------------------------------------------------------------------- #
# Factory — pick the best index available, degrade gracefully
# --------------------------------------------------------------------------- #
def build_index(
    chunks: list[Chunk],
    model_name: str = "all-MiniLM-L6-v2",
    prefer_embeddings: bool = True,
):
    """Return the best index we can build for the current environment.

    - If `prefer_embeddings` and sentence-transformers imports cleanly, use the
      real EmbeddingIndex.
    - Otherwise fall back to the zero-dependency HashingIndex so the app always
      runs. Callers can inspect `type(index).__name__` to tell the user which
      retriever is active.
    """
    if prefer_embeddings:
        try:
            return EmbeddingIndex(chunks, model_name=model_name)
        except ImportError:
            pass  # no sentence-transformers installed -> fall back below
    return HashingIndex(chunks)
