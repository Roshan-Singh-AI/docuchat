"""
Tests for the index. We use the zero-dependency HashingIndex so the suite runs
offline with no model download and no API key. The core property: a keyword
query retrieves the chunk that actually contains that keyword.
"""

from docuchat.chunker import Chunk
from docuchat.index import HashingIndex, build_index, tokenize


def _chunks(*texts: str) -> list[Chunk]:
    """Helper: wrap raw strings as Chunks with sequential ids/spans."""
    out = []
    pos = 0
    for i, t in enumerate(texts):
        out.append(Chunk(chunk_id=i, text=t, start=pos, end=pos + len(t)))
        pos += len(t)
    return out


CHUNKS = _chunks(
    "Photosynthesis converts sunlight into chemical energy in plants.",
    "The Great Barrier Reef is the world's largest coral reef system.",
    "Python is a high-level programming language known for readability.",
)


def test_tokenize_lowercases_and_splits():
    assert tokenize("Hello, WORLD! 42") == ["hello", "world", "42"]


def test_retrieval_returns_the_matching_chunk_first():
    idx = HashingIndex(CHUNKS)
    hits = idx.search("coral reef", k=3)
    top_chunk, _score = hits[0]
    assert "coral reef" in top_chunk.text.lower()


def test_retrieval_finds_programming_chunk():
    idx = HashingIndex(CHUNKS)
    hits = idx.search("programming language", k=3)
    top_chunk, _score = hits[0]
    assert "programming language" in top_chunk.text.lower()


def test_search_respects_k():
    idx = HashingIndex(CHUNKS)
    assert len(idx.search("energy", k=1)) == 1
    assert len(idx.search("energy", k=2)) == 2


def test_search_returns_chunk_and_score_pairs():
    idx = HashingIndex(CHUNKS)
    hits = idx.search("sunlight energy", k=2)
    for chunk, score in hits:
        assert isinstance(chunk, Chunk)
        assert isinstance(score, float)


def test_empty_index_returns_no_hits():
    assert HashingIndex([]).search("anything", k=3) == []


def test_hashing_is_deterministic_across_instances():
    # Two separate HashingIndex objects must rank identically — we rely on a
    # stable hash (not Python's randomized hash()) for reproducible tests.
    a = HashingIndex(CHUNKS).search("coral reef", k=3)
    b = HashingIndex(CHUNKS).search("coral reef", k=3)
    assert [c.chunk_id for c, _ in a] == [c.chunk_id for c, _ in b]


def test_build_index_falls_back_without_embeddings():
    # With prefer_embeddings=False we must get the zero-dep HashingIndex,
    # regardless of whether sentence-transformers happens to be installed.
    idx = build_index(CHUNKS, prefer_embeddings=False)
    assert isinstance(idx, HashingIndex)
    hits = idx.search("coral reef", k=1)
    assert "coral reef" in hits[0][0].text.lower()
