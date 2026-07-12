"""
Tests for the chunker. These pin down the two properties we rely on:
chunk COUNT (the window slides correctly) and OVERLAP (consecutive chunks
share the configured number of characters). No dependencies, runs offline.
"""

from docuchat.chunker import CHUNK_OVERLAP, CHUNK_SIZE, chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_short_text_is_one_chunk():
    text = "a short document that fits comfortably in a single chunk"
    chunks = chunk_text(text, chunk_size=600, overlap=100)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == 0
    assert chunks[0].text == text


def test_chunk_count_matches_window_math():
    # 1000 chars, no word-boundary snapping (no spaces), size 300 / overlap 100.
    # step = 200, so starts at 0, 200, 400, 600, 800 -> 5 chunks.
    text = "x" * 1000
    chunks = chunk_text(text, chunk_size=300, overlap=100)
    assert len(chunks) == 5
    # ids are sequential from 0
    assert [c.chunk_id for c in chunks] == [0, 1, 2, 3, 4]


def test_overlap_is_preserved_between_consecutive_chunks():
    # Use a no-space string so word-snapping doesn't move boundaries; then the
    # last `overlap` chars of chunk N must equal the first `overlap` of N+1.
    text = "".join(str(i % 10) for i in range(1000))
    overlap = 100
    chunks = chunk_text(text, chunk_size=300, overlap=overlap)
    assert len(chunks) >= 2
    for a, b in zip(chunks, chunks[1:]):
        assert a.text[-overlap:] == b.text[:overlap]


def test_spans_map_back_into_the_original_text():
    # Each chunk's recorded [start:end] span should reproduce its text
    # (before stripping). This is what makes citations honest.
    text = ("The mitochondria is the powerhouse of the cell. " * 40).strip()
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    for c in chunks:
        assert text[c.start : c.end].strip() == c.text


def test_word_boundaries_are_respected():
    # With spaces present, chunk boundaries should not split a word: every
    # chunk (except possibly the last) should end at a whole word.
    words = " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(words, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    for c in chunks[:-1]:
        # a chunk that snapped to whitespace won't end mid-"word"
        assert not c.text.endswith("wor")


def test_invalid_params_raise():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("abc", chunk_size=100, overlap=100)  # overlap must be < size


def test_default_constants_are_sane():
    # Guard against someone accidentally setting overlap >= size in the defaults.
    assert 0 <= CHUNK_OVERLAP < CHUNK_SIZE
