"""
Loader — turn a source file into plain text.

DocuChat is a single-document RAG demo, so "loading" is deliberately simple:

  - .pdf  -> extract text page by page with pypdf
  - .txt  -> read the file as UTF-8

We return one flat string. Chunking (chunker.py) is a separate step, because
how you split text is a design decision worth isolating and testing on its own.

Why pypdf? It's pure-Python, has no system dependencies (no poppler, no Java),
and installs cleanly anywhere — the same "must run for whoever clones it"
philosophy as the rest of the project. It only extracts a text layer; it does
NOT OCR scanned images. That limitation is called out in DECISIONS.md.
"""

from __future__ import annotations

from pathlib import Path


class UnsupportedFileType(ValueError):
    """Raised when we're handed a file extension we don't know how to read."""


def load_text(path: str | Path) -> str:
    """Load a .pdf or .txt file into a single plain-text string.

    Args:
        path: path to a .pdf or .txt file.

    Returns:
        The document's text with pages joined by blank lines.

    Raises:
        FileNotFoundError: if the path doesn't exist.
        UnsupportedFileType: for any extension other than .pdf / .txt.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".pdf":
        return _load_pdf(path)
    raise UnsupportedFileType(
        f"Unsupported file type '{suffix}'. DocuChat handles .pdf and .txt only."
    )


def load_pdf_bytes(data: bytes) -> str:
    """Extract text from raw PDF bytes.

    Used by the Streamlit UI, which hands us an in-memory upload rather than a
    path on disk. Kept as a thin wrapper so the extraction logic lives in one
    place (_extract_pdf).
    """
    import io

    return _extract_pdf(io.BytesIO(data))


def _load_pdf(path: Path) -> str:
    with path.open("rb") as fh:
        return _extract_pdf(fh)


def _extract_pdf(stream) -> str:
    """Read every page's text layer and join with blank lines.

    `stream` is any binary file-like object (an open file or a BytesIO).
    """
    from pypdf import PdfReader

    reader = PdfReader(stream)
    pages: list[str] = []
    for page in reader.pages:
        # extract_text() can return None for image-only / empty pages.
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
    return "\n\n".join(pages)
