"""
load_cuad.py — pull a few real contracts from CUAD into DocuChat's input format.

CUAD (the Contract Understanding Atticus Dataset) is the standard *public*
dataset for contract-understanding research: ~500 real commercial contracts with
expert legal annotations, released by The Atticus Project under CC-BY-4.0.

  Dataset card : https://huggingface.co/datasets/theatticusproject/cuad
  Project site : https://www.atticusprojectai.org/cuad

The committed demo ships a small *fictional* sample contract (data/sample.txt)
so the app runs with zero setup and no downloads. This script is the optional
"real data" path: it downloads a handful of genuine CUAD contracts and writes
each one out as a plain .txt file — exactly the format DocuChat's loader and
Streamlit uploader already accept — so you can then "chat with" a real contract.

This is intentionally NOT part of the runtime or the test suite. It needs the
optional `datasets` dependency and network access, so we do NOT download or
commit any dataset files by default; you run this yourself when you want real
data. DocuChat only *ingests* CUAD contracts for Q&A here — it does not train or
evaluate on the annotations.

Usage:
    pip install datasets          # optional dev dependency, not required to run
    python scripts/load_cuad.py --count 3 --out-dir data/cuad

Then in the app, upload one of the written .txt files (or point load_text at it).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def _slugify(title: str) -> str:
    """Turn a contract title into a safe, short filename stem."""
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return (slug or "contract")[:60]


def load_cuad_contracts(count: int = 3) -> list[tuple[str, str]]:
    """Return up to `count` (title, contract_text) pairs from CUAD.

    Imports `datasets` lazily so the rest of the repo (and the tests) never
    depend on it. CUAD's QA-style rows repeat the full contract in a `context`
    field per question, so we de-duplicate by title to get distinct contracts.

    Raises:
        ImportError: if the optional `datasets` package isn't installed.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "This script needs the optional `datasets` package.\n"
            "Install it with:  pip install datasets\n"
            "(It is NOT required to run the DocuChat demo — the bundled "
            "fictional sample works with zero setup.)"
        ) from exc

    # "theatticusproject/cuad" is the canonical Hugging Face id; "cuad" also
    # resolves. We read the train split and pull distinct contracts by title.
    dataset = load_dataset("theatticusproject/cuad", split="train")

    seen: set[str] = set()
    contracts: list[tuple[str, str]] = []
    for row in dataset:
        title = str(row.get("title") or "contract").strip()
        text = str(row.get("context") or "").strip()
        if not text or title in seen:
            continue
        seen.add(title)
        contracts.append((title, text))
        if len(contracts) >= count:
            break
    return contracts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--count", type=int, default=3, help="How many contracts to export."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/cuad"),
        help="Where to write the .txt files (gitignored; not committed).",
    )
    args = parser.parse_args()

    contracts = load_cuad_contracts(count=args.count)
    if not contracts:
        print("No contracts returned from CUAD.")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i, (title, text) in enumerate(contracts):
        out_path = args.out_dir / f"{i:02d}-{_slugify(title)}.txt"
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote {out_path}  ({len(text):,} chars) — {title}")

    print(
        f"\nDone. Upload one of these .txt files in the DocuChat sidebar, "
        f"or point docuchat.loader.load_text() at it, to chat with a real "
        f"CUAD contract."
    )


if __name__ == "__main__":
    main()
