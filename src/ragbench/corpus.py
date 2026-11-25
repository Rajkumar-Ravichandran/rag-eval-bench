"""Load and chunk markdown corpus."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "data" / "corpus"


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks(corpus_dir: Path | None = None) -> list[Chunk]:
    base = corpus_dir or DEFAULT_CORPUS
    chunks: list[Chunk] = []
    for path in sorted(base.glob("*.md")):
        doc_id = path.stem
        body = path.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        for i, para in enumerate(paragraphs):
            chunks.append(Chunk(doc_id=doc_id, chunk_id=f"{doc_id}#{i}", text=para))
    if not chunks:
        raise FileNotFoundError(f"no corpus markdown in {base}")
    return chunks


def tokenize_for_bm25(text: str) -> list[str]:
    return _tokenize(text)
