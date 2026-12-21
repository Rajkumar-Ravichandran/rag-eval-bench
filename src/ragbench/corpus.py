"""Load and chunk markdown corpus."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = ROOT / "data" / "corpus"
TRUST_TIERS = ("quarantine", "bronze", "silver", "gold")
TRUST_TIER_RANK = {tier: rank for rank, tier in enumerate(TRUST_TIERS)}


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    trust_tier: str | None = None

    def __post_init__(self) -> None:
        if self.trust_tier is not None and self.trust_tier not in TRUST_TIERS:
            raise ValueError(f"trust_tier must be one of {', '.join(TRUST_TIERS)} or None")


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks(corpus_dir: Path | None = None) -> list[Chunk]:
    base = corpus_dir or DEFAULT_CORPUS
    raw_chunks: list[tuple[str, str, str]] = []
    for path in sorted(base.glob("*.md")):
        doc_id = path.stem
        body = path.read_text(encoding="utf-8")
        source_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
        paragraphs: list[str] = []
        pending_headings: list[str] = []
        for paragraph in source_paragraphs:
            if all(line.lstrip().startswith("#") for line in paragraph.splitlines()):
                pending_headings.append(paragraph)
                continue
            if pending_headings:
                paragraph = "\n".join([*pending_headings, paragraph])
                pending_headings.clear()
            paragraphs.append(paragraph)
        paragraphs.extend(pending_headings)
        for i, para in enumerate(paragraphs):
            raw_chunks.append((doc_id, f"{doc_id}#{i}", para))
    if not raw_chunks:
        raise FileNotFoundError(f"no corpus markdown in {base}")

    manifest_path = base / "trust_tiers.json"
    chunk_tiers: dict[str, str] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("trust_tiers.json must contain valid UTF-8 JSON") from exc
        if (
            not isinstance(manifest, dict)
            or type(manifest.get("format_version")) is not int
            or manifest["format_version"] != 1
        ):
            raise ValueError("trust_tiers.json must have format_version 1")
        chunk_tiers = manifest.get("chunk_tiers")
        if not isinstance(chunk_tiers, dict):
            raise ValueError("trust_tiers.json needs a chunk_tiers object")
        for chunk_id, tier in chunk_tiers.items():
            if (
                not isinstance(chunk_id, str)
                or not isinstance(tier, str)
                or tier not in TRUST_TIERS
            ):
                raise ValueError("trust_tiers.json contains an invalid chunk ID or tier")
        known_ids = {chunk_id for _, chunk_id, _ in raw_chunks}
        unknown_ids = sorted(set(chunk_tiers) - known_ids)
        if unknown_ids:
            raise ValueError(
                "trust_tiers.json references unknown chunks: " + ", ".join(unknown_ids)
            )

    chunks = [
        Chunk(doc_id, chunk_id, text, chunk_tiers.get(chunk_id))
        for doc_id, chunk_id, text in raw_chunks
    ]
    if not chunks:
        raise FileNotFoundError(f"no corpus markdown in {base}")
    return chunks


def tokenize_for_bm25(text: str) -> list[str]:
    return _tokenize(text)
