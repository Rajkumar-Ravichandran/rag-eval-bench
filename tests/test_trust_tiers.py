from __future__ import annotations

import json
from pathlib import Path

import pytest

from ragbench.corpus import Chunk, load_chunks
from ragbench.eval_runner import load_golden, run_eval
from ragbench.retriever import Hit


def test_load_chunks_reads_optional_trust_tier_manifest(tmp_path: Path) -> None:
    (tmp_path / "policy.md").write_text(
        "# Pricing\n\nEnterprise plan costs $120 monthly.\n\nAsk support for details.",
        encoding="utf-8",
    )
    (tmp_path / "trust_tiers.json").write_text(
        json.dumps({"format_version": 1, "chunk_tiers": {"policy#0": "gold"}}),
        encoding="utf-8",
    )

    chunks = load_chunks(tmp_path)

    assert [chunk.trust_tier for chunk in chunks] == ["gold", None]


@pytest.mark.parametrize(
    "manifest",
    [
        {"format_version": 2, "chunk_tiers": {}},
        {"format_version": 1, "chunk_tiers": {"missing#0": "gold"}},
        {"format_version": 1, "chunk_tiers": {"policy#0": "unknown"}},
    ],
)
def test_load_chunks_rejects_invalid_trust_tier_manifest(tmp_path: Path, manifest) -> None:
    (tmp_path / "policy.md").write_text("A policy paragraph.", encoding="utf-8")
    (tmp_path / "trust_tiers.json").write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="trust_tiers.json"):
        load_chunks(tmp_path)


def test_load_chunks_reports_malformed_manifest_as_validation_error(tmp_path: Path) -> None:
    (tmp_path / "policy.md").write_text("A policy paragraph.", encoding="utf-8")
    (tmp_path / "trust_tiers.json").write_text("{invalid", encoding="utf-8")

    with pytest.raises(ValueError, match="valid UTF-8 JSON"):
        load_chunks(tmp_path)


def test_chunk_rejects_unknown_trust_tier() -> None:
    with pytest.raises(ValueError, match="trust_tier"):
        Chunk("policy", "policy#0", "Text", "platinum")


def test_golden_set_rejects_unknown_minimum_trust_tier(tmp_path: Path) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps(
            {
                "id": "price",
                "question": "Enterprise plan monthly price",
                "gold_doc_ids": ["pricing"],
                "min_trust_tier": "platinum",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="min_trust_tier"):
        load_golden(golden)


def test_eval_filters_low_trust_hits_and_reports_raw_and_filtered_quality(tmp_path: Path) -> None:
    chunks = [
        Chunk("noise", "noise#0", "Enterprise plan monthly price is $999.", "quarantine"),
        Chunk("pricing", "pricing#0", "Enterprise plan costs $120 monthly.", "silver"),
        Chunk("legacy", "legacy#0", "Enterprise plans cost $100 monthly.", None),
    ]

    class FixedRetriever:
        def __init__(self) -> None:
            self.chunks = chunks

        def search(self, _query: str, k: int = 5) -> list[Hit]:
            return [
                Hit(chunks[0], 9.0, 1),
                Hit(chunks[2], 8.0, 2),
                Hit(chunks[1], 7.0, 3),
            ][:k]

    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "id": "price-filtered",
                    "question": "Enterprise plan monthly price",
                    "gold_doc_ids": ["pricing"],
                    "min_trust_tier": "bronze",
                },
                {
                    "id": "price-unfiltered",
                    "question": "Enterprise plan monthly price",
                    "gold_doc_ids": ["pricing"],
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )

    report = run_eval(k=3, abstain_threshold=1.0, retriever=FixedRetriever(), golden_path=golden)

    case = report.cases[0]
    assert case.abstained is False
    assert case.citation_doc_id == "pricing"
    assert case.retrieved_doc_ids == ["pricing"]
    assert case.raw_recall_at_k == 1.0
    assert case.recall_at_k == 1.0
    assert case.raw_retrieved_chunk_ids == ["noise#0", "legacy#0", "pricing#0"]
    assert case.rejected_chunk_ids == ["noise#0", "legacy#0"]
    assert report.trust_filter_rejection_rate == pytest.approx(2 / 3)
    assert report.trust_filter_rejected_hits == 2
    assert report.trust_filter_enabled is True
    assert report.trust_filter_tiers == ["bronze"]
    assert report.trust_filtered_case_count == 1
    assert report.cases[1].rejected_chunk_ids == []


def test_eval_abstains_when_every_hit_is_below_the_minimum_trust_tier(tmp_path: Path) -> None:
    chunk = Chunk("pricing", "pricing#0", "Enterprise plan costs $120 monthly.", "bronze")

    class FixedRetriever:
        def __init__(self) -> None:
            self.chunks = [chunk]

        def search(self, _query: str, k: int = 5) -> list[Hit]:
            return [Hit(chunk, 8.0, 1)]

    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        json.dumps(
            {
                "id": "price",
                "question": "Enterprise plan monthly price",
                "gold_doc_ids": ["pricing"],
                "min_trust_tier": "bronze",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    report = run_eval(
        k=1,
        abstain_threshold=1.0,
        retriever=FixedRetriever(),
        golden_path=golden,
        min_trust_tier="silver",
    )

    assert report.cases[0].abstained is True
    assert report.cases[0].abstain_correct is False
    assert report.cases[0].rejected_chunk_ids == ["pricing#0"]
    assert report.cases[0].raw_recall_at_k == 1.0
    assert report.cases[0].recall_at_k == 0.0
    assert report.min_trust_tier == "silver"
    assert report.cases[0].min_trust_tier == "silver"
    assert report.trust_filter_enabled is True
    assert report.trust_filter_tiers == ["silver"]
