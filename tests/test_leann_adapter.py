from __future__ import annotations

from types import SimpleNamespace

import pytest

from ragbench.corpus import Chunk
from ragbench.eval_runner import run_eval
from ragbench.integrations.leann import (
    LeannRetriever,
    build_leann_index,
    create_retriever,
)


def test_build_leann_index_uses_local_embeddings_and_stable_metadata(tmp_path) -> None:
    chunks = [Chunk("policy", "policy#0", "Refunds are available within 30 days.", "silver")]
    calls = {"add": [], "path": None}

    class FakeBuilder:
        def __init__(self, **kwargs):
            calls["configuration"] = kwargs

        def add_text(self, text, metadata):
            calls["add"].append((text, metadata))

        def build_index(self, path):
            calls["path"] = path

    target = tmp_path / "index.leann"
    result = build_leann_index(target, chunks, builder_factory=FakeBuilder)

    assert result == target
    assert calls["configuration"] == {
        "backend_name": "hnsw",
        "embedding_mode": "sentence-transformers",
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    }
    assert calls["add"] == [
        (
            "Refunds are available within 30 days.",
            {"doc_id": "policy", "chunk_id": "policy#0", "trust_tier": "silver"},
        )
    ]
    assert calls["path"] == str(target)


def test_search_maps_leann_metadata_and_reverses_distance_scores() -> None:
    chunks = [
        Chunk("policy", "policy#0", "Refunds are available within 30 days.", "silver"),
        Chunk("policy", "policy#1", "A receipt is required."),
    ]
    calls = {}

    class FakeSearcher:
        def search(self, query, top_k):
            calls["search"] = (query, top_k)
            return [
                SimpleNamespace(
                    metadata={"doc_id": "policy", "chunk_id": "policy#0", "trust_tier": "silver"},
                    text=chunks[0].text,
                    score=0.2,
                ),
                SimpleNamespace(
                    metadata={"doc_id": "policy", "chunk_id": "policy#1"},
                    text=chunks[1].text,
                    score=0.7,
                ),
            ]

        def close(self):
            calls["closed"] = True

    retriever = LeannRetriever(
        "unused.leann", chunks, score_direction="lower", searcher=FakeSearcher()
    )

    hits = retriever.search("refund period", k=2)
    retriever.close()

    assert calls == {"search": ("refund period", 2), "closed": True}
    assert [(hit.chunk.chunk_id, hit.score, hit.rank) for hit in hits] == [
        ("policy#0", -0.2, 1),
        ("policy#1", -0.7, 2),
    ]
    assert retriever.benchmark_metadata == {
        "backend": "LEANN",
        "source_score_direction": "lower",
        "score_transform": "negate_distance",
    }


@pytest.mark.parametrize(
    ("metadata", "text", "score", "message"),
    [
        ({"doc_id": "unknown", "chunk_id": "x"}, "text", 0.2, "unknown local chunk"),
        ({"doc_id": "policy", "chunk_id": "policy#0"}, "stale", 0.2, "differs from"),
        (
            {"doc_id": "policy", "chunk_id": "policy#0"},
            "Refunds are available within 30 days.",
            float("nan"),
            "non-finite",
        ),
        (
            {"doc_id": "policy", "chunk_id": "policy#0"},
            "Refunds are available within 30 days.",
            True,
            "invalid or non-finite",
        ),
    ],
)
def test_search_rejects_stale_unknown_or_nonfinite_results(metadata, text, score, message) -> None:
    chunk = Chunk("policy", "policy#0", "Refunds are available within 30 days.")
    searcher = SimpleNamespace(
        search=lambda _query, top_k: [SimpleNamespace(metadata=metadata, text=text, score=score)]
    )
    retriever = LeannRetriever("unused.leann", [chunk], searcher=searcher)

    with pytest.raises(ValueError, match=message):
        retriever.search("refund", k=1)


def test_search_rejects_duplicate_results_and_invalid_direction() -> None:
    chunk = Chunk("policy", "policy#0", "Refunds are available within 30 days.")
    result = SimpleNamespace(
        metadata={"doc_id": "policy", "chunk_id": "policy#0"},
        text=chunk.text,
        score=0.8,
    )
    retriever = LeannRetriever(
        "unused.leann",
        [chunk],
        searcher=SimpleNamespace(search=lambda _query, top_k: [result, result]),
    )

    with pytest.raises(ValueError, match="duplicate local chunk"):
        retriever.search("refund", k=2)
    with pytest.raises(ValueError, match="score_direction"):
        LeannRetriever("unused.leann", [chunk], score_direction="unknown", searcher=object())


def test_search_rejects_more_results_than_requested() -> None:
    chunk = Chunk("policy", "policy#0", "Refunds are available within 30 days.")
    result = SimpleNamespace(
        metadata={"doc_id": "policy", "chunk_id": "policy#0"},
        text=chunk.text,
        score=0.8,
    )
    retriever = LeannRetriever(
        "unused.leann",
        [chunk],
        searcher=SimpleNamespace(search=lambda _query, top_k: [result, result]),
    )

    with pytest.raises(ValueError, match="more results than requested"):
        retriever.search("refund", k=1)


def test_cli_factory_requires_an_index_and_reads_score_direction(monkeypatch) -> None:
    monkeypatch.delenv("RAGBENCH_LEANN_INDEX", raising=False)
    with pytest.raises(ValueError, match="RAGBENCH_LEANN_INDEX"):
        create_retriever()

    monkeypatch.setenv("RAGBENCH_LEANN_INDEX", "/tmp/ragbench-test.leann")
    monkeypatch.setenv("RAGBENCH_LEANN_SCORE_DIRECTION", "lower")
    calls = {}

    def fake_retriever(index_path, *, score_direction):
        calls["args"] = (index_path, score_direction)
        return object()

    monkeypatch.setattr("ragbench.integrations.leann.LeannRetriever", fake_retriever)
    retriever = create_retriever()

    assert retriever is not None
    assert calls["args"] == ("/tmp/ragbench-test.leann", "lower")


def test_leann_distance_scores_work_through_the_full_evaluator(tmp_path) -> None:
    chunk = Chunk(
        "pricing",
        "pricing#0",
        "Enterprise plan monthly price is 1200 dollars.",
    )
    searcher = SimpleNamespace(
        search=lambda _query, top_k: [
            SimpleNamespace(
                metadata={"doc_id": "pricing", "chunk_id": "pricing#0"},
                text=chunk.text,
                score=0.2,
            )
        ]
    )
    retriever = LeannRetriever("unused.leann", [chunk], score_direction="lower", searcher=searcher)
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        '{"id":"price","question":"Enterprise plan monthly price","gold_doc_ids":["pricing"]}\n',
        encoding="utf-8",
    )

    report = run_eval(
        retriever=retriever,
        golden_path=golden,
        k=1,
        abstain_threshold=-0.3,
    )

    assert report.citation_hit_rate == 1.0
    assert report.abstain_accuracy == 1.0
    assert report.retriever_score_direction == "lower"
    assert report.retriever_score_transform == "negate_distance"
    assert report.abstain_threshold == -0.3
