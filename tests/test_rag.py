import json
from types import SimpleNamespace

import pytest

from ragbench.eval_runner import EvalReport, EvalRow, load_golden, run_eval
from ragbench.rag import Answer, _enough_overlap, answer_question, keyword_overlap_baseline
from ragbench.retriever import BM25Retriever, Hit


def test_enterprise_price_citation() -> None:
    retriever = BM25Retriever()
    ans = answer_question(retriever, "Enterprise plan monthly price")
    assert not ans.abstain
    assert ans.citations[0].doc_id == "pricing"
    assert "1200" in (ans.text or "")


@pytest.mark.parametrize(
    ("question", "doc_id", "answer_fragment"),
    [
        ("What are standard support hours in Pacific time?", "support-hours", "6 AM to 6 PM"),
        ("How soon must admins enable two-factor authentication?", "security-2fa", "14 days"),
    ],
)
def test_heading_context_prevents_abstaining_on_supported_answers(
    question: str, doc_id: str, answer_fragment: str
) -> None:
    answer = answer_question(BM25Retriever(), question)

    assert not answer.abstain
    assert answer.citations[0].doc_id == doc_id
    assert answer_fragment in (answer.text or "")


def test_abstain_off_corpus() -> None:
    retriever = BM25Retriever()
    ans = answer_question(retriever, "weather on Mars tomorrow")
    assert ans.abstain


@pytest.mark.parametrize("threshold", [float("nan"), float("inf"), True])
def test_answer_question_rejects_invalid_abstain_threshold(threshold) -> None:
    with pytest.raises(ValueError, match="abstain_threshold must be a finite number"):
        answer_question(
            BM25Retriever(), "Enterprise plan monthly price", abstain_threshold=threshold
        )


def test_answer_question_accepts_a_negative_threshold_for_distance_scores() -> None:
    question = "Enterprise plan monthly price"
    retriever = BM25Retriever()
    hits = [Hit(hit.chunk, score=-0.2, rank=hit.rank) for hit in retriever.search(question, k=3)]

    answer = answer_question(
        retriever,
        question,
        hits=hits,
        abstain_threshold=-0.5,
    )

    assert not answer.abstain
    assert answer.citations[0].doc_id == "pricing"


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_answer_question_rejects_invalid_result_count(k) -> None:
    with pytest.raises(ValueError, match="k must be a positive integer"):
        answer_question(BM25Retriever(), "Enterprise plan monthly price", k=k)


def test_overlap_gate_requires_exact_tokens() -> None:
    assert not _enough_overlap("rate latency quota", "SLA: latency and corporate benefits")


def test_eval_meets_bar() -> None:
    report = run_eval(k=5, abstain_threshold=1.0)
    assert report.recall_at_k >= 0.85
    assert report.citation_hit_rate >= 0.75
    assert report.abstain_accuracy >= 1.0
    assert report.keyword_overlap_recall >= 0.85
    assert len(report.cases) == report.n
    answerable = next(case for case in report.cases if case.id == "enterprise_price")
    assert answerable.gold_doc_ids == ["pricing"]
    assert "pricing" in answerable.retrieved_doc_ids
    assert answerable.citation_doc_id == "pricing"
    assert answerable.recall_at_k == 1.0
    assert answerable.citation_hit is True
    abstention = next(case for case in report.cases if case.id == "abstain_nonsense")
    assert abstention.expected_abstain is True
    assert abstention.abstain_correct is True
    assert abstention.recall_at_k is None
    assert abstention.citation_hit is None


def test_keyword_overlap_baseline_uses_the_same_cutoff() -> None:
    retriever = BM25Retriever()

    assert keyword_overlap_baseline(
        retriever.chunks, "How much does the enterprise plan cost per month?", k=1
    ) == ["pricing"]


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_keyword_overlap_baseline_rejects_invalid_result_count(k) -> None:
    with pytest.raises(ValueError, match="k must be a positive integer"):
        keyword_overlap_baseline(BM25Retriever().chunks, "enterprise pricing", k=k)


def test_abstain_accuracy_penalizes_abstaining_on_answerable_questions(monkeypatch) -> None:
    monkeypatch.setattr(
        "ragbench.eval_runner.answer_question",
        lambda _retriever, question, **_kwargs: Answer(
            question=question, text=None, citations=[], abstain=True
        ),
    )

    report = run_eval()

    assert report.abstain_accuracy == pytest.approx(0.2)


def test_abstention_only_eval_marks_retrieval_metrics_undefined(monkeypatch) -> None:
    monkeypatch.setattr(
        "ragbench.eval_runner.load_golden",
        lambda: [EvalRow("abstain", "weather on Mars tomorrow", [], expect_abstain=True)],
    )

    report = run_eval()

    assert report.recall_at_k is None
    assert report.citation_hit_rate is None
    assert report.keyword_overlap_recall is None
    assert report.abstain_accuracy == 1.0


def test_cli_fails_gate_when_citation_rate_is_undefined(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        "ragbench.cli.run_eval",
        lambda **_kwargs: EvalReport(1, None, None, 1.0, None),
    )

    with pytest.raises(SystemExit, match="citation_hit_rate is undefined"):
        from ragbench.cli import main

        main(["eval"])

    assert '"citation_hit_rate": null' in capsys.readouterr().out


def test_recall_counts_each_relevant_document(monkeypatch) -> None:
    class OneDocRetriever:
        chunks = (
            SimpleNamespace(doc_id="doc-a"),
            SimpleNamespace(doc_id="doc-b"),
        )

        def search(self, _question, k):
            return [SimpleNamespace(chunk=SimpleNamespace(doc_id="doc-a"))]

    monkeypatch.setattr("ragbench.eval_runner.BM25Retriever", OneDocRetriever)
    monkeypatch.setattr(
        "ragbench.eval_runner.load_golden",
        lambda: [EvalRow("multi", "question", ["doc-a", "doc-b"])],
    )
    monkeypatch.setattr(
        "ragbench.eval_runner.answer_question",
        lambda _retriever, question, **_kwargs: Answer(
            question=question, text="answer", citations=[], abstain=False
        ),
    )
    monkeypatch.setattr(
        "ragbench.eval_runner.keyword_overlap_baseline",
        lambda _chunks, _question, k=5: ["doc-a"],
    )

    report = run_eval()

    assert report.recall_at_k == pytest.approx(0.5)
    assert report.keyword_overlap_recall == pytest.approx(0.5)


def test_eval_rejects_golden_rows_with_unknown_corpus_documents(monkeypatch) -> None:
    class RetrieverWithOneDocument:
        chunks = (SimpleNamespace(doc_id="known-doc"),)

    monkeypatch.setattr("ragbench.eval_runner.BM25Retriever", RetrieverWithOneDocument)
    monkeypatch.setattr(
        "ragbench.eval_runner.load_golden",
        lambda: [EvalRow("stale-reference", "question", ["missing-doc"])],
    )

    with pytest.raises(ValueError, match="stale-reference.*missing-doc"):
        run_eval()


def test_eval_accepts_custom_retriever_and_searches_once_per_question(tmp_path) -> None:
    delegate = BM25Retriever()

    class CountingRetriever:
        chunks = delegate.chunks

        def __init__(self) -> None:
            self.search_calls = 0

        def search(self, question: str, k: int = 5):
            self.search_calls += 1
            return delegate.search(question, k=k)

    golden = tmp_path / "custom-golden.jsonl"
    golden.write_text(
        '{"id":"price","question":"Enterprise plan monthly price","gold_doc_ids":["pricing"]}\n',
        encoding="utf-8",
    )
    retriever = CountingRetriever()

    report = run_eval(retriever=retriever, golden_path=golden)

    assert report.n == 1
    assert report.citation_hit_rate == 1.0
    assert retriever.search_calls == 1
    assert report.retriever.endswith("CountingRetriever")


def test_cli_loads_local_retriever_factory(tmp_path, monkeypatch, capsys) -> None:
    adapter = tmp_path / "local_adapter.py"
    adapter.write_text(
        "from ragbench.retriever import BM25Retriever\n"
        "def create_retriever():\n"
        "    return BM25Retriever()\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        '{"id":"price","question":"Enterprise plan monthly price","gold_doc_ids":["pricing"]}\n',
        encoding="utf-8",
    )

    from ragbench.cli import main

    main(
        [
            "eval",
            "--golden",
            str(golden),
            "--retriever",
            "local_adapter:create_retriever",
            "--fail-below",
            "0",
            "--abstain-threshold",
            "0.5",
        ]
    )

    report = json.loads(capsys.readouterr().out)
    assert report["retriever"].endswith("BM25Retriever")
    assert report["abstain_threshold"] == 0.5
    assert report["citation_hit_rate"] == 1.0


def test_retriever_preserves_explicit_empty_corpus() -> None:
    retriever = BM25Retriever([])

    assert retriever.chunks == []
    assert retriever.search("anything") == []


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
@pytest.mark.parametrize("chunks", [None, []])
def test_retriever_rejects_invalid_result_count(k, chunks) -> None:
    retriever = BM25Retriever(chunks)

    with pytest.raises(ValueError, match="k must be a positive integer"):
        retriever.search("anything", k=k)


def test_golden_loader_rejects_string_abstain_flags(tmp_path) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        '{"id":"q1","question":"Question?","gold_doc_ids":[],"expect_abstain":"false"}\n',
        encoding="utf-8",
    )

    with pytest.raises(TypeError, match="expect_abstain.*boolean"):
        load_golden(golden)


def test_golden_loader_rejects_duplicate_ids_and_missing_answerable_gold(tmp_path) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text(
        '{"id":"q1","question":"Question?","gold_doc_ids":["doc"]}\n'
        '{"id":"q1","question":"Another question?","gold_doc_ids":["doc"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate golden set id"):
        load_golden(golden)

    golden.write_text(
        '{"id":"q2","question":"Question?","gold_doc_ids":["doc"]}\n'
        '{"id":" q2 ","question":"Another question?","gold_doc_ids":["doc"]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate golden set id 'q2'"):
        load_golden(golden)

    golden.write_text('{"id":"q2","question":"Question?","gold_doc_ids":[]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="needs at least one gold document"):
        load_golden(golden)


@pytest.mark.parametrize(
    "row",
    [
        '{"id":"q1","id":"q2","question":"Question?","gold_doc_ids":["doc"]}',
        (
            '{"id":"q1","question":"Question?","gold_doc_ids":["doc"],'
            '"metadata":{"source":"first","source":"second"}}'
        ),
    ],
)
def test_golden_loader_rejects_duplicate_json_keys(tmp_path, row: str) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text(row + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="invalid JSON in golden set line 1: duplicate key"):
        load_golden(golden)


def test_golden_loader_rejects_empty_sets(tmp_path) -> None:
    golden = tmp_path / "golden.jsonl"
    golden.write_text("\n  \n", encoding="utf-8")

    with pytest.raises(ValueError, match="golden set must contain at least one row"):
        load_golden(golden)
