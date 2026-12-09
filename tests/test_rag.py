from ragbench.eval_runner import run_eval
from ragbench.rag import answer_question
from ragbench.retriever import BM25Retriever


def test_enterprise_price_citation() -> None:
    retriever = BM25Retriever()
    ans = answer_question(retriever, "Enterprise plan monthly price")
    assert not ans.abstain
    assert ans.citations[0].doc_id == "pricing"
    assert "1200" in (ans.text or "")


def test_abstain_off_corpus() -> None:
    retriever = BM25Retriever()
    ans = answer_question(retriever, "weather on Mars tomorrow")
    assert ans.abstain


def test_eval_meets_bar() -> None:
    report = run_eval(k=5, abstain_threshold=1.0)
    assert report.recall_at_k >= 0.85
    assert report.citation_hit_rate >= 0.75
    assert report.abstain_accuracy >= 1.0


def test_retriever_preserves_explicit_empty_corpus() -> None:
    retriever = BM25Retriever([])

    assert retriever.chunks == []
    assert retriever.search("anything") == []
