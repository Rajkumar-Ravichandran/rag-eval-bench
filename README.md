# rag-eval-bench

Fixed corpus **RAG** with **BM25**, extractive answers, citation doc ids, and a golden eval harness.

Requires Python 3.13 or newer. The current test environment uses Python 3.15.3.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make check
make demo
```

## Decision enabled

You ship RAG only when **recall@k**, **citation hit rate**, and **abstain** behavior are measured on gold questions. The evaluation report includes per-question retrieval, citation, and abstention results so you can locate each failure. Recall averages the fraction of each answerable question's gold documents retrieved in the top *k*.

## Failure mode

Synonym drift hurts BM25. Eval will fail if corpus and gold set diverge.

## Critic

**Skeptic:** “BM25 is not RAG in 2026.”  
**Response:** Wave 1 tests **eval discipline and citations** without an LLM bill. You can now swap the retriever and keep the same gold questions.

## Compare a local retriever

The Python evaluator accepts any retriever with a `chunks` list and a
`search(question, k)` method that returns `Hit` records. The command line can load a local
factory from `module:callable`:

```bash
ragbench eval --golden eval/golden.jsonl --retriever my_adapter:create_retriever
```

Your adapter must return the same `Chunk` and `Hit` types used by this package. The CLI imports
and runs your local Python factory in the current process. The evaluator uses one retrieval call
per question for both answer generation and retrieval metrics. This keeps results aligned when a
retriever is stochastic. The JSON report names the retriever. No cloud service or API key is
required by the evaluator.

See [PLAN.md](PLAN.md) and [CASE_STUDY.md](CASE_STUDY.md).

## Related repo

- **[TraceBench](https://github.com/Rajkumar-Ravichandran/TraceBench)** — evaluate agent trace regressions with local, deterministic tests.

MIT License.
