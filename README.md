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

## Evaluate evidence trust tiers

RAG Eval Bench can compare retrieval quality before and after a minimum evidence-trust rule.
The supported tiers are `quarantine`, `bronze`, `silver`, and `gold`, from lowest to highest.
Unrated chunks fail a configured minimum. Without a minimum, retrieval behavior stays unchanged.

Add optional labels in `data/corpus/trust_tiers.json`:

```json
{
  "format_version": 1,
  "chunk_tiers": {
    "pricing#0": "gold",
    "pricing#1": "bronze"
  }
}
```

Chunk IDs follow the current paragraph split. The loader rejects unknown chunk IDs and tier names.
Keep this manifest with the corpus version it labels. A local evaluation can then apply a threshold:

```bash
ragbench eval --min-trust-tier silver --fail-below 0
```

A golden JSONL row can set its own `min_trust_tier`; the CLI option overrides row values. The
evaluator filters the retriever's raw top *k* chunks before answer and citation scoring. It does not
search deeper to replace rejected chunks. This measures the effect of applying a trust gate to the
current retrieval result; it does not measure a backend that filters before ranking. `recall_at_k`
and citation metrics use accepted chunks. The report also includes `raw_recall_at_k`, the rejected
chunk IDs, rejection rate, and abstention after filtering. This exposes the trade-off between
excluding low-trust evidence and losing relevant coverage. It does not claim that a tier is true:
teams must define and review their own evidence labels. This independent evaluation approach follows
the growing use of graded evidence in current GraphRAG systems, including [Semantica 0.8.0](https://github.com/semantica-agi/semantica/releases/tag/v0.8.0).

### Optional LEANN adapter

The optional `ragbench.integrations.leann` adapter connects a local LEANN index. Install LEANN
separately because its backend needs large native and machine-learning packages. Build an index
from this repo's corpus with its local sentence-transformer model:

```bash
python - <<'PY'
from ragbench.integrations.leann import build_leann_index

build_leann_index(".local/ragbench.leann")
PY
```

The first model use can download model files. After that, index build and query use the local
model. The builder stores each document and chunk ID as metadata. The adapter checks those IDs
and exact chunk text against the local corpus before it reports a hit. It rejects unknown IDs,
duplicate hits, stale text, and non-finite scores.

```bash
RAGBENCH_LEANN_INDEX=.local/ragbench.leann \
  ragbench eval --retriever ragbench.integrations.leann:create_retriever \
  --golden eval/golden.jsonl --abstain-threshold 0 --fail-below 0
```

The default score direction is higher-is-better. If the LEANN index uses a distance metric, set
`RAGBENCH_LEANN_SCORE_DIRECTION=lower`; the adapter negates those distances. Retrieval score
ranges differ between backends. Calibrate `--abstain-threshold` on separate validation questions
before you compare abstention or citation results. The report records the threshold, score
direction, and transform. Keep `--fail-below` as a release gate for held-out questions. The
adapter does not send data to a cloud service.

See [PLAN.md](PLAN.md) and [CASE_STUDY.md](CASE_STUDY.md).

## Related repo

- **[TraceBench](https://github.com/Rajkumar-Ravichandran/TraceBench)** — evaluate agent trace regressions with local, deterministic tests.

MIT License.
