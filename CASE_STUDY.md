# Case study — citations before LLMs

**Corpus:** eight fictional product docs under `data/corpus/`.

**Harness:** `eval/golden.jsonl` with ten rows (eight answerable, two abstain).

**Current `ragbench eval` (k=5, threshold=1.2):**

| Metric | Result |
|--------|--------|
| recall@5 | 1.00 |
| citation_hit_rate | 1.00 |
| abstain_accuracy | 1.00 |
| keyword overlap recall@5 | 1.00 |

This small golden set does not show a retrieval advantage for BM25 over keyword overlap. Add harder paraphrases and ambiguous questions before making a comparative retrieval claim.

**Skeptic:** “Extractive top chunk is not an answer.”  
**Response:** The product is **verifiable citations**; generation is wave 1.1 behind the same eval.
