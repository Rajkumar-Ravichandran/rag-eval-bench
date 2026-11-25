# Case study — citations before LLMs

**Corpus:** eight fictional product docs under `data/corpus/`.

**Harness:** `eval/golden.jsonl` with ten rows (eight answerable, two abstain).

**Typical `ragbench eval` (k=5, threshold=1.2):**

| Metric | Target |
|--------|--------|
| recall@k | ≥ 0.85 |
| citation_hit_rate | ≥ 0.75 |
| abstain_accuracy | 1.0 on off-corpus questions |
| grep_recall | Often lower than BM25 on paraphrases |

**Skeptic:** “Extractive top chunk is not an answer.”  
**Response:** The product is **verifiable citations**; generation is wave 1.1 behind the same eval.