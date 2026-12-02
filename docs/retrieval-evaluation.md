# Retrieval evaluation after human relevance labeling

The 55 approved query scenarios and the 969 human query–incident relevance judgments are sufficient for **retrieval evaluation**. `reference_answers.jsonl` is not required for nDCG/Recall; it is required for the separate answer-quality evaluation and for the current all-in-one `ready_for_evaluation` flag in `validate_golden_set.py`.

Run from the project root after `data/golden/relevance_judgments.jsonl` has been imported:

```bash
uv run python scripts/evaluate_retrieval.py
```

The script reads:

- `data/golden/query_seeds.jsonl` — approved query IDs;
- `data/golden/relevance_judgments.jsonl` — human grades 0/1/2;
- `data/processed/incident_catalog.jsonl` — valid incident IDs;
- `runs/retrieval/retrieval_results.jsonl` — BM25, Dense and Hybrid top-10 result lists.

It requires every retrieved query/incident pair to have an explicit human qrel. Missing labels are not treated as grade 0. This is expected for the current union pool, because the 969 judgments were imported from the pooled annotation CSV.

Outputs:

- `runs/evaluation/retrieval_metrics_summary.json` — system means, bootstrap 95% confidence intervals, paired differences and input hashes;
- `runs/evaluation/retrieval_metrics_per_query.csv` — one row per query and retriever.

Metrics:

- **nDCG@5** is the primary graded metric. Grades 0/1/2 use gain `2^grade - 1` and logarithmic rank discount. The ideal ranking uses all judged candidates for the query.
- **Recall@5** is the secondary metric. Its denominator is all grade>0 incidents in that query's judged pooled set (the union of BM25/Dense/Hybrid top-10 results), not every potentially relevant incident in the full CSB corpus.
- Precision@5, HitRate@5 and MRR@5 are additional diagnostics.

All 55 queries in the current import have at least one positive grade, so nDCG and Recall should be defined for all 55. The script still handles no-positive queries explicitly.

## Why `validate_golden_set.py` still says `ready_for_evaluation=false`

The current validator uses `ready_for_evaluation` as an end-to-end readiness flag. It requires every positive `(query_id, incident_id)` judgment to appear under that query's `historical_incidents` in `reference_answers.jsonl`. The reported 839 are positive **query–incident pairs**, not necessarily 839 distinct historical incidents. Retrieval metrics can be reported before that reference-answer work is complete. Do not change or fabricate qrels merely to make this flag true.

After retrieval results are frozen and reported, curate the reference causes and recommendations for answer evaluation, with source-backed document/page/section/quote and the dated recommendation status snapshot.
