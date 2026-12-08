# Retrieval Evaluation

## Evaluation set

The current retrieval evaluation uses the same frozen set for all systems:

- 55 approved query scenarios;
- 969 human relevance judgments with grades 0/1/2;
- 839 positive query–incident pairs and 130 grade-0 judgments;
- pooled candidate depth of 15–21 incidents per query.

The judged pool is the union of the BM25, Dense and Hybrid incident-level top-10 results. It is not an exhaustive list of all relevant CSB incidents. Recall@5 is measured against the grade-positive incidents in this judged pool.

## Run

```bash
uv run python scripts/evaluate_retrieval.py
```

The script reads:

- `data/golden/query_seeds.jsonl`;
- `data/golden/relevance_judgments.jsonl`;
- `data/processed/incident_catalog.jsonl`;
- `runs/retrieval/retrieval_results.jsonl`.

Every retrieved query–incident pair must have an explicit qrel. Missing qrels are not converted to grade 0.

## Metrics

- **nDCG@5** is the primary graded metric. Gain is `2^grade - 1`; discount is logarithmic; the ideal ranking uses all judged candidates for the query.
- **Recall@5** divides the number of grade-positive incidents in the top five by all grade-positive incidents in that query's judged pool.
- **Precision@5**, **HitRate@5**, and **MRR@5** are additional diagnostics.
- The summary includes bootstrap 95% confidence intervals and paired differences between systems.

## Current saved results

| System | nDCG@5 | Recall@5 | Precision@5 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.750 | 0.264 | 0.804 | 0.909 |
| Dense | 0.860 | 0.303 | 0.916 | 0.964 |
| Hybrid | 0.880 | 0.310 | 0.938 | 1.000 |

Paired mean nDCG@5 differences:

- Dense − BM25: +0.110, 95% CI [0.071, 0.149].
- Hybrid − BM25: +0.130, 95% CI [0.087, 0.176].
- Hybrid − Dense: +0.020, 95% CI [-0.019, 0.057].

The last interval includes zero; the saved results do not establish a conclusive nDCG advantage of Hybrid over Dense.

**Run provenance:** `runs/retrieval/retrieval_results.jsonl` does not record whether Hybrid was run with the default cross-encoder reranker or `--no-rerank`. `HybridRetriever` defaults to reranking. Re-run both modes with explicit settings and persist a run manifest before reporting a reranker ablation.

## Golden-set and reference-answer validation

`data/golden/reference_answers_qa.json` reports all 839 positive pairs covered, zero missing/extra pairs, zero source-case leakage and no errors. The committed `data/golden/validation_summary.json` is stale if it still reports 839 missing reference answers. Refresh it by running:

```bash
uv run python scripts/validate_golden_set.py --require-approved-queries --require-judgments
uv run python scripts/validate_reference_answers.py
```

The 839 figure counts positive **query–incident pairs**, not distinct historical incidents.

## Outputs

- `runs/evaluation/retrieval_metrics_summary.json`
- `runs/evaluation/retrieval_metrics_per_query.csv`
