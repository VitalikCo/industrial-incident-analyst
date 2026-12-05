# Golden Set and Reference Answers

This directory contains the current 55-query CSB evaluation set and its reference artifacts.

## Current contents

- `query_seeds.jsonl` — 55 approved English incident-description queries from 55 distinct source investigations. The `source_case` and `source_case_exclusion` fields are evaluation metadata; only `query_text` is sent to the system under test.
- `query_review.csv` — query-review record for the approved query texts.
- `relevance_judgments.jsonl` — 969 pooled incident-level relevance judgments (grades 0/1/2) across 55 queries.
- `reference_answers.jsonl` — source-grounded historical cause/mechanism excerpts and linked recommendation records for all 839 positive query–incident pairs.
- `reference_answers_build_report.json` — build counts, input hashes, recommendation policy and integrity summary.
- `annotation_pool.csv`, `annotation_pool_annotator_A.csv`, `annotation_pool_annotator_B_sample.csv` — pooled annotation material and original annotator exports.
- `annotations/` — annotator agreement and disagreement artifacts.
- `pool_provenance.jsonl` — internal retrieval provenance; keep blinded from annotators until labels are fixed.
- `pool_excluded_source_leakage.jsonl` — source-case retrieval hits removed by the pool builder.

## Reference answer structure

Each line in `reference_answers.jsonl` corresponds to one `query_id`. It contains the query text, an abstention flag, and `historical_incidents`. Each historical incident is linked to its `incident_id`, carries the existing relevance grade/dimensions, and contains source-grounded cause evidence and all linked recommendation records from the frozen catalog. Recommendation statuses are tied to the `2026-09-16` snapshot. The retrieval algorithms are not used to choose which recommendations appear in the references.

Cause excerpts are exact text from the cited extracted CSB page. Cause types preserve the distinction between formal root-cause findings, probable causes, documented causes, physical incident mechanisms, and cases where the CSB could not determine a cause. Recommendations are explicitly linked to the historical incident and must not be interpreted as recommendations for the new query incident.

## Annotator agreement

The double-labelled sample contains 275 query–incident pairs. Raw agreement is 57.1%; linear weighted Cohen's kappa is 0.188 and quadratic weighted kappa is 0.213. These values indicate low agreement. Preserve the independent labels and disagreement records and adjudicate disagreements before describing the relevance labels as fully adjudicated gold data.

## Validation

Run:

```bash
uv run python scripts/build_reference_answers.py
uv run python scripts/validate_reference_answers.py
uv run python scripts/validate_golden_set.py --require-approved-queries --require-judgments
```

The validator checks structural completeness and source-citation integrity. It does not certify semantic agreement between annotators or replace adjudication. See `docs/golden-set-workflow.md` and `docs/golden-set-labeling-guide.md` for the complete methodology.
