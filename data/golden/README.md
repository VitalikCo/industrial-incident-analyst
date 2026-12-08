# Golden Set and Reference Answers

This directory contains the frozen 55-query CSB evaluation set and its reference artifacts.

## Contents

- `query_seeds.jsonl` – 55 approved English incident-description queries derived from 55 distinct source investigations. Only `query_text` is sent to the system under test; source-case fields are evaluation metadata.
- `query_review.csv` – reviewed query text and approval status.
- `relevance_judgments.jsonl` – 969 incident-level relevance judgments with grades 0/1/2.
- `reference_answers.jsonl` – source-grounded historical cause/mechanism records and linked recommendations for all 839 positive query–incident pairs.
- `reference_answers_build_report.json` and `reference_answers_qa.json` – build provenance and source-integrity checks.
- `annotation_pool.csv`, `annotation_pool_annotator_A.csv`, `annotation_pool_annotator_B_sample.csv` – pooled annotation data and original annotator exports.
- `annotations/` – annotator agreement and disagreement artifacts.
- `pool_provenance.jsonl` – internal retrieval provenance; keep it separate from the blinded annotation files.
- `pool_excluded_source_leakage.jsonl` – source-case hits removed defensively by the pool builder.

## Current evaluation snapshot

- 55 approved query scenarios from 55 distinct source investigations.
- 969 pooled query–incident judgments: 839 positive pairs and 130 grade-0 pairs.
- 73 distinct historical incidents appear in the positive reference set.
- The candidate pool is the blinded union of BM25, Dense and Hybrid incident-level top-10 results, deduplicated by `incident_id`. Each query has 15–21 pooled candidates.

## Reference answer structure

Each JSONL record represents one query and contains `historical_incidents`. Every historical incident has a stable `incident_id`, title, relevance grade/dimensions, relevance rationale/evidence, documented cause or mechanism records, and recommendation records linked to that incident. Recommendation statuses are tied to the frozen **2026-09-16** workbook snapshot.

Cause types preserve the distinction between formal root-cause findings, probable causes, documented causes, physical incident mechanisms, and cases where the CSB could not determine a cause. Historical causes and recommendations must not be attributed to the new incident in the query.

## Annotator agreement

Annotator A labelled all 969 pooled pairs. Annotator B independently labelled a sample of 275 pairs (five per query). The double-labelled sample has:

- raw agreement: **96.0%**;
- linear weighted Cohen's kappa: **0.851**;
- quadratic weighted Cohen's kappa: **0.833**;
- 11 disagreements among 275 pairs.

The imported primary qrels are Annotator A's labels. The second annotator's sample is a reliability check. Original independent labels and the disagreement file are preserved.

## Validation

Run from the repository root:

```bash
uv run python scripts/validate_reference_answers.py
uv run python scripts/validate_golden_set.py --require-approved-queries --require-judgments
```

The reference-answer validator checks query coverage, positive qrel/reference correspondence, incident linkage, cause-page quotations, recommendation IDs, recommendation linkage and snapshot dates. The golden-set validator checks query approvals, relevance labels, evidence and evaluation readiness.

See `docs/golden-set-labeling-guide.md`, `docs/golden-set-workflow.md`, and `docs/annotation-instructions.md` for the labeling scale and workflow.
