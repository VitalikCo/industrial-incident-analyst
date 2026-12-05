# Golden Set and Reference Answers

## Current snapshot

The frozen evaluation bundle currently contains:

- **55 approved query scenarios** from 55 distinct source investigations;
- **969 pooled query–incident judgments** (15–21 pooled incidents per query);
- **839 positive query–incident pairs** (grades 1 or 2), covering **73 distinct historical incidents**;
- **130 grade-0 judgments**;
- 55 answer records in `data/golden/reference_answers.jsonl`;
- 55 answers each from BM25, Dense, and Hybrid in `runs/answers/`.

The retrieval pool is the union of the incident-level top-10 results from BM25, Dense, and Hybrid, deduplicated by `incident_id` and blinded before annotation. It is a judged pool, not an exhaustive list of every relevant CSB investigation. The per-query pool depth is 15–21.

The reference-answer records cover all 839 positive query–incident pairs. They include a source-grounded cause/mechanism excerpt and every recommendation linked to that historical incident in the frozen incident/recommendation mapping. Recommendation records carry their official IDs, text, recipient/status metadata, and the **2026-09-16** workbook snapshot date. Where the report contains the recommendation ID, the record also includes report page/section evidence.

## 1. Query scenarios and source-case exclusion

`data/golden/query_seeds.jsonl` contains the approved English query scenarios. Only `query_text` is passed to the system under test. The `source_case` and `source_case_exclusion` objects are evaluation metadata.

Each query is derived from one source investigation. The complete source-case exclusion bundle covers the source `incident_id`, investigation IDs, all associated documents, and linked recommendation IDs. Apply the exclusion before retrieval and consistently across the document index and structured recommendation lookup. A source case must not re-enter through a summary, appendix, duplicate report, or tool result.

Do not edit query text or exclusion metadata during a model comparison. If either changes, rerun all three retrieval systems and rebuild the pool.

## 2. Relevance scale and labeling guide

Use `docs/golden-set-labeling-guide.md` as the labeling specification.

- `0` — not meaningfully relevant;
- `1` — partially relevant: at least one useful shared dimension, but limited transferability;
- `2` — strongly relevant: a meaningful combination of hazard/material, equipment or process, and failure mechanism/event sequence.

Record the five dimensions (`substance_or_hazard`, `equipment_or_process`, `failure_mechanism`, `event_sequence`, `recommendation_transferability`), a short rationale, and at least one source citation with document, page, section, and supporting quote.

A shared chemical, industry, equipment label, or consequence alone is not sufficient for grade 2. Judge the historical incident as a whole, not each PDF as a separate incident.

## 3. Annotator agreement and adjudication

The current annotation artifacts report:

- Annotator A: 969 pairs;
- Annotator B: an independent sample of 275 pairs (five per query);
- raw agreement on the double-labelled sample: **57.1%**;
- linear weighted Cohen's kappa: **0.188**;
- quadratic weighted Cohen's kappa: **0.213**;
- 118 disagreements among 275 double-labelled pairs.

This agreement is low. Preserve the two original annotator files and the disagreement table. Review and adjudicate the disagreements before describing the qrels as fully adjudicated gold labels. Do not overwrite either original annotation. Report both the pre-adjudication agreement and the adjudication procedure in the evaluation report.

The current `relevance_judgments.jsonl` contains the 969 primary imported judgments. The 275-pair sample is a reliability check, not a substitute for adjudicating every disagreement.

## 4. Reference causes and recommendations

`data/golden/reference_answers.jsonl` has one record per query. Under each query, `historical_incidents` contains exactly the positively judged incidents for that query (grade 1 or 2).

Each historical incident contains:

- `incident_id`, title and its existing relevance grade/dimensions;
- the labeling rationale and relevance evidence;
- `documented_causes`, with `linked_incident_id`, `cause_type`, claim and exact source-page citation;
- `recommendations`, each with `linked_incident_id`, official recommendation ID, text, recipient, status and dated status source;
- the source-document list.

Cause types distinguish a formal root-cause finding, a probable cause, a documented cause, a physical incident mechanism, and a case where the CSB could not determine the cause. Do not upgrade an incident description or a probable cause to a definitive root-cause statement.

All recommendations in the reference record are taken from the checked incident/recommendation links and the frozen CSB recommendations catalog. The list is not selected or ranked by BM25, Dense, or Hybrid. A recommendation's status is time-dependent; interpret it only with its `status_as_of` and workbook source. The snapshot date in this bundle is **2026-09-16**.

Every cause and recommendation remains nested under, and explicitly linked to, its historical `incident_id`. It must never be presented as a finding or recommendation for the new incident in the query.

## 5. Retrieval and answer evaluation

Primary retrieval metric: `nDCG@5` with graded relevance 0/1/2.

Secondary retrieval metrics: `Recall@5`, `Precision@5`, and `MRR@5` where available. Calculate Recall@5 against the judged pooled relevant set and state the pooling limitation. All queries in the current snapshot have at least one positive judgment; if future additions produce a query with no judged relevant case, nDCG is undefined for that query. Exclude it from the primary nDCG mean and report the no-known-relevant slice separately.

Evaluate retrieval and answer generation separately. The three retrieval configurations are:

- S0 / Baseline: BM25;
- S1 / V1: dense retrieval;
- S2 / V2: hybrid BM25 + dense retrieval with reciprocal-rank fusion.

Keep the corpus snapshot, chunking, source-case exclusions, query set, and evaluation protocol fixed. The same generation model and output schema must be used when comparing the generated answers. Reranking and abstention should be analyzed through separate ablations so their effects are identifiable.

For answer evaluation, report cause precision/recall/F1 under explicit claim-matching rules, recommendation-ID accuracy, citation validity/coverage, unsupported-answer rate, false-refusal rate, JSON validity, and abstention correctness. Keep historical causes attached to their source incident.

## 6. LLM judge calibration

The local judge (Phi-4-mini 3.8B, with Llama 3.2 3B as an alternative) must be calibrated against human labels on a development subset. Report raw agreement and weighted Cohen's kappa. If agreement is below the predeclared threshold, use the judge for triage only and preserve human adjudicated labels as the reference. Do not use the judge to create or silently overwrite human gold labels.

## 7. Validation and reproducibility

Build or refresh the reference answers with:

```bash
uv run python scripts/build_reference_answers.py
uv run python scripts/validate_reference_answers.py
uv run python scripts/validate_golden_set.py --require-approved-queries --require-judgments
```

The validator checks that every positive qrel has a reference record, every cause citation points to an existing page and contains its quoted text, recommendation IDs exist in the frozen catalog, and status dates match the catalog snapshot. This is a structural/provenance check; it does not calculate annotator agreement or replace semantic adjudication.

Keep the following immutable during a paired system comparison: query IDs/text, relevance grades, source-case exclusion bundles, recommendation snapshot, and chunk-store snapshot. Record hashes and software/model versions for each evaluation run.
