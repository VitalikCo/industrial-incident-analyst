# Golden-set Relevance Labeling Guide

## Unit of judgment

Judge one historical **incident**, not an individual PDF. Multiple volumes, appendices, translations, summaries and recommendations may describe one incident and must not be counted as separate incidents.

Use only facts supported by the CSB source material. Do not infer missing details from general industrial knowledge.

## Relevance scale

### 0 – Not meaningfully relevant

The incidents do not share a useful safety mechanism or process pattern. A superficial word, industry or consequence match is insufficient.

### 1 – Partially relevant

The incidents share one important dimension, but the historical case offers limited direct help. The overlap may be a substance/hazard, equipment family or broad failure mode while other core circumstances differ.

### 2 – Strongly relevant

The historical incident shares a meaningful combination of hazard/material, equipment or process context, and failure mechanism/event sequence. Its documented causes or recommendations could directly inform an analyst's review of the new scenario.

Examples of grade 2 include a similar flammable-vapor release and ignition sequence, a comparable reactive-chemical decomposition in a process vessel, or a toxic gas release during maintenance where isolation and residual inventory are central.

## Dimensions to record

For every candidate, record:

- `substance_or_hazard`;
- `equipment_or_process`;
- `failure_mechanism`;
- `event_sequence`;
- `recommendation_transferability`.

Each dimension uses `match`, `partial`, `no_match`, or `unknown`. A shared substance or equipment label alone does not automatically justify grade 2. `unknown` means that the report does not provide enough evidence; it is not a grade of 0.

## Annotation procedure

1. Read the query and the candidate incident's source materials.
2. Record a document ID, page, section and short supporting quote.
3. Assign grade 0, 1 or 2.
4. Write a concise rationale.
5. Do not inspect retriever identity, rank or score. The pool is blinded and shuffled.
6. Preserve each annotator's independent source file before discussing disagreements.

A grade-0 label still requires evidence explaining why the apparent similarity is superficial or why the mechanisms differ. Do not mark an unlabelled candidate as grade 0.

## Current annotation snapshot

- Annotator A labelled all 969 pooled pairs and supplies the primary qrels.
- Annotator B independently labelled 275 pairs (five per each of the 55 queries).
- Raw agreement: 96.0%.
- Linear weighted Cohen's kappa: 0.851.
- Quadratic weighted Cohen's kappa: 0.833.
- Disagreements: 11; preserved in `data/golden/annotations/annotator_disagreements.csv`.

The 275-pair second annotation is a reliability sample, not a replacement for the full primary qrels. Report the sample size, agreement statistics and any later adjudication procedure explicitly.

## Pooling and incomplete judgments

For each query, pool the incident-level top-10 results from BM25, Dense and Hybrid, deduplicate by `incident_id`, and shuffle before annotation. The current pool has 15–21 candidates per query. Recall@5 and nDCG@5 are measured against this judged pool, not the full CSB archive.

If a future query has no judged relevant incident, nDCG is undefined for it. Exclude it from the primary nDCG mean and report the no-known-relevant slice separately. Evaluate abstention on that slice independently.

## Repository workflow

`data/golden/query_seeds.jsonl` contains 55 approved scenarios. The query's `source_case` and `source_case_exclusion` fields are evaluation metadata; only `query_text` is sent to the system. The whole-investigation exclusion bundle covers associated documents, investigations and recommendation IDs.

The candidate pool is in `data/golden/annotation_pool.csv`; the original annotator files are retained separately. The imported qrels are in `data/golden/relevance_judgments.jsonl`. Source-grounded reference causes and recommendations are in `data/golden/reference_answers.jsonl`.
