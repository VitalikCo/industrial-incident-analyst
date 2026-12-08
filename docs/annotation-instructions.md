# Relevance Annotation Instructions for the CSB Incident Pool

## Work allocation

- `annotation_pool_annotator_A.csv`: annotator A labels all 969 query–incident pairs and provides the primary qrels.
- `annotation_pool_annotator_B_sample.csv`: annotator B independently labels a sample of five pairs per query (275 pairs total).
- The annotators work independently and do not inspect each other's files before both submissions are complete.
- The annotation files omit retriever names, ranks, scores and mapping-status flags. Do not use `pool_provenance.jsonl` during annotation.

## Unit of judgment

Judge one historical **incident** per row, not one PDF. Multiple reports, volumes, appendices, translations and recommendations may describe one incident; they are not separate candidates.

`candidate_brief` is a navigation aid. Verify the relevant facts in the source report pages/sections. The source document ID and page are recorded in `candidate_brief_document_id` and `candidate_brief_page`. The parsed page text is stored in `data/processed/chunk_store/pages.jsonl`; the corresponding source PDFs are included under `data/raw/reports/` (with supplementary files under `data/raw/supplementary/` where applicable).

## Grade definitions

- **0 – Not meaningfully relevant.** Only superficial overlap, such as the same broad industry or consequence, with no useful shared hazard, equipment/process or failure mechanism.
- **1 – Partially relevant.** One important dimension overlaps (for example, chemical, equipment family or broad failure mode), but the case offers limited direct transfer to the described incident.
- **2 – Strongly relevant.** A meaningful combination of hazard/material, equipment/process and failure mechanism/event sequence overlaps; the historical case could directly inform the new scenario.

A shared substance or equipment label alone is not enough for grade 2. Do not infer details absent from the CSB evidence. `unknown` in a dimension means the report does not provide enough evidence; it is not the same as grade 0.

For each row, record:

- `relevance_grade`: integer 0, 1 or 2;
- `substance_or_hazard`, `equipment_or_process`, `failure_mechanism`, `event_sequence`, `recommendation_transferability`: `match`, `partial`, `no_match` or `unknown`;
- `rationale`: concise explanation of the grade;
- `evidence_document_id`, `evidence_page`, `evidence_section`, `supporting_quote`: verifiable evidence from the historical CSB source;
- `annotator_id`: stable annotator identifier;
- `annotation_status`: `final` for a completed independent judgment.

A grade-0 label still needs evidence and a rationale explaining why the apparent similarity is superficial or why the mechanisms differ.

## Import and agreement

The current primary qrels were imported from Annotator A's full file:

```bash
cp data/golden/annotation_pool_annotator_A.csv data/golden/annotation_pool.csv
uv run python scripts/import_relevance_labels.py
```

Agreement on the independent double-labelled sample is calculated with:

```bash
uv run python scripts/compare_annotators.py \
  --annotator-a data/golden/annotation_pool_annotator_A.csv \
  --annotator-b data/golden/annotation_pool_annotator_B_sample.csv \
  --output-dir data/golden/annotations
```
