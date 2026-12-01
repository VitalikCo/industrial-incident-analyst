# Relevance annotation instructions for the CSB incident pool

## Work allocation

- `annotation_pool_annotator_A.csv`: annotator A labels all 969 query–incident pairs.
- `annotation_pool_annotator_B_sample.csv`: annotator B independently labels a stratified sample of 5 pairs per query (275 pairs total). This gives double-annotation coverage across all 55 queries without requiring both annotators to label the full pool.
- The two annotators must not discuss labels or see each other's files until both submissions are complete.
- Neither file contains retriever names, ranks, scores, or mapping-status flags. Do not open `pool_provenance.jsonl` while annotating.

## Unit of judgment

Judge one historical **incident** per row, not one PDF. Multiple reports, volumes, appendices, and recommendations may describe one incident; they are not separate candidates.

`candidate_brief` is a navigation aid only. Read the source report pages/sections before assigning a final grade. The source document ID and page for the brief are in `candidate_brief_document_id` and `candidate_brief_page`. The project Chunk Store is at `data/processed/chunk_store/pages.jsonl`; the original PDFs remain the citation sources on the user's machine.

## Grade definitions

- **0 — Not meaningfully relevant.** Only superficial overlap, such as the same broad industry or the same consequence, with no useful shared hazard, equipment/process, or failure mechanism.
- **1 — Partially relevant.** One important dimension overlaps (e.g. chemical, equipment family, or broad failure mode), but the case offers limited direct transfer to the described incident.
- **2 — Strongly relevant.** A meaningful combination of hazard/material, equipment/process, and failure mechanism/event sequence overlaps; the historical case could directly inform investigation of the new scenario.

A shared substance or equipment label alone is not enough for grade 2. Do not infer details absent from the CSB evidence. `unknown` in a dimension means that the report does not provide enough evidence; it is not the same as a grade of 0.

For each row fill:

- `relevance_grade`: integer 0, 1, or 2;
- `substance_or_hazard`, `equipment_or_process`, `failure_mechanism`, `event_sequence`, `recommendation_transferability`: one of `match`, `partial`, `no_match`, `unknown`;
- `rationale`: one or two concise sentences explaining the grade;
- `evidence_document_id`, `evidence_page`, `evidence_section`, `supporting_quote`: evidence from the candidate's historical CSB investigation. Quote should be short and verifiable against the extracted page text;
- `annotator_id`: stable ID such as `annotator_A` or `annotator_B`;
- `annotation_status`: `final` after independent review.

A grade 0 still requires evidence and a short rationale. Cite a page that supports why the apparent similarity is superficial or why the mechanisms differ.

## Import and agreement

After A has labelled the full file, use it as the primary qrels input:

```bash
cp data/golden/annotation_pool_annotator_A.csv data/golden/annotation_pool.csv
uv run python scripts/import_relevance_labels.py
```

After both independent files are complete, calculate agreement:

```bash
uv run python scripts/compare_annotators.py \
  --annotator-a data/golden/annotation_pool_annotator_A.csv \
  --annotator-b data/golden/annotation_pool_annotator_B_sample.csv \
  --output-dir data/golden/annotations
```

Report raw agreement and weighted Cohen's kappa (linear and quadratic), along with the confusion matrix and number of double-labelled pairs. Review `annotator_disagreements.csv` only after both submissions are frozen. Preserve both original files; make adjudicated qrels separately.

Do not mark an unlabelled candidate as grade 0. An unlabelled row is unknown. A query can be marked `expected_abstention=true` only after every pooled candidate for that query is labelled and all grades are 0, with human review.
