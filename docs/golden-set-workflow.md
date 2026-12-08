# Golden Set and Reference Answers

## Current evaluation snapshot

The committed golden-set bundle contains:

- **55 approved query scenarios** derived from 55 distinct source investigations;
- **969 pooled query–incident relevance judgments**;
- **839 positive query–incident pairs** (grades 1 or 2), covering **73 historical incidents**;
- **130 grade-0 judgments**;
- 55 reference-answer records covering every positive query–incident pair;
- 55 generated answers for each of BM25, Dense, and Hybrid.

The candidate pool is the blinded union of the incident-level top-10 lists returned by BM25, Dense, and Hybrid, deduplicated by `incident_id`. Its depth is 15–21 incidents per query. It is a judged pool, not an exhaustive list of every potentially relevant CSB incident.

## 1. Query scenarios and source-case exclusion

`data/golden/query_seeds.jsonl` contains the approved English scenarios. Only `query_text` is sent to the retrieval and answer pipelines. The `source_case` and `source_case_exclusion` fields are evaluation metadata.

Each query has one source investigation. Its exclusion bundle contains the source incident ID, investigation IDs, associated document IDs, and recommendation IDs. Retrieval applies this bundle before ranking. 

The exclusion unit is the whole investigation, not just the source PDF. Sibling reports, volumes, appendices, summaries, translations and recommendation records are included when they are present in the local catalog. For multi-event investigations, this can exclude sibling events as well; this is an intentional conservative choice.

## 2. Relevance scale and annotation reliability

Use [golden-set-labeling-guide.md](golden-set-labeling-guide.md) for the 0/1/2 definitions and examples. Annotators record five dimensions: substance/hazard, equipment/process, failure mechanism, event sequence, and recommendation transferability. A shared industry, substance or equipment label alone is not sufficient for grade 2.

Current annotation summary:

| Measure | Count/result |
|---|---:|
| Annotator A (primary qrels) | 969 pairs |
| Annotator B (independent sample) | 275 pairs |
| Double-labelled pairs | 275 |
| Raw agreement | 96.0% |
| Linear weighted Cohen's kappa | 0.851 |
| Quadratic weighted Cohen's kappa | 0.833 |
| Disagreements | 11 |

The imported 969 qrels are Annotator A's labels. Annotator B independently labelled five candidates per query as a reliability sample. The 11 disagreements are preserved in `data/golden/annotations/annotator_disagreements.csv`. Preserve both annotators' source files.

## 3. Reference causes and recommendations

`data/golden/reference_answers.jsonl` contains one record per query. Under `historical_incidents`, it contains exactly the positively judged incidents for that query. Each incident record stores source-grounded cause/mechanism information, its evidence page, and linked recommendation records.

The cause records distinguish documented causes, root causes/contributing factors, probable causes, physical incident mechanisms, and cases where the cause could not be determined. Do not upgrade a probable cause or incident description into a definitive root-cause finding.

The recommendation records are linked to the historical incident and carry their official ID, text, recipient/status metadata and `status_as_of`. The workbook snapshot date is **2026-09-16**. Recommendation status must always be described with its snapshot date.

`data/golden/reference_answers_qa.json` currently reports 839 positive pairs covered, zero missing/extra pairs, zero source-case leakage, and no source-integrity errors. This QA file is the current reference-answer coverage result; refresh the separate golden-set validation summary after rebuilding the local data.

## 4. Retrieval and answer evaluation

The three retrieval configurations are:

- **Baseline / S0:** BM25 lexical retrieval.
- **V1 / S1:** Dense retrieval with BGE-M3 embeddings and Qdrant.
- **V2 / S2:** Hybrid BM25 + dense retrieval with RRF, followed by the cross-encoder reranker in the default code path.

`HybridRetriever` defaults to `rerank=True`. Use `--no-rerank` for the RRF-only ablation.

Keep the corpus, chunk store, source-case exclusions, query set and qrels fixed across systems. The answer-generation model and output schema must also be held fixed when comparing answer outputs.

Primary retrieval metric: graded `nDCG@5`, using gain `2^grade - 1`. Secondary metrics: `Recall@5`, `Precision@5`, `HitRate@5`, and `MRR@5`.

Recall@5 uses the grade-positive incidents in the pooled judged set as its denominator, not every incident in the complete CSB archive. If a future query has no judged relevant incident, nDCG is undefined for that query; exclude it from the primary nDCG mean and report that slice separately.

Current saved retrieval means:

| System | nDCG@5 | Recall@5 | Precision@5 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 | 0.750 | 0.264 | 0.804 | 0.909 |
| Dense | 0.860 | 0.303 | 0.916 | 0.964 |
| Hybrid | 0.880 | 0.310 | 0.938 | 1.000 |

Hybrid exceeds BM25 on nDCG@5 by 0.130 (paired bootstrap 95% CI: 0.087–0.176). The Hybrid–Dense difference is 0.020 (95% CI: -0.019–0.057), which includes zero.

The answer-level judge implements `incident_relevance`, `recommendation_transferability`, and `evidence_grounding`. 

## 5. Judge calibration

The judge is configured independently through `JUDGE_BASE_URL`, `JUDGE_MODEL`, and `JUDGE_API_KEY`.

## 6. Validation commands

```bash
uv run python scripts/validate_golden_set.py --require-approved-queries --require-judgments
uv run python scripts/validate_reference_answers.py
uv run python scripts/evaluate_retrieval.py
```

The golden-set validator checks query approval, qrel coverage and reference-answer coverage. The reference-answer validator checks that every positive qrel has a reference record, cause quotes occur on their cited pages, recommendation IDs and text match the frozen catalog, and recommendation snapshot dates are consistent.
