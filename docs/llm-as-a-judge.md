# LLM-as-a-judge answer evaluation

`scripts/evaluate_answers_llm_judge.py` scores the BM25, Dense and Hybrid answers in
`runs/answers/` against `data/golden/reference_answers.jsonl` using a separate judge model
configured under `llm_as_a_judge` in `configs/llm.yaml`.

The judge returns **discrete labels only**: 0/1/2 grades, dimension flags, per-claim verdicts
and a one-sentence justification. Every mean and rate in the output is computed by the script
from those labels. The model is never asked to average, count or rate a set as a whole.

## Metrics

| Metric | Unit | Scale | Question |
|---|---|---|---|
| `incident_relevance` | returned incident | 0/1/2 + 5 dimension flags | Is this historical incident genuinely comparable to the new one? |
| `recommendation_transferability` | cited recommendation | 0/1/2 + `topic_faithful` | Is this CSB recommendation relevant and actionable for the new incident? |
| `evidence_grounding` | returned incident | 0/1/2 + per-claim verdicts | Is each `match_reason` claim supported by the cited page text? |

### `incident_relevance`

Uses the same 0/1/2 scale and the same five dimensions as
[golden-set-labeling-guide.md](golden-set-labeling-guide.md), so judge grades are directly
comparable to the human qrels.

- 0 — no shared safety mechanism or process pattern; a superficial word, industry or
  consequence match is not enough.
- 1 — one important dimension is shared, but the historical case offers limited direct help.
- 2 — a meaningful combination of hazard/material, equipment/process and failure
  mechanism/event sequence.

The human `relevance_grade` is **withheld** from the prompt. The judge sees the reference
incident's `documented_causes` (and optionally its `match_reason`) as an anchor, but must
produce its own grade. This keeps the judge independent of the label it is being compared to.

Incidents that are not in the reference set (grade-0 or unjudged in the pooled qrels) are
listed under `NOT IN REFERENCE` and graded from their own `match_reason` and citations. They
are not penalised for being absent.

### `recommendation_transferability`

The reference contains **all** incident-linked recommendations (8,733 records, ~10 per
incident), not a curated relevant subset, so recall against the reference is not a quality
signal. The judge instead scores each cited recommendation for transferability to the new
incident:

- 0 — addresses a hazard, equipment or failure mode absent from the new incident.
- 1 — same hazard class or process family, but a materially different context.
- 2 — addresses a hazard or failure mode present in the new incident and could be applied.

`topic_faithful` separately checks whether the answer's short `topic` label accurately
summarises the recommendation text. The answer only carries `id` and `topic`, so the full
recommendation text, status, recipient and issue date are joined from
`data/processed/recommendation_catalog.jsonl`.

### `evidence_grounding`

The answer only carries citation strings such as `CSB-6324 p.21 (BACKGROUND / REACTOR 6)`, so
the cited page text is joined from `data/processed/chunk_store/pages.jsonl` (truncated to
`--max-page-chars`, default 2000).

The judge separates two kinds of claim in `match_reason`:

- **factual claims** about the historical incident — verdicts `supported`,
  `partially_supported`, `unsupported`, `contradicted`;
- **the comparative conclusion** — judged on whether the supported facts warrant it, not on
  whether a single page states the comparison.

Incident grounding score: 0 = largely unsupported or contradicted, 1 = mixed, 2 = every
material factual claim is supported and the comparison follows from them.

## Context contract

| Given to the judge | Withheld |
|---|---|
| `query_text` (from the reference record) | the retriever name (blinded) |
| the answer's `similar_incidents` | the human `relevance_grade` |
| reference `documented_causes` (truncated) | the reference's full recommendation list |
| cited page text from the page store | the reference `relevance_dimensions` |
| full cited recommendation text from the catalog | — (nothing withheld) |

## Aggregation

`mean_grade`, `mean_transferability`, `mean_grounding` and `unsupported_claim_rate` are
computed by the script:

- per query row: the arithmetic mean over the items that answer returned;
- per retriever in the summary: the **pooled** mean over all returned items across all 55
  queries. `n_incidents` / `n_recommendations` / `n_claims` are reported alongside so the
  weighting is visible.

A judge reply that fails schema validation is retried once, then recorded as an `error` row.
Error rows are excluded from the means and counted in `failed_calls`; they are never treated
as a zero score.

## Incident resolution

The answer schema stores the incident **title**, not the ID, and the model sometimes
paraphrases it. Resolution order: exact title, normalized title, the incident that owns the
cited report documents, then fuzzy title match among those candidates. On the current run all
767 returned incidents resolved (723 exact, 1 normalized, 8 by document, 35 fuzzy, 0
unresolved).

## Run

```bash
# Full run: 3 retrievers x 55 queries x 3 metrics = 495 judge calls
uv run python scripts/evaluate_answers_llm_judge.py --workers 8

# Smoke test
uv run python scripts/evaluate_answers_llm_judge.py --limit 2 --retrievers hybrid

# One metric only
uv run python scripts/evaluate_answers_llm_judge.py --metrics evidence_grounding

# Resume after an interruption
uv run python scripts/evaluate_answers_llm_judge.py --resume --workers 8
```

The judge endpoint resolves from `--base-url` / `--model` / `--api-key`, then
`JUDGE_BASE_URL` / `JUDGE_MODEL` / `JUDGE_API_KEY`, then the `llm_as_a_judge` block of
`configs/llm.yaml`.

## Outputs

- `runs/evaluation/llm_judge_scores.jsonl` — one row per retriever, query and metric, with
  every per-item label and justification.
- `runs/evaluation/llm_judge_summary.json` — per-retriever means for each metric and the
  failed-call count.
- `runs/evaluation/llm_judge_traces.jsonl` — one row per judge model call with latency,
  provider token usage (including cached reads) and cost in RUB.
- `runs/evaluation/llm_judge_traces_summary.json` — aggregate cost, latency and tokens, with
  `tracing_by_retriever` so judge spend can be attributed per retrieval strategy.