# Tools and Agents

## Scope and autonomy

The Industrial Incident Analyst uses a **deterministic, read-only orchestrator (low autonomy)**. It does not plan arbitrary actions, write to external systems, control equipment, or make operational decisions. Its only actions are bounded queries over the local CSB corpus and recommendation catalog, followed by one answer-generation call. This is appropriate for a safety-relevant decision-support application: the engineer remains responsible for interpreting historical evidence and deciding what to do.

## Tool 1: `search_similar_incidents`

**Purpose:** find similar historical incidents in the local CSB corpus and return evidence with provenance.

Input contract (`SearchSimilarIncidentsInput`):

| Field | Type | Constraint |
|---|---|---|
| `query_text` | string | 1–5,000 characters |
| `strategy` | enum string | `bm25`, `dense`, `hybrid`; default `hybrid` |
| `top_k` | integer | 1–10; default 5 |
| `chunk_cutoff` | integer | 1–600; default 300 |
| `source_case_exclusion` | object or null | accepts the current query-seed fields: `scope`, `incident_id`, `source_case_ids`, `investigation_ids`, `document_ids`, `recommendation_ids`, `recommendation_snapshot_date`, `status` |
| `rerank` | boolean | default true; relevant to hybrid |

Output contract (`ToolResult[SearchSimilarIncidentsOutput]`):

- `ok` plus exactly one of `data` or `error`;
- for success: strategy, requested `top_k`, whether source exclusion was applied, and up to 10 incident hits;
- each hit: incident ID, title, rank, score and at most two evidence chunks;
- each evidence chunk: chunk/document ID, page range, section path and at most 500 characters of text.

The tool calls the existing `BM25Retriever`, `DenseRetriever`, or `HybridRetriever`. Source-case exclusions are passed into the existing retriever before results are returned.

## Tool 2: `lookup_csb_recommendations`

**Purpose:** query structured CSB recommendations associated with one historical incident.

Input contract (`LookupCSBRecommendationsInput`):

| Field | Type | Constraint |
|---|---|---|
| `incident_id` | string | required, 1–128 characters; must exist in the incident catalog |
| `query_text` | string | 1–5,000 characters |
| `top_k` | integer | 1–5; default 3 |

Output contract (`ToolResult[LookupCSBRecommendationsOutput]`):

- incident ID and snapshot date;
- mapping/catalog status for the incident, so `automatic_candidate_mapping` is explicitly disclosed to the LLM and is not presented as manually verified;
- up to five recommendation records with official ID, text, status, `status_as_of`, recipient, issue date, score, workbook and source page;
- status date is taken from the frozen catalog when present; the project snapshot fallback is `2026-09-16`.

This is the required structured-data query tool. It uses the existing `RecommendationRanker` over recommendations linked to the requested incident.

## Typed errors and limits

Both tools return a typed `ToolError` instead of raising unhandled errors to the agent. Codes:

- `INVALID_INPUT` – Pydantic input validation failed;
- `INDEX_UNAVAILABLE` – local index/catalog files cannot be loaded;
- `INCIDENT_NOT_FOUND` – incident ID is not in the catalog;
- `DEPENDENCY_UNAVAILABLE` – transient embedding, Qdrant, reranker, connection or timeout error (`retryable=true`);
- `RETRIEVAL_FAILED` / `RECOMMENDATION_LOOKUP_FAILED` – operation failed for a non-transient reason;
- `OUTPUT_LIMIT_EXCEEDED` – serialized tool output exceeded 30,000 characters;
- `INTERNAL_ERROR` – answer generation or final schema validation failed.

Bounds: query 5,000 characters; retrieval top-k 10; chunk cutoff 600; evidence 2 chunks per incident × 500 characters; recommendation top-k 5 × 900 characters; total serialized tool output 30,000 characters; final agent context 40,000 characters.

## Agent sequence

`IndustrialIncidentAnalystAgent.run()` performs one fixed sequence:

1. Validate the new incident description and run `search_similar_incidents` once.
2. For each returned historical incident, call `lookup_csb_recommendations` once.
3. Assemble bounded evidence and recommendation context, including an explicit citation token per evidence item.
4. Make one configured LLM call and validate the JSON using the existing `QueryAnswer` Pydantic schema.
5. Validate that the LLM selected only retrieved incident titles, only recommendation IDs returned by the structured lookup, and citations that resolve to a document page (or page range) returned by the search tool or an exact returned recommendation ID. Section labels are display-only and compared after normalization. Fabricated incidents, IDs, and out-of-context citations produce a typed error instead of being accepted.
6. Add the recommendation snapshot-date limitation to the answer when applicable.

There is no open-ended tool loop. Tool calls are read-only and do not need a human confirmation step. Any plant action, work-order change, recommendation acceptance, or external communication is outside this agent's scope and would require separate human approval.

## Run

From the repository root:

```bash
uv run python scripts/run_agent.py --retriever hybrid --limit 2
```

For a full batch:

```bash
uv run python scripts/run_agent.py --retriever hybrid --resume
```

To ask one ad-hoc question without a query-seed file, pass the text on the command line. `--query-id` is optional and defaults to `adhoc`:

```bash
uv run python scripts/run_agent.py --retriever dense \
  --query-text "During restart of a process unit, pressure rose in a residue-treatment vessel and it ruptured."
```

`--query-text` and `--queries` are mutually exclusive, `--query-id` and `--query-ids` only apply to their own mode, and the ad-hoc text keeps the tool-input bounds (1–5,000 characters). Because the text is a shell argv value, quote it, and prefer `--query-text="..."` when it starts with `-`.

Outputs:

- `runs/answers/hybrid_agent_answers.jsonl`
- `runs/answers/hybrid_agent_failures.jsonl`
- `runs/traces/hybrid_agent_traces.jsonl` – one row per model call
- `runs/traces/hybrid_agent_tracing_summary.json` – cost, latency and tokens

An ad-hoc run writes the same four artifacts under a separate `{retriever}_adhoc` name (`runs/answers/dense_adhoc_agent_answers.jsonl`, `runs/traces/dense_adhoc_agent_traces.jsonl`, …) so it never overwrites the batch answers or truncates the batch trace file, and it prints the full answer JSON to stdout. `--output` / `--failures` still override the answers and failures paths; the trace paths follow the mode automatically.

Other supported strategies: `bm25` and `dense`. Hybrid uses the existing reranker unless `--no-rerank` is passed. The command uses the existing `configs/llm.yaml` / `LLM_*` environment configuration.

## Tracing, cost and latency

Every model call made by the agent – the answer LLM, the embedder (dense/hybrid) and the reranker (hybrid) – is traced by `retrieval/tracing.py`. Each call records its latency, the token usage reported by the provider, and its cost from `configs/pricing.yaml`. The per-query console line and the `tracing` block of the run summary report the totals; the judge is the only paid model, so agent runs report `0` RUB. See [observability.md](observability.md).


## Contract tests

```bash
uv run pytest -q tests/test_tool_contracts.py tests/test_agent_orchestrator.py tests/test_run_agent_cli.py
```

Tests cover source-case exclusion forwarding, input bounds, structured recommendation metadata, typed not-found errors, the fixed tool-call sequence, and the CLI contract (ad-hoc `--query-text` vs batch `--queries`, including the separate `{retriever}_adhoc` artifact paths). They use fake index/retrieval/LLM dependencies and require no running Qdrant, Ollama, or reranker service.
