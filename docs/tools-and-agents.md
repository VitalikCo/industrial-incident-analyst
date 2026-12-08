# Tools and Agent Orchestration

## Scope and autonomy

The Tools + Agent path is a deterministic, read-only orchestrator with low autonomy. It queries the local CSB incident corpus and recommendation catalog, then makes one answer-generation call. It does not plan arbitrary actions, write to external systems, control equipment, or make operational decisions.

## Tool 1: `search_similar_incidents`

**Purpose:** retrieve similar historical incidents and bounded evidence with source provenance.

Input model: `SearchSimilarIncidentsInput` in `scripts/retrieval/tools.py`.

| Field | Type | Constraint |
|---|---|---|
| `query_text` | string | 1–5,000 characters |
| `strategy` | string | `bm25`, `dense` or `hybrid`; default `hybrid` |
| `top_k` | integer | 1–10; default 5 |
| `chunk_cutoff` | integer | 1–600; default 300 |
| `source_case_exclusion` | object or null | exclusion metadata and source identifiers |
| `rerank` | boolean | default true; affects Hybrid |

The exclusion object accepts `incident_id`, `source_case_ids`, `investigation_ids`, `document_ids`, `recommendation_ids`, and descriptive fields (`scope`, `recommendation_snapshot_date`, `status`). The retriever receives the explicit incident, investigation, document and recommendation ID lists. `source_case_ids` is retained in the request and is interpreted by the agent's post-check only when it uses the `incident:<id>` form; it is not independently translated into investigation filters by the tool.

The tool returns a `ToolResult[SearchSimilarIncidentsOutput]` envelope. A successful result contains the strategy, requested `top_k`, an exclusion-applied flag, and up to ten incident hits. Each hit contains incident ID, title, rank, score and up to two evidence chunks. Each evidence chunk is limited to 500 characters and carries document ID, page range and section path.

## Tool 2: `lookup_csb_recommendations`

**Purpose:** query the structured local CSB recommendation catalog for one historical incident.

Input model: `LookupCSBRecommendationsInput`.

| Field | Type | Constraint |
|---|---|---|
| `incident_id` | string | 1–128 characters; must exist in the incident catalog |
| `query_text` | string | 1–5,000 characters |
| `top_k` | integer | 1–5; default 3 |

The result includes the incident ID, mapping/catalog status and up to five recommendation records. A record contains its official ID, text (maximum 900 characters), status and `status_as_of`, recipient metadata, issue date, score and workbook provenance. The current workbook snapshot is 2026-09-16.

## Typed errors and limits

Tool failures are returned as `ToolResult` envelopes containing a typed `ToolError`; successful results contain `data` and no `error`, while failed results contain `error` and no `data`.

Tool-level error codes include:

- `INVALID_INPUT`;
- `INDEX_UNAVAILABLE`;
- `INCIDENT_NOT_FOUND`;
- `DEPENDENCY_UNAVAILABLE`;
- `RETRIEVAL_FAILED`;
- `RECOMMENDATION_LOOKUP_FAILED`;
- `OUTPUT_LIMIT_EXCEEDED`;
- `INTERNAL_ERROR`;
- `SECURITY_VIOLATION` (used by the agent's security boundary).

The main bounds are: query 5,000 characters; retrieval `top_k` 10; chunk cutoff 600; two evidence chunks per incident at 500 characters each; five recommendation records at 900 characters each; serialized tool output 30,000 characters; final agent prompt 40,000 characters. Errors include a code, message, retryable flag and bounded details.

## Agent sequence

`IndustrialIncidentAnalystAgent.run()` performs a fixed sequence:

1. Validate the incident description and call `search_similar_incidents` once.
2. Verify the search tool's exclusion flag and reject returned excluded incident IDs or evidence document IDs.
3. Call `lookup_csb_recommendations` once for each returned historical incident.
4. Reject recommendations whose IDs belong to the held-out source case or whose returned incident ID does not match the requested incident.
5. Assemble bounded context and make one generation-model call.
6. Validate the answer schema, retrieved incident titles, recommendation IDs, citations and output limits.
7. Add the recommendation snapshot-date limitation when an answer contains historical recommendations.

The agent's post-retrieval verifier checks excluded incident IDs and evidence document IDs. The retriever itself applies the investigation-ID filter before ranking; the agent's output does not currently carry investigation IDs for a second independent investigation-ID check. This is a possible defence-in-depth improvement.

There is no open-ended tool loop. Both tools are read-only. Any plant action, work-order change, recommendation acceptance or external communication is outside the agent's scope and requires a separate process and approval.

## Run

```bash
uv run python scripts/run_agent.py --retriever hybrid --limit 2
uv run python scripts/run_agent.py --retriever hybrid --resume
```

Other strategies are `bm25` and `dense`; Hybrid uses the cross-encoder unless `--no-rerank` is passed. The CLI processes query seeds. For an ad-hoc incident description, call `IndustrialIncidentAnalystAgent.run()` from Python as shown in the root README.

## Contract tests

```bash
uv run pytest -q tests/test_tool_contracts.py tests/test_agent_orchestrator.py tests/test_security.py
```

The tests use fake index, retrieval and LLM dependencies. They cover input validation, source-exclusion forwarding, structured recommendation metadata, typed not-found errors, selected security checks and the fixed tool-call sequence; they do not require live Qdrant, Ollama or reranker services.
