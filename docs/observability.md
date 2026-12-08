# Tracing, cost and latency

Requirement: **every model call is traced; cost and latency are reported.**

`scripts/retrieval/tracing.py` implements this with no extra dependencies. Every
model client wraps its HTTP request in `ModelTracer.model_call`, so each request
produces one `ModelCallRecord` carrying a measured wall-clock latency, the token
usage reported by the provider, and the cost derived from `configs/pricing.yaml`.

## What is traced

| Call site | Operation | Endpoint | Token usage |
|---|---|---|---|
| `LLMClient.chat_json` (`llm.py`) | `chat` | `POST /v1/chat/completions` | `usage.prompt_tokens`, `completion_tokens`, `prompt_tokens_details.cached_tokens` |
| `JudgeClient.chat_json` (inherits `LLMClient`) | `chat` | `POST /v1/chat/completions` | same |
| `Embedder.embed` (`embeddings.py`) | `embeddings` | `POST :11434/v1/embeddings` | `usage.prompt_tokens` for the batch |
| `RerankerClient.rerank` (`reranker.py`) | `rerank` | `POST :7997/rerank` | `usage.prompt_tokens` (query + all documents) |

All four figures come from the provider, so no token count is estimated. When a
server returns no `usage`, the record is marked `"source": "unavailable"` and the
counts stay zero rather than being guessed; `calls_without_usage` in the summary
counts those cases.

`JudgeClient` inherits `chat_json`, so the judge is traced without extra wiring —
and it is the only paid model in this project.

Qdrant lookups are vector-store queries, not model calls, and are not traced.

## Where traces go

| Script | Trace file | Summary |
|---|---|---|
| `scripts/run_agent.py` | `runs/traces/{retriever}_agent_traces.jsonl` | `runs/traces/{retriever}_agent_tracing_summary.json` |
| `scripts/run_answers.py` | `runs/traces/{retriever}_answers_traces.jsonl` | `runs/traces/{retriever}_answers_tracing_summary.json` |
| `scripts/run_retrieval.py` | `runs/traces/{retriever}_retrieval_traces.jsonl` | `runs/traces/{retriever}_retrieval_tracing_summary.json` |
| `scripts/embed_chunks.py` | `runs/traces/embed_chunks_traces.jsonl` | `runs/traces/embed_chunks_tracing_summary.json` |
| `scripts/evaluate_answers_llm_judge.py` | `<output-dir>/llm_judge_traces.jsonl` | `<output-dir>/llm_judge_traces_summary.json` |

`run_agent.py` uses the `{retriever}_adhoc_*` names instead of `{retriever}_*` when it
is given a single `--query-text`, so an ad-hoc question never truncates the batch
trace file.

Each trace row is written and flushed immediately, so a crashed run keeps the
calls it already made. `--resume` appends instead of truncating. A trace file is
one JSON object per line:

```json
{
  "trace_id": "hybrid/Q001/incident_relevance",
  "span_id": "3e71807e3aef43f89fa79e9e4a7ccef8",
  "parent_id": null,
  "operation": "chat",
  "model": "openai/gpt-oss-120b",
  "base_url": "https://BASE_URL",
  "started_at_utc": "2026-12-07T14:49:55.729311+00:00",
  "finished_at_utc": "2026-12-07T14:50:03.998526+00:00",
  "latency_ms": 8268.78,
  "status": "ok",
  "attempt": 1,
  "error_type": null,
  "error_message": null,
  "tokens": {
    "prompt_tokens": 3257,
    "completion_tokens": 1645,
    "cached_tokens": 48,
    "total_tokens": 4902,
    "source": "provider"
  },
  "input_items": 2,
  "input_chars": 16066,
  "pricing_known": true,
  "cost": 0.0385141,
  "currency": "RUB",
  "details": {"max_tokens": 8000, "temperature": 0.0, "response_model": "openai/gpt-oss-120b"}
}
```

`trace_id` groups the calls of one unit of work: the query ID for the answer
scripts (`Q001`), `{retriever}/{query_id}/{metric}` for the judge, `batch-N` for
embedding batches. Calls outside any scope share the tracer's `run_id`.

## Cost

Prices live in `configs/pricing.yaml` (per 1M tokens, in `currency`):

| Model | Input | Output | Cached read | Used by |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | 2.85 | 17.77 | 2.85 | LLM-as-a-judge (**paid**) |
| `qwen3.8-27b` | 0.0 | 0.0 | 0.0 | answer generation (free for this project) |
| `bge-m3` | 0.0 | 0.0 | 0.0 | embedder (local Ollama) |
| `BAAI/bge-reranker-v2-m3` | 0.0 | 0.0 | 0.0 | reranker (local service) |

The formula (`ModelPricing.cost`) is:

```text
billable_input = max(prompt_tokens - cached_tokens, 0)
cost = billable_input    / 1e6 * input_per_1m
     + cached_tokens     / 1e6 * cached_input_per_1m
     + completion_tokens / 1e6 * output_per_1m
```

A model missing from the table is billed at the `default` block (0.0) **and**
flagged `"pricing_known": false`, and its name is listed in
`unknown_pricing_models`, so a forgotten price is visible instead of silently
free. Model names resolve case-insensitively and fall back to the base name
before a `:tag` suffix, because Ollama reports `bge-m3:latest` for `bge-m3`.

## Reporting

Every instrumented script prints a per-unit line and an aggregate block:

```text
Q001: 5 incidents, abstained=False | latency=13524ms tokens=4477/1154 cost=0.000000 RUB calls=3
```

and adds a `"tracing"` block to its JSON summary:

```text
calls, failed_calls, calls_without_usage
latency_ms: {total, mean, p50, p95, max}
tokens:     {prompt, completion, cached, total}
cost, currency, all_pricing_known, unknown_pricing_models
by_operation: {chat, embeddings, rerank -> the same block}
by_model:     {model -> the same block}
```

`evaluate_answers_llm_judge.py` additionally reports `tracing_by_retriever`, so the
judge spend can be attributed per retrieval strategy.

## Reading a run

```powershell
# Per-call view: one line per model call
Get-Content runs/traces/hybrid_agent_traces.jsonl |
  ForEach-Object {
    $r = $_ | ConvertFrom-Json
    "{0,-10} {1,-24} {2,9:N0}ms  {3,6}/{4,-5}  {5} {6}" -f `
      $r.operation, $r.model, $r.latency_ms,
      $r.tokens.prompt_tokens, $r.tokens.completion_tokens, $r.cost, $r.currency
  }
```

```bash
# Aggregate view
cat runs/traces/hybrid_agent_tracing_summary.json
```

## Limitations

- **Cold starts dominate the first call.** The first embedding or rerank request
  after a service restart includes model loading. Latency is measured end-to-end, so the first span is a
  cold-start number, not steady-state inference time.
- **Retries are separate spans.** A retried request appears as several records
  with `attempt` 1, 2, … instead of one inflated latency, so a retry is visible
  rather than averaged away. Failed attempts carry `status: "error"` and the
  error type/message.
- **The judge cost is per call, not per answer.** One judged answer costs three
  judge calls (one per metric) when all metrics are enabled.
- **`--resume` summaries cover the resumed work only.** Earlier rows are still in
  the trace file but are not re-read into the in-memory summary.
- **Reranker tokens are input-only.** A cross-encoder produces scores, not tokens,
  so `completion_tokens` is always 0 there.
- **Costs are estimates from a static price table**, not provider billing
  records. Update `configs/pricing.yaml` when prices change.

