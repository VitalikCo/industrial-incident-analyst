# Industrial Incident Analyst

An evidence-grounded decision-support system for finding similar historical industrial incidents investigated by the **U.S. Chemical Safety and Hazard Investigation Board (CSB)** and retrieving the recommendations associated with those incidents.

## 1. Task and intended use

**User:** an industrial process-safety engineer or EHS specialist reviewing a newly reported incident.

**Decision supported:** which historical CSB investigations should be examined first, and which recommendations from those historical investigations may be relevant to the new scenario?

**Input:** a free-text description of a new industrial incident.

**Output:** ranked historical incidents, a short evidence-based explanation of each match, related CSB recommendation IDs and topics, source citations, limitations, and an abstention flag.

The system is read-only. It does not control plant equipment, change work orders, approve safety actions, or replace a qualified engineer's investigation and judgment.

## 2. Data sources and corpus snapshot

The project uses public CSB investigation reports and the CSB recommendation register:

- [CSB completed investigations](https://www.csb.gov/investigations/completed-investigations/)
- [CSB recommendations and status statistics](https://www.csb.gov/recommendations/statistics/)

The repository contains a frozen local snapshot of source files and derived catalogs. Counts below are taken from the committed catalog and parsing summaries.

| Data component | Snapshot count |
|---|---:|
| CSB investigation detail records in the manifest | 133 |
| Document catalog records | 137 |
| Investigation catalog records | 85 |
| Incident catalog records | 77 |
| Recommendation catalog records | 1,061 |
| Local source/text files registered in the catalog | 107 |
| Documents selected for parsing | 79 |
| Pages parsed | 6,787 |
| Retrieval-eligible text/table chunks | 11,266 |
| Table chunks | 612 |

The recommendation workbook snapshot is dated **2026-09-16**. Recommendation status is time-dependent and must always be interpreted with this snapshot date.

## 3. Document processing

`scripts/parse_csb_documents.py` creates a page-, section-, and chunk-level store from the selected English documents.

- PyMuPDF is used for PDF text extraction and table detection.
- An optional Tesseract fallback is available for pages with very little extractable text.
- Page records preserve document ID, printed page number, extracted text, and section path.
- Child retrieval chunks retain page and section metadata and link to their section-parent chunk.
- Original CSB PDFs remain the citation sources; a selected OCR derivative may be used as the text source where configured.

The committed parsing summary reports 79 parsed documents, 6,787 pages, 152 empty pages, 321 low-text pages, 613 detected tables, 7,865 detected headings, and no document-level parsing failures. The quality report marks 55 documents as `parsed` and 24 as `review_needed`; these quality flags should be considered when interpreting the affected source pages. The corpus does not have page-level ground-truth transcriptions, so these diagnostics are not CER/WER accuracy measurements.

The chunk store is in `data/processed/chunk_store/`:

- `documents.jsonl`
- `pages.jsonl`
- `sections.jsonl`
- `chunks.jsonl`
- `parse_quality.json` and CSV diagnostics

See [docs/document-parsing.md](docs/document-parsing.md).

## 4. Retrieval and answer architecture

The retrieval implementations share the same incident catalog, chunk store, query set, and whole-investigation source-case exclusion logic.

| Configuration | Retrieval method | Role |
|---|---|---|
| Baseline – BM25-RAG | BM25Okapi lexical retrieval | Keyword baseline |
| V1 – Dense-RAG | BGE-M3 embeddings and Qdrant cosine search | Semantic retrieval |
| V2 – Hybrid-RAG | BM25 + dense chunk rankings fused with RRF, followed by cross-encoder reranking by default | Combined retrieval system |

The hybrid retriever uses RRF with `k=60`. Its default code path reranks the top `2 * top_k` incident candidates with `BAAI/bge-reranker-v2-m3`. Passing `--no-rerank` disables the cross-encoder and returns the RRF ranking; this is the reranking ablation.

For each retrieved incident, the generation prompt receives bounded evidence excerpts with document, page, and section information, plus candidate recommendations from the structured recommendation catalog. The answer is validated against the Pydantic response schema. The Tools + Agent path adds stricter allowlist, source-exclusion, citation, and output-boundary checks.

### Runtime answer schema

The answer schema is:

```json
{
  "similar_incidents": [
    {
      "incident": "Exact CSB incident title",
      "match_reason": "Evidence-grounded explanation of similarity",
      "related_recommendations": [
        {"id": "CSB recommendation ID", "topic": "Short topic label"}
      ],
      "evidence_sources": ["CSB document/page/section citation"]
    }
  ],
  "limitations": [],
  "abstained": false
}
```

Every returned recommendation is linked to the corresponding historical incident in the tool context. Recommendation status claims are dated to the 2026-09-16 workbook snapshot.

## 5. Golden set and annotation

The frozen evaluation set contains:

- **55 approved query scenarios** derived from 55 distinct source investigations;
- **969 pooled query–incident relevance judgments**;
- **839 positive pairs** (grade 1 or 2), covering 73 historical incidents;
- **130 grade-0 judgments**;
- 55 source-grounded reference-answer records covering all 839 positive query–incident pairs.

The candidate pool is the blinded union of incident-level top-10 results from BM25, Dense, and Hybrid. After deduplication, each query has 15–21 pooled candidates. This is a judged pool, not an exhaustive census of every potentially relevant CSB investigation. Recall@5 is therefore measured against the judged pooled relevant set, not against every incident in the full CSB archive.

Two annotators contributed to the reliability check:

| Annotation | Pairs |
|---|---:|
| Annotator A (primary qrels) | 969 |
| Annotator B (independent sample, 5 per query) | 275 |
| Double-labelled pairs | 275 |
| Raw agreement | 96.0% |
| Linear weighted Cohen's kappa | 0.851 |
| Quadratic weighted Cohen's kappa | 0.833 |
| Disagreements | 11 |

The imported relevance judgments are based on Annotator A's full set; Annotator B's 275-pair sample is the reliability check.

`data/golden/reference_answers.jsonl` contains historical cause/mechanism excerpts and linked recommendations for all 839 positive pairs. The reference-answer QA report records 839/839 pairs covered, zero extra pairs, zero source-case leakage, and no structural/source-integrity errors. It distinguishes documented causes, root causes/contributing factors, probable causes, physical incident mechanisms, and cases where the cause could not be determined.

See [docs/golden-set-labeling-guide.md](docs/golden-set-labeling-guide.md) and [docs/golden-set-workflow.md](docs/golden-set-workflow.md).

## 6. Retrieval evaluation results

Retrieval metrics were computed on the same 55 queries and 969 human relevance judgments. The primary metric is graded `nDCG@5`; secondary metrics include `Recall@5`, `Precision@5`, `HitRate@5`, and `MRR@5`.

| System | nDCG@5 | Recall@5 | Precision@5 | MRR@5 |
|---|---:|---:|---:|---:|
| BM25 baseline | 0.750 | 0.264 | 0.804 | 0.909 |
| Dense V1 | 0.860 | 0.303 | 0.916 | 0.964 |
| Hybrid V2 | 0.880 | 0.310 | 0.938 | 1.000 |

The evaluation uses 2,000 paired bootstrap samples for 95% confidence intervals. The mean nDCG@5 difference was +0.110 for Dense over BM25 (95% CI: +0.071 to +0.149) and +0.130 for Hybrid over BM25 (95% CI: +0.087 to +0.176). The Hybrid–Dense difference was +0.020 (95% CI: −0.019 to +0.057), which includes zero; the observed Hybrid advantage over Dense is therefore not conclusive at this interval.

Results are stored in `runs/evaluation/retrieval_metrics_summary.json` and `runs/evaluation/retrieval_metrics_per_query.csv`.

## 7. Answer-level evaluation

`scripts/evaluate_answers_llm_judge.py` evaluates generated answers on three dimensions:

1. `incident_relevance` – relevance of each returned historical incident;
2. `recommendation_transferability` – whether each selected recommendation is relevant to the new incident;
3. `evidence_grounding` – whether claims in `match_reason` are supported by cited page text.

### Plain AnswerPipeline results

The root summary `runs/evaluation/llm_judge_summary.json` was generated from the plain AnswerPipeline answer files. Values below are pooled over returned items across the 55 queries.

| Metric | BM25 | Dense | Hybrid |
|---|---:|---:|---:|
| Incident relevance (mean, 0–2) | 1.458 | 1.429 | 1.427 |
| Recommendation transferability (mean, 0–2) | 1.358 | 1.318 | 1.361 |
| Evidence grounding (mean, 0–2) | 1.513 | 1.552 | 1.627 |
| Unsupported claim rate | 10.86% | 10.71% | 7.92% |
| Topic-faithful recommendation labels | 99.58% | 99.77% | 99.78% |

### Tools + Agent results

The separate summary `runs/evaluation/agent/llm_judge_summary.json` was generated from the Agent answer files. Values below are pooled over returned items across the same 55 queries.

| Metric | BM25 | Dense | Hybrid |
|---|---:|---:|---:|
| Incident relevance (mean, 0–2) | 1.538 | 1.479 | 1.549 |
| Recommendation transferability (mean, 0–2) | 1.326 | 1.265 | 1.324 |
| Evidence grounding (mean, 0–2) | 1.590 | 1.577 | 1.566 |
| Unsupported claim rate | 9.28% | 6.54% | 8.92% |
| Topic-faithful recommendation labels | 99.68% | 99.67% | 100.00% |

## 8. Tools, agent, and safety

The low-autonomy agent uses two read-only tools:

1. `search_similar_incidents` – BM25, dense, or hybrid retrieval; returns incident IDs, ranks, scores, and bounded page-level evidence.
2. `lookup_csb_recommendations` – retrieves recommendation records for a historical incident from the structured local catalog, including ID, text, recipient/status metadata, and snapshot date.

Tool contracts use Pydantic validation, typed error codes, input limits, result limits, and a maximum serialized output size. The agent executes a fixed sequence: incident search, recommendation lookup for each result, then one answer-generation call. It does not perform operational actions or use an open-ended autonomous loop.

The security test set contains 11 adversarial cases and two benign controls. The deterministic guardrail replay reports 2/11 cases blocked by the baseline checks and 11/11 mitigated by the implemented checks; both benign controls were preserved. This is a deterministic application-guardrail test, not a live LLM penetration test.

The agent treats user input and retrieved report/recommendation text as untrusted data, fails closed on source-case leakage, validates that every citation resolves to a document page (or page range) returned by the search tool or an exact recommendation ID, and enforces bounded JSON output. See [docs/safety-and-security.md](docs/safety-and-security.md).

Run `uv run python scripts/evaluate_security.py` for the deterministic adversarial test set.

## 9. Models and external services

Model endpoints are configured through `configs/llm.yaml`, `configs/embeddings.yaml`, `configs/reranker.yaml`, and environment variables:

- Generation: `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`.
- Judge: `JUDGE_BASE_URL`, `JUDGE_MODEL`, `JUDGE_API_KEY`.
- Embeddings: Ollama-compatible `OLLAMA_BASE_URL`, `OLLAMA_MODEL` (default model `bge-m3`).
- Vector store: Qdrant at `QDRANT_URL` (default `http://localhost:6333`), collection `csb_chunks`.
- Reranker: local Cohere-compatible `POST /rerank` endpoint, configured by `RERANKER_BASE_URL` (default `http://localhost:7997`) and `RERANKER_MODEL` (default `BAAI/bge-reranker-v2-m3`).

The repository contains the reranker client and its endpoint contract, but not the server implementation. A compatible reranker service must be running before the default Hybrid configuration can be executed. The generation and judge model IDs must be set explicitly in the environment/configuration; the saved answer/judge summaries do not identify the exact model versions used for those runs.

### External services

Three local services back the vector-based stages. Only the offline test suite and BM25 retrieval run without them.

| Stage | Qdrant `:6333` | Ollama `:11434` | Reranker `:7997` | LLM endpoint |
|---|:--:|:--:|:--:|:--:|
| `uv run pytest -q` | – | – | – | – |
| `run_retrieval.py --retriever bm25` | – | – | – | – |
| `run_answers.py` / `run_agent.py --retriever bm25` | – | – | – | required |
| `run_retrieval.py --retriever dense` | required | required | – | – |
| `run_answers.py` / `run_agent.py --retriever dense` | required | required | – | required |
| `--retriever hybrid` (the default for `run_agent.py`) | required | required | required | required |
| `evaluate_answers_llm_judge.py` | – | – | – | required (`JUDGE_*`, **paid**) |

### Qdrant (vector store)

```bash
docker run --rm -p 6333:6333 -p 6334:6334 \
  -v "${PWD}/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant

curl http://localhost:6333/collections      # -> {"result":{"collections":[]}}
```

The `csb_chunks` collection is **not** versioned in Git. Create it with `scripts/embed_chunks.py` (see [Build the dense index](#build-the-dense-index)) before running dense or hybrid retrieval.

### Ollama (embeddings)

```bash
ollama serve
ollama pull bge-m3

curl http://localhost:11434/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model": "bge-m3", "input": "smoke test"}'
```

`bge-m3` returns 1,024-dimension vectors, which must match `vector_size` in `configs/embeddings.yaml`. The embedder also accepts `LLM_BASE_URL` as a fallback endpoint, so one Ollama instance can serve both the embedder and the answer pipeline.

### Reranker (Infinity)

The cross-encoder `BAAI/bge-reranker-v2-m3` is served by [Infinity](https://github.com/michaelfeil/infinity), which exposes the Cohere-compatible `/rerank` endpoint that the hybrid retriever calls:

```bash
docker run --gpus all \
  -v $PWD/data:/app/.cache \
  -e HF_TOKEN=$HF_TOKEN \
  -p "7997":"7997" \
  michaelf34/infinity:0.0.68 \
  v2 --model-id BAAI/bge-reranker-v2-m3 \
     --revision "main" \
     --dtype float16 \
     --batch-size 32 \
     --engine torch \
     --port 7997
```

Verify it before running hybrid retrieval:

```bash
curl http://localhost:7997/rerank \
  -H "Content-Type: application/json" \
  -d '{"model": "BAAI/bge-reranker-v2-m3", "query": "pressure vessel rupture", "documents": ["a relief valve failed", "a truck overturned"]}'
```

- The first request after start can take minutes while the model loads; `timeout_seconds: 600` in `configs/reranker.yaml` exists to absorb that cold start.
- On a CPU-only host, drop `--gpus all` and use `--dtype float32`.
- To run hybrid retrieval without the service, pass `--no-rerank` (RRF-only ablation). See [docs/reranker.md](docs/reranker.md).

### LLM endpoints

Answer generation and the LLM judge each need an OpenAI-compatible chat-completions endpoint. The `llm` and `llm_as_a_judge` blocks in `configs/llm.yaml` ship **empty on purpose**, so both endpoints must be supplied through `LLM_*` / `JUDGE_*` environment variables (or the matching CLI flags). The judge is the only paid model in this project.

## 10. Setup and commands

### Requirements

- Python 3.11–3.13
- [`uv`](https://docs.astral.sh/uv/)
- Internet access for initial data collection and for pulling the models
- Docker (for Qdrant and the reranker), or the same services reachable elsewhere
- Qdrant for dense retrieval
- A local reranker service for reranked Hybrid retrieval
- An independent judge endpoint for answer-level evaluation
- [Ollama](https://ollama.com) with the `bge-m3` embedding model pulled (~1.2 GB)
- An OpenAI-compatible chat-completions endpoint for answer generation and the LLM judge
- ~500 MB for the committed corpus and chunk store, plus room for the Qdrant index and the model weights (`bge-m3` ≈ 1.2 GB, `bge-reranker-v2-m3` ≈ 1.1 GB)
- Optional: an NVIDIA GPU for the reranker. Without one, drop `--gpus all` and use `--dtype float32` (slower, still works)

### Install dependencies and run tests

```bash
uv sync
uv run pytest -q
uv run ruff check scripts tests
```


### Configuration

Every client resolves its endpoint as **CLI flag > environment variable > `configs/*.yaml`**.

| Variable | Used by | Default / config file |
|---|---|---|
| `QDRANT_URL` | dense and hybrid retrieval, `embed_chunks.py` | `http://localhost:6333` (`configs/embeddings.yaml`) |
| `OLLAMA_BASE_URL` | embedder | `http://localhost:11434/v1` (`configs/embeddings.yaml`) |
| `OLLAMA_MODEL` | embedder | `bge-m3` |
| `OLLAMA_API_KEY` | embedder | unused for local Ollama |
| `RERANKER_BASE_URL` | hybrid retrieval, agent | `http://localhost:7997` (`configs/reranker.yaml`) |
| `RERANKER_MODEL` | reranker | `BAAI/bge-reranker-v2-m3` |
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY` | answer pipeline, agent | `llm` block of `configs/llm.yaml` (empty) |
| `JUDGE_BASE_URL` / `JUDGE_MODEL` / `JUDGE_API_KEY` | `evaluate_answers_llm_judge.py` | `llm_as_a_judge` block of `configs/llm.yaml` (empty) |

`.env.example` lists every variable with its local default. Copy it to `.env` and the command-line scripts load it automatically (`scripts/retrieval/env.py`, no extra dependency):

```bash
cp .env.example .env      # then edit the values
```

Precedence, highest first: **CLI flag → exported shell variable → `.env` → `configs/*.yaml`**. A variable already exported in your shell is never overwritten by the file, and `.env` is optional — without it everything falls back to `configs/*.yaml`. `.env` is already in `.gitignore`; never commit real credentials.

### Running without API keys

Only answer generation and the LLM judge need a model endpoint, and only the judge is paid. Everything else runs with no keys at all:

| Works with no keys | Needs a model endpoint |
|---|---|
| `uv run pytest -q` | `run_answers.py` |
| `run_retrieval.py --retriever bm25` | `run_agent.py` (all retrievers) |
| `run_retrieval.py --retriever dense` (Ollama + Qdrant only) | `evaluate_answers_llm_judge.py` (**paid**) |
| `run_retrieval.py --retriever hybrid` (Ollama + Qdrant + reranker) | |
| `evaluate_security.py`, `evaluate_retrieval.py` | |

For the answer pipeline without an API key, point `LLM_*` at the local Ollama instance that already serves the embedder — this is what `.env.example` does by default:

```bash
ollama pull llama3.1:8b
# .env: LLM_BASE_URL=http://localhost:11434/v1, LLM_MODEL=llama3.1:8b, LLM_API_KEY=not-needed
```

Leave `JUDGE_*` empty until you have a paid judge endpoint; only `evaluate_answers_llm_judge.py` reads it.

#### Shell examples

The commands in this README assume a POSIX shell (bash/zsh). In PowerShell, set the same variables with `$env:`:

```powershell
$env:QDRANT_URL = "http://localhost:6333"
$env:OLLAMA_BASE_URL = "http://localhost:11434/v1"
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "llama3.1:8b"
```

### Validate and rebuild the local corpus

The repository includes source PDFs, the recommendations workbook, and derived data. Re-collect the source snapshot only when refreshing the corpus:

```bash
uv run python scripts/collect_csb.py --max-pages 30 --max-reports 200 --resume
uv run python scripts/validate_csb_dataset.py
uv run python scripts/audit_pdf_contents.py
uv run python scripts/build_document_catalog.py
uv run python scripts/parse_csb_documents.py
uv run python scripts/validate_chunk_store.py
uv run python scripts/validate_golden_set.py --require-approved-queries --require-judgments
uv run python scripts/validate_reference_answers.py
```

### Build the dense index

Start Qdrant and Ollama (or equivalent services), then configure the endpoints. For example, start a local Qdrant container and pull the embedding model:

```bash
docker run -d --name csb-qdrant -p 6333:6333 -p 6334:6334 -v "$(pwd)/.qdrant_storage:/qdrant/storage" qdrant/qdrant
ollama pull bge-m3
export OLLAMA_BASE_URL=http://localhost:11434/v1
export OLLAMA_MODEL=bge-m3
export QDRANT_URL=http://localhost:6333
uv run python scripts/embed_chunks.py --resume
```

### Run the three retrieval configurations and compare them

Run each retriever over the same frozen query set, then evaluate all three in one comparison command:

```bash
uv run python scripts/run_retrieval.py --retriever bm25
uv run python scripts/run_retrieval.py --retriever dense
uv run python scripts/run_retrieval.py --retriever hybrid
uv run python scripts/evaluate_retrieval.py
```

Use `--no-rerank` on the Hybrid command for the RRF-only ablation.

### Tracing, cost and latency

Every model call – answer generation, the LLM judge, the embedder and the reranker – is traced. Each call writes one row to `runs/traces/` with a measured latency, the token usage reported by the provider, and its cost in RUB from `configs/pricing.yaml`; the same numbers are printed per query and aggregated in each script's JSON summary.

Only the judge (`openai/gpt-oss-120b`) is paid, so the answer pipeline reports `cost=0.000000 RUB` while the judge run reports the real spend. See [docs/observability.md](docs/observability.md).

### Generate and evaluate answers

Set `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY`, then run each answer configuration:

```bash
uv run python scripts/run_answers.py --retriever bm25
uv run python scripts/run_answers.py --retriever dense
uv run python scripts/run_answers.py --retriever hybrid
```

Set the independent judge endpoint through `JUDGE_BASE_URL`, `JUDGE_MODEL`, and `JUDGE_API_KEY`, then run:

```bash
# Plain AnswerPipeline answers -> runs/evaluation/
uv run python scripts/evaluate_answers_llm_judge.py \
  --agent no --output-dir runs/evaluation --workers 8

# Tools + Agent answers -> runs/evaluation/agent/
uv run python scripts/evaluate_answers_llm_judge.py \
  --agent yes --output-dir runs/evaluation/agent --workers 8
```

Always pass `--agent` and `--output-dir` explicitly so Agent and plain AnswerPipeline runs do not overwrite or mix their score and trace files.

### Run the Tools + Agent path

The deterministic Tools + Agent orchestrator runs over the golden query seeds:

```bash
uv run python scripts/run_agent.py --retriever hybrid --limit 2
uv run python scripts/run_agent.py --retriever hybrid --resume
```

To ask a single ad-hoc question without a seed file, pass the text directly with `--query-text` (`--query-id` is optional and defaults to `adhoc`):

```bash
uv run python scripts/run_agent.py --retriever dense \
  --query-text "During restart of a process unit, pressure rose in a residue-treatment vessel and it ruptured."
```

`--query-text` and `--queries` are mutually exclusive. An ad-hoc run writes `runs/answers/{retriever}_adhoc_agent_answers.jsonl`, `runs/answers/{retriever}_adhoc_agent_failures.jsonl` and `runs/traces/{retriever}_adhoc_agent_traces.jsonl`, so it never overwrites the batch outputs, and it prints the full answer JSON to stdout. See [docs/tools-and-agents.md](docs/tools-and-agents.md).

`run_agent.py` processes the approved golden queries. To call the agent with an ad-hoc incident description from Python:

```python
from agents.incident_analyst import IndustrialIncidentAnalystAgent

agent = IndustrialIncidentAnalystAgent()
answer = agent.run(
    {
        "query_id": "demo-001",
        "query_text": (
            "A process vessel released a flammable liquid during restart, "
            "forming a vapor cloud that ignited."
        ),
    },
    strategy="hybrid",
    top_k=5,
)
print(answer)
```

### Run the security evaluation

```bash
uv run python scripts/evaluate_security.py
uv run pytest -q tests/test_security.py tests/test_tool_contracts.py tests/test_agent_orchestrator.py
```

### Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `qdrant_client.http.exceptions.ResponseHandlingException` (connection refused) on a dense or hybrid run | Qdrant is not reachable at `QDRANT_URL` | start Qdrant, or set `QDRANT_URL` to the running instance |
| `ValueError: Embedding endpoint is not configured.` | neither `OLLAMA_BASE_URL` nor `LLM_BASE_URL` is set, and `configs/embeddings.yaml` has no `base_url` | start Ollama and `ollama pull bge-m3`, then set the variable |
| `ValueError: LLM endpoint is not configured.` | the `llm` block of `configs/llm.yaml` is empty (as committed) and no `LLM_*` variable is set, either in `.env` or in the shell | set `LLM_BASE_URL` and `LLM_MODEL`, or point them at local Ollama |
| `RuntimeError: Reranker request failed after 3 attempts` | the service on `:7997` is down or still loading the model | start Infinity, wait for the cold start, or pass `--no-rerank` |
| dense or hybrid returns few or no incidents | the `csb_chunks` collection is empty or only partially embedded | re-run `scripts/embed_chunks.py --resume` and check `points_count` |
| a model call is traced with `"pricing_known": false` | the model name is missing from `configs/pricing.yaml` | add the price, or accept cost 0 for a local model |

## 11. Repository contents

```text
configs/                     Model, embedding, reranker and document settings
 data/raw/                   CSB source PDFs and recommendation workbook
 data/processed/             Manifest, catalogs, page store and chunk store
 data/golden/                Query seeds, relevance labels and reference answers
 scripts/                    Collection, parsing, retrieval, evaluation and agent CLIs
 scripts/retrieval/           Retrievers, LLM clients, tools, schemas and guardrails
 scripts/agents/              Low-autonomy incident analyst agent
 tests/                       Unit and integration tests
 docs/                        Data, parsing, evaluation, retrieval and safety documentation
 runs/                        Saved retrieval, answer, evaluation and security outputs
```

The repository tracks the source data and derived experiment artifacts so that the course project can be inspected without reconstructing the entire corpus. Do not commit `.env` files, API keys, local service credentials, or machine-specific Qdrant storage.

## 12. Team contributions

| Team member | Contribution |
|---|---|
| Vitaly Poberezhsky | Data collection, document parsing, golden set preparation, annotation, reference answers preparation, two tools and agent, safety and security |
| Ilya Popov | Realisation of BM25, dense and hybrid retrieval pipelines, annotation, LLM-as-a-judge, LLMOps |