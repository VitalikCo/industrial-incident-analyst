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

Model endpoints are configured through `configs/llm.yaml` and environment variables:

- Generation: `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`.
- Judge: `JUDGE_BASE_URL`, `JUDGE_MODEL`, `JUDGE_API_KEY`.
- Embeddings: Ollama-compatible `OLLAMA_BASE_URL`, `OLLAMA_MODEL` (default model `bge-m3`).
- Vector store: Qdrant at `QDRANT_URL` (default `http://localhost:6333`), collection `csb_chunks`.
- Reranker: local Cohere-compatible `POST /rerank` endpoint (default `http://localhost:7997`), model `BAAI/bge-reranker-v2-m3`.

The repository contains the reranker client and its endpoint contract, but not the server implementation. A compatible reranker service must be running before the default Hybrid configuration can be executed. The generation and judge model IDs must be set explicitly in the environment/configuration; the saved answer/judge summaries do not identify the exact model versions used for those runs.

## 10. Setup and commands

### Requirements

- Python 3.11–3.13
- [`uv`](https://docs.astral.sh/uv/)
- Qdrant for dense retrieval
- Ollama or another OpenAI-compatible embedding endpoint serving `bge-m3`
- A local reranker service for reranked Hybrid retrieval
- An OpenAI-compatible generation endpoint
- An independent judge endpoint for answer-level evaluation

### Install dependencies and run tests

```bash
uv sync
uv run pytest -q
uv run ruff check scripts tests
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