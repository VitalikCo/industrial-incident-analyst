# Industrial Incident Analyst

An evidence-grounded system for finding similar industrial incidents, their documented causes, and the safety recommendations that followed.

## Current milestone: CSB data snapshot

The first milestone collects publicly available data from the U.S. Chemical Safety and Hazard Investigation Board (CSB):

- completed-investigation detail pages;
- final investigation report PDFs and selected supplementary publications;
- the official recommendations spreadsheet as a dated snapshot;
- a JSONL manifest with URLs, dates, locations, incident types, recommendation IDs, local file paths, and SHA-256 checksums.

Sources:

- <https://www.csb.gov/investigations/completed-investigations/>
- <https://www.csb.gov/recommendations/statistics/>

## Requirements

- Python 3.11–3.13
- `uv` (recommended)
- Internet access for initial data collection and for pulling the models
- Docker (for Qdrant and the reranker), or the same services reachable elsewhere
- [Ollama](https://ollama.com) with the `bge-m3` embedding model pulled (~1.2 GB)
- An [OI]-compatible chat-completions endpoint for answer generation and the LLM judge
- ~500 MB for the committed corpus and chunk store, plus room for the Qdrant index and the model weights (`bge-m3` ≈ 1.2 GB, `bge-reranker-v2-m3` ≈ 1.1 GB)
- Optional: an NVIDIA GPU for the reranker. Without one, drop `--gpus all` and use `--dtype float32` (slower, still works)

## External services

Three local services back the vector-based stages. Only the offline test suite and BM25 retrieval run without them.

| Stage | Qdrant `:6333` | Ollama `:11434` | Reranker `:7997` | LLM endpoint |
|---|:--:|:--:|:--:|:--:|
| `uv run pytest -q` | – | – | – | – |
| `run_retrieval.py --retriever bm25` | – | – | – | – |
| `run_answers.py` / `run_agent.py --retriever bm25` | – | – | – | required |
| `run_retrieval.py --retriever dense` | required | required | – | – |
| `run_answers.py` / `run_agent.py --retriever dense` | required | required | – | required |
| `--retriever hybrid` (the default for `run_agent.py`) | required | required | required | answers only |
| `evaluate_answers_llm_judge.py` | – | – | – | required (`JUDGE_*`, **paid**) |

### Qdrant (vector store)

```bash
docker run --rm -p 6333:6333 -p 6334:6334 \
  -v "${PWD}/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant

curl http://localhost:6333/collections      # -> {"result":{"collections":[]}}
```

The `csb_chunks` collection is **not** versioned in Git. Create it with `scripts/embed_chunks.py` (see [End-to-end run order](#end-to-end-run-order)) before running dense or hybrid retrieval.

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

Answer generation and the LLM judge each need an [OI]-compatible chat-completions endpoint. The `llm` and `llm_as_a_judge` blocks in `configs/llm.yaml` ship **empty on purpose**, so both endpoints must be supplied through `LLM_*` / `JUDGE_*` environment variables (or the matching CLI flags). The judge is the only paid model in this project.

## Setup

```bash
uv sync
```

## Configuration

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

### Shell examples

The commands in this README assume a POSIX shell (bash/zsh). In PowerShell, set the same variables with `$env:`:

```powershell
$env:QDRANT_URL = "http://localhost:6333"
$env:OLLAMA_BASE_URL = "http://localhost:11434/v1"
$env:LLM_BASE_URL = "http://localhost:11434/v1"
$env:LLM_MODEL = "llama3.1:8b"
```

## End-to-end run order

From a clean clone, with the services above running:

```bash
# 1. Install
uv sync

# 2. Offline smoke test: no Qdrant, Ollama, reranker or LLM endpoint needed
uv run pytest -q

# 3. Build the vector index (mandatory: the Qdrant collection is not versioned)
uv run python scripts/embed_chunks.py --limit 2      # smoke test
uv run python scripts/embed_chunks.py --resume       # full run
curl http://localhost:6333/collections/csb_chunks    # points_count must match the chunk count

# 4. Retrieval, one strategy at a time
uv run python scripts/run_retrieval.py --retriever bm25
uv run python scripts/run_retrieval.py --retriever dense
uv run python scripts/run_retrieval.py --retriever hybrid

# 5. Answers and the agent (need an LLM endpoint)
uv run python scripts/run_answers.py --retriever hybrid --limit 2
uv run python scripts/run_agent.py --retriever hybrid --limit 2

# 6. Evaluation
uv run python scripts/evaluate_retrieval.py
uv run python scripts/evaluate_answers_llm_judge.py   # paid judge
```

Step 3 is the only stage that must run on every machine: collection, catalog building and parsing are already reflected in the committed data.

## Collect the initial local snapshot

From the project root:

```bash
uv run python scripts/collect_csb.py --max-pages 20 --max-reports 100 --verbose
```

The script stops when no further archive entries are found. It downloads only links explicitly labelled as final reports and records missing/failed PDFs in the manifest.

To collect metadata and the recommendation spreadsheet without downloading report PDFs:

```bash
uv run python scripts/collect_csb.py --no-download-pdfs
```

Outputs:

```text
data/
├── raw/
│   ├── reports/                         # downloaded source report PDFs
│   └── recommendations/
│       ├── csb_recommendations_latest.xlsx
│       └── download_metadata.json
└── processed/
    └── manifest.jsonl
```

## Validate the collection

```bash
uv run pytest -q
```

Inspect `data/processed/collection_summary.json`, `manifest.jsonl`, and the PDF content audit. Documents with poor or missing text are blocked from retrieval until a usable text source exists. The system does **not** require a human to approve every document in the corpus.

## Data handling

The snapshot is committed: `data/raw/reports/` (the source report PDFs), `data/raw/recommendations/` (workbook plus download metadata), `data/processed/` (manifest, catalogs, `pdf_content_audit.*`, the `chunk_store/`), `data/golden/` and `runs/`. A fresh clone therefore already contains the corpus and the chunk store, and only the Qdrant index has to be rebuilt locally.

What this means in practice:

- Re-running `scripts/collect_csb.py`, `scripts/build_document_catalog.py` or `scripts/parse_csb_documents.py` is optional. Do it only when you intend to regenerate the data, and expect large diffs.
- The repository is large (a ~430 MB Git pack). Make sure you have disk space and time to clone it.
- `data/raw/` is currently **not** excluded by `.gitignore` (those rules are commented out), so new downloads are tracked by default. Change `.gitignore` deliberately rather than assuming large files are skipped.
- Keep a separate local backup of the downloaded data before the course checkpoint. Do not commit credentials or `.env` files.

## Automatic document classification and catalog build

Document-level manual review queues have been removed. The builder uses:

- CSB source metadata and the first-page PDF audit for deterministic rule-based classification;
- `data/processed/document_classification_candidates.csv` for the 70 existing source-checked classification candidates;
- `configs/document_overrides.yaml` for a small number of explicit source-specific corrections, aliases, and registered supplemental files;
- the official CSB recommendations workbook and its snapshot metadata.

Machine-generated candidate links remain labelled as candidates. They are **not** added to verified `incident_ids` and are not represented as human-approved. Confidence values such as `high` and `medium-high` are qualitative source-check labels, not calibrated probabilities. The candidate file is data/provenance, not a human annotation sheet.

Rebuild all catalogs after extracting this update into the project that contains your local report PDFs:

```bash
uv run python scripts/build_document_catalog.py
```

The archive includes catalogs already migrated to the automatic-classification schema. Their `file_exists` and `text_source_exists` flags were carried forward from the previous local catalog snapshot (`2026-11-13T00:13:33Z`); they were not rechecked in this uploaded ZIP because it does not contain the complete `data/raw/reports/` directory. Run the builder on your original WSL project to refresh those filesystem checks.

The builder writes:

```text
data/processed/
├── document_catalog.jsonl / document_catalog.csv
├── investigation_catalog.jsonl / investigation_catalog.csv
├── incident_catalog.jsonl / incident_catalog.csv
├── recommendation_catalog.jsonl / recommendation_catalog.csv
└── catalog_build_summary.json
```

**Important:** rebuild the catalogs before running retrieval or evaluation. The catalog outputs included in an archive may predate a change to the builder. The rebuild must run on the machine where `data/raw/reports/` contains the original downloaded PDFs; the source PDFs are not recreated by this code update.

See [docs/automatic-document-classification.md](docs/automatic-document-classification.md), [docs/incident-catalog-design.md](docs/incident-catalog-design.md), and [docs/data-card.md](docs/data-card.md).

## Evaluation and the golden set

The current evaluation bundle contains **55 approved query scenarios**, **969 pooled query–incident judgments**, and **839 positive query–incident pairs** covering **73 distinct historical incidents**. Query texts are anonymized descriptions derived from 55 distinct source investigations. The held-out source investigation is excluded as a complete `incident_id` bundle (documents, appendices/summaries and linked recommendations), not just as one PDF.

The pool is the blinded union of incident-level top-10 results from BM25, Dense and Hybrid. Pool depth is 15–21 incidents per query; it is a practical judged pool, not an exhaustive census of every relevant CSB case. `data/golden/reference_answers.jsonl` now contains the source-grounded historical cause/mechanism excerpts and the incident-linked recommendation records for all 839 positive query–incident pairs. Recommendations are drawn from the frozen incident/recommendation mapping, not selected by one of the retrievers. Recommendation status is tied to the included workbook snapshot dated `2026-09-16`.

The independent annotator check currently covers 275 double-labelled pairs. Raw agreement is 57.1%; linear weighted Cohen's kappa is 0.188 and quadratic weighted kappa is 0.213. This is low agreement, so preserve both annotators' original files and adjudicate disagreements before describing the qrels as fully adjudicated gold labels. Do not overwrite the original labels.

Rebuild the reference-answer records from the frozen CSB page-text snapshot and incident/recommendation catalogs, then validate reference and golden-set coverage:

```bash
uv run python scripts/build_reference_answers.py
uv run python scripts/validate_reference_answers.py
uv run python scripts/validate_golden_set.py --require-approved-queries --require-judgments
```

The validators check structural completeness, that every positive qrel has a matching historical-incident reference, that cause quotes exist on the cited page, and that recommendation IDs and status snapshot dates match the frozen catalog. They do not replace semantic review or annotator adjudication. See [docs/golden-set-workflow.md](docs/golden-set-workflow.md) and [docs/golden-set-labeling-guide.md](docs/golden-set-labeling-guide.md).

### Answer-level evaluation with an LLM judge

`scripts/evaluate_answers_llm_judge.py` scores the BM25, Dense and Hybrid answers against the reference answers on three judge metrics: incident relevance, recommendation transferability and evidence grounding. The judge returns discrete labels only; every mean and rate is computed by the script. Results are written to `runs/evaluation/llm_judge_scores.jsonl` and `runs/evaluation/llm_judge_summary.json`. See [docs/llm-as-a-judge.md](docs/llm-as-a-judge.md).

## Tracing, cost and latency

Every model call — answer generation, the LLM judge, the embedder and the reranker — is traced. Each call writes one row to `runs/traces/` with a measured latency, the token usage reported by the provider, and its cost in RUB from `configs/pricing.yaml`; the same numbers are printed per query and aggregated in each script's JSON summary.

Only the judge (`openai/gpt-oss-120b`) is paid, so the answer pipeline reports `cost=0.000000 RUB` while the judge run reports the real spend. See [docs/observability.md](docs/observability.md).


## Running the agent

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

## Document Parsing and chunk store

The Document Parsing stage creates page-, section- and chunk-level records from the English documents currently enabled for retrieval. It uses PyMuPDF text extraction and table detection by default; an optional Tesseract fallback can OCR pages with a nearly empty text layer.

```bash
# First run a small smoke test against a document with a local text source.
uv run python scripts/parse_csb_documents.py --document-id CSB-6203 --limit-pages 4 --output-dir runs/parser_smoke
uv run python scripts/validate_chunk_store.py --store-dir runs/parser_smoke

# Then parse the complete selected corpus and validate it.
uv run python scripts/parse_csb_documents.py
uv run python scripts/validate_chunk_store.py
```

The full store is written to `data/processed/chunk_store/` (`documents.jsonl`, `pages.jsonl`, `sections.jsonl`, `chunks.jsonl`, `parse_quality.json`, `parse_quality.csv`). The original PDFs remain the citation sources; `text_source_path` is used for extraction when a separate OCR derivative exists. Explicit and candidate incident IDs remain separate in every chunk. Read [docs/document-parsing.md](docs/document-parsing.md) for parser rules, chunking, quality metrics, limitations and the optional OCR setup. The design adapts the structural chunk-store and page-provenance ideas from the lecturers' [Practice 03](https://github.com/Industrial-AI-Research-Lab/course-ml-for-industry-data/tree/main/practice-03-document-parsing).

## Recommendation status snapshots

Recommendation status is time-dependent. Every answer must identify the snapshot date used for a status claim (currently `2026-09-16` in the included workbook metadata), rather than describing the value as indefinitely current.


## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `qdrant_client.http.exceptions.ResponseHandlingException` (connection refused) on a dense or hybrid run | Qdrant is not reachable at `QDRANT_URL` | start Qdrant, or set `QDRANT_URL` to the running instance |
| `ValueError: Embedding endpoint is not configured.` | neither `OLLAMA_BASE_URL` nor `LLM_BASE_URL` is set, and `configs/embeddings.yaml` has no `base_url` | start Ollama and `ollama pull bge-m3`, then set the variable |
| `ValueError: LLM endpoint is not configured.` | the `llm` block of `configs/llm.yaml` is empty (as committed) and no `LLM_*` variable is set, either in `.env` or in the shell | set `LLM_BASE_URL` and `LLM_MODEL`, or point them at local Ollama |
| `RuntimeError: Reranker request failed after 3 attempts` | the service on `:7997` is down or still loading the model | start Infinity, wait for the cold start, or pass `--no-rerank` |
| dense or hybrid returns few or no incidents | the `csb_chunks` collection is empty or only partially embedded | re-run `scripts/embed_chunks.py --resume` and check `points_count` |
| a model call is traced with `"pricing_known": false` | the model name is missing from `configs/pricing.yaml` | add the price, or accept cost 0 for a local model |

## Safety and Security

The agent treats user input and retrieved report/recommendation text as untrusted data, fails closed on source-case leakage, validates that every citation resolves to a document page (or page range) returned by the search tool or an exact recommendation ID, and enforces bounded JSON output. See [docs/safety-and-security.md](docs/safety-and-security.md).
Run `uv run python scripts/evaluate_security.py` for the deterministic adversarial test set.
