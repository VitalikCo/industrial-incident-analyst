# Document Parsing and the CSB Chunk Store

## Purpose

The parser converts selected English CSB investigation reports and supplementary incident documents into a reproducible page/section/chunk store for BM25, dense and hybrid retrieval. The original PDF remains the citation source. When a separate OCR-derived PDF is selected in `text_source_path`, that derivative is used for extraction and its path is recorded separately.

The parser preserves catalog provenance: `document_id`, `csb_document_id`, printed `investigation_id`, candidate investigation key, explicit `incident_ids`, candidate `candidate_incident_ids`, recommendation IDs and source-case identity. It does not promote candidate mappings to explicit mappings.

## Parser and chunking policy

### Reader selection

1. `text_source_path` is preferred when it exists; otherwise the original `local_path` is used.
2. PyMuPDF reads text blocks in page reading order and records their PDF-point bounding boxes, font sizes and bold-font hints.
3. `page.find_tables()` extracts detected tables. The closest preceding table caption is retained, and text blocks inside the table area are removed from the paragraph stream to avoid duplication.
4. Repeated short lines in the top/bottom page margins are treated as running headers/footers when they recur on enough pages. Standalone page-number lines are removed.
5. Table-of-contents pages are preserved in `pages.jsonl` and `chunks.jsonl` for provenance, but their chunks are marked `retrieval_eligible=false`.
6. Optional Tesseract fallback can be enabled for pages with fewer than 80 extracted characters. OCR output is used only when it contains more text than the native layer.

### Section detection

The section detector combines known CSB headings, numbered headings, bold/larger typography and short all-caps headings. This is a deterministic heuristic, not a guarantee of perfect semantic structure recovery. The store preserves `detection_basis` so section assignments can be audited. Section-parent chunks are contextual records and are not directly indexed; retrievable text/table chunks point to their section and parent chunk.

### Chunking

- Text paragraphs are combined within the configured character budget and split near paragraph/sentence boundaries when necessary.
- The default maximum text chunk length is 4,200 characters with 450 characters of overlap for oversized paragraphs.
- A detected table remains one `table` chunk with its Markdown representation, extracted rows, caption, page and bounding box. Very large tables may exceed the text chunk limit intentionally because splitting can destroy row/column relationships.
- Each retrieval chunk records `page_start`, `page_end`, `source_pages`, `section_id`, `section_path` and `parent_chunk_id` where available.

## Outputs

The default output directory is `data/processed/chunk_store/`:

| File | Contents |
|---|---|
| `documents.jsonl` | Parsed documents, source paths/checksums, parser version and per-document quality summary |
| `pages.jsonl` | Parsed page text, dimensions, headings, block/table counts, reader and runtime |
| `sections.jsonl` | Detected section hierarchy, page ranges and detection basis |
| `chunks.jsonl` | Retrieval text/table chunks and non-retrieval section-parent/contents chunks |
| `parse_quality.json` | Aggregate parsing summary, document metrics and errors |
| `parse_quality.csv` | Per-document diagnostics |
| `page_quality.csv` | Per-page text length, numeric tokens, tables, headings, empty/low-text status and runtime |

The current chunk store and its quality outputs are committed to this repository as part of the reproducible project snapshot. Rebuild them when source files, catalog mappings or parser settings change; after rebuilding, refresh the dense index before running Dense or Hybrid retrieval.

## Commands

Run from the project root in Ubuntu WSL:

```bash
# Parse the documents currently enabled for English retrieval.
uv run python scripts/parse_csb_documents.py

# Validate generated JSONL files and cross-references before indexing.
uv run python scripts/validate_chunk_store.py

# Smoke-test a small source before parsing the full corpus.
uv run python scripts/parse_csb_documents.py --document-id CSB-6203 --limit-pages 4 --output-dir /tmp/csb-parser-smoke
uv run python scripts/validate_chunk_store.py --store-dir /tmp/csb-parser-smoke
```

Optional OCR fallback (requires the Tesseract system executable and English language data):

```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-eng
tesseract --list-langs
uv run python scripts/parse_csb_documents.py --ocr-fallback tesseract
```

Tesseract is not a Python dependency. The default parser works without it. `--limit-pages` and `--limit-documents` are for smoke tests; omit them when building the full chunk store.

The parser returns a non-zero exit code if a selected retrieval document has a missing text source or fails to parse. The output summary records parsed, skipped and failed documents.

## Parsing quality measurements

The parser streams completed document outputs to staged JSONL/CSV files and holds only the current PDF's parsing objects in memory.

Per-document and per-page diagnostics include:

- source page count and parsed page count;
- pages with text, empty pages and low-text pages;
- text coverage and mean characters per page;
- detected table and section counts;
- mean retrieval-chunk length;
- replacement-character count, OCR pages used and repeated running-line patterns removed;
- parser version and runtime;
- page-level text length, word count, numeric-token count and reader used.

## Reproducibility and retrieval

The parser stores the selected parser name/version and actual parse source path for every page/document. Index only chunks with `retrieval_eligible=true`. Keep original source paths and page metadata for citations. Apply the source-case exclusion bundle from `incident_catalog.jsonl` before retrieval results are passed to the answer model.
