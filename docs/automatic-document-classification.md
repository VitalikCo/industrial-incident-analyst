# Document Classification and Catalog Mapping Policy

## Purpose

The catalog combines CSB source metadata, PDF content audits, a source-checked classification candidate table and explicit source-specific overrides. Classification, incident mapping and retrieval eligibility are stored as separate fields.

## Classification inputs

1. `data/processed/manifest.jsonl` – CSB detail-page metadata, source URLs, local paths, collected recommendation IDs and checksums.
2. `data/processed/pdf_content_audit.json` – page counts, first-page previews and extraction warnings.
3. `data/processed/document_classification_candidates.csv` – 70 source-checked classification candidates.
4. `configs/document_overrides.yaml` – explicit source-specific corrections, aliases, OCR text sources and supplemental publications.
5. The official CSB recommendation workbook – recommendation text and status tied to its snapshot date.

## Current candidate table

The 70 candidate records are classified as follows:

| `classification_profile` | Count | Catalog treatment |
|---|---:|---|
| `primary_report` | 53 | Primary incident evidence; retrieval enabled when text and incident mapping are available |
| `supplementary_case_study` | 12 | Searchable supplementary incident evidence |
| `primary_translation` | 2 | Linked for source-case exclusion; not included in the English retrieval collection |
| `supplementary_appendix` | 1 | Supplementary incident evidence |
| `topic_study_excluded` | 2 | Excluded from incident ranking |
| **Total** | **70** | |

## Mapping provenance

The catalog distinguishes:

- `incident_ids`: explicit source-specific mappings;
- `candidate_incident_ids`: automatically assigned candidate mappings;
- `mapping_status`: whether the mapping is a candidate or an explicit override;
- `classification_status`, `classification_method`, `classification_basis` and `classification_note`: how the document type was assigned;
- `retrieval_enabled`: whether the document has a usable local text source and is eligible for retrieval.

## Retrieval policy

- English primary reports are used as primary incident evidence when a text source and incident mapping are available.
- CSB case studies and incident-specific appendices may be retrieved as supplementary evidence; they do not become primary final reports.
- The Spanish translations CSB-6323 and CSB-6269 remain associated with their incidents for source-case exclusion, but are excluded from English retrieval. Their English reports, CSB-6304 (Cuisine Solutions) and CSB-6268 (Foundation Food Group), are present in `data/raw/reports/` and are the preferred English sources.
- Topic-level hazard studies are excluded from incident ranking.
- Missing local files or text sources block retrieval regardless of classification.
- Explicit source corrections and aliases in `configs/document_overrides.yaml` take precedence over candidate-table suggestions.

## Source-case exclusion

Exclusion is applied at the whole-investigation level. The bundle includes associated incident IDs, investigation IDs, document IDs and recommendation IDs present in the local snapshot. Multi-event investigations can therefore exclude sibling events; this is intentionally conservative to reduce source-case leakage.

`source_case_exclusion_ready=true` means a bundle has been constructed from an explicit or candidate mapping.

## Current source-specific corrections

- Cuisine Solutions: CSB-6304 is the English final report; CSB-6323 is the Spanish translation.
- Foundation Food Group: CSB-6268 is the English final report; CSB-6269 is the Spanish translation.
- Barton Solvents: retain its CSB case-study classification rather than classifying it as a full final investigation report.
- Husky Energy Superior: retain the local Appendix D classification.
- CAPECO, Tosco Avon, Sonat and T2 Laboratories retain their source-facing report-number conventions and explicit recommendation join-key handling.
- Multi-event investigations retain separate incident IDs while sharing a conservative investigation-level exclusion bundle.

## Rebuild

Run on a machine that contains the local source PDF files:

```bash
uv run python scripts/audit_pdf_contents.py
uv run python scripts/build_document_catalog.py
uv run python scripts/validate_csb_dataset.py
```

The generated catalogs are derived artifacts. Rebuild them after changing the manifest, PDF audit, classification candidates, overrides or recommendation snapshot.
