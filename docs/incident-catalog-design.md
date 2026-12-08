# Incident Catalog Design and Source-Case Exclusion

## 1. Catalog entities

| Entity | Meaning | Example |
|---|---|---|
| Document | One physical file or registered publication | Report volume, appendix, translation or executive summary |
| Investigation | A CSB investigation/report number that may have several publications | Macondo investigation `2010-10-I-OS` |
| Incident | The historical event, or one event within a multi-event investigation | `MACONDO_2010` |
| Recommendation | One recommendation register record | `2010-10-I-OS-R01` |

A multi-volume report is one investigation, not several incidents. A report can cover multiple events; those may have separate incident IDs when supported by the source.

## 2. Identifier and recommendation join conventions

The printed report identifier is preserved as a source-facing value. Normalized keys are used only for joins to recommendation records. Do not use `recommendation_match_key` as the displayed report number or silently change the printed source value.

The recommendation register keeps explicit/verified `incident_ids` separate from `candidate_incident_ids`. Source-case exclusion uses the union of recommendation IDs associated with the investigation so candidate links are not accidentally left available to the held-out query.

## 3. Classification and mapping provenance

The catalog combines CSB metadata, first-page PDF audit rules, the 70-row source-checked candidate table, and source-specific overrides in `configs/document_overrides.yaml`.

- `incident_ids` contains explicit source-specific mappings.
- `candidate_incident_ids` contains candidate mappings.
- `mapping_status` distinguishes candidate mappings from explicit overrides.
- `classification_status`, `classification_method`, `classification_confidence` and `classification_basis` describe document classification provenance.

A candidate mapping is not promoted to a verified mapping merely because it is used for retrieval or exclusion. Confidence labels are qualitative, not calibrated probabilities.

## 4. Retrieval eligibility and text sources

A document is retrieval-enabled only when its selected `text_source_path` exists locally and can be parsed. The original PDF remains the citation source. A selected OCR derivative may be used as the text source for a scanned or poor-quality PDF.

The Spanish translations CSB-6323 and CSB-6269 are retained in the exclusion bundle but excluded from English retrieval. Their English reports CSB-6304 (Cuisine Solutions) and CSB-6268 (Foundation Food Group) are present in the local corpus and used as the English source documents.

## 5. Whole-investigation source-case exclusion

A held-out query excludes the complete source investigation, not just one PDF. Its bundle contains the known incident IDs, investigation IDs, associated document IDs and linked recommendation IDs. This prevents sibling volumes, appendices, summaries, translations and recommendation records from revealing the source case.

For multi-event investigations, the same documents and recommendation records may be associated with multiple event IDs. Exclusion may therefore remove sibling events; this is intentionally conservative.

`source_case_exclusion_ready=true` means the catalog built an exclusion bundle from the available explicit or candidate mapping. It does not certify that every candidate mapping is verified.

## 6. Recommendation snapshot

The included workbook records recommendation information as of the **2026-09-16 Board Vote**. Each recommendation record carries its snapshot date and source metadata. Answers must not present the status as indefinitely current.

## 7. Current catalog outputs

The builder produces document, investigation, incident and recommendation JSONL/CSV catalogs plus `catalog_build_summary.json`. The current summary contains 137 document records, 85 investigation records, 77 incident records and 1,061 recommendation records.

Rebuild catalogs after changing the manifest, PDF audit, candidate table, overrides or recommendation workbook:

```bash
uv run python scripts/build_document_catalog.py
```
