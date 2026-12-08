# Data Card – CSB Industrial Incident Corpus

## Purpose

The corpus supports retrieval and evidence-grounded analysis of historical industrial incidents investigated by the U.S. Chemical Safety and Hazard Investigation Board (CSB).

## Sources

1. CSB Completed Investigations: https://www.csb.gov/investigations/completed-investigations/
2. CSB Recommendations Statistics: https://www.csb.gov/recommendations/statistics/

## Unit of data

The primary analytical unit is a historical incident. One incident may be represented by multiple source documents, including a final report, volumes, appendices, translations and summaries. Investigation, incident, document and recommendation identifiers are maintained separately in the catalog.

## Snapshot and collection

The repository contains a frozen source snapshot, including CSB PDF publications and the official recommendation workbook. The collector records source URLs, metadata, local paths and SHA-256 checksums. The workbook included in the current catalog is dated 2026-09-16; recommendation statuses must be interpreted relative to that snapshot.

## Known limitations

- The corpus contains selected CSB-investigated incidents, not all industrial accidents.
- Some archive entries are studies or supplementary publications rather than standalone final incident reports.
- CSB reports vary in layout, length, tables, scanned pages and terminology.
- Catalog mappings distinguish explicit/verified links from candidate links. Candidate links are useful for retrieval and conservative source-case exclusion but are not verified incident annotations.
- Source-case exclusion is limited to the documents and recommendation records represented in the local snapshot.
- Recommendation statuses may change after the workbook snapshot date.

## Intended use

The corpus supports academic retrieval and decision support. It is not a regulatory database, certified investigation, or replacement for a qualified process-safety professional. The system must not invent causal findings or recommendations.

## Reproducibility

The repository tracks its source data and derived artifacts. Preserve the manifest, source URLs, checksums, recommendation workbook and catalog build summaries when refreshing the corpus. Record the code revision and model versions associated with any new evaluation run.