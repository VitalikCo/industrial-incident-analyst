"""Validate coverage and source integrity of the generated reference-answer JSONL."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data/golden"
DATA = ROOT / "data/processed"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm(value: str) -> str:
    return " ".join((value or "").split())


def validate() -> dict[str, Any]:
    queries = read_jsonl(GOLDEN / "query_seeds.jsonl")
    qrels = read_jsonl(GOLDEN / "relevance_judgments.jsonl")
    answers = read_jsonl(GOLDEN / "reference_answers.jsonl")
    incidents = read_jsonl(DATA / "incident_catalog.jsonl")
    recommendations = read_jsonl(DATA / "recommendation_catalog.jsonl")
    pages = read_jsonl(DATA / "chunk_store/pages.jsonl")

    query_by_id = {x["query_id"]: x for x in queries}
    incident_by_id = {x["incident_id"]: x for x in incidents}
    recommendation_by_id = {x["recommendation_id"]: x for x in recommendations}
    page_by_key = {(x["document_id"], x["page"]): x for x in pages}
    answer_by_id = {x.get("query_id"): x for x in answers}

    positive_pairs = {
        (x["query_id"], x["incident_id"]) for x in qrels if int(x.get("grade", 0)) > 0
    }
    answer_pairs: set[tuple[str, str]] = set()
    errors: list[str] = []
    cause_count = 0
    rec_appearances = 0
    rec_page_evidence_count = 0
    cause_types: Counter[str] = Counter()
    recommendation_status_dates: Counter[str] = Counter()

    if len(answer_by_id) != len(answers):
        errors.append("Duplicate query_id values in reference_answers.jsonl")
    if set(answer_by_id) != set(query_by_id):
        errors.append(
            f"Query coverage mismatch: missing={sorted(set(query_by_id)-set(answer_by_id))[:10]}, "
            f"extra={sorted(set(answer_by_id)-set(query_by_id))[:10]}"
        )

    for qid, answer in answer_by_id.items():
        query = query_by_id.get(qid)
        if query is None:
            continue
        if answer.get("query_text") != query.get("query_text"):
            errors.append(f"{qid}: reference query_text differs from query_seeds.jsonl")

        expected_iids = {iid for q, iid in positive_pairs if q == qid}
        actual_iids = [x.get("incident_id") for x in answer.get("historical_incidents", [])]
        if len(actual_iids) != len(set(actual_iids)):
            errors.append(f"{qid}: duplicate historical incident records")
        if set(actual_iids) != expected_iids:
            errors.append(
                f"{qid}: positive qrel/reference mismatch; "
                f"missing={sorted(expected_iids-set(actual_iids))[:10]}, "
                f"extra={sorted(set(actual_iids)-expected_iids)[:10]}"
            )

        exclusion = query.get("source_case_exclusion", {})
        excluded_incident = exclusion.get("incident_id") or query.get("source_case", {}).get("source_incident_id")
        excluded_recommendations = set(exclusion.get("recommendation_ids", []))
        if excluded_incident in set(actual_iids):
            errors.append(f"{qid}: source incident {excluded_incident} leaked into references")

        for historical in answer.get("historical_incidents", []):
            iid = historical.get("incident_id")
            if iid not in incident_by_id:
                errors.append(f"{qid}/{iid}: incident missing from incident_catalog.jsonl")
                continue
            answer_pairs.add((qid, iid))
            incident = incident_by_id[iid]

            causes = historical.get("documented_causes", [])
            if not causes:
                errors.append(f"{qid}/{iid}: no documented cause/mechanism record")
            for cause in causes:
                cause_count += 1
                cause_types[cause.get("cause_type", "unknown")] += 1
                if cause.get("linked_incident_id") != iid:
                    errors.append(f"{qid}/{iid}: cause linked_incident_id mismatch")
                evidence = cause.get("evidence", {})
                page = page_by_key.get((evidence.get("document_id"), evidence.get("page")))
                quote = norm(evidence.get("supporting_quote", ""))
                if not page:
                    errors.append(f"{qid}/{iid}: cause evidence page not found")
                elif not quote or quote not in norm(page.get("text", "")):
                    errors.append(f"{qid}/{iid}: cause evidence quote not found on cited page")
                if norm(cause.get("claim", "")) != quote:
                    errors.append(f"{qid}/{iid}: cause claim differs from supporting quote")

            expected_rec_ids = set(incident.get("recommendation_ids", [])) | set(
                incident.get("candidate_recommendation_ids", [])
            )
            expected_rec_ids = {rid for rid in expected_rec_ids if rid in recommendation_by_id}
            recommendations_in_answer = historical.get("recommendations", [])
            actual_rec_ids = [r.get("recommendation_id") for r in recommendations_in_answer]
            actual_rec_set = set(actual_rec_ids)
            if len(actual_rec_ids) != len(actual_rec_set):
                errors.append(f"{qid}/{iid}: duplicate recommendation IDs")
            if actual_rec_set != expected_rec_ids:
                errors.append(
                    f"{qid}/{iid}: recommendation mapping mismatch; "
                    f"missing={sorted(expected_rec_ids-actual_rec_set)[:10]}, "
                    f"extra={sorted(actual_rec_set-expected_rec_ids)[:10]}"
                )
            if excluded_recommendations.intersection(actual_rec_set):
                errors.append(f"{qid}/{iid}: source-investigation recommendation leaked into references")

            for rec in recommendations_in_answer:
                rec_appearances += 1
                rid = rec.get("recommendation_id")
                source_rec = recommendation_by_id.get(rid)
                if source_rec is None:
                    errors.append(f"{qid}/{iid}: recommendation {rid} missing from catalog")
                    continue
                if rec.get("linked_incident_id") != iid:
                    errors.append(f"{qid}/{iid}/{rid}: recommendation linked_incident_id mismatch")
                if rec.get("text") != source_rec.get("text"):
                    errors.append(f"{qid}/{iid}/{rid}: recommendation text differs from catalog")
                expected_status_date = source_rec.get("source_snapshot_date")
                if rec.get("status_as_of") != expected_status_date:
                    errors.append(f"{qid}/{iid}/{rid}: status snapshot date differs from catalog")
                recommendation_status_dates[rec.get("status_as_of", "unknown")] += 1
                rec_evidence = rec.get("evidence")
                if rec_evidence:
                    rec_page_evidence_count += 1
                    rec_page = page_by_key.get((rec_evidence.get("document_id"), rec_evidence.get("page")))
                    rec_quote = norm(rec_evidence.get("supporting_quote", ""))
                    if not rec_page:
                        errors.append(f"{qid}/{iid}/{rid}: recommendation evidence page not found")
                    elif rec_quote and rec_quote not in norm(rec_page.get("text", "")):
                        errors.append(f"{qid}/{iid}/{rid}: recommendation quote not found on cited page")

    missing_pairs = positive_pairs - answer_pairs
    extra_pairs = answer_pairs - positive_pairs
    if missing_pairs:
        errors.append(f"{len(missing_pairs)} positive qrel pairs are missing from reference answers")
    if extra_pairs:
        errors.append(f"{len(extra_pairs)} reference pairs have no positive qrel")

    report = {
        "query_count": len(answers),
        "positive_qrel_pairs": len(positive_pairs),
        "reference_query_incident_pairs": len(answer_pairs),
        "missing_positive_pairs": len(missing_pairs),
        "extra_reference_pairs": len(extra_pairs),
        "unique_reference_incidents": len({iid for _, iid in answer_pairs}),
        "cause_records": cause_count,
        "cause_type_counts": dict(cause_types),
        "recommendation_appearances": rec_appearances,
        "recommendation_records_with_report_page_evidence": rec_page_evidence_count,
        "recommendation_status_snapshot_counts": dict(recommendation_status_dates),
        "source_case_leakage": 0 if not any("leaked" in e for e in errors) else None,
        "structurally_and_source_valid": not errors,
        "errors": errors,
    }
    (GOLDEN / "reference_answers_qa.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    report = validate()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["structurally_and_source_valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
