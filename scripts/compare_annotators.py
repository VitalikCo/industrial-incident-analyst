"""Compare independent 0/1/2 relevance grades and compute weighted Cohen's kappa.

Example:
  uv run python scripts/compare_annotators.py \
    --annotator-a data/golden/annotation_pool_annotator_A.csv \
    --annotator-b data/golden/annotation_pool_annotator_B_sample.csv \
    --output-dir data/golden/annotations

Only rows with a grade in both files are compared. Pair identity is (query_id,
 candidate_incident_id). The script reports raw agreement, linear and quadratic
weighted Cohen's kappa, a confusion matrix and a disagreements CSV.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

GRADES = (0, 1, 2)
REQUIRED = {"query_id", "candidate_incident_id", "relevance_grade"}


def read_labels(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    output: dict[tuple[str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not REQUIRED.issubset(reader.fieldnames):
            raise ValueError(f"{path}: required columns are {sorted(REQUIRED)}")
        for line_number, row in enumerate(reader, start=2):
            qid = (row.get("query_id") or "").strip()
            iid = (row.get("candidate_incident_id") or "").strip()
            raw_grade = (row.get("relevance_grade") or "").strip()
            if not raw_grade:
                continue
            try:
                grade = int(raw_grade)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: grade must be 0, 1 or 2") from exc
            if grade not in GRADES:
                raise ValueError(f"{path}:{line_number}: grade must be 0, 1 or 2")
            key = (qid, iid)
            if key in output:
                raise ValueError(f"{path}:{line_number}: duplicate pair {key}")
            output[key] = row
    return output


def weighted_kappa(pairs: list[tuple[int, int]], power: int) -> float | None:
    n = len(pairs)
    if not n:
        return None
    confusion = [[0 for _ in GRADES] for _ in GRADES]
    for a, b in pairs:
        confusion[a][b] += 1
    row_totals = [sum(row) for row in confusion]
    col_totals = [sum(confusion[i][j] for i in range(3)) for j in range(3)]
    observed = 0.0
    expected = 0.0
    for i in GRADES:
        for j in GRADES:
            weight = 1.0 - (abs(i - j) / 2.0) ** power
            observed += weight * confusion[i][j] / n
            expected += weight * (row_totals[i] / n) * (col_totals[j] / n)
    if math.isclose(1.0 - expected, 0.0):
        return None
    return (observed - expected) / (1.0 - expected)


def compare(path_a: Path, path_b: Path, output_dir: Path) -> dict[str, Any]:
    a = read_labels(path_a)
    b = read_labels(path_b)
    common = sorted(set(a) & set(b))
    only_a = sorted(set(a) - set(b))
    only_b = sorted(set(b) - set(a))
    pairs = [(int(a[key]["relevance_grade"]), int(b[key]["relevance_grade"])) for key in common]
    confusion = [[0 for _ in GRADES] for _ in GRADES]
    for grade_a, grade_b in pairs:
        confusion[grade_a][grade_b] += 1
    disagreements = []
    for key, (grade_a, grade_b) in zip(common, pairs):
        if grade_a != grade_b:
            disagreements.append({
                "query_id": key[0], "candidate_incident_id": key[1],
                "grade_annotator_a": grade_a, "grade_annotator_b": grade_b,
                "query_text": a[key].get("query_text", ""),
                "candidate_title": a[key].get("candidate_title", ""),
                "rationale_a": a[key].get("rationale", ""),
                "rationale_b": b[key].get("rationale", ""),
            })
    output_dir.mkdir(parents=True, exist_ok=True)
    disagreement_path = output_dir / "annotator_disagreements.csv"
    fields = [
        "query_id", "candidate_incident_id", "grade_annotator_a", "grade_annotator_b",
        "query_text", "candidate_title", "rationale_a", "rationale_b",
    ]
    with disagreement_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(disagreements)
    raw_agreement = sum(x == y for x, y in pairs) / len(pairs) if pairs else None
    summary = {
        "annotator_a_labelled_pairs": len(a),
        "annotator_b_labelled_pairs": len(b),
        "independently_double_labelled_pairs": len(common),
        "pairs_only_in_a": len(only_a),
        "pairs_only_in_b": len(only_b),
        "raw_agreement": raw_agreement,
        "linear_weighted_cohens_kappa": weighted_kappa(pairs, power=1),
        "quadratic_weighted_cohens_kappa": weighted_kappa(pairs, power=2),
        "confusion_matrix_rows_a_cols_b_labels_0_1_2": confusion,
        "grade_distribution_a": dict(Counter(x for x, _ in pairs)),
        "grade_distribution_b": dict(Counter(y for _, y in pairs)),
        "disagreement_count": len(disagreements),
        "disagreement_file": str(disagreement_path),
        "notes": [
            "Weighted kappa is reported because relevance grades 0/1/2 are ordinal.",
            "Review disagreements only after both annotators have submitted independent labels.",
            "Do not overwrite the original independent annotation files during adjudication.",
        ],
    }
    (output_dir / "annotator_agreement_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotator-a", type=Path, required=True)
    parser.add_argument("--annotator-b", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data/golden/annotations"))
    args = parser.parse_args()
    result = compare(args.annotator_a, args.annotator_b, args.output_dir)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
