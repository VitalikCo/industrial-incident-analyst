from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QRELS = ROOT / "data/golden/relevance_judgments.jsonl"
DEFAULT_SCORES = ROOT / "runs/evaluation/llm_judge_scores.jsonl"
DEFAULT_OUTPUT = ROOT / "runs/evaluation/llm_judge_calibration.json"
RETRIEVERS = ("bm25", "dense", "hybrid")
LABELS = (0, 1, 2)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    result: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_no}")
            result.append(row)
    return result


def weighted_cohens_kappa(matrix: list[list[int]], weighting: str) -> float | None:
    """Weighted Cohen's kappa; rows are human labels, columns are judge labels."""
    n = sum(sum(row) for row in matrix)
    if n == 0:
        return None

    row_totals = [sum(row) for row in matrix]
    col_totals = [sum(matrix[i][j] for i in LABELS) for j in LABELS]
    observed_agreement = 0.0
    expected_agreement = 0.0

    for human_grade in LABELS:
        for judge_grade in LABELS:
            distance = abs(human_grade - judge_grade)
            if weighting == "linear":
                weight = 1.0 - distance / 2.0
            elif weighting == "quadratic":
                weight = 1.0 - (distance * distance) / 4.0
            else:
                raise ValueError(f"Unknown weighting: {weighting}")

            observed_agreement += matrix[human_grade][judge_grade] / n * weight
            expected_agreement += (
                row_totals[human_grade] / n
                * col_totals[judge_grade] / n
                * weight
            )

    if expected_agreement == 1.0:
        return None
    return (observed_agreement - expected_agreement) / (1.0 - expected_agreement)


def calculate_three_metrics(pairs: list[tuple[int, int]]) -> dict[str, float | None]:
    """Return exactly the three requested agreement metrics."""
    n = len(pairs)
    if n == 0:
        raise ValueError("Cannot calculate agreement: there are no matched human/judge pairs")

    matrix = [[0, 0, 0] for _ in LABELS]
    exact_matches = 0
    for human_grade, judge_grade in pairs:
        matrix[human_grade][judge_grade] += 1
        exact_matches += int(human_grade == judge_grade)

    return {
        "exact_agreement": exact_matches / n,
        "weighted_cohens_kappa_linear": weighted_cohens_kappa(matrix, "linear"),
        "weighted_cohens_kappa_quadratic": weighted_cohens_kappa(matrix, "quadratic"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qrels", type=Path, default=DEFAULT_QRELS)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    # Human labels: one reference grade per query/incident pair.
    human: dict[tuple[str, str], int] = {}
    qrel_rows = read_jsonl(args.qrels)
    for line_no, row in enumerate(qrel_rows, 1):
        query_id = row.get("query_id")
        incident_id = row.get("incident_id")
        grade = row.get("grade")
        if not query_id or not incident_id:
            raise ValueError(f"Qrel row {line_no}: query_id and incident_id are required")
        if isinstance(grade, bool) or grade not in LABELS:
            raise ValueError(f"Qrel row {line_no}: grade must be 0, 1 or 2")
        key = (str(query_id), str(incident_id))
        if key in human:
            raise ValueError(f"Duplicate human qrel for {query_id}/{incident_id}")
        human[key] = int(grade)

    # Judge predictions can contain repeated incident IDs; group them before scoring.
    predictions: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    for row in read_jsonl(args.scores):
        if row.get("metric") != "incident_relevance":
            continue
        retriever = row.get("retriever")
        if retriever not in RETRIEVERS or row.get("error"):
            continue
        query_id = row.get("query_id")
        if not query_id:
            continue
        for incident in row.get("incidents") or []:
            incident_id = incident.get("incident_id")
            grade = incident.get("grade")
            if not incident_id or isinstance(grade, bool) or grade not in LABELS:
                continue
            key = (str(retriever), str(query_id), str(incident_id))
            predictions[key].append(int(grade))

    systems: dict[str, Any] = {}
    for retriever in RETRIEVERS:
        pairs: list[tuple[int, int]] = []
        for (system, query_id, incident_id), grades in predictions.items():
            if system != retriever:
                continue
            human_grade = human.get((query_id, incident_id))
            if human_grade is None:
                continue
            # Conservative collapse of repeated predictions for the same incident.
            judge_grade = min(grades)
            pairs.append((human_grade, judge_grade))

        if not pairs:
            raise ValueError(
                f"No matching human/judge pairs for retriever={retriever}; check input files"
            )

        systems[retriever] = {
            "n_pairs": len(pairs),
            "metrics": calculate_three_metrics(pairs),
        }

    output = {
        "human_qrel_pairs": len(human),
        "ordinal_scale": "0 = not relevant; 1 = partially relevant; 2 = strongly relevant",
        "duplicate_policy": "minimum judge grade per (retriever, query_id, incident_id)",
        "systems": systems,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
