"""Compare LLM-judge incident relevance grades with the human qrels.

Run from the repository root:
    uv run python scripts/calibrate_llm_judge.py

Grade 0 is treated as FAIL / not relevant; grades 1 and 2 as PASS / relevant.
If the same (retriever, query, incident_id) occurs more than once in a judge
row, its minimum grade is used (conservative collapse); duplicates are reported.
Confidence intervals use a query-cluster bootstrap, keeping all pairs from a
sampled query together.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QRELS = ROOT / "data/golden/relevance_judgments.jsonl"
DEFAULT_SCORES = ROOT / "runs/evaluation/llm_judge_scores.jsonl"
DEFAULT_OUTPUT = ROOT / "runs/evaluation/llm_judge_calibration.json"
DEFAULT_PAIRS_OUTPUT = ROOT / "runs/evaluation/llm_judge_calibration_pairs.csv"
RETRIEVERS = ("bm25", "dense", "hybrid")
LABELS = (0, 1, 2)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"Expected a JSON object at {path}:{line_no}")
            rows.append(value)
    return rows


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def weighted_kappa(matrix: list[list[int]], kind: str) -> float | None:
    """Cohen's weighted kappa; matrix rows=human, columns=judge."""
    n = sum(sum(row) for row in matrix)
    if not n:
        return None
    row_totals = [sum(row) for row in matrix]
    col_totals = [sum(matrix[i][j] for i in range(3)) for j in range(3)]
    observed = expected = 0.0
    for human in LABELS:
        for judge in LABELS:
            distance = abs(human - judge)
            if kind == "linear":
                agreement_weight = 1.0 - distance / 2.0
            else:
                agreement_weight = 1.0 - (distance * distance) / 4.0
            observed += (matrix[human][judge] / n) * agreement_weight
            expected += (row_totals[human] / n) * (col_totals[judge] / n) * agreement_weight
    return (observed - expected) / (1.0 - expected) if expected < 1.0 else None


def calculate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    matrix = [[0, 0, 0] for _ in LABELS]
    for row in rows:
        matrix[row["human_grade"]][row["judge_grade"]] += 1

    n = len(rows)
    exact = sum(matrix[i][i] for i in LABELS)
    class_metrics: dict[str, Any] = {}
    for label in LABELS:
        tp = matrix[label][label]
        support = sum(matrix[label])
        predicted = sum(matrix[i][label] for i in LABELS)
        precision = ratio(tp, predicted)
        recall = ratio(tp, support)
        f1 = ratio(2 * tp, support + predicted)
        class_metrics[str(label)] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
            "predicted_count": predicted,
        }

    # Binary gate: 0 = FAIL / not relevant; 1 or 2 = PASS / relevant.
    tp = fp = fn = tn = 0
    for row in rows:
        human_pass = row["human_grade"] > 0
        judge_pass = row["judge_grade"] > 0
        if human_pass and judge_pass:
            tp += 1
        elif not human_pass and judge_pass:
            fp += 1
        elif human_pass and not judge_pass:
            fn += 1
        else:
            tn += 1

    return {
        "n_pairs": n,
        "exact_agreement": ratio(exact, n),
        "weighted_cohens_kappa_linear": weighted_kappa(matrix, "linear"),
        "weighted_cohens_kappa_quadratic": weighted_kappa(matrix, "quadratic"),
        "mean_human_grade": ratio(sum(row["human_grade"] for row in rows), n),
        "mean_judge_grade": ratio(sum(row["judge_grade"] for row in rows), n),
        "confusion_matrix": {
            "rows_human_columns_judge_labels_0_1_2": matrix,
            "human_label_counts": [sum(matrix[i]) for i in LABELS],
            "judge_label_counts": [sum(matrix[i][j] for i in LABELS) for j in LABELS],
        },
        "per_class": class_metrics,
        "binary_pass_fail": {
            "definition": "grade 0 = FAIL/not relevant; grades 1 and 2 = PASS/relevant",
            "true_pass": tp,
            "false_pass": fp,
            "missed_pass": fn,
            "true_fail_detected": tn,
            "pass_precision": ratio(tp, tp + fp),
            "pass_recall": ratio(tp, tp + fn),
            # Among all judge PASS decisions, what share are human FAILs?
            "false_pass_share_among_judge_passes": ratio(fp, tp + fp),
            # Among all human FAIL cases, what share did the judge incorrectly PASS?
            "false_pass_rate_on_human_failures": ratio(fp, fp + tn),
            # Recall for detecting human FAIL cases (also specificity).
            "failure_detection_recall": ratio(tn, tn + fp),
        },
    }


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def query_bootstrap(
    rows: list[dict[str, Any]], *, samples: int, seed: int,
) -> dict[str, Any]:
    if samples <= 0 or not rows:
        return {"samples": 0}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["query_id"]].append(row)
    query_ids = sorted(groups)
    rng = random.Random(seed)
    values: dict[str, list[float]] = defaultdict(list)
    metrics = (
        "exact_agreement",
        "weighted_cohens_kappa_linear",
        "weighted_cohens_kappa_quadratic",
    )
    for _ in range(samples):
        sampled_rows: list[dict[str, Any]] = []
        for _ in query_ids:
            sampled_rows.extend(groups[query_ids[rng.randrange(len(query_ids))]])
        result = calculate_metrics(sampled_rows)
        for key in metrics:
            value = result[key]
            if value is not None:
                values[key].append(value)
        binary = result["binary_pass_fail"]
        for key in ("false_pass_share_among_judge_passes", "false_pass_rate_on_human_failures", "failure_detection_recall"):
            value = binary[key]
            if value is not None:
                values[key].append(value)
    return {
        "method": "query-cluster bootstrap; queries sampled with replacement, all pairs retained",
        "samples_requested": samples,
        "ci_95": {
            key: {
                "lower": percentile(series, 0.025),
                "upper": percentile(series, 0.975),
                "valid_samples": len(series),
            }
            for key, series in values.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qrels", type=Path, default=DEFAULT_QRELS)
    parser.add_argument("--scores", type=Path, default=DEFAULT_SCORES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pairs-output", type=Path, default=DEFAULT_PAIRS_OUTPUT)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap_samples < 0:
        parser.error("--bootstrap-samples must be >= 0")

    qrel_rows = read_jsonl(args.qrels)
    qrels: dict[tuple[str, str], int] = {}
    annotators: Counter[str] = Counter()
    annotation_statuses: Counter[str] = Counter()
    for line_no, row in enumerate(qrel_rows, 1):
        key = (row.get("query_id"), row.get("incident_id"))
        grade = row.get("grade")
        if not all(key):
            raise ValueError(f"Qrel line {line_no}: query_id and incident_id are required")
        if isinstance(grade, bool) or grade not in LABELS:
            raise ValueError(f"Qrel line {line_no}: grade must be integer 0, 1 or 2")
        if key in qrels:
            raise ValueError(f"Duplicate human qrel for {key[0]}/{key[1]}")
        qrels[key] = int(grade)
        if row.get("annotator_id") is not None:
            annotators[str(row["annotator_id"])] += 1
        if row.get("annotation_status") is not None:
            annotation_statuses[str(row["annotation_status"])] += 1

    score_rows = read_jsonl(args.scores)
    predictions: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    titles: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    failed_calls: Counter[str] = Counter()
    unresolved_items: Counter[str] = Counter()
    total_judge_items: Counter[str] = Counter()
    for row in score_rows:
        if row.get("metric") != "incident_relevance":
            continue
        retriever = row.get("retriever")
        if retriever not in RETRIEVERS:
            continue
        if "error" in row:
            failed_calls[retriever] += 1
            continue
        for incident in row.get("incidents") or []:
            total_judge_items[retriever] += 1
            incident_id = incident.get("incident_id")
            grade = incident.get("grade")
            if not incident_id:
                unresolved_items[retriever] += 1
                continue
            if isinstance(grade, bool) or grade not in LABELS:
                continue
            key = (retriever, row.get("query_id"), incident_id)
            predictions[key].append(int(grade))
            titles[key].append(str(incident.get("title") or ""))

    per_retriever: dict[str, Any] = {}
    pair_rows: list[dict[str, Any]] = []
    for index, retriever in enumerate(RETRIEVERS):
        collapsed: list[dict[str, Any]] = []
        duplicate_pairs = 0
        duplicate_items = 0
        for (system, query_id, incident_id), grades in sorted(predictions.items()):
            if system != retriever:
                continue
            if len(grades) > 1:
                duplicate_pairs += 1
                duplicate_items += len(grades) - 1
            human_grade = qrels.get((query_id, incident_id))
            if human_grade is None:
                continue
            # Conservative de-duplication: never let a repeated ID inflate agreement.
            judge_grade = min(grades)
            record = {
                "retriever": retriever,
                "query_id": query_id,
                "incident_id": incident_id,
                "human_grade": human_grade,
                "judge_grade": judge_grade,
                "judge_grades_before_dedup": ";".join(str(value) for value in grades),
                "duplicate_prediction_count": len(grades),
                "exact_match": int(human_grade == judge_grade),
                "absolute_grade_error": abs(human_grade - judge_grade),
            }
            collapsed.append(record)
            pair_rows.append(record)

        unique_judge_pairs = sum(1 for key in predictions if key[0] == retriever)
        matched_keys = {(row["query_id"], row["incident_id"]) for row in collapsed}
        scored_queries = len({row["query_id"] for row in collapsed})
        if not collapsed:
            raise ValueError(f"No qrel/judge overlap for retriever={retriever}; check input files")
        summary = calculate_metrics(collapsed)
        summary.update({
            "judge_items_in_file": total_judge_items[retriever],
            "unique_judge_query_incident_pairs": unique_judge_pairs,
            "matched_qrel_pairs": len(collapsed),
            "qrels_covered": len(matched_keys),
            "qrel_coverage_of_judge_pairs": ratio(len(matched_keys), unique_judge_pairs),
            "judge_coverage_of_all_qrels": ratio(len(matched_keys), len(qrels)),
            "judge_pairs_missing_human_qrel": unique_judge_pairs - len(matched_keys),
            "human_qrels_not_scored_by_judge": len(qrels) - len(matched_keys),
            "queries_covered": scored_queries,
            "failed_judge_calls": failed_calls[retriever],
            "unresolved_judge_items": unresolved_items[retriever],
            "duplicate_pairs_collapsed": duplicate_pairs,
            "extra_duplicate_items_collapsed": duplicate_items,
            "duplicate_policy": "minimum judge grade per (retriever, query_id, incident_id)",
            "query_cluster_bootstrap": query_bootstrap(
                collapsed, samples=args.bootstrap_samples, seed=args.seed + index * 1009
            ),
        })
        per_retriever[retriever] = summary

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.pairs_output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_from": {
            "human_qrels": str(args.qrels),
            "llm_judge_scores": str(args.scores),
            "metric": "incident_relevance",
            "human_qrel_pairs": len(qrels),
            "human_annotator_id_counts": dict(annotators),
            "human_annotation_status_counts": dict(annotation_statuses),
        },
        "interpretation": {
            "ordinal_labels": "0 = not relevant; 1 = partially relevant; 2 = strongly relevant",
            "binary_gate": "0 = FAIL/not relevant; 1 or 2 = PASS/relevant",
            "kappa_matrix_orientation": "rows=human qrel, columns=LLM judge",
            "scope": "Only the intersection of judged answer incidents and human qrels is evaluated; missing qrels are not treated as grade 0.",
        },
        "retrievers": per_retriever,
    }
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with args.pairs_output.open("w", encoding="utf-8", newline="") as stream:
        columns = [
            "retriever", "query_id", "incident_id", "human_grade", "judge_grade",
            "judge_grades_before_dedup", "duplicate_prediction_count", "exact_match",
            "absolute_grade_error",
        ]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(pair_rows)

    print(json.dumps({"summary": str(args.output), "pairs": str(args.pairs_output), "retrievers": per_retriever}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
