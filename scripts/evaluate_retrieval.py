"""Evaluate BM25, Dense and Hybrid retrieval against human graded qrels.

This evaluates retrieval only; it does not require reference_answers.jsonl.
All retrieved query/incident pairs must have a human relevance judgment.

Run from the repository root:
    uv run python scripts/evaluate_retrieval.py
    uv run python scripts/evaluate_retrieval.py --k 5 --bootstrap-samples 2000

Outputs:
    runs/evaluation/retrieval_metrics_summary.json
    runs/evaluation/retrieval_metrics_per_query.csv

Metrics:
- nDCG@k with gain 2**grade - 1 and logarithmic discount log2(rank + 1)
- Recall@k against all judged relevant incidents in the pooled qrels for that query
- Precision@k (denominator k), HitRate@k, and MRR@k

Queries with no judged relevant incident have undefined nDCG/Recall/MRR and are
reported separately rather than being assigned zero or a perfect score.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ROOT / "runs/retrieval/retrieval_results.jsonl"
DEFAULT_GOLDEN = ROOT / "data/golden"
DEFAULT_CATALOG = ROOT / "data/processed/incident_catalog.jsonl"
DEFAULT_OUTPUT = ROOT / "runs/evaluation"
RETRIEVERS = ("bm25", "dense", "hybrid")
VALID_GRADES = {0, 1, 2}
METRIC_KEYS = ("ndcg", "recall", "precision", "hit_rate", "mrr")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def gain(grade: int) -> float:
    return float((2 ** grade) - 1)


def dcg(grades: list[int], k: int) -> float:
    return sum(gain(grade) / math.log2(rank + 1) for rank, grade in enumerate(grades[:k], 1))


def percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def bootstrap_mean_ci(
    values: list[float], *, samples: int, seed: int,
) -> dict[str, float | int | None]:
    if not values:
        return {"lower_95": None, "upper_95": None, "samples": samples}
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(samples):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    return {
        "lower_95": percentile(means, 0.025),
        "upper_95": percentile(means, 0.975),
        "samples": samples,
    }


def evaluate_query(
    ranked_incidents: list[str], qrels: dict[str, int], k: int,
) -> dict[str, Any]:
    top_ids = ranked_incidents[:k]
    top_grades = [qrels[iid] for iid in top_ids]
    positives = sum(1 for grade in qrels.values() if grade > 0)
    retrieved_positives = sum(1 for grade in top_grades if grade > 0)
    dcg_value = dcg(top_grades, k)
    ideal_grades = sorted(qrels.values(), reverse=True)[:k]
    idcg_value = dcg(ideal_grades, k)
    ndcg = dcg_value / idcg_value if idcg_value > 0 else None
    recall = retrieved_positives / positives if positives else None
    precision = retrieved_positives / k if k else None
    hit_rate = 1.0 if retrieved_positives else 0.0
    reciprocal_rank = None
    if positives:
        for rank, grade in enumerate(top_grades, 1):
            if grade > 0:
                reciprocal_rank = 1.0 / rank
                break
        if reciprocal_rank is None:
            reciprocal_rank = 0.0
    return {
        "ndcg": ndcg,
        "recall": recall,
        "precision": precision,
        "hit_rate": hit_rate,
        "mrr": reciprocal_rank,
        "judged_pool_size": len(qrels),
        "judged_relevant_count": positives,
        "relevant_retrieved_at_k": retrieved_positives,
        "top_k_incident_ids": top_ids,
        "top_k_grades": top_grades,
    }


def load_qrels(path: Path, query_ids: set[str], known_incidents: set[str]) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for line_no, row in enumerate(read_jsonl(path), 1):
        qid = row.get("query_id")
        iid = row.get("incident_id")
        grade = row.get("grade")
        if qid not in query_ids:
            raise ValueError(f"Qrel line {line_no}: unknown query_id {qid!r}")
        if iid not in known_incidents:
            raise ValueError(f"Qrel line {line_no}: unknown incident_id {iid!r}")
        if isinstance(grade, bool) or grade not in VALID_GRADES:
            raise ValueError(f"Qrel line {line_no}: grade must be integer 0, 1 or 2")
        if iid in qrels[qid]:
            raise ValueError(f"Duplicate qrel for {qid}/{iid}")
        qrels[qid][iid] = int(grade)
    missing_query_qrels = sorted(query_ids - set(qrels))
    if missing_query_qrels:
        raise ValueError(f"Queries without any qrels: {missing_query_qrels[:10]}")
    return dict(qrels)


def load_runs(
    path: Path, query_ids: set[str], known_incidents: set[str],
) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    runs: dict[str, dict[str, list[str]]] = {name: {} for name in RETRIEVERS}
    record_counts = {name: 0 for name in RETRIEVERS}
    result_counts: dict[str, list[int]] = {name: [] for name in RETRIEVERS}
    for line_no, row in enumerate(read_jsonl(path), 1):
        qid = row.get("query_id")
        retriever = row.get("retriever")
        if qid not in query_ids:
            raise ValueError(f"Retrieval line {line_no}: unknown query_id {qid!r}")
        if retriever not in RETRIEVERS:
            raise ValueError(f"Retrieval line {line_no}: retriever must be one of {RETRIEVERS}")
        if qid in runs[retriever]:
            raise ValueError(f"Duplicate run record for {retriever}/{qid}")
        hits = row.get("results")
        if not isinstance(hits, list):
            raise ValueError(f"Retrieval line {line_no}: results must be a list")
        ordered = sorted(hits, key=lambda hit: hit.get("rank", 10**9))
        ranks = [hit.get("rank") for hit in ordered]
        if ranks != list(range(1, len(ordered) + 1)):
            raise ValueError(f"{retriever}/{qid}: ranks must be unique and contiguous from 1")
        ids = [hit.get("incident_id") for hit in ordered]
        if any(iid not in known_incidents for iid in ids):
            unknown = [iid for iid in ids if iid not in known_incidents]
            raise ValueError(f"{retriever}/{qid}: unknown incident IDs {unknown[:5]}")
        if len(set(ids)) != len(ids):
            raise ValueError(f"{retriever}/{qid}: duplicate incident IDs in ranked results")
        runs[retriever][qid] = ids
        record_counts[retriever] += 1
        result_counts[retriever].append(len(ids))

    for retriever in RETRIEVERS:
        missing = sorted(query_ids - set(runs[retriever]))
        extra = sorted(set(runs[retriever]) - query_ids)
        if missing or extra:
            raise ValueError(
                f"{retriever}: run must contain exactly the golden query IDs; "
                f"missing={missing[:10]}, extra={extra[:10]}"
            )
    metadata = {
        "records_by_retriever": record_counts,
        "result_count_min_by_retriever": {name: min(vals) for name, vals in result_counts.items()},
        "result_count_max_by_retriever": {name: max(vals) for name, vals in result_counts.items()},
    }
    return runs, metadata


def evaluate(
    *, run_path: Path, qrels_path: Path, query_path: Path, catalog_path: Path,
    output_dir: Path, k: int = 5, bootstrap_samples: int = 2000, seed: int = 20261202,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k must be >= 1")
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be >= 0")
    queries = read_jsonl(query_path)
    query_ids_list = [row.get("query_id") for row in queries]
    if len(query_ids_list) != len(set(query_ids_list)):
        raise ValueError("Duplicate query_id values in query_seeds.jsonl")
    query_ids = set(query_ids_list)
    approved = [row.get("query_id") for row in queries if row.get("query_status") == "approved"]
    if len(approved) != len(queries):
        raise ValueError(f"Only {len(approved)}/{len(queries)} queries have status=approved")

    incident_rows = read_jsonl(catalog_path)
    known_incidents = {row.get("incident_id") for row in incident_rows}
    qrels = load_qrels(qrels_path, query_ids, known_incidents)
    runs, run_metadata = load_runs(run_path, query_ids, known_incidents)

    retrieved_pairs = {
        (qid, iid)
        for retriever in RETRIEVERS
        for qid, ranked in runs[retriever].items()
        for iid in ranked
    }
    judged_pairs = {(qid, iid) for qid, values in qrels.items() for iid in values}
    unjudged_retrieved = sorted(retrieved_pairs - judged_pairs)
    if unjudged_retrieved:
        raise ValueError(
            f"{len(unjudged_retrieved)} retrieved query/incident pairs have no human qrel; "
            f"examples={unjudged_retrieved[:10]}. Missing judgments must not be treated as grade 0."
        )
    judged_not_retrieved = sorted(judged_pairs - retrieved_pairs)

    per_query_rows: list[dict[str, Any]] = []
    system_results: dict[str, dict[str, dict[str, Any]]] = {}
    system_summaries: dict[str, Any] = {}
    for retriever in RETRIEVERS:
        results_by_query: dict[str, dict[str, Any]] = {}
        for qid in query_ids_list:
            result = evaluate_query(runs[retriever][qid], qrels[qid], k)
            results_by_query[qid] = result
            per_query_rows.append({
                "query_id": qid, "retriever": retriever,
                **{key: result[key] for key in METRIC_KEYS},
                "judged_pool_size": result["judged_pool_size"],
                "judged_relevant_count": result["judged_relevant_count"],
                f"relevant_retrieved_at_{k}": result["relevant_retrieved_at_k"],
                "top_k_incident_ids": ";".join(result["top_k_incident_ids"]),
                "top_k_grades": ";".join(str(x) for x in result["top_k_grades"]),
            })
        system_results[retriever] = results_by_query
        summary: dict[str, Any] = {
            "queries_total": len(query_ids_list),
            "queries_with_relevant_judgments": sum(
                result["judged_relevant_count"] > 0 for result in results_by_query.values()
            ),
            "queries_without_relevant_judgments": sum(
                result["judged_relevant_count"] == 0 for result in results_by_query.values()
            ),
            "queries_scored_for_ndcg_and_recall": sum(
                result["ndcg"] is not None for result in results_by_query.values()
            ),
            "mean_judged_pool_size": sum(r["judged_pool_size"] for r in results_by_query.values()) / len(results_by_query),
            "mean_judged_relevant_per_query": sum(r["judged_relevant_count"] for r in results_by_query.values()) / len(results_by_query),
            "metrics": {},
        }
        for metric in METRIC_KEYS:
            values = [r[metric] for r in results_by_query.values() if r[metric] is not None]
            metric_summary: dict[str, Any] = {
                "mean": sum(values) / len(values) if values else None,
                "median": percentile(values, 0.5),
                "n": len(values),
            }
            if bootstrap_samples:
                metric_summary["bootstrap_95_ci"] = bootstrap_mean_ci(
                    values, samples=bootstrap_samples, seed=seed + RETRIEVERS.index(retriever) * 100 + METRIC_KEYS.index(metric),
                )
            summary["metrics"][f"{metric}@{k}" if metric != "mrr" else f"MRR@{k}"] = metric_summary
        system_summaries[retriever] = summary

    comparisons: dict[str, Any] = {}
    metric_names = [f"ndcg@{k}", f"recall@{k}", f"precision@{k}", f"hit_rate@{k}", f"MRR@{k}"]
    for left, right in (("dense", "bm25"), ("hybrid", "bm25"), ("hybrid", "dense")):
        label = f"{left}_minus_{right}"
        comparisons[label] = {}
        for metric, display_name in zip(METRIC_KEYS, metric_names):
            diffs = []
            for qid in query_ids_list:
                a = system_results[left][qid][metric]
                b = system_results[right][qid][metric]
                if a is not None and b is not None:
                    diffs.append(a - b)
            comparisons[label][display_name] = {
                "mean_paired_difference": sum(diffs) / len(diffs) if diffs else None,
                "n": len(diffs),
                "bootstrap_95_ci": bootstrap_mean_ci(
                    diffs, samples=bootstrap_samples,
                    seed=seed + 1000 + len(comparisons) * 100 + METRIC_KEYS.index(metric),
                ) if bootstrap_samples else None,
            }

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "retrieval_only",
        "top_k": k,
        "query_count": len(query_ids_list),
        "qrel_pair_count": len(judged_pairs),
        "retrieved_unique_query_incident_pairs": len(retrieved_pairs),
        "judged_pairs_not_in_any_top_10": len(judged_not_retrieved),
        "unjudged_retrieved_pairs": len(unjudged_retrieved),
        "retrieval_run_metadata": run_metadata,
        "input_sha256": {
            "retrieval_results": sha256_file(run_path),
            "relevance_judgments": sha256_file(qrels_path),
            "query_seeds": sha256_file(query_path),
        },
        "systems": system_summaries,
        "paired_comparisons": comparisons,
        "metric_definitions": {
            f"nDCG@{k}": "Graded gain=(2^grade-1); discount=log2(rank+1); ideal ranking uses all judged candidates for the query.",
            f"Recall@{k}": "Number of grade>0 incidents in top-k divided by all grade>0 incidents in the judged pooled set for that query.",
            f"Precision@{k}": "Number of grade>0 incidents in top-k divided by k.",
            f"HitRate@{k}": "1 if at least one grade>0 incident is in top-k, else 0.",
            f"MRR@{k}": "Reciprocal rank of the first grade>0 incident in top-k; 0 if none, undefined when no positive qrels exist.",
        },
        "limitations": [
            "Recall is measured against the judged pooled set (the union of BM25, Dense and Hybrid top-10 results), not every potentially relevant CSB case in the full corpus.",
            "A qrel with grade 0 is an explicit human judgment; a missing qrel is unknown and is treated as an evaluation error if a system retrieved it.",
            "These are retrieval metrics only. Reference causes/recommendations and answer correctness are evaluated separately.",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "retrieval_metrics_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = output_dir / "retrieval_metrics_per_query.csv"
    fields = list(per_query_rows[0]) if per_query_rows else []
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_query_rows)
    summary["outputs"] = {
        "summary_json": str(summary_path.relative_to(ROOT)) if ROOT in summary_path.parents else str(summary_path),
        "per_query_csv": str(csv_path.relative_to(ROOT)) if ROOT in csv_path.parents else str(csv_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--qrels", type=Path, default=DEFAULT_GOLDEN / "relevance_judgments.jsonl")
    parser.add_argument("--queries", type=Path, default=DEFAULT_GOLDEN / "query_seeds.jsonl")
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    result = evaluate(
        run_path=args.run, qrels_path=args.qrels, query_path=args.queries,
        catalog_path=args.catalog, output_dir=args.output_dir,
        k=args.k, bootstrap_samples=args.bootstrap_samples, seed=args.seed,
    )
    print(json.dumps({
        "query_count": result["query_count"],
        "qrel_pair_count": result["qrel_pair_count"],
        "retrieved_unique_query_incident_pairs": result["retrieved_unique_query_incident_pairs"],
        "systems": {
            name: {metric: values["mean"] for metric, values in item["metrics"].items()}
            for name, item in result["systems"].items()
        },
        "paired_comparisons": result["paired_comparisons"],
        "outputs": result["outputs"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
