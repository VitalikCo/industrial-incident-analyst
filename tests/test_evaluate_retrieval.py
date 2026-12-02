import json
from pathlib import Path

import pytest

from scripts.evaluate_retrieval import evaluate, evaluate_query


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_evaluate_query_uses_graded_ndcg_and_recall_against_all_positive_qrels():
    result = evaluate_query(
        ["A", "B", "C", "D", "E", "F"],
        {"A": 2, "B": 1, "C": 0, "D": 2, "E": 0, "F": 1},
        k=3,
    )
    assert result["ndcg"] == pytest.approx(
        (3 / 1 + 1 / 1.5849625007 + 0) /
        (3 / 1 + 3 / 1.5849625007 + 1 / 2)
    )
    assert result["recall"] == pytest.approx(2 / 4)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["hit_rate"] == 1.0
    assert result["mrr"] == 1.0


def make_inputs(tmp_path: Path, *, omit_qrel=False):
    queries = [{"query_id": "Q1", "query_status": "approved"}, {"query_id": "Q2", "query_status": "approved"}]
    incidents = [{"incident_id": x} for x in "ABCDE"]
    qrels = [
        {"query_id": "Q1", "incident_id": "A", "grade": 2},
        {"query_id": "Q1", "incident_id": "B", "grade": 1},
        {"query_id": "Q1", "incident_id": "C", "grade": 0},
        {"query_id": "Q2", "incident_id": "D", "grade": 2},
        {"query_id": "Q2", "incident_id": "E", "grade": 0},
    ]
    if omit_qrel:
        qrels = [row for row in qrels if not (row["query_id"] == "Q1" and row["incident_id"] == "B")]
    runs = []
    rankings = {
        "bm25": {"Q1": ["A", "B", "C"], "Q2": ["D", "E"]},
        "dense": {"Q1": ["B", "A", "C"], "Q2": ["E", "D"]},
        "hybrid": {"Q1": ["A", "C", "B"], "Q2": ["D", "E"]},
    }
    for method, by_query in rankings.items():
        for qid, ids in by_query.items():
            runs.append({"query_id": qid, "retriever": method, "results": [
                {"incident_id": iid, "rank": rank, "score": 1.0 / rank}
                for rank, iid in enumerate(ids, 1)
            ]})
    run_path, qrel_path, query_path, catalog_path = [tmp_path / x for x in ["runs.jsonl", "qrels.jsonl", "queries.jsonl", "catalog.jsonl"]]
    write_jsonl(run_path, runs)
    write_jsonl(qrel_path, qrels)
    write_jsonl(query_path, queries)
    write_jsonl(catalog_path, incidents)
    return run_path, qrel_path, query_path, catalog_path


def test_evaluate_writes_summary_and_paired_comparisons(tmp_path):
    run_path, qrel_path, query_path, catalog_path = make_inputs(tmp_path)
    summary = evaluate(
        run_path=run_path, qrels_path=qrel_path, query_path=query_path,
        catalog_path=catalog_path, output_dir=tmp_path / "out", k=2,
        bootstrap_samples=100, seed=17,
    )
    assert summary["query_count"] == 2
    assert summary["qrel_pair_count"] == 5
    assert summary["unjudged_retrieved_pairs"] == 0
    assert summary["systems"]["bm25"]["metrics"]["ndcg@2"]["mean"] == pytest.approx(1.0)
    assert summary["systems"]["bm25"]["metrics"]["recall@2"]["mean"] == pytest.approx(1.0)
    assert "hybrid_minus_bm25" in summary["paired_comparisons"]
    assert (tmp_path / "out/retrieval_metrics_summary.json").is_file()
    assert (tmp_path / "out/retrieval_metrics_per_query.csv").is_file()


def test_evaluate_fails_when_a_retrieved_pair_has_no_human_judgment(tmp_path):
    run_path, qrel_path, query_path, catalog_path = make_inputs(tmp_path, omit_qrel=True)
    with pytest.raises(ValueError, match="no human qrel"):
        evaluate(
            run_path=run_path, qrels_path=qrel_path, query_path=query_path,
            catalog_path=catalog_path, output_dir=tmp_path / "out", k=2,
            bootstrap_samples=0,
        )
