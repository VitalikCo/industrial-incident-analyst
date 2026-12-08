"""Score BM25, Dense and Hybrid answers with an LLM judge.

The judge returns discrete labels only: 0/1/2 grades, dimension flags, per-claim
verdicts and a one-sentence justification. Every mean and rate in the output is
computed here from those labels, never by the model.

Run from the project root:
    uv run python scripts/evaluate_answers_llm_judge.py
    uv run python scripts/evaluate_answers_llm_judge.py --limit 2 --retrievers hybrid
    uv run python scripts/evaluate_answers_llm_judge.py --metrics incident_relevance
    uv run python scripts/evaluate_answers_llm_judge.py --resume --workers 4

Outputs:
    runs/evaluation/llm_judge_scores.jsonl   one row per retriever, query and metric
    runs/evaluation/llm_judge_summary.json   per-retriever means for each metric
"""
from __future__ import annotations

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from retrieval.env import load_env_file
from retrieval.judge import (
    DEFAULT_CATALOG,
    DEFAULT_PAGES,
    DEFAULT_RECOMMENDATIONS,
    DEFAULT_REFERENCE,
    GROUNDING_SYSTEM,
    RECOMMENDATION_SYSTEM,
    RELEVANCE_SYSTEM,
    UNSUPPORTED_VERDICTS,
    GroundingResponse,
    IncidentResolver,
    RecommendationResponse,
    RelevanceResponse,
    align_judgments,
    align_recommendations,
    build_grounding_user_prompt,
    build_recommendation_user_prompt,
    build_relevance_user_prompt,
    iter_jsonl,
    judge_with_retry,
    load_catalog,
    load_pages,
    load_recommendations,
    resolve_answer_incidents,
)
from retrieval.llm import JudgeClient
from retrieval.tracing import configure_tracer, format_trace_line, trace_scope
from retrieval.tracing import summarize as summarize_tracing

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANSWERS_DIR = ROOT / "runs/answers"
DEFAULT_OUTPUT_DIR = ROOT / "runs/evaluation"
RETRIEVERS = ("bm25", "dense", "hybrid")
METRICS = ("incident_relevance", "recommendation_transferability", "evidence_grounding")


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def score_incident_relevance(
    client: Any,
    query_text: str,
    incidents: list[dict[str, Any]],
    reference: dict[str, Any],
    *,
    include_reference_match_reason: bool,
) -> dict[str, Any]:
    """Grade every returned incident 0/1/2 against the reference and the rubric."""
    user = build_relevance_user_prompt(
        query_text,
        incidents,
        reference,
        include_reference_match_reason=include_reference_match_reason,
    )
    response = judge_with_retry(client, RELEVANCE_SYSTEM, user, RelevanceResponse)
    aligned = align_judgments(response.incidents, incidents)
    scored: list[dict[str, Any]] = []
    for incident, judgment in zip(incidents, aligned):
        scored.append(
            {
                "title": incident["title"],
                "incident_id": incident["incident_id"],
                "resolution": incident["resolution"],
                "in_reference": incident["in_reference"],
                "grade": judgment.grade if judgment else None,
                "dimensions": judgment.dimensions if judgment else {},
                "justification": judgment.justification if judgment else "",
            }
        )
    grades = [item["grade"] for item in scored if item["grade"] is not None]
    return {"incidents": scored, "mean_grade": mean(grades)}


def score_recommendation_transferability(
    client: Any,
    query_text: str,
    incidents: list[dict[str, Any]],
    recommendations: dict[str, dict[str, Any]],
    reference: dict[str, Any],
) -> dict[str, Any]:
    """Judge how transferable each cited recommendation is to the new incident."""
    user = build_recommendation_user_prompt(query_text, incidents, recommendations, reference)
    response = judge_with_retry(client, RECOMMENDATION_SYSTEM, user, RecommendationResponse)
    aligned = align_recommendations(response.recommendations, incidents)
    scored: list[dict[str, Any]] = []
    for incident, cited, judgment in aligned:
        scored.append(
            {
                "incident": incident["title"],
                "incident_id": incident["incident_id"],
                "recommendation_id": cited.get("id"),
                "system_topic": cited.get("topic"),
                "transferability": judgment.transferability if judgment else None,
                "topic_faithful": judgment.topic_faithful if judgment else None,
                "justification": judgment.justification if judgment else "",
            }
        )
    values = [item["transferability"] for item in scored if item["transferability"] is not None]
    faithful = [item["topic_faithful"] for item in scored if item["topic_faithful"] is not None]
    return {
        "recommendations": scored,
        "mean_transferability": mean(values),
        "topic_faithful_rate": mean([1.0 if flag else 0.0 for flag in faithful]),
    }


def score_evidence_grounding(
    client: Any,
    query_text: str,
    incidents: list[dict[str, Any]],
    pages: dict[tuple[str, int], dict[str, Any]],
    *,
    max_page_chars: int,
) -> dict[str, Any]:
    """Check every match_reason claim against the cited report page text."""
    user = build_grounding_user_prompt(
        query_text, incidents, pages, max_page_chars=max_page_chars
    )
    response = judge_with_retry(client, GROUNDING_SYSTEM, user, GroundingResponse)
    aligned = align_judgments(response.incidents, incidents)
    scored: list[dict[str, Any]] = []
    for incident, judgment in zip(incidents, aligned):
        claims = (
            [
                {"claim": claim.claim, "verdict": claim.verdict, "citation": claim.citation}
                for claim in judgment.claims
            ]
            if judgment
            else []
        )
        scored.append(
            {
                "title": incident["title"],
                "incident_id": incident["incident_id"],
                "grounding_score": judgment.grounding_score if judgment else None,
                "claims": claims,
                "unsupported_claims": [
                    claim["claim"]
                    for claim in claims
                    if claim["verdict"] in UNSUPPORTED_VERDICTS
                ],
            }
        )
    scores = [item["grounding_score"] for item in scored if item["grounding_score"] is not None]
    all_claims = [claim for item in scored for claim in item["claims"]]
    unsupported = [claim for claim in all_claims if claim["verdict"] in UNSUPPORTED_VERDICTS]
    return {
        "incidents": scored,
        "mean_grounding": mean(scores),
        "unsupported_claim_rate": len(unsupported) / len(all_claims) if all_claims else None,
    }


def aggregate(metric: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute the summary block for one metric and one retriever."""
    if metric == "incident_relevance":
        grades = [
            incident["grade"]
            for row in rows
            for incident in row.get("incidents") or []
            if incident.get("grade") is not None
        ]
        return {"mean_grade": mean(grades), "n_incidents": len(grades), "n_queries": len(rows)}
    if metric == "recommendation_transferability":
        values = [
            item["transferability"]
            for row in rows
            for item in row.get("recommendations") or []
            if item.get("transferability") is not None
        ]
        faithful = [
            item["topic_faithful"]
            for row in rows
            for item in row.get("recommendations") or []
            if item.get("topic_faithful") is not None
        ]
        return {
            "mean_transferability": mean(values),
            "topic_faithful_rate": mean([1.0 if flag else 0.0 for flag in faithful]),
            "n_recommendations": len(values),
            "n_queries": len(rows),
        }
    scores = [
        incident["grounding_score"]
        for row in rows
        for incident in row.get("incidents") or []
        if incident.get("grounding_score") is not None
    ]
    claims = [
        claim
        for row in rows
        for incident in row.get("incidents") or []
        for claim in incident.get("claims") or []
    ]
    unsupported = [claim for claim in claims if claim["verdict"] in UNSUPPORTED_VERDICTS]
    return {
        "mean_grounding": mean(scores),
        "unsupported_claim_rate": len(unsupported) / len(claims) if claims else None,
        "n_incidents": len(scores),
        "n_claims": len(claims),
        "n_queries": len(rows),
    }


def summarize(
    rows: list[dict[str, Any]],
    retrievers: list[str],
    metrics: list[str],
    query_count: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "query_count": query_count,
        "metrics": {},
        "failed_calls": {},
    }
    for metric in metrics:
        summary["metrics"][metric] = {}
        for retriever in retrievers:
            subset = [
                row
                for row in rows
                if row.get("metric") == metric
                and row.get("retriever") == retriever
                and "error" not in row
            ]
            summary["metrics"][metric][retriever] = aggregate(metric, subset)
    for retriever in retrievers:
        summary["failed_calls"][retriever] = sum(
            1 for row in rows if row.get("retriever") == retriever and "error" in row
        )
    return summary


def main() -> int:
    # A local .env is optional; exported variables and CLI flags keep precedence.
    load_env_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answers-dir", type=Path, default=DEFAULT_ANSWERS_DIR)
    parser.add_argument(
        "--agent",
        choices=["yes", "no"],
        default="yes",
        help="Judge agent answers ({retriever}_agent_answers.jsonl) or plain "
        "answers ({retriever}_answers.jsonl). Default: yes",
    )
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--recommendations", type=Path, default=DEFAULT_RECOMMENDATIONS)
    parser.add_argument("--pages", type=Path, default=DEFAULT_PAGES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--traces",
        type=Path,
        default=None,
        help="Trace JSONL path (default: <output-dir>/llm_judge_traces.jsonl)",
    )
    parser.add_argument("--retrievers", nargs="+", choices=RETRIEVERS, default=list(RETRIEVERS))
    parser.add_argument("--metrics", nargs="+", choices=METRICS, default=list(METRICS))
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N queries")
    parser.add_argument("--query-ids", nargs="*", default=None, help="Process only these query IDs")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent judge calls")
    parser.add_argument("--resume", action="store_true", help="Skip rows already in the scores file")
    parser.add_argument(
        "--reference-context",
        choices=["causes", "match_reason"],
        default="match_reason",
        help="How much of the human reference the relevance judge sees",
    )
    parser.add_argument("--max-page-chars", type=int, default=2000)
    parser.add_argument("--base-url", default=None, help="Override JUDGE_BASE_URL")
    parser.add_argument("--model", default=None, help="Override JUDGE_MODEL")
    parser.add_argument("--api-key", default=None, help="Override JUDGE_API_KEY")
    args = parser.parse_args()

    reference = {row["query_id"]: row for row in iter_jsonl(args.reference)}
    resolver = IncidentResolver(load_catalog(args.catalog))
    recommendations = (
        load_recommendations(args.recommendations)
        if "recommendation_transferability" in args.metrics
        else {}
    )
    answers_suffix = "_agent_answers" if args.agent == "yes" else "_answers"
    answers = {
        name: {
            row["query_id"]: row
            for row in iter_jsonl(args.answers_dir / f"{name}{answers_suffix}.jsonl")
        }
        for name in args.retrievers
    }

    query_ids = [
        query_id
        for query_id in reference
        if any(query_id in answers[name] for name in args.retrievers)
    ]
    if args.query_ids:
        wanted = set(args.query_ids)
        query_ids = [query_id for query_id in query_ids if query_id in wanted]
    if args.limit is not None:
        query_ids = query_ids[: args.limit]

    tasks = [
        (retriever, query_id, answers[retriever][query_id])
        for retriever in args.retrievers
        for query_id in query_ids
        if query_id in answers[retriever]
    ]

    resolved: dict[tuple[str, str], list[dict[str, Any]]] = {}
    wanted_pages: set[tuple[str, int]] = set()
    for retriever, query_id, answer in tasks:
        incidents = resolve_answer_incidents(answer, reference[query_id], resolver)
        resolved[(retriever, query_id)] = incidents
        for incident in incidents:
            wanted_pages.update(incident["cited_pages"])
    pages = load_pages(args.pages, wanted_pages) if "evidence_grounding" in args.metrics else {}

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "llm_judge_scores.jsonl"
    summary_path = output_dir / "llm_judge_summary.json"
    # Traces live next to the evaluation outputs, so a custom --output-dir keeps them together.
    traces = args.traces or output_dir / "llm_judge_traces.jsonl"
    trace_summary = traces.with_name(f"{traces.stem}_summary.json")

    done: set[tuple[str, str, str]] = set()
    if args.resume and scores_path.is_file():
        for row in iter_jsonl(scores_path):
            if "error" not in row:
                done.add((row["retriever"], row["query_id"], row["metric"]))

    work = [
        (retriever, query_id, metric)
        for retriever, query_id, _ in tasks
        for metric in args.metrics
        if (retriever, query_id, metric) not in done
    ]

    # Trace every judge call (the only paid model); configure before the client is built.
    tracer = configure_tracer(traces, append=args.resume)
    client = JudgeClient(base_url=args.base_url, model=args.model, api_key=args.api_key)

    def run(item: tuple[str, str, str]) -> dict[str, Any]:
        retriever, query_id, metric = item
        incidents = resolved[(retriever, query_id)]
        query_text = reference[query_id]["query_text"]
        try:
            # Each judge call is traced; the trace id ties the call to its task so
            # cost can be reported per retriever, query and metric.
            with trace_scope(f"{retriever}/{query_id}/{metric}"):
                if metric == "incident_relevance":
                    payload = score_incident_relevance(
                        client,
                        query_text,
                        incidents,
                        reference[query_id],
                        include_reference_match_reason=args.reference_context == "match_reason",
                    )
                elif metric == "recommendation_transferability":
                    payload = score_recommendation_transferability(
                        client, query_text, incidents, recommendations, reference[query_id]
                    )
                else:
                    payload = score_evidence_grounding(
                        client, query_text, incidents, pages, max_page_chars=args.max_page_chars
                    )
        except Exception as exc:  # noqa: BLE001 - record the failure and continue
            return {
                "retriever": retriever,
                "query_id": query_id,
                "metric": metric,
                "error": str(exc),
            }
        return {"retriever": retriever, "query_id": query_id, "metric": metric, **payload}

    lock = threading.Lock()
    with scores_path.open("a" if args.resume else "w", encoding="utf-8") as stream:

        def handle(row: dict[str, Any]) -> None:
            with lock:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                status = "FAILED" if "error" in row else "ok"
                trace_id = f"{row['retriever']}/{row['query_id']}/{row['metric']}"
                print(
                    f"{row['retriever']}/{row['query_id']}/{row['metric']}: {status} | "
                    f"{format_trace_line(summarize_tracing(tracer.records_for(trace_id)))}"
                )

        if args.workers > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(run, item) for item in work]
                for future in as_completed(futures):
                    handle(future.result())
        else:
            for item in work:
                handle(run(item))

    summary = summarize(
        list(iter_jsonl(scores_path)), args.retrievers, args.metrics, len(query_ids)
    )
    # Cost and latency of the judge calls made by this process. With --resume these
    # cover the resumed work only; earlier rows are still in the trace file.
    summary["tracing"] = tracer.summary()
    summary["tracing_by_retriever"] = {
        retriever: summarize_tracing(
            [
                record
                for record in tracer.records()
                if record.trace_id.startswith(f"{retriever}/")
            ]
        )
        for retriever in args.retrievers
    }
    summary["traces"] = str(traces)
    summary["trace_summary"] = str(trace_summary)
    tracer.write_summary(trace_summary)
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




