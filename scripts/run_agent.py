"""Run the deterministic Tools + Agent orchestration over query seeds.

Example:
    uv run python scripts/run_agent.py --retriever hybrid --limit 2
    uv run python scripts/run_agent.py --retriever bm25 --resume
    uv run python scripts/run_agent.py --retriever dense \
        --query-text "A batch vessel foamed over and released flammable gas."
"""
from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agents.incident_analyst import AgentExecutionError, IndustrialIncidentAnalystAgent
from retrieval.env import load_env_file
from retrieval.index import read_jsonl
from retrieval.tracing import configure_tracer, format_trace_line, summarize, trace_scope

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUERIES = ROOT / "data/golden/query_seeds.jsonl"
DEFAULT_QUERIES_LABEL = DEFAULT_QUERIES.relative_to(ROOT).as_posix()


def main() -> int:
    # A local .env is optional; exported variables and CLI flags keep precedence.
    load_env_file()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queries",
        type=Path,
        default=None,
        help=f"Path to query_seeds.jsonl (default: {DEFAULT_QUERIES_LABEL})",
    )
    parser.add_argument(
        "--query-text",
        default=None,
        help="Ad-hoc query text; runs exactly this one query instead of --queries",
    )
    parser.add_argument(
        "--query-id",
        default="adhoc",
        help="Query ID used with --query-text (default: adhoc)",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--failures", type=Path, default=None)
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chunk-cutoff", type=int, default=300)
    parser.add_argument("--recs-per-incident", type=int, default=3)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--query-ids", nargs="*", default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.query_text is not None and args.queries is not None:
        parser.error("--query-text and --queries are mutually exclusive")
    if args.query_text is None and args.query_id != "adhoc":
        parser.error("--query-id requires --query-text")
    if args.query_text is not None and args.query_ids:
        parser.error("--query-ids requires --queries")
    if args.query_text is not None and not args.query_text.strip():
        parser.error("--query-text must not be empty")

    adhoc = args.query_text is not None
    # An ad-hoc run gets its own artifact names so a one-off question never
    # overwrites the batch answers or truncates the batch trace file.
    label = f"{args.retriever}_adhoc" if adhoc else args.retriever
    output = args.output or ROOT / f"runs/answers/{label}_agent_answers.jsonl"
    failures = args.failures or ROOT / f"runs/answers/{label}_agent_failures.jsonl"
    traces = ROOT / f"runs/traces/{label}_agent_traces.jsonl"
    trace_summary = ROOT / f"runs/traces/{label}_agent_tracing_summary.json"
    if adhoc:
        queries = [{"query_id": args.query_id, "query_text": args.query_text}]
    else:
        queries = read_jsonl(args.queries or DEFAULT_QUERIES)
        if args.query_ids:
            selected = set(args.query_ids)
            queries = [row for row in queries if row["query_id"] in selected]
        if args.limit is not None:
            queries = queries[: args.limit]

    # One trace row per model call (chat/embeddings/rerank) with latency, tokens and cost.
    # Configure before constructing the agent: clients capture the tracer at init.
    tracer = configure_tracer(traces, append=args.resume)
    agent = IndustrialIncidentAnalystAgent()
    existing_ids: set[str] = set()
    if args.resume and output.is_file():
        existing_ids = {
            json.loads(line)["query_id"]
            for line in output.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }

    output.parent.mkdir(parents=True, exist_ok=True)
    failures.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    succeeded = failed = abstained = 0
    with (
        output.open(mode, encoding="utf-8") as out_stream,
        failures.open(mode, encoding="utf-8") as fail_stream,
    ):
        for query in queries:
            qid = query["query_id"]
            if qid in existing_ids:
                print(f"{qid}: skipped (already answered)")
                continue
            try:
                with trace_scope(qid):
                    answer = agent.run(
                        query,
                        strategy=args.retriever,
                        top_k=args.top_k,
                        chunk_cutoff=args.chunk_cutoff,
                        recommendations_per_incident=args.recs_per_incident,
                        rerank=not args.no_rerank,
                    )
            except AgentExecutionError as exc:
                failed += 1
                fail_stream.write(
                    json.dumps(
                        {
                            "query_id": qid,
                            "error": {
                                "code": exc.error.code.value,
                                "message": exc.error.message,
                                "retryable": exc.error.retryable,
                                "details": exc.error.details,
                            },
                            "failed_at_utc": datetime.now(UTC).isoformat(),
                        },
                        ensure_ascii=False,
                    ) + "\n"
                )
                fail_stream.flush()
                print(f"{qid}: FAILED - {exc}")
                continue
            except Exception as exc:  # noqa: BLE001 - keep the batch running after a failed query
                failed += 1
                fail_stream.write(
                    json.dumps(
                        {
                            "query_id": qid,
                            "error": {
                                "code": "INTERNAL_ERROR",
                                "message": str(exc)[:500],
                                "retryable": False,
                            },
                            "failed_at_utc": datetime.now(UTC).isoformat(),
                        },
                        ensure_ascii=False,
                    ) + "\n"
                )
                fail_stream.flush()
                print(f"{qid}: FAILED - {type(exc).__name__}: {exc}")
                continue

            out_stream.write(json.dumps(answer, ensure_ascii=False) + "\n")
            out_stream.flush()
            succeeded += 1
            abstained += int(answer["abstained"])
            print(
                f"{qid}: {len(answer['similar_incidents'])} incidents, "
                f"abstained={answer['abstained']} | "
                f"{format_trace_line(summarize(tracer.records_for(qid)))}"
            )
            if adhoc:
                # One-off questions are read by a human, so show the whole answer.
                print(json.dumps(answer, indent=2, ensure_ascii=False))

    summary: dict[str, Any] = {
        "mode": "adhoc" if adhoc else "batch",
        "queries_requested": len(queries),
        "succeeded": succeeded,
        "failed": failed,
        "abstained": abstained,
        "retriever": args.retriever,
        "queries": "ad-hoc query text" if adhoc else str(args.queries or DEFAULT_QUERIES),
        "output": str(output),
        "failures": str(failures),
        "traces": str(traces),
        "trace_summary": str(trace_summary),
        "tracing": tracer.summary(),
        "finished_at_utc": datetime.now(UTC).isoformat(),
    }
    tracer.write_summary(trace_summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
