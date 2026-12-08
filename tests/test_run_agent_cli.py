"""CLI contract for ``scripts/run_agent.py``: ad-hoc ``--query-text`` vs batch ``--queries``.

The live agent is replaced by a fake so these tests never touch Qdrant, Ollama or a
reranker, and ``ROOT`` is redirected to ``tmp_path`` so no run artifacts are written
into the repository.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import run_agent
from retrieval.tracing import ModelTracer

ANSWER = {"similar_incidents": [], "limitations": [], "abstained": True}


class FakeAgent:
    """Records the queries the CLI hands to the orchestrator."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def run(self, query: dict, **kwargs):
        self.calls.append({"query": query, **kwargs})
        return {"query_id": query["query_id"], **ANSWER}


@pytest.fixture()
def cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[FakeAgent, Path]:
    agent = FakeAgent()
    monkeypatch.setattr(run_agent, "ROOT", tmp_path)
    monkeypatch.setattr(run_agent, "IndustrialIncidentAnalystAgent", lambda: agent)
    # In-memory tracer: nothing is appended to a trace sink, the summary still lands in tmp_path.
    monkeypatch.setattr(run_agent, "configure_tracer", lambda *args, **kwargs: ModelTracer())
    return agent, tmp_path


def _set_argv(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["run_agent.py", *argv])


def test_query_text_runs_a_single_adhoc_query(cli, monkeypatch, capsys) -> None:
    agent, root = cli
    _set_argv(
        monkeypatch,
        "--retriever",
        "dense",
        "--query-text",
        "A process vessel ruptured.",
        "--query-id",
        "adhoc-1",
        "--top-k",
        "3",
    )

    assert run_agent.main() == 0

    assert len(agent.calls) == 1
    assert agent.calls[0]["query"] == {
        "query_id": "adhoc-1",
        "query_text": "A process vessel ruptured.",
    }
    assert agent.calls[0]["strategy"] == "dense"
    assert agent.calls[0]["top_k"] == 3

    answers = root / "runs/answers/dense_adhoc_agent_answers.jsonl"
    assert json.loads(answers.read_text(encoding="utf-8").strip())["query_id"] == "adhoc-1"
    assert (root / "runs/answers/dense_adhoc_agent_failures.jsonl").is_file()
    assert (root / "runs/traces/dense_adhoc_agent_tracing_summary.json").is_file()
    # The batch artifacts of the same retriever stay untouched.
    assert not (root / "runs/answers/dense_agent_answers.jsonl").exists()
    # A human reads the ad-hoc answer, so the whole JSON object is printed.
    assert '"abstained": true' in capsys.readouterr().out


def test_query_id_defaults_to_adhoc(cli, monkeypatch) -> None:
    agent, _ = cli
    _set_argv(monkeypatch, "--query-text", "A process vessel ruptured.")

    assert run_agent.main() == 0

    assert agent.calls[0]["query"]["query_id"] == "adhoc"


def test_batch_mode_keeps_the_existing_paths(cli, monkeypatch) -> None:
    agent, root = cli
    seeds = root / "seeds.jsonl"
    seeds.write_text(
        json.dumps({"query_id": "Q001", "query_text": "A process vessel ruptured."}) + "\n",
        encoding="utf-8",
    )
    _set_argv(monkeypatch, "--retriever", "bm25", "--queries", str(seeds), "--limit", "1")

    assert run_agent.main() == 0

    assert agent.calls[0]["query"]["query_id"] == "Q001"
    assert (root / "runs/answers/bm25_agent_answers.jsonl").is_file()
    assert (root / "runs/traces/bm25_agent_tracing_summary.json").is_file()
    assert not (root / "runs/answers/bm25_adhoc_agent_answers.jsonl").exists()


@pytest.mark.parametrize(
    "argv",
    [
        ("--query-text", "A process vessel ruptured.", "--queries", "seeds.jsonl"),
        ("--query-id", "adhoc-1"),
        ("--query-text", "A process vessel ruptured.", "--query-ids", "Q001"),
        ("--query-text", "   "),
    ],
)
def test_invalid_argument_combinations_fail_before_any_run(
    cli, monkeypatch, capsys, argv
) -> None:
    agent, root = cli
    _set_argv(monkeypatch, *argv)

    with pytest.raises(SystemExit) as excinfo:
        run_agent.main()

    assert excinfo.value.code == 2
    assert agent.calls == []
    assert not (root / "runs").exists()