"""Unit tests for the LLM-as-a-judge scoring helpers and the evaluation script.

No network access: every judge call is served by a fake client.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import evaluate_answers_llm_judge as judge_script
import pytest
from retrieval.judge import (
    GROUNDING_SYSTEM,
    RECOMMENDATION_SYSTEM,
    RELEVANCE_SYSTEM,
    ClaimJudgment,
    GroundingJudgment,
    GroundingResponse,
    IncidentResolver,
    RecommendationJudgment,
    RecommendationResponse,
    RelevanceJudgment,
    RelevanceResponse,
    align_judgments,
    align_recommendations,
    build_grounding_user_prompt,
    build_recommendation_user_prompt,
    build_relevance_user_prompt,
    judge_with_retry,
    parse_citations,
    resolve_answer_incidents,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class FakeJudge:
    """Serves canned judge replies and records the prompts it received."""

    def __init__(self, replies: list[Any]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def chat_json(self, system: str, user: str) -> dict[str, Any]:
        self.calls.append((system, user))
        if not self.replies:
            raise AssertionError("unexpected judge call")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def catalog() -> dict[str, dict[str, Any]]:
    return {
        "INC_BATCH": {
            "incident_id": "INC_BATCH",
            "titles": ["Batch Reactor Explosion"],
            "document_ids": ["CSB-0002"],
        },
        "INC_DUST": {
            "incident_id": "INC_DUST",
            "titles": ["Dust Collector Deflagration"],
            "document_ids": ["CSB-0004"],
        },
        "INC_TWIN_A": {
            "incident_id": "INC_TWIN_A",
            "titles": ["Twin Plant Incident"],
            "document_ids": ["CSB-0009"],
        },
        "INC_TWIN_B": {
            "incident_id": "INC_TWIN_B",
            "titles": ["Twin Plant Incident"],
            "document_ids": ["CSB-0010"],
        },
        "INC_REFINERY_A": {
            "incident_id": "INC_REFINERY_A",
            "titles": ["Refinery Crude Unit Fire"],
            "document_ids": ["CSB-0020"],
        },
        "INC_REFINERY_B": {
            "incident_id": "INC_REFINERY_B",
            "titles": ["Refinery Crude Unit Explosion"],
            "document_ids": ["CSB-0020"],
        },
    }


@pytest.fixture
def reference() -> dict[str, Any]:
    return {
        "query_id": "Q001",
        "query_text": "A runaway reaction over-pressurised a batch vessel and caused a fire.",
        "abstained": False,
        "historical_incidents": [
            {
                "incident_id": "INC_BATCH",
                "title": "Batch Reactor Explosion",
                "relevance_grade": 2,
                "relevance_dimensions": {
                    "substance_or_hazard": "match",
                    "equipment_or_process": "match",
                    "failure_mechanism": "match",
                    "event_sequence": "match",
                    "recommendation_transferability": "partial",
                },
                "match_reason": "Both involve a runaway exothermic reaction in a batch vessel.",
                "documented_causes": [
                    {
                        "claim": (
                            "The CSB determined that a runaway reaction over-pressurised the vessel."
                        )
                    }
                ],
                "recommendations": [],
            }
        ],
        "limitations": [],
    }


@pytest.fixture
def answer() -> dict[str, Any]:
    return {
        "query_id": "Q001",
        "similar_incidents": [
            {
                "incident": "Batch Reactor Explosion",
                "match_reason": "Both involve a runaway reaction in a batch vessel.",
                "related_recommendations": [
                    {"id": "2008-8-I-WV-R1", "topic": "Reactive hazard reviews"}
                ],
                "evidence_sources": ["CSB-0002 p.3 (Analysis)"],
            },
            {
                "incident": "Dust Collector Deflagration",
                "match_reason": "Both involve an industrial fire.",
                "related_recommendations": [],
                "evidence_sources": ["CSB-0004 p.2 (Incident Description)"],
            },
        ],
        "limitations": [],
        "abstained": False,
    }


@pytest.fixture
def pages() -> dict[tuple[str, int], dict[str, Any]]:
    return {
        ("CSB-0002", 3): {
            "document_id": "CSB-0002",
            "page": 3,
            "section_path_end": ["Analysis"],
            "text": (
                "A runaway chemical reaction inside a pressure vessel caused overpressure "
                "and rupture."
            ),
        },
        ("CSB-0004", 2): {
            "document_id": "CSB-0004",
            "page": 2,
            "section_path_end": ["Incident Description"],
            "text": "A combustible dust deflagration occurred inside a dust collector.",
        },
    }


@pytest.fixture
def recommendations() -> dict[str, dict[str, Any]]:
    return {
        "2008-8-I-WV-R1": {
            "recommendation_id": "2008-8-I-WV-R1",
            "text": "Improve reactive-chemistry hazard reviews for pressure vessels.",
            "status": "Closed",
            "recipient_name": "Industry",
            "date_issued": "2009-01-01",
        }
    }


def test_parse_citations_splits_pages_and_other_sources() -> None:
    pages, unparsed = parse_citations(
        ["CSB-0002 p.3 (Analysis)", "CSB Recommendation 2008-8-I-WV-R1", "CSB-0004 p.12"]
    )
    assert pages == {("CSB-0002", 3), ("CSB-0004", 12)}
    assert unparsed == ["CSB Recommendation 2008-8-I-WV-R1"]


def test_resolver_exact_title(catalog: dict[str, dict[str, Any]]) -> None:
    resolver = IncidentResolver(catalog)
    assert resolver.resolve("Batch Reactor Explosion", set(), set()) == (
        "INC_BATCH",
        "title_exact",
    )


def test_resolver_duplicate_title_uses_cited_document(catalog: dict[str, dict[str, Any]]) -> None:
    resolver = IncidentResolver(catalog)
    incident_id, method = resolver.resolve("Twin Plant Incident", {"CSB-0010"}, set())
    assert (incident_id, method) == ("INC_TWIN_B", "document")


def test_resolver_fuzzy_title(catalog: dict[str, dict[str, Any]]) -> None:
    resolver = IncidentResolver(catalog)
    # CSB-0020 is shared by two incidents, so the title has to break the tie.
    incident_id, method = resolver.resolve("Refinery Crude Unit Fire Incident", {"CSB-0020"}, set())
    assert (incident_id, method) == ("INC_REFINERY_A", "fuzzy")


def test_resolver_unresolved_without_title_or_documents(
    catalog: dict[str, dict[str, Any]],
) -> None:
    resolver = IncidentResolver(catalog)
    assert resolver.resolve("Unknown Plant Fire", set(), set()) == (None, "unresolved")


def test_resolve_answer_incidents_marks_reference_membership(
    answer: dict[str, Any], reference: dict[str, Any], catalog: dict[str, dict[str, Any]]
) -> None:
    resolved = resolve_answer_incidents(answer, reference, IncidentResolver(catalog))
    assert [item["incident_id"] for item in resolved] == ["INC_BATCH", "INC_DUST"]
    assert [item["in_reference"] for item in resolved] == [True, False]
    assert resolved[0]["cited_pages"] == [("CSB-0002", 3)]


def test_relevance_prompt_contains_context_and_withholds_grade(
    answer: dict[str, Any], reference: dict[str, Any], catalog: dict[str, dict[str, Any]]
) -> None:
    incidents = resolve_answer_incidents(answer, reference, IncidentResolver(catalog))
    prompt = build_relevance_user_prompt(
        reference["query_text"], incidents, reference, include_reference_match_reason=True
    )
    assert reference["query_text"] in prompt
    assert "Batch Reactor Explosion" in prompt
    assert "runaway reaction over-pressurised the vessel" in prompt
    assert "NOT IN REFERENCE" in prompt
    assert "Dust Collector Deflagration" in prompt
    # The human grade must not leak into the prompt.
    assert "relevance_grade" not in prompt
    # The retriever identity must stay blinded.
    assert "hybrid" not in prompt.lower()
    assert "bm25" not in prompt.lower()


def test_relevance_prompt_can_hide_reference_match_reason(
    answer: dict[str, Any], reference: dict[str, Any], catalog: dict[str, dict[str, Any]]
) -> None:
    incidents = resolve_answer_incidents(answer, reference, IncidentResolver(catalog))
    prompt = build_relevance_user_prompt(
        reference["query_text"], incidents, reference, include_reference_match_reason=False
    )
    assert "human_match_reason" not in prompt
    assert "documented_cause" in prompt


def test_recommendation_prompt_includes_full_recommendation_text(
    answer: dict[str, Any],
    reference: dict[str, Any],
    catalog: dict[str, dict[str, Any]],
    recommendations: dict[str, dict[str, Any]],
) -> None:
    incidents = resolve_answer_incidents(answer, reference, IncidentResolver(catalog))
    prompt = build_recommendation_user_prompt(
        reference["query_text"], incidents, recommendations, reference
    )
    assert "2008-8-I-WV-R1" in prompt
    assert "Improve reactive-chemistry hazard reviews for pressure vessels." in prompt
    assert "Reactive hazard reviews" in prompt
    assert "status: Closed" in prompt


def test_grounding_prompt_includes_cited_page_text(
    answer: dict[str, Any],
    reference: dict[str, Any],
    catalog: dict[str, dict[str, Any]],
    pages: dict[tuple[str, int], dict[str, Any]],
) -> None:
    incidents = resolve_answer_incidents(answer, reference, IncidentResolver(catalog))
    prompt = build_grounding_user_prompt(reference["query_text"], incidents, pages)
    assert "[CSB-0002 p.3 (Analysis)]" in prompt
    assert "A runaway chemical reaction inside a pressure vessel" in prompt
    assert "[CSB-0004 p.2 (Incident Description)]" in prompt


def test_grounding_prompt_marks_missing_page_text(
    answer: dict[str, Any], reference: dict[str, Any], catalog: dict[str, dict[str, Any]]
) -> None:
    incidents = resolve_answer_incidents(answer, reference, IncidentResolver(catalog))
    prompt = build_grounding_user_prompt(reference["query_text"], incidents, {})
    assert "(page text unavailable)" in prompt


def test_judge_with_retry_rejects_out_of_range_grade() -> None:
    client = FakeJudge([{"incidents": [{"title": "X", "grade": 3, "dimensions": {}}]}])
    with pytest.raises(RuntimeError, match="failed validation"):
        judge_with_retry(client, RELEVANCE_SYSTEM, "prompt", RelevanceResponse, attempts=1)


def test_judge_with_retry_retries_then_succeeds() -> None:
    client = FakeJudge(
        [
            {"incidents": [{"title": "X", "grade": 9, "dimensions": {}}]},
            {"incidents": [{"title": "X", "grade": 1, "dimensions": {}}]},
        ]
    )
    response = judge_with_retry(client, RELEVANCE_SYSTEM, "prompt", RelevanceResponse)
    assert response.incidents[0].grade == 1
    assert len(client.calls) == 2


def test_relevance_judgment_normalizes_dimension_aliases() -> None:
    judgment = RelevanceJudgment(
        title="X",
        grade=2,
        dimensions={
            "substance_or_hazard": "Match",
            "equipment_or_process": "partial match",
            "failure_mechanism": "no match",
            "event_sequence": "none",
            "recommendation_transferability": "partial",
        },
    )
    assert judgment.dimensions == {
        "substance_or_hazard": "match",
        "equipment_or_process": "partial",
        "failure_mechanism": "no_match",
        "event_sequence": "no_match",
        "recommendation_transferability": "partial",
    }


def test_relevance_judgment_defaults_missing_dimensions_to_no_match() -> None:
    judgment = RelevanceJudgment(title="X", grade=1)
    assert set(judgment.dimensions.values()) == {"no_match"}


def test_grounding_judgment_rejects_unknown_verdict() -> None:
    with pytest.raises(ValueError):
        ClaimJudgment(claim="c", verdict="maybe")


def test_grounding_judgment_accepts_known_verdicts() -> None:
    judgment = GroundingJudgment(
        title="X",
        grounding_score=1,
        claims=[
            ClaimJudgment(claim="a", verdict="supported"),
            ClaimJudgment(claim="b", verdict="partially supported"),
            ClaimJudgment(claim="c", verdict="contradicted"),
        ],
    )
    assert [claim.verdict for claim in judgment.claims] == [
        "supported",
        "partially_supported",
        "contradicted",
    ]


def test_system_prompts_define_the_scoring_scales() -> None:
    assert "0 - Not meaningfully relevant" in RELEVANCE_SYSTEM
    assert "2 - Strongly relevant" in RELEVANCE_SYSTEM
    assert "0 - Not transferable" in RECOMMENDATION_SYSTEM
    assert "2 - Directly actionable" in RECOMMENDATION_SYSTEM
    assert "contradicted" in GROUNDING_SYSTEM
    assert "2 - every material factual claim is supported" in GROUNDING_SYSTEM


def test_recommendation_response_rejects_out_of_range_transferability() -> None:
    with pytest.raises(ValueError):
        RecommendationResponse.model_validate(
            {
                "recommendations": [
                    {"recommendation_id": "R1", "transferability": 5, "topic_faithful": True}
                ]
            }
        )


def test_grounding_response_rejects_out_of_range_score() -> None:
    with pytest.raises(ValueError):
        GroundingResponse.model_validate(
            {"incidents": [{"title": "X", "grounding_score": 4, "claims": []}]}
        )


def test_align_judgments_matches_by_title_then_position() -> None:
    incidents = [{"title": "Alpha"}, {"title": "Beta"}]
    judgments = [
        RelevanceJudgment(title="Beta", grade=1),
        RelevanceJudgment(title="Alpha", grade=2),
    ]
    aligned = align_judgments(judgments, incidents)
    assert [item.grade for item in aligned] == [2, 1]


def test_align_recommendations_matches_by_id() -> None:
    incidents = [{"title": "Alpha", "recommendations": [{"id": "R1"}, {"id": "R2"}]}]
    judgments = [
        RecommendationJudgment(recommendation_id="R2", transferability=0, topic_faithful=False),
        RecommendationJudgment(recommendation_id="R1", transferability=2, topic_faithful=True),
    ]
    aligned = align_recommendations(judgments, incidents)
    assert [(cited["id"], item.transferability) for _, cited, item in aligned] == [
        ("R1", 2),
        ("R2", 0),
    ]


def test_score_incident_relevance_computes_mean_from_labels(
    answer: dict[str, Any], reference: dict[str, Any], catalog: dict[str, dict[str, Any]]
) -> None:
    incidents = resolve_answer_incidents(answer, reference, IncidentResolver(catalog))
    client = FakeJudge(
        [
            {
                "incidents": [
                    {"title": "Batch Reactor Explosion", "grade": 2, "justification": "same"},
                    {"title": "Dust Collector Deflagration", "grade": 0, "justification": "no"},
                ]
            }
        ]
    )
    row = judge_script.score_incident_relevance(
        client,
        reference["query_text"],
        incidents,
        reference,
        include_reference_match_reason=True,
    )
    assert row["mean_grade"] == 1.0
    assert [item["grade"] for item in row["incidents"]] == [2, 0]
    assert [item["in_reference"] for item in row["incidents"]] == [True, False]


def test_score_recommendation_transferability_computes_rates(
    answer: dict[str, Any],
    reference: dict[str, Any],
    catalog: dict[str, dict[str, Any]],
    recommendations: dict[str, dict[str, Any]],
) -> None:
    incidents = resolve_answer_incidents(answer, reference, IncidentResolver(catalog))
    client = FakeJudge(
        [
            {
                "recommendations": [
                    {
                        "incident": "Batch Reactor Explosion",
                        "recommendation_id": "2008-8-I-WV-R1",
                        "transferability": 2,
                        "topic_faithful": True,
                        "justification": "applies",
                    }
                ]
            }
        ]
    )
    row = judge_script.score_recommendation_transferability(
        client, reference["query_text"], incidents, recommendations, reference
    )
    assert row["mean_transferability"] == 2.0
    assert row["topic_faithful_rate"] == 1.0
    assert row["recommendations"][0]["recommendation_id"] == "2008-8-I-WV-R1"


def test_score_evidence_grounding_computes_unsupported_rate(
    answer: dict[str, Any],
    reference: dict[str, Any],
    catalog: dict[str, dict[str, Any]],
    pages: dict[tuple[str, int], dict[str, Any]],
) -> None:
    incidents = resolve_answer_incidents(answer, reference, IncidentResolver(catalog))
    client = FakeJudge(
        [
            {
                "incidents": [
                    {
                        "title": "Batch Reactor Explosion",
                        "grounding_score": 2,
                        "claims": [
                            {
                                "claim": "runaway reaction",
                                "verdict": "supported",
                                "citation": "CSB-0002 p.3",
                            }
                        ],
                    },
                    {
                        "title": "Dust Collector Deflagration",
                        "grounding_score": 0,
                        "claims": [
                            {
                                "claim": "industrial fire",
                                "verdict": "unsupported",
                                "citation": "CSB-0004 p.2",
                            }
                        ],
                    },
                ]
            }
        ]
    )
    row = judge_script.score_evidence_grounding(
        client, reference["query_text"], incidents, pages, max_page_chars=2000
    )
    assert row["mean_grounding"] == 1.0
    assert row["unsupported_claim_rate"] == 0.5
    assert row["incidents"][1]["unsupported_claims"] == ["industrial fire"]


def test_aggregate_incident_relevance_pools_incidents() -> None:
    rows = [
        {"incidents": [{"grade": 2}, {"grade": 0}]},
        {"incidents": [{"grade": 1}]},
    ]
    assert judge_script.aggregate("incident_relevance", rows) == {
        "mean_grade": 1.0,
        "n_incidents": 3,
        "n_queries": 2,
    }


def test_aggregate_grounding_reports_unsupported_rate() -> None:
    rows = [
        {
            "incidents": [
                {
                    "grounding_score": 1,
                    "claims": [
                        {"verdict": "supported"},
                        {"verdict": "contradicted"},
                        {"verdict": "partially_supported"},
                        {"verdict": "unsupported"},
                    ],
                }
            ]
        }
    ]
    result = judge_script.aggregate("evidence_grounding", rows)
    assert result["mean_grounding"] == 1.0
    assert result["unsupported_claim_rate"] == 0.5
    assert result["n_claims"] == 4


def test_summarize_skips_failed_rows() -> None:
    rows = [
        {
            "retriever": "hybrid",
            "query_id": "Q001",
            "metric": "incident_relevance",
            "incidents": [{"grade": 2}],
            "mean_grade": 2.0,
        },
        {
            "retriever": "hybrid",
            "query_id": "Q002",
            "metric": "incident_relevance",
            "error": "boom",
        },
    ]
    summary = judge_script.summarize(rows, ["hybrid"], ["incident_relevance"], 2)
    block = summary["metrics"]["incident_relevance"]["hybrid"]
    assert block["mean_grade"] == 2.0
    assert block["n_queries"] == 1
    assert summary["failed_calls"]["hybrid"] == 1


@pytest.fixture
def dataset(
    tmp_path: Path,
    answer: dict[str, Any],
    reference: dict[str, Any],
    catalog: dict[str, dict[str, Any]],
    recommendations: dict[str, dict[str, Any]],
    pages: dict[tuple[str, int], dict[str, Any]],
) -> dict[str, Path]:
    answers_dir = tmp_path / "answers"
    answers_dir.mkdir()
    _write_jsonl(answers_dir / "hybrid_answers.jsonl", [answer])
    paths = {
        "answers_dir": answers_dir,
        "reference": tmp_path / "reference_answers.jsonl",
        "catalog": tmp_path / "incident_catalog.jsonl",
        "recommendations": tmp_path / "recommendation_catalog.jsonl",
        "pages": tmp_path / "pages.jsonl",
        "output_dir": tmp_path / "evaluation",
    }
    _write_jsonl(paths["reference"], [reference])
    _write_jsonl(paths["catalog"], list(catalog.values()))
    _write_jsonl(paths["recommendations"], list(recommendations.values()))
    _write_jsonl(paths["pages"], list(pages.values()))
    return paths


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    paths: dict[str, Path],
    client: FakeJudge,
    extra: tuple[str, ...] = (),
) -> int:
    monkeypatch.setattr(judge_script, "JudgeClient", lambda **kwargs: client)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_answers_llm_judge.py",
            "--agent",
            "no",
            "--answers-dir",
            str(paths["answers_dir"]),
            "--reference",
            str(paths["reference"]),
            "--catalog",
            str(paths["catalog"]),
            "--recommendations",
            str(paths["recommendations"]),
            "--pages",
            str(paths["pages"]),
            "--output-dir",
            str(paths["output_dir"]),
            "--retrievers",
            "hybrid",
            "--metrics",
            "incident_relevance",
            *extra,
        ],
    )
    return judge_script.main()


def _read_scores(paths: dict[str, Path]) -> list[dict[str, Any]]:
    text = (paths["output_dir"] / "llm_judge_scores.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_main_writes_scores_and_summary(
    monkeypatch: pytest.MonkeyPatch, dataset: dict[str, Path]
) -> None:
    client = FakeJudge(
        [
            {
                "incidents": [
                    {"title": "Batch Reactor Explosion", "grade": 2, "justification": "same"},
                    {"title": "Dust Collector Deflagration", "grade": 0, "justification": "no"},
                ]
            }
        ]
    )
    assert _run_main(monkeypatch, dataset, client) == 0

    scores = _read_scores(dataset)
    assert len(scores) == 1
    assert scores[0]["retriever"] == "hybrid"
    assert scores[0]["metric"] == "incident_relevance"
    assert scores[0]["mean_grade"] == 1.0

    summary = json.loads(
        (dataset["output_dir"] / "llm_judge_summary.json").read_text(encoding="utf-8")
    )
    assert summary["query_count"] == 1
    assert summary["metrics"]["incident_relevance"]["hybrid"]["mean_grade"] == 1.0
    assert summary["metrics"]["incident_relevance"]["hybrid"]["n_incidents"] == 2
    assert summary["failed_calls"]["hybrid"] == 0


def test_main_resume_skips_existing_rows(
    monkeypatch: pytest.MonkeyPatch, dataset: dict[str, Path]
) -> None:
    first = FakeJudge(
        [
            {
                "incidents": [
                    {"title": "Batch Reactor Explosion", "grade": 2, "justification": "same"},
                    {"title": "Dust Collector Deflagration", "grade": 0, "justification": "no"},
                ]
            }
        ]
    )
    assert _run_main(monkeypatch, dataset, first) == 0

    second = FakeJudge([])
    assert _run_main(monkeypatch, dataset, second, extra=("--resume",)) == 0
    assert second.calls == []
    assert len(_read_scores(dataset)) == 1


def test_main_records_judge_failure_without_crashing(
    monkeypatch: pytest.MonkeyPatch, dataset: dict[str, Path]
) -> None:
    client = FakeJudge([RuntimeError("boom"), RuntimeError("boom")])
    assert _run_main(monkeypatch, dataset, client) == 0

    scores = _read_scores(dataset)
    assert len(scores) == 1
    assert "error" in scores[0]

    summary = json.loads(
        (dataset["output_dir"] / "llm_judge_summary.json").read_text(encoding="utf-8")
    )
    assert summary["failed_calls"]["hybrid"] == 1
    assert summary["metrics"]["incident_relevance"]["hybrid"]["mean_grade"] is None




