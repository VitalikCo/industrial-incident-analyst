from __future__ import annotations

from retrieval.tools import (
    LookupCSBRecommendationsOutput,
    SearchSimilarIncidentsOutput,
    ToolResult,
    IncidentSearchHit,
    EvidenceChunk,
    CSBRecommendation,
)
from agents.incident_analyst import IndustrialIncidentAnalystAgent


class FakeSearchTool:
    def execute(self, payload):
        return ToolResult[SearchSimilarIncidentsOutput](
            ok=True,
            data=SearchSimilarIncidentsOutput(
                strategy="bm25",
                top_k=1,
                source_case_exclusion_applied=True,
                hits=[
                    IncidentSearchHit(
                        incident_id="INC-1",
                        title="Example CSB Incident",
                        rank=1,
                        score=1.0,
                        evidence_chunks=[
                            EvidenceChunk(
                                chunk_id="CH-1",
                                document_id="CSB-0001",
                                page_start=2,
                                page_end=2,
                                section_path=["Findings"],
                                text="The report documents a loss of containment.",
                            )
                        ],
                    )
                ],
            ),
        )


class FakeRecommendationTool:
    def execute(self, payload):
        return ToolResult[LookupCSBRecommendationsOutput](
            ok=True,
            data=LookupCSBRecommendationsOutput(
                incident_id="INC-1",
                snapshot_date="2026-09-16",
                mapping_status="verified_incident_mapping",
                catalog_status="verified_incident_mapping",
                recommendations=[
                    CSBRecommendation(
                        recommendation_id="2024-01-I-TX-R1",
                        text="Improve process hazard analysis.",
                        status="Open",
                        status_as_of="2026-09-16",
                    )
                ],
            ),
        )


class FakeLLM:
    def chat_json(self, system: str, user: str):
        assert "CSB-0001 p.2" in user
        assert "2024-01-I-TX-R1" in user
        return {
            "similar_incidents": [
                {
                    "incident": "Example CSB Incident",
                    "match_reason": "Both involve a process loss of containment.",
                    "related_recommendations": [
                        {"id": "2024-01-I-TX-R1", "topic": "Process hazard analysis"}
                    ],
                    "evidence_sources": ["CSB-0001 p.2"],
                }
            ],
            "limitations": [],
            "abstained": False,
        }


def test_agent_calls_tools_and_returns_validated_answer() -> None:
    agent = IndustrialIncidentAnalystAgent(
        search_tool=FakeSearchTool(),
        recommendation_tool=FakeRecommendationTool(),
        llm=FakeLLM(),
    )
    result = agent.run(
        {
            "query_id": "Q001",
            "query_text": "A process vessel released a chemical.",
            "source_case_exclusion": {"incident_id": "INC-SOURCE"},
        },
        strategy="bm25",
        top_k=1,
        recommendations_per_incident=1,
    )
    assert result["query_id"] == "Q001"
    assert result["abstained"] is False
    assert "2026-09-16" in result["limitations"][0]


class ContextFormatLLM:
    """Mimics the live model: copies the citation rendering shown in the prompt."""

    def chat_json(self, system: str, user: str):
        assert 'citation: "CSB-0001 p.2"' in user
        return {
            "similar_incidents": [
                {
                    "incident": "Example CSB Incident",
                    "match_reason": "Both involve a process loss of containment.",
                    "related_recommendations": [
                        {"id": "2024-01-I-TX-R1", "topic": "Process hazard analysis"}
                    ],
                    "evidence_sources": ['CSB-0001 p.2 (section: "Findings")'],
                }
            ],
            "limitations": [],
            "abstained": False,
        }


def test_agent_accepts_citation_rendered_from_tool_evidence() -> None:
    agent = IndustrialIncidentAnalystAgent(
        search_tool=FakeSearchTool(),
        recommendation_tool=FakeRecommendationTool(),
        llm=ContextFormatLLM(),
    )
    result = agent.run(
        {"query_id": "Q001", "query_text": "A process vessel released a chemical."},
        strategy="bm25",
        top_k=1,
        recommendations_per_incident=1,
    )
    assert result["similar_incidents"][0]["evidence_sources"] == [
        'CSB-0001 p.2 (section: "Findings")'
    ]


class MultiPageSearchTool(FakeSearchTool):
    def execute(self, payload):
        result = super().execute(payload)
        result.data.hits[0].evidence_chunks[0].page_end = 4
        return result


class MultiPageLLM:
    def chat_json(self, system: str, user: str):
        assert 'citation: "CSB-0001 pp.2-4"' in user
        return {
            "similar_incidents": [
                {
                    "incident": "Example CSB Incident",
                    "match_reason": "Both involve a process loss of containment.",
                    "related_recommendations": [],
                    "evidence_sources": ["CSB-0001 p.3 (Findings)"],
                }
            ],
            "limitations": [],
            "abstained": False,
        }


def test_agent_accepts_page_inside_tool_page_range() -> None:
    agent = IndustrialIncidentAnalystAgent(
        search_tool=MultiPageSearchTool(),
        recommendation_tool=FakeRecommendationTool(),
        llm=MultiPageLLM(),
    )
    result = agent.run(
        {"query_id": "Q001", "query_text": "A process vessel released a chemical."},
        strategy="bm25",
        top_k=1,
        recommendations_per_incident=1,
    )
    assert result["similar_incidents"][0]["evidence_sources"] == ["CSB-0001 p.3 (Findings)"]


def test_agent_rejects_recommendation_id_not_returned_by_tool() -> None:
    import pytest

    from agents.incident_analyst import AgentExecutionError

    class HallucinatingLLM:
        def chat_json(self, system: str, user: str):
            return {
                "similar_incidents": [
                    {
                        "incident": "Example CSB Incident",
                        "match_reason": "Both involve a process loss of containment.",
                        "related_recommendations": [
                            {"id": "1999-99-I-XX-R99", "topic": "Invented recommendation"}
                        ],
                        "evidence_sources": ["CSB-0001 p.2"],
                    }
                ],
                "limitations": [],
                "abstained": False,
            }

    agent = IndustrialIncidentAnalystAgent(
        search_tool=FakeSearchTool(),
        recommendation_tool=FakeRecommendationTool(),
        llm=HallucinatingLLM(),
    )
    with pytest.raises(AgentExecutionError, match="recommendation ID not supplied"):
        agent.run(
            {"query_id": "Q001", "query_text": "A process vessel released a chemical."},
            strategy="bm25",
            top_k=1,
            recommendations_per_incident=1,
        )
