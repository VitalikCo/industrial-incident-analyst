from __future__ import annotations

from retrieval.tools import (
    LookupCSBRecommendationsTool,
    SearchSimilarIncidentsTool,
    ToolErrorCode,
)


class FakeIndex:
    incident_by_id = {
        "INC-1": {
            "incident_id": "INC-1",
            "titles": ["Example CSB Incident"],
            "recommendation_ids": ["2024-01-I-TX-R1"],
            "candidate_recommendation_ids": [],
            "mapping_status": "automatic_candidate_mapping",
            "catalog_status": "automatic_candidate_mapping",
        }
    }
    recommendation_by_id = {
        "2024-01-I-TX-R1": {
            "recommendation_id": "2024-01-I-TX-R1",
            "text": "Improve process hazard analysis for the relevant process unit.",
            "status": "Open",
            "source_snapshot_date": "2026-09-16",
            "recipient_name": "Example Operator",
            "recipient_type": "Company",
            "date_issued": "2024-01-01",
        }
    }


class FakeRetriever:
    def retrieve(self, query_text: str, top_k: int, exclusion: dict | None, chunk_cutoff: int):
        assert query_text == "chemical release from a process vessel"
        assert exclusion == {
            "incident_id": "INC-SOURCE",
            "investigation_ids": ["2019-03-I-IL"],
            "document_ids": ["CSB-9999"],
            "recommendation_ids": ["2019-3-I-IL-R1"],
        }
        return [
            {
                "incident_id": "INC-1",
                "title": "Example CSB Incident",
                "score": 0.91,
                "rank": 1,
                "evidence_chunks": [
                    {
                        "chunk_id": "CH-1",
                        "document_id": "CSB-0001",
                        "page_start": 4,
                        "page_end": 4,
                        "section_path": ["Incident Analysis"],
                        "text": (
                            "A process vessel released a hazardous chemical "
                            "after a loss of containment."
                        ),
                    }
                ],
            }
        ][:top_k]


class FakeRanker:
    def rank(self, incident_id: str, query_text: str, top_n: int = 5):
        assert incident_id == "INC-1"
        return [
            {
                "recommendation_id": "2024-01-I-TX-R1",
                "text": "ignored",
                "status": "Open",
                "score": 1.2,
            }
        ][:top_n]


def test_search_tool_contract_and_source_exclusion() -> None:
    tool = SearchSimilarIncidentsTool(
        index=FakeIndex(),
        retriever_factory=lambda strategy, index, rerank: FakeRetriever(),
    )
    result = tool.execute(
        {
            "query_text": "chemical release from a process vessel",
            "strategy": "bm25",
            "top_k": 3,
            "source_case_exclusion": {
                "scope": "whole_investigation",
                "incident_id": "INC-SOURCE",
                "source_case_ids": ["investigation:2019-3-I-IL"],
                "investigation_ids": ["2019-03-I-IL"],
                "document_ids": ["CSB-9999"],
                "recommendation_ids": ["2019-3-I-IL-R1"],
                "recommendation_snapshot_date": "2026-09-16",
                "status": "whole_investigation_candidate_scope",
            },
        }
    )
    assert result.ok and result.data is not None
    assert result.data.source_case_exclusion_applied is True
    assert result.data.hits[0].incident_id == "INC-1"
    assert result.data.hits[0].evidence_chunks[0].page_start == 4


def test_search_tool_rejects_invalid_top_k() -> None:
    tool = SearchSimilarIncidentsTool(
        index=FakeIndex(), retriever_factory=lambda *_: FakeRetriever()
    )
    result = tool.execute({"query_text": "x", "top_k": 999})
    assert not result.ok
    assert result.error is not None
    assert result.error.code == ToolErrorCode.INVALID_INPUT


def test_recommendation_tool_returns_catalog_metadata() -> None:
    tool = LookupCSBRecommendationsTool(index=FakeIndex(), ranker=FakeRanker())
    result = tool.execute(
        {"incident_id": "INC-1", "query_text": "process vessel release", "top_k": 2}
    )
    assert result.ok and result.data is not None
    rec = result.data.recommendations[0]
    assert rec.recommendation_id == "2024-01-I-TX-R1"
    assert rec.status == "Open"
    assert rec.status_as_of == "2026-09-16"
    assert rec.recipient_name == "Example Operator"
    assert rec.source_page == "https://www.csb.gov/recommendations/statistics/"
    assert result.data.mapping_status == "automatic_candidate_mapping"


def test_recommendation_tool_has_typed_not_found_error() -> None:
    tool = LookupCSBRecommendationsTool(index=FakeIndex(), ranker=FakeRanker())
    result = tool.execute({"incident_id": "MISSING", "query_text": "query"})
    assert not result.ok
    assert result.error is not None
    assert result.error.code == ToolErrorCode.INCIDENT_NOT_FOUND
