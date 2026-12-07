"""Typed, read-only tools used by the Industrial Incident Analyst agent.

Tool 1: search_similar_incidents (BM25, dense, or hybrid retrieval).
Tool 2: lookup_csb_recommendations (query over the structured CSB catalog).

Both tools return ToolResult envelopes with explicit typed errors. Limits are
intentionally conservative for predictable prompts and bounded output sizes.
"""
from __future__ import annotations

from enum import Enum
from typing import Annotated, Any, Callable, Generic, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

T = TypeVar("T", bound=BaseModel)

MAX_QUERY_CHARS = 5_000
MAX_TOP_K = 10
MAX_CHUNK_CUTOFF = 600
MAX_EVIDENCE_CHUNKS_PER_INCIDENT = 2
MAX_EVIDENCE_CHARS = 500
MAX_RECOMMENDATIONS = 5
MAX_RECOMMENDATION_CHARS = 900
MAX_TOOL_OUTPUT_CHARS = 30_000
RECOMMENDATION_SNAPSHOT_DATE = "2026-09-16"
ShortId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
QueryText = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUERY_CHARS),
]


class ToolErrorCode(str, Enum):
    INVALID_INPUT = "INVALID_INPUT"
    INDEX_UNAVAILABLE = "INDEX_UNAVAILABLE"
    INCIDENT_NOT_FOUND = "INCIDENT_NOT_FOUND"
    DEPENDENCY_UNAVAILABLE = "DEPENDENCY_UNAVAILABLE"
    RETRIEVAL_FAILED = "RETRIEVAL_FAILED"
    RECOMMENDATION_LOOKUP_FAILED = "RECOMMENDATION_LOOKUP_FAILED"
    OUTPUT_LIMIT_EXCEEDED = "OUTPUT_LIMIT_EXCEEDED"
    INTERNAL_ERROR = "INTERNAL_ERROR"
    SECURITY_VIOLATION = "SECURITY_VIOLATION"


class ToolError(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: ToolErrorCode
    message: str = Field(min_length=1, max_length=500)
    retryable: bool = False
    details: dict[str, str] = Field(default_factory=dict)


class ToolResult(BaseModel, Generic[T]):
    """Exactly one of data/error is present; callers must check ``ok``."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    data: T | None = None
    error: ToolError | None = None

    @model_validator(mode="after")
    def validate_envelope(self) -> "ToolResult[T]":
        if self.ok and (self.data is None or self.error is not None):
            raise ValueError("Successful ToolResult requires data and forbids error")
        if not self.ok and (self.error is None or self.data is not None):
            raise ValueError("Failed ToolResult requires error and forbids data")
        return self


class SourceCaseExclusion(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope: str | None = Field(default=None, max_length=64)
    incident_id: ShortId | None = None
    source_case_ids: list[ShortId] = Field(default_factory=list, max_length=100)
    investigation_ids: list[ShortId] = Field(default_factory=list, max_length=100)
    document_ids: list[ShortId] = Field(default_factory=list, max_length=200)
    recommendation_ids: list[ShortId] = Field(default_factory=list, max_length=500)
    recommendation_snapshot_date: str | None = Field(default=None, max_length=32)
    status: str | None = Field(default=None, max_length=64)


class SearchSimilarIncidentsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query_text: QueryText
    strategy: str = Field(default="hybrid", pattern="^(bm25|dense|hybrid)$")
    top_k: int = Field(default=5, ge=1, le=MAX_TOP_K)
    chunk_cutoff: int = Field(default=300, ge=1, le=MAX_CHUNK_CUTOFF)
    source_case_exclusion: SourceCaseExclusion | None = None
    rerank: bool = True


class EvidenceChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(max_length=256)
    document_id: str = Field(max_length=128)
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    section_path: list[str] = Field(default_factory=list, max_length=12)
    text: str = Field(max_length=MAX_EVIDENCE_CHARS)


class IncidentSearchHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str = Field(max_length=128)
    title: str = Field(max_length=500)
    rank: int = Field(ge=1, le=MAX_TOP_K)
    score: float
    evidence_chunks: list[EvidenceChunk] = Field(max_length=MAX_EVIDENCE_CHUNKS_PER_INCIDENT)


class SearchSimilarIncidentsOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: str
    top_k: int
    hits: list[IncidentSearchHit] = Field(max_length=MAX_TOP_K)
    source_case_exclusion_applied: bool


class LookupCSBRecommendationsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: ShortId
    query_text: QueryText
    top_k: int = Field(default=3, ge=1, le=MAX_RECOMMENDATIONS)


class CSBRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommendation_id: str = Field(min_length=1, max_length=128)
    text: str = Field(max_length=MAX_RECOMMENDATION_CHARS)
    status: str | None = Field(default=None, max_length=80)
    status_as_of: str = Field(default=RECOMMENDATION_SNAPSHOT_DATE, max_length=32)
    recipient_name: str | None = Field(default=None, max_length=300)
    recipient_type: str | None = Field(default=None, max_length=120)
    date_issued: str | None = Field(default=None, max_length=32)
    score: float = 0.0
    source: str = "CSB recommendations workbook"
    source_snapshot_label: str | None = Field(default=None, max_length=200)
    source_workbook: str | None = Field(default=None, max_length=300)
    source_page: str | None = Field(default=None, max_length=500)


class LookupCSBRecommendationsOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str
    mapping_status: str | None = Field(default=None, max_length=120)
    catalog_status: str | None = Field(default=None, max_length=120)
    recommendations: list[CSBRecommendation] = Field(max_length=MAX_RECOMMENDATIONS)
    snapshot_date: str = RECOMMENDATION_SNAPSHOT_DATE


def _success(data: T) -> ToolResult[T]:
    return ToolResult[T](ok=True, data=data)


def _failure(
    code: ToolErrorCode,
    message: str,
    *,
    retryable: bool = False,
    details: dict[str, str] | None = None,
) -> ToolResult[Any]:
    return ToolResult[Any](
        ok=False,
        error=ToolError(code=code, message=message, retryable=retryable, details=details or {}),
    )


def _classify_dependency_error(exc: Exception) -> bool:
    """Return True for likely transient network/service errors."""
    name = type(exc).__name__.casefold()
    message = str(exc).casefold()
    markers = ("connection", "timeout", "network", "qdrant", "embedding", "rerank", "503", "502")
    return any(marker in name or marker in message for marker in markers)


def _make_retriever(strategy: str, index: Any, rerank: bool = True) -> Any:
    """Lazy imports avoid loading model/service clients for BM25-only tools."""
    if strategy == "bm25":
        from .bm25 import BM25Retriever

        return BM25Retriever(index)
    if strategy == "dense":
        from .dense import DenseRetriever

        return DenseRetriever(index)
    if strategy == "hybrid":
        from .hybrid import HybridRetriever

        return HybridRetriever(index, rerank=rerank)
    raise ValueError(f"Unsupported retrieval strategy: {strategy}")


class SearchSimilarIncidentsTool:
    """Search similar historical CSB incidents with source-case exclusion."""

    name = "search_similar_incidents"
    description = (
        "Search the CSB incident corpus using BM25, dense vector search, or hybrid retrieval. "
        "Returns incident IDs, ranked scores, and bounded page-level evidence."
    )

    def __init__(
        self,
        index: Any | None = None,
        retriever_factory: Callable[[str, Any, bool], Any] | None = None,
    ) -> None:
        self.index = index
        self.retriever_factory = retriever_factory or _make_retriever

    def execute(
        self, payload: SearchSimilarIncidentsInput | dict[str, Any]
    ) -> ToolResult[SearchSimilarIncidentsOutput]:
        try:
            request = (
                payload
                if isinstance(payload, SearchSimilarIncidentsInput)
                else SearchSimilarIncidentsInput.model_validate(payload)
            )
        except ValidationError as exc:
            return _failure(
                ToolErrorCode.INVALID_INPUT,
                "Invalid search_similar_incidents arguments.",
                details={"validation_error": str(exc)[:1_000]},
            )

        try:
            if self.index is None:
                from .index import ChunkIndex

                self.index = ChunkIndex()
        except Exception as exc:  # noqa: BLE001 - convert backend failures into typed tool errors
            return _failure(
                ToolErrorCode.INDEX_UNAVAILABLE,
                "The CSB chunk index or incident catalog could not be loaded.",
                retryable=False,
                details={"exception_type": type(exc).__name__, "reason": str(exc)[:300]},
            )

        try:
            retriever = self.retriever_factory(request.strategy, self.index, request.rerank)
            exclusion = (
                request.source_case_exclusion.model_dump(
                    include={
                        "incident_id",
                        "investigation_ids",
                        "document_ids",
                        "recommendation_ids",
                    },
                    exclude_none=True,
                )
                if request.source_case_exclusion
                else None
            )
            if exclusion and not any(exclusion.values()):
                exclusion = None
            raw_hits = retriever.retrieve(
                request.query_text,
                top_k=request.top_k,
                exclusion=exclusion,
                chunk_cutoff=request.chunk_cutoff,
            )
            hits: list[IncidentSearchHit] = []
            for rank, raw in enumerate(raw_hits[: request.top_k], start=1):
                evidence = []
                for chunk in raw.get("evidence_chunks", [])[:MAX_EVIDENCE_CHUNKS_PER_INCIDENT]:
                    evidence.append(
                        EvidenceChunk(
                            chunk_id=str(chunk.get("chunk_id") or "unknown"),
                            document_id=str(chunk.get("document_id") or "unknown"),
                            page_start=chunk.get("page_start"),
                            page_end=chunk.get("page_end"),
                            section_path=[
                                str(x)[:160] for x in (chunk.get("section_path") or [])[:12]
                            ],
                            text=" ".join(str(chunk.get("text", "")).split())[:MAX_EVIDENCE_CHARS],
                        )
                    )
                hits.append(
                    IncidentSearchHit(
                        incident_id=str(raw["incident_id"]),
                        title=str(raw.get("title") or raw["incident_id"])[:500],
                        rank=rank,
                        score=float(raw.get("score", 0.0)),
                        evidence_chunks=evidence,
                    )
                )
            output = SearchSimilarIncidentsOutput(
                strategy=request.strategy,
                top_k=request.top_k,
                hits=hits,
                source_case_exclusion_applied=bool(exclusion),
            )
            encoded = output.model_dump_json()
            if len(encoded) > MAX_TOOL_OUTPUT_CHARS:
                return _failure(
                    ToolErrorCode.OUTPUT_LIMIT_EXCEEDED,
                    f"Search result exceeded the {MAX_TOOL_OUTPUT_CHARS}-character output limit.",
                )
            return _success(output)
        except Exception as exc:  # noqa: BLE001
            transient = _classify_dependency_error(exc)
            return _failure(
                (
                    ToolErrorCode.DEPENDENCY_UNAVAILABLE
                    if transient
                    else ToolErrorCode.RETRIEVAL_FAILED
                ),
                "The incident retrieval operation failed.",
                retryable=transient,
                details={"exception_type": type(exc).__name__, "reason": str(exc)[:300]},
            )


class LookupCSBRecommendationsTool:
    """Look up recommendations linked to a historical incident in the CSB catalog."""

    name = "lookup_csb_recommendations"
    description = (
        "Query the structured CSB recommendations catalog for one historical incident. "
        "Returns official IDs, recommendation text, recipient, status, and snapshot date."
    )

    def __init__(self, index: Any | None = None, ranker: Any | None = None) -> None:
        self.index = index
        self.ranker = ranker

    def execute(
        self, payload: LookupCSBRecommendationsInput | dict[str, Any]
    ) -> ToolResult[LookupCSBRecommendationsOutput]:
        try:
            request = (
                payload
                if isinstance(payload, LookupCSBRecommendationsInput)
                else LookupCSBRecommendationsInput.model_validate(payload)
            )
        except ValidationError as exc:
            return _failure(
                ToolErrorCode.INVALID_INPUT,
                "Invalid lookup_csb_recommendations arguments.",
                details={"validation_error": str(exc)[:1_000]},
            )

        try:
            if self.index is None:
                from .index import ChunkIndex

                self.index = ChunkIndex()
            if request.incident_id not in self.index.incident_by_id:
                return _failure(
                    ToolErrorCode.INCIDENT_NOT_FOUND,
                    f"Incident {request.incident_id!r} is not present in the incident catalog.",
                )
            if self.ranker is None:
                from .recommendations import RecommendationRanker

                self.ranker = RecommendationRanker(self.index)
            ranked = self.ranker.rank(request.incident_id, request.query_text, top_n=request.top_k)
            recommendations: list[CSBRecommendation] = []
            for item in ranked[: request.top_k]:
                recommendation_id = str(item["recommendation_id"])
                source = self.index.recommendation_by_id.get(recommendation_id, {})
                recommendations.append(
                    CSBRecommendation(
                        recommendation_id=recommendation_id,
                        text=(
                            " ".join(str(source.get("text") or item.get("text", "")).split())
                            [:MAX_RECOMMENDATION_CHARS]
                        ),
                        status=source.get("status") or item.get("status"),
                        status_as_of=(
                            source.get("source_snapshot_date")
                            or item.get("source_snapshot_date")
                            or RECOMMENDATION_SNAPSHOT_DATE
                        ),
                        recipient_name=source.get("recipient_name"),
                        recipient_type=source.get("recipient_type"),
                        date_issued=source.get("date_issued"),
                        score=float(item.get("score", 0.0)),
                        source_snapshot_label=source.get("source_snapshot_label"),
                        source_workbook=source.get("source_workbook"),
                        source_page=source.get("source_page")
                        or "https://www.csb.gov/recommendations/statistics/",
                    )
                )
            incident_record = self.index.incident_by_id[request.incident_id]
            output = LookupCSBRecommendationsOutput(
                incident_id=request.incident_id,
                mapping_status=incident_record.get("mapping_status"),
                catalog_status=incident_record.get("catalog_status"),
                recommendations=recommendations,
                snapshot_date=RECOMMENDATION_SNAPSHOT_DATE,
            )
            if len(output.model_dump_json()) > MAX_TOOL_OUTPUT_CHARS:
                return _failure(
                    ToolErrorCode.OUTPUT_LIMIT_EXCEEDED,
                    "Recommendation result exceeded the "
                    f"{MAX_TOOL_OUTPUT_CHARS}-character output limit.",
                )
            return _success(output)
        except FileNotFoundError as exc:
            return _failure(
                ToolErrorCode.INDEX_UNAVAILABLE,
                "The incident or recommendation catalog is unavailable.",
                details={"reason": str(exc)[:300]},
            )
        except Exception as exc:  # noqa: BLE001
            transient = _classify_dependency_error(exc)
            return _failure(
                (
                    ToolErrorCode.DEPENDENCY_UNAVAILABLE
                    if transient
                    else ToolErrorCode.RECOMMENDATION_LOOKUP_FAILED
                ),
                "The structured recommendation lookup failed.",
                retryable=transient,
                details={"exception_type": type(exc).__name__, "reason": str(exc)[:300]},
            )
