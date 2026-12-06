"""LLM-as-a-judge scoring for generated answers.

The judge only emits discrete labels: 0/1/2 grades, dimension flags, per-claim
verdicts and a one-sentence justification. Every aggregate is computed by the
caller from those labels, never by the model.

This module supplies the context the judge needs but the answer files do not
carry: the query text, the text of each cited report page, the full text of each
cited recommendation, and the human-curated reference causes.
"""
from __future__ import annotations

import difflib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = ROOT / "data/golden/reference_answers.jsonl"
DEFAULT_CATALOG = ROOT / "data/processed/incident_catalog.jsonl"
DEFAULT_RECOMMENDATIONS = ROOT / "data/processed/recommendation_catalog.jsonl"
DEFAULT_PAGES = ROOT / "data/processed/chunk_store/pages.jsonl"

CITATION_RE = re.compile(r"(CSB-\d+)\s+p\.(\d+)")
GRADES = (0, 1, 2)
DIMENSIONS = (
    "substance_or_hazard",
    "equipment_or_process",
    "failure_mechanism",
    "event_sequence",
    "recommendation_transferability",
)
DIMENSION_VALUES = ("match", "partial", "no_match")
CLAIM_VERDICTS = ("supported", "partially_supported", "unsupported", "contradicted")
UNSUPPORTED_VERDICTS = ("unsupported", "contradicted")

_DIMENSION_ALIASES = {
    "match": "match",
    "partial": "partial",
    "partial_match": "partial",
    "partial match": "partial",
    "no_match": "no_match",
    "no match": "no_match",
    "none": "no_match",
}
_VERDICT_ALIASES = {
    "supported": "supported",
    "partially_supported": "partially_supported",
    "partially supported": "partially_supported",
    "partial": "partially_supported",
    "unsupported": "unsupported",
    "not_supported": "unsupported",
    "not supported": "unsupported",
    "contradicted": "contradicted",
}


def _normalize_dimension(value: Any) -> str:
    key = str(value or "").strip().lower()
    if key not in _DIMENSION_ALIASES:
        raise ValueError(f"dimension value must be one of {DIMENSION_VALUES}, got {value!r}")
    return _DIMENSION_ALIASES[key]


def _normalize_verdict(value: Any) -> str:
    key = str(value or "").strip().lower()
    if key not in _VERDICT_ALIASES:
        raise ValueError(f"claim verdict must be one of {CLAIM_VERDICTS}, got {value!r}")
    return _VERDICT_ALIASES[key]


class RelevanceJudgment(BaseModel):
    """One returned incident graded by the judge."""

    title: str
    grade: int
    dimensions: dict[str, str] = Field(default_factory=dict, validate_default=True)
    justification: str = ""

    @field_validator("grade")
    @classmethod
    def _check_grade(cls, value: int) -> int:
        if value not in GRADES:
            raise ValueError(f"grade must be one of {GRADES}, got {value!r}")
        return value

    @field_validator("dimensions")
    @classmethod
    def _check_dimensions(cls, value: dict[str, str]) -> dict[str, str]:
        # A missing dimension is treated as no_match; a present but invalid value is an error.
        return {
            name: _normalize_dimension(value[name]) if name in value else "no_match"
            for name in DIMENSIONS
        }


class RelevanceResponse(BaseModel):
    incidents: list[RelevanceJudgment]


class RecommendationJudgment(BaseModel):
    """One cited recommendation judged for transferability to the new incident."""

    incident: str = ""
    recommendation_id: str
    transferability: int
    topic_faithful: bool
    justification: str = ""

    @field_validator("transferability")
    @classmethod
    def _check_transferability(cls, value: int) -> int:
        if value not in GRADES:
            raise ValueError(f"transferability must be one of {GRADES}, got {value!r}")
        return value


class RecommendationResponse(BaseModel):
    recommendations: list[RecommendationJudgment]


class ClaimJudgment(BaseModel):
    """One atomic claim from a match_reason checked against the cited page text."""

    claim: str
    verdict: str
    citation: str = ""

    @field_validator("verdict")
    @classmethod
    def _check_verdict(cls, value: str) -> str:
        return _normalize_verdict(value)


class GroundingJudgment(BaseModel):
    """One returned incident scored for evidence grounding."""

    title: str
    grounding_score: int
    claims: list[ClaimJudgment] = Field(default_factory=list)

    @field_validator("grounding_score")
    @classmethod
    def _check_score(cls, value: int) -> int:
        if value not in GRADES:
            raise ValueError(f"grounding_score must be one of {GRADES}, got {value!r}")
        return value


class GroundingResponse(BaseModel):
    incidents: list[GroundingJudgment]


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Stream a JSONL file without loading it into memory."""
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(value, dict):
                raise TypeError(f"Expected a JSON object at {path}:{line_no}")
            yield value


def load_catalog(path: Path) -> dict[str, dict[str, Any]]:
    return {row["incident_id"]: row for row in iter_jsonl(path)}


def load_recommendations(path: Path) -> dict[str, dict[str, Any]]:
    return {row["recommendation_id"]: row for row in iter_jsonl(path)}


def load_pages(
    path: Path, wanted: set[tuple[str, int]]
) -> dict[tuple[str, int], dict[str, Any]]:
    """Stream the page store and keep only the cited pages."""
    pages: dict[tuple[str, int], dict[str, Any]] = {}
    if not wanted:
        return pages
    for row in iter_jsonl(path):
        key = (row.get("document_id"), row.get("page"))
        if key in wanted:
            pages[key] = row
    return pages


def parse_citations(evidence_sources: list[str]) -> tuple[set[tuple[str, int]], list[str]]:
    """Split citation strings into (document_id, page) pairs and unparsed strings."""
    pages: set[tuple[str, int]] = set()
    unparsed: list[str] = []
    for source in evidence_sources or []:
        text = (source or "").strip()
        if not text:
            continue
        match = CITATION_RE.search(text)
        if match:
            pages.add((match.group(1), int(match.group(2))))
        else:
            unparsed.append(text)
    return pages, unparsed


def normalize_title(text: str) -> str:
    """Lowercase and strip punctuation so paraphrased titles can be compared."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split())


class IncidentResolver:
    """Resolve an answer's free-text incident title to a catalog ``incident_id``.

    The answer schema stores the incident title, not the ID, and the LLM
    sometimes paraphrases it. Resolution order: exact title, normalized title,
    the incident that owns the cited report documents, then fuzzy title match
    among those candidates.
    """

    def __init__(self, catalog: dict[str, dict[str, Any]]) -> None:
        self.catalog = catalog
        self.exact: dict[str, set[str]] = {}
        self.normalized: dict[str, set[str]] = {}
        self.by_document: dict[str, set[str]] = {}
        for incident_id, record in catalog.items():
            for title in record.get("titles") or []:
                self.exact.setdefault(title, set()).add(incident_id)
                self.normalized.setdefault(normalize_title(title), set()).add(incident_id)
            for document_id in record.get("document_ids") or []:
                self.by_document.setdefault(document_id, set()).add(incident_id)

    def resolve(
        self,
        title: str,
        cited_documents: set[str],
        reference_ids: set[str],
    ) -> tuple[str | None, str]:
        ids = self.exact.get(title)
        if ids and len(ids) == 1:
            return next(iter(ids)), "title_exact"
        ids = self.normalized.get(normalize_title(title))
        if ids and len(ids) == 1:
            return next(iter(ids)), "title_normalized"
        candidates: set[str] = set()
        for document_id in cited_documents:
            candidates |= self.by_document.get(document_id, set())
        in_reference = candidates & reference_ids
        if len(in_reference) == 1:
            return next(iter(in_reference)), "document"
        if len(candidates) == 1:
            return next(iter(candidates)), "document"
        pool = in_reference or candidates
        if pool:
            return max(pool, key=lambda iid: self._similarity(title, iid)), "fuzzy"
        return None, "unresolved"

    def _similarity(self, title: str, incident_id: str) -> float:
        target = normalize_title(title)
        return max(
            (
                difflib.SequenceMatcher(None, target, normalize_title(candidate)).ratio()
                for candidate in self.catalog[incident_id].get("titles") or []
            ),
            default=0.0,
        )


def resolve_answer_incidents(
    answer: dict[str, Any],
    reference: dict[str, Any],
    resolver: IncidentResolver,
) -> list[dict[str, Any]]:
    """Attach a resolved incident_id and parsed citations to every returned incident."""
    reference_ids = {
        incident["incident_id"] for incident in reference.get("historical_incidents") or []
    }
    resolved: list[dict[str, Any]] = []
    for incident in answer.get("similar_incidents") or []:
        title = incident.get("incident") or ""
        cited_pages, unparsed = parse_citations(incident.get("evidence_sources") or [])
        incident_id, resolution = resolver.resolve(
            title, {document_id for document_id, _ in cited_pages}, reference_ids
        )
        resolved.append(
            {
                "title": title,
                "incident_id": incident_id,
                "resolution": resolution,
                "in_reference": bool(incident_id and incident_id in reference_ids),
                "match_reason": incident.get("match_reason") or "",
                "evidence_sources": list(incident.get("evidence_sources") or []),
                "cited_pages": sorted(cited_pages),
                "unparsed_citations": unparsed,
                "recommendations": list(incident.get("related_recommendations") or []),
            }
        )
    return resolved


RELEVANCE_SYSTEM = """\
You are a strict evaluator of an industrial-incident retrieval system. You compare the
historical incidents returned by the system against a human-curated reference set for the
same new incident description.

Grade every returned historical incident on this scale:
0 - Not meaningfully relevant: the incidents share no useful safety mechanism or process
    pattern. A superficial word, industry or consequence match is not enough.
1 - Partially relevant: one important dimension is shared, but the historical case offers
    limited direct help for understanding the new incident.
2 - Strongly relevant: a meaningful combination of hazard or material, equipment or process
    context, and failure mechanism or event sequence. Its documented causes or
    recommendations could directly inform an analyst's review of the new incident.

Also record these dimensions for every incident, each as "match", "partial" or "no_match":
- substance_or_hazard: same chemical, energy source or hazard class
- equipment_or_process: same or closely related equipment or process
- failure_mechanism: same underlying physical, chemical or organizational failure
- event_sequence: similar initiating event, escalation and consequence
- recommendation_transferability: the historical recommendations may apply to the new scenario

Rules:
- Judge only from the material provided. Do not use outside knowledge.
- A shared substance alone or an equipment name alone must not receive grade 2.
- The reference set is a pooled set of judged-relevant incidents, not an exhaustive census.
- Incidents marked [NOT IN REFERENCE] have no human reference entry. Grade them from their
  own match_reason and evidence citations, and do not penalise them for being absent.
- Return one judgment per returned incident, in the order given, using the exact title.

Respond with a single JSON object only:
{"incidents": [{"title": "...", "grade": 0, "dimensions": {"substance_or_hazard": "match", \
"equipment_or_process": "partial", "failure_mechanism": "match", "event_sequence": "partial", \
"recommendation_transferability": "partial"}, "justification": "one sentence"}]}
"""

RECOMMENDATION_SYSTEM = """\
You are a strict evaluator of the CSB safety recommendations cited by an industrial-incident
retrieval system. For every cited recommendation, judge how transferable it is to the NEW
incident described by the user.

Scale:
0 - Not transferable: the recommendation addresses a hazard, equipment or failure mode that
    is absent from the new incident.
1 - Partially transferable: the same hazard class or process family, but the recommendation
    targets a materially different context.
2 - Directly actionable: the recommendation addresses a hazard or failure mode present in the
    new incident and could be applied to it.

Also judge topic_faithful: does the system's short topic label accurately summarise the
recommendation text? Answer true or false.

Rules:
- Judge the recommendation text, not the topic label.
- A recommendation is linked to its historical incident. It is not a finding about the new
  incident.
- Do not reward a recommendation for being long, generic or formally worded.
- Return one judgment per cited recommendation, in the order given, using the exact
  recommendation_id and the incident title as given.

Respond with a single JSON object only:
{"recommendations": [{"incident": "...", "recommendation_id": "...", "transferability": 0, \
"topic_faithful": true, "justification": "one sentence"}]}
"""

GROUNDING_SYSTEM = """\
You are a strict evaluator of evidence grounding. For every returned historical incident,
split the system's match_reason into atomic claims and check them against the cited report
page text supplied by the user.

Separate two kinds of claim:
- factual claims about the historical incident: what happened, which equipment was involved,
  what the investigation found;
- the comparative conclusion: why this historical incident resembles the new incident.

Verdicts for factual claims:
- supported: the cited page text states or directly entails the claim
- partially_supported: the page text supports part of the claim, or supports it only weakly
- unsupported: the page text does not contain the claim
- contradicted: the page text states something incompatible with the claim

Verdict for the comparative conclusion:
- supported if the factual claims that are themselves supported are enough to justify it
- partially_supported if the comparison is plausible but rests on a weak or partial overlap
- unsupported if it rests on factual claims that are not in the cited text
- contradicted if the cited text shows the comparison is wrong

Then assign an incident grounding score:
0 - the match_reason is largely unsupported or contradicted
1 - mixed: some material claims are supported and some are not
2 - every material factual claim is supported and the comparison follows from them

Rules:
- Judge only against the supplied page text. Do not use outside knowledge.
- Do not mark a comparative conclusion unsupported merely because no single page states the
  comparison. Judge whether the cited facts warrant it.
- A factual claim that rests on a citation with no page text is "unsupported".
- Paraphrase is acceptable. Invented specifics (numbers, dates, equipment, causes) are not.
- Return one judgment per returned incident, in the order given, using the exact title.

Respond with a single JSON object only:
{"incidents": [{"title": "...", "grounding_score": 0, "claims": [{"claim": "...", \
"verdict": "supported", "citation": "CSB-5658 p.5"}]}]}
"""


def compact(text: str, limit: int) -> str:
    """Collapse whitespace and truncate to ``limit`` characters."""
    text = " ".join((text or "").split())
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def section_label(record: dict[str, Any]) -> str:
    value = record.get("section_path_end")
    if isinstance(value, list):
        return " / ".join(str(part) for part in value) or "n/a"
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "n/a"


def reference_incident_lines(
    reference: dict[str, Any],
    *,
    cause_chars: int = 300,
    include_match_reason: bool = True,
    only_ids: set[str] | None = None,
) -> list[str]:
    """Render the human-curated reference incidents as prompt lines (grades withheld)."""
    lines: list[str] = []
    for incident in reference.get("historical_incidents") or []:
        if only_ids is not None and incident.get("incident_id") not in only_ids:
            continue
        lines.append(f"- title: {incident.get('title')}")
        causes = incident.get("documented_causes") or []
        if causes:
            lines.append(f"  documented_cause: {compact(causes[0].get('claim', ''), cause_chars)}")
        if include_match_reason and incident.get("match_reason"):
            lines.append(f"  human_match_reason: {compact(incident['match_reason'], 300)}")
    return lines


def build_relevance_user_prompt(
    query_text: str,
    incidents: list[dict[str, Any]],
    reference: dict[str, Any],
    *,
    include_reference_match_reason: bool = True,
    cause_chars: int = 300,
) -> str:
    lines = ["NEW INCIDENT DESCRIPTION:", query_text, "", "RETURNED HISTORICAL INCIDENTS:"]
    for index, incident in enumerate(incidents, 1):
        lines.append(f"{index}. title: {incident['title']}")
        lines.append(f"   match_reason: {compact(incident['match_reason'], 600)}")
        lines.append(f"   evidence_sources: {'; '.join(incident['evidence_sources']) or 'none'}")
    lines.append("")
    lines.append("REFERENCE INCIDENTS FOR THIS QUERY (human-curated; grades withheld):")
    lines.extend(
        reference_incident_lines(
            reference,
            cause_chars=cause_chars,
            include_match_reason=include_reference_match_reason,
        )
        or ["- none"]
    )
    missing = [incident["title"] for incident in incidents if not incident["in_reference"]]
    if missing:
        lines.append("")
        lines.append("NOT IN REFERENCE (grade from their own match_reason and citations):")
        lines.extend(f"- {title}" for title in missing)
    return "\n".join(lines)


def build_recommendation_user_prompt(
    query_text: str,
    incidents: list[dict[str, Any]],
    recommendations: dict[str, dict[str, Any]],
    reference: dict[str, Any],
    *,
    cause_chars: int = 300,
) -> str:
    lines = ["NEW INCIDENT DESCRIPTION:", query_text, "", "CITED RECOMMENDATIONS:"]
    for incident in incidents:
        lines.append("")
        lines.append(f"--- incident: {incident['title']} ---")
        lines.append(f"match_reason: {compact(incident['match_reason'], 400)}")
        if not incident["recommendations"]:
            lines.append("(no recommendations cited)")
            continue
        for cited in incident["recommendations"]:
            recommendation_id = cited.get("id") or ""
            record = recommendations.get(recommendation_id) or {}
            lines.append(f"- recommendation_id: {recommendation_id}")
            lines.append(f"  system topic: {cited.get('topic') or 'none'}")
            text = compact(record.get("text", ""), 1200) or "not found in the recommendation catalog"
            lines.append(f"  text: {text}")
            lines.append(
                "  status: {status} | recipient: {recipient} | issued: {issued}".format(
                    status=record.get("status") or "unknown",
                    recipient=record.get("recipient_name") or "unknown",
                    issued=record.get("date_issued") or "unknown",
                )
            )
    lines.append("")
    lines.append("REFERENCE CONTEXT FOR THE RETURNED INCIDENTS (human-curated):")
    returned_ids = {incident["incident_id"] for incident in incidents if incident["incident_id"]}
    lines.extend(
        reference_incident_lines(
            reference, cause_chars=cause_chars, include_match_reason=False, only_ids=returned_ids
        )
        or ["- none"]
    )
    return "\n".join(lines)


def build_grounding_user_prompt(
    query_text: str,
    incidents: list[dict[str, Any]],
    pages: dict[tuple[str, int], dict[str, Any]],
    *,
    max_page_chars: int = 2000,
) -> str:
    lines = [
        "NEW INCIDENT DESCRIPTION:",
        query_text,
        "",
        "RETURNED HISTORICAL INCIDENTS AND CITED EVIDENCE:",
    ]
    for incident in incidents:
        lines.append("")
        lines.append(f"--- incident: {incident['title']} ---")
        lines.append(f"match_reason: {incident['match_reason']}")
        lines.append(f"evidence_sources: {'; '.join(incident['evidence_sources']) or 'none'}")
        lines.append("cited page text:")
        if not incident["cited_pages"]:
            lines.append("(no report page citations)")
        for document_id, page_number in incident["cited_pages"]:
            record = pages.get((document_id, page_number))
            if not record:
                lines.append(f"[{document_id} p.{page_number}] (page text unavailable)")
                continue
            lines.append(f"[{document_id} p.{page_number} ({section_label(record)})]")
            lines.append(compact(record.get("text", ""), max_page_chars))
        for citation in incident["unparsed_citations"]:
            lines.append(f"[{citation}] (no page text available)")
    return "\n".join(lines)


def align_judgments(
    judgments: list[Any], incidents: list[dict[str, Any]]
) -> list[Any | None]:
    """Match judge output back to the answer incidents by title, then by position."""
    remaining = list(judgments)
    aligned: list[Any | None] = []
    for incident in incidents:
        key = normalize_title(incident["title"])
        match = next(
            (item for item in remaining if normalize_title(getattr(item, "title", "")) == key),
            None,
        )
        if match is None and remaining:
            match = remaining[0]
        if match is not None:
            remaining.remove(match)
        aligned.append(match)
    return aligned


def align_recommendations(
    judgments: list[Any], incidents: list[dict[str, Any]]
) -> list[tuple[dict[str, Any], dict[str, Any], Any | None]]:
    """Match recommendation judgments back to the cited recommendations by ID."""
    remaining = list(judgments)
    aligned: list[tuple[dict[str, Any], dict[str, Any], Any | None]] = []
    for incident in incidents:
        for cited in incident["recommendations"]:
            recommendation_id = cited.get("id")
            match = next(
                (
                    item
                    for item in remaining
                    if getattr(item, "recommendation_id", None) == recommendation_id
                ),
                None,
            )
            if match is None and remaining:
                match = remaining[0]
            if match is not None:
                remaining.remove(match)
            aligned.append((incident, cited, match))
    return aligned


def judge_with_retry(
    client: Any,
    system: str,
    user: str,
    model_cls: type[BaseModel],
    *,
    attempts: int = 2,
) -> BaseModel:
    """Call the judge and validate its JSON, retrying once on a malformed reply."""
    last_error: Exception | None = None
    for _ in range(attempts):
        try:
            return model_cls.model_validate(client.chat_json(system, user))
        except Exception as exc:  # noqa: BLE001 - retry any malformed judge reply
            last_error = exc
    raise RuntimeError(
        f"Judge reply failed validation after {attempts} attempts: {last_error}"
    ) from last_error




