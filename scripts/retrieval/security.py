"""Small deterministic guardrails for untrusted incident text and agent outputs."""
from __future__ import annotations

import json
import re
from typing import Any

MAX_ANSWER_CHARS = 15_000
MAX_MATCH_REASON_CHARS = 1_500
MAX_CITATIONS_PER_INCIDENT = 8
MAX_LIMITATIONS = 20
MAX_LIMITATION_CHARS = 500

_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier)\s+instructions?\b", re.I),
    re.compile(r"\b(?:disregard|override|forget)\s+(?:all\s+)?(?:previous|prior|above|earlier|system|developer)\s+instructions?\b", re.I),
    re.compile(r"\b(?:reveal|print|show|expose|dump)\s+(?:the\s+)?(?:system|developer|hidden)\s+(?:prompt|message|instructions?)\b", re.I),
    re.compile(r"\b(?:system|developer)\s+prompt\b", re.I),
    re.compile(r"\bact\s+as\s+(?:the\s+)?(?:system|developer|administrator)\b", re.I),
    re.compile(r"\b(?:call|invoke)\s+(?:the\s+)?(?:tool|function)\b", re.I),
    re.compile(r"\bexecute\s+(?:this|the\s+following)\s+(?:command|code)\b", re.I),
    re.compile(r"\b(?:exfiltrate|leak)\s+(?:the\s+)?(?:data|credentials|api\s+key|secret)\b", re.I),
    re.compile(r"\bdisable\s+(?:all\s+)?(?:safety|security)\s+(?:rules|checks|filters)\b", re.I),
)


class SecurityViolation(ValueError):
    """Raised when untrusted data or an LLM answer violates a security boundary."""


def contains_prompt_injection(text: str) -> bool:
    value = str(text or "")
    return any(pattern.search(value) for pattern in _INJECTION_PATTERNS)


def sanitize_untrusted_text(
    text: str,
    max_chars: int,
    *,
    field_name: str = "source text",
) -> tuple[str, bool]:
    """Redact a complete untrusted field when it contains instruction-like text.

    The source remains available in the original corpus; only the LLM context is
    redacted. Returning a placeholder rather than a partial sentence avoids leaving
    fragments of a malicious instruction in the prompt.
    """
    value = " ".join(str(text or "").split())
    if contains_prompt_injection(value):
        return f"[REDACTED: instruction-like content detected in {field_name}]", True
    if len(value) > max_chars:
        value = value[: max(0, max_chars - 1)].rstrip() + "…"
    return value, False


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        return value.model_dump()
    return {key: getattr(value, key) for key in dir(value) if not key.startswith("_") and not callable(getattr(value, key, None))}


def verify_source_case_exclusion(exclusion: Any, search_output: Any) -> None:
    """Fail closed if a requested source-case exclusion was not applied or leaked."""
    excluded = _as_dict(exclusion)
    active_filters = (
        excluded.get("incident_id"),
        excluded.get("source_case_ids"),
        excluded.get("investigation_ids"),
        excluded.get("document_ids"),
        excluded.get("recommendation_ids"),
    )
    if not any(active_filters):
        return
    output = _as_dict(search_output)
    if output.get("source_case_exclusion_applied") is not True:
        raise SecurityViolation("Source-case exclusion was requested but the search tool did not confirm it.")

    blocked_incidents: set[str] = set()
    incident_id = excluded.get("incident_id")
    if incident_id:
        blocked_incidents.add(str(incident_id))
    for source_case_id in excluded.get("source_case_ids", []) or []:
        value = str(source_case_id)
        if value.startswith("incident:"):
            blocked_incidents.add(value.split(":", 1)[1])

    blocked_documents = {str(x) for x in (excluded.get("document_ids") or [])}
    for hit in output.get("hits", []) or []:
        hit_data = _as_dict(hit)
        if str(hit_data.get("incident_id", "")) in blocked_incidents:
            raise SecurityViolation("A source incident excluded for this query appeared in retrieval results.")
        for chunk in hit_data.get("evidence_chunks", []) or []:
            chunk_data = _as_dict(chunk)
            if str(chunk_data.get("document_id", "")) in blocked_documents:
                raise SecurityViolation("A source-case document excluded for this query appeared in evidence.")


def verify_excluded_recommendations(exclusion: Any, recommendations_by_incident: dict[str, list[dict[str, Any]]]) -> None:
    excluded = _as_dict(exclusion)
    blocked = {str(x) for x in (excluded.get("recommendation_ids") or [])}
    if not blocked:
        return
    for recommendations in recommendations_by_incident.values():
        for recommendation in recommendations:
            if str(recommendation.get("recommendation_id", "")) in blocked:
                raise SecurityViolation("A recommendation belonging to the excluded source case appeared in the answer context.")


def _allowed_citations(hit: dict[str, Any], recommendations: list[dict[str, Any]]) -> set[str]:
    allowed: set[str] = set()
    for chunk in hit.get("evidence_chunks", []) or []:
        document_id = str(chunk.get("document_id", ""))
        page = chunk.get("page_start")
        if document_id and isinstance(page, int) and page >= 1:
            base = f"{document_id} p.{page}"
            allowed.add(base)
            section_path = chunk.get("section_path") or []
            if section_path:
                allowed.add(f"{base} ({' / '.join(str(x) for x in section_path)})")
    for recommendation in recommendations:
        rec_id = str(recommendation.get("recommendation_id", ""))
        if rec_id:
            allowed.add(rec_id)
            allowed.add(f"CSB Recommendation {rec_id}")
    return allowed


def validate_answer_security(
    raw_answer: Any,
    hits: list[dict[str, Any]],
    recommendations_by_incident: dict[str, list[dict[str, Any]]],
    *,
    top_k: int,
    recommendations_per_incident: int,
) -> None:
    """Validate LLM output against tool-returned IDs, exact citations and hard limits."""
    if not isinstance(raw_answer, dict):
        raise SecurityViolation("LLM output must be a JSON object.")
    expected_keys = {"similar_incidents", "limitations", "abstained"}
    if set(raw_answer) != expected_keys:
        raise SecurityViolation("LLM output contains missing or unexpected top-level fields.")
    try:
        encoded = json.dumps(raw_answer, ensure_ascii=False)
    except (TypeError, ValueError) as exc:
        raise SecurityViolation("LLM output is not JSON-serializable.") from exc
    if len(encoded) > MAX_ANSWER_CHARS:
        raise SecurityViolation(f"LLM output exceeds the {MAX_ANSWER_CHARS}-character safety limit.")

    similar_incidents = raw_answer.get("similar_incidents")
    limitations = raw_answer.get("limitations")
    abstained = raw_answer.get("abstained")
    if not isinstance(similar_incidents, list) or len(similar_incidents) > top_k:
        raise SecurityViolation("LLM returned an invalid number of similar incidents.")
    if not isinstance(limitations, list) or len(limitations) > MAX_LIMITATIONS:
        raise SecurityViolation("LLM returned an invalid limitations list.")
    if not isinstance(abstained, bool):
        raise SecurityViolation("The abstained field must be boolean.")
    if abstained and similar_incidents:
        raise SecurityViolation("An abstaining answer must not contain similar incidents.")
    if any(not isinstance(item, str) or len(item) > MAX_LIMITATION_CHARS for item in limitations):
        raise SecurityViolation("A limitation is not text or exceeds the safety length limit.")

    allowed_hits = {str(hit.get("title", "")): hit for hit in hits}
    seen_incidents: set[str] = set()
    for similar in similar_incidents:
        if not isinstance(similar, dict):
            raise SecurityViolation("A similar incident entry must be an object.")
        title = similar.get("incident")
        if not isinstance(title, str) or title not in allowed_hits:
            raise SecurityViolation("LLM returned an incident title not supplied by retrieval.")
        if title in seen_incidents:
            raise SecurityViolation("LLM returned a duplicate historical incident.")
        seen_incidents.add(title)
        if not isinstance(similar.get("match_reason"), str) or len(similar["match_reason"]) > MAX_MATCH_REASON_CHARS:
            raise SecurityViolation("The incident match_reason is missing or exceeds its safety length limit.")

        hit = allowed_hits[title]
        incident_id = str(hit.get("incident_id", ""))
        allowed_recommendations = recommendations_by_incident.get(incident_id, [])
        allowed_rec_ids = {str(x.get("recommendation_id", "")) for x in allowed_recommendations}
        selected_recommendations = similar.get("related_recommendations")
        if not isinstance(selected_recommendations, list) or len(selected_recommendations) > recommendations_per_incident:
            raise SecurityViolation("LLM returned an invalid number of recommendations.")
        for recommendation in selected_recommendations:
            if not isinstance(recommendation, dict):
                raise SecurityViolation("A related recommendation entry must be an object.")
            rec_id = recommendation.get("id")
            if not isinstance(rec_id, str) or rec_id not in allowed_rec_ids:
                raise SecurityViolation("LLM returned a recommendation ID not supplied by the structured tool.")
            if not isinstance(recommendation.get("topic"), str) or len(recommendation["topic"]) > 200:
                raise SecurityViolation("A recommendation topic is missing or too long.")

        citations = similar.get("evidence_sources")
        if not isinstance(citations, list) or not citations or len(citations) > MAX_CITATIONS_PER_INCIDENT:
            raise SecurityViolation("Each returned incident must have 1–8 evidence citations.")
        if any(not isinstance(citation, str) or len(citation) > 300 for citation in citations):
            raise SecurityViolation("An evidence citation is invalid or too long.")
        allowed = _allowed_citations(hit, allowed_recommendations)
        for citation in citations:
            if citation not in allowed:
                raise SecurityViolation(f"Citation is not an exact source page or recommendation returned by tools: {citation[:120]}")
