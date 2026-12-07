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
MAX_CITATION_PAGE_SPAN = 50

# A citation must resolve to a page returned by the search tool. The optional
# parentheses hold a human-readable section label taken from a PDF outline, which
# is noisy (upper case, sentence fragments, abbreviations) and therefore compared
# after normalization rather than byte-for-byte.
_CITATION_RE = re.compile(
    r"^\s*(?P<document>[A-Za-z0-9][A-Za-z0-9_.-]*)\s+p{1,2}\.\s*(?P<page>\d+)"
    r"(?:\s*[-\u2013]\s*(?P<page_end>\d+))?"
    r"(?:\s*\((?P<section>.*)\))?\s*$",
    re.DOTALL,
)
_SECTION_LABEL_PREFIX_RE = re.compile(r"^\s*sections?\s*:\s*", re.IGNORECASE)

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


def _normalize_section_label(text: str) -> str:
    """Normalize a display-only section label for tolerant comparison."""
    value = str(text or "").strip()
    # Labels arrive as ``section: "..."`` or with the whole value quoted, so
    # remove quotes and the ``section:`` prefix in either order.
    for _ in range(2):
        value = value.strip().strip("\"'`“”‘’").strip()
        value = _SECTION_LABEL_PREFIX_RE.sub("", value).strip()
    value = value.rstrip(".…").strip()
    return " ".join(value.casefold().split())


def _section_matches(claimed: str, allowed: str) -> bool:
    claimed_normalized = _normalize_section_label(claimed)
    if not claimed_normalized:
        return False
    allowed_normalized = _normalize_section_label(allowed)
    if not allowed_normalized:
        return True
    return (
        claimed_normalized == allowed_normalized
        or allowed_normalized.startswith(claimed_normalized)
        or claimed_normalized.startswith(allowed_normalized)
    )


def _parse_citation_details(value: str) -> tuple[str, int, int, str | None] | None:
    match = _CITATION_RE.match(str(value or ""))
    if match is None:
        return None
    document_id = match.group("document").strip().upper()
    try:
        start = int(match.group("page"))
        end = int(match.group("page_end") or start)
    except ValueError:  # pragma: no cover - the regex already guarantees digits
        return None
    if start < 1 or end < start or end - start >= MAX_CITATION_PAGE_SPAN:
        return None
    return document_id, start, end, match.group("section")


def parse_citation(citation: str) -> tuple[str, int, int] | None:
    """Split a citation into ``(document_id, first_page, last_page)``."""
    parsed = _parse_citation_details(citation)
    if parsed is None:
        return None
    document_id, start, end, _ = parsed
    return document_id, start, end


def allowed_citation_pages(hits: list[dict[str, Any]]) -> dict[tuple[str, int], set[str]]:
    """Map every tool-returned ``(document, page)`` pair to its section labels."""
    allowed: dict[tuple[str, int], set[str]] = {}
    for hit in hits:
        for chunk in hit.get("evidence_chunks", []) or []:
            chunk_data = _as_dict(chunk)
            document_id = str(chunk_data.get("document_id", "")).strip()
            start = chunk_data.get("page_start")
            end = chunk_data.get("page_end")
            if not document_id or not isinstance(start, int) or start < 1:
                continue
            last = end if isinstance(end, int) and end >= start else start
            last = min(last, start + MAX_CITATION_PAGE_SPAN - 1)
            section = " / ".join(str(part) for part in (chunk_data.get("section_path") or []))
            for page in range(start, last + 1):
                allowed.setdefault((document_id.upper(), page), set()).add(section)
    return allowed


def _recommendation_citation_forms(recommendation_ids: set[str]) -> set[str]:
    forms: set[str] = set()
    for recommendation_id in recommendation_ids:
        value = str(recommendation_id or "").strip()
        if value:
            forms.add(value.casefold())
            forms.add(f"csb recommendation {value}".casefold())
    return forms


def citation_is_allowed(
    citation: str,
    allowed_pages: dict[tuple[str, int], set[str]],
    recommendation_ids: set[str],
) -> bool:
    """Return True when a citation resolves to a tool-returned page or recommendation.

    The page part is the provenance claim that matters: it must belong to a chunk
    the tool returned. Section labels are display-only metadata from the PDF
    outline, so a case-insensitive, whitespace-normalized abbreviation of a known
    label is accepted, but an invented label for a known page is not.
    """
    value = str(citation or "").strip()
    if not value:
        return False
    if value.casefold() in _recommendation_citation_forms(recommendation_ids):
        return True
    parsed = _parse_citation_details(value)
    if parsed is None:
        return False
    document_id, start, end, section = parsed
    for page in range(start, end + 1):
        if (document_id, page) not in allowed_pages:
            return False
    if section is not None:
        for page in range(start, end + 1):
            sections = {label for label in allowed_pages[(document_id, page)] if label}
            if sections and not any(_section_matches(section, label) for label in sections):
                return False
    return True


def validate_answer_security(
    raw_answer: Any,
    hits: list[dict[str, Any]],
    recommendations_by_incident: dict[str, list[dict[str, Any]]],
    *,
    top_k: int,
    recommendations_per_incident: int,
) -> None:
    """Validate LLM output against tool-returned IDs, pages and hard limits."""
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

    hits_by_title: dict[str, list[dict[str, Any]]] = {}
    for hit in hits:
        hit_title = str(hit.get("title", ""))
        if hit_title:
            hits_by_title.setdefault(hit_title, []).append(hit)
    seen_incidents: set[str] = set()
    for similar in similar_incidents:
        if not isinstance(similar, dict):
            raise SecurityViolation("A similar incident entry must be an object.")
        title = similar.get("incident")
        if not isinstance(title, str) or title not in hits_by_title:
            raise SecurityViolation("LLM returned an incident title not supplied by retrieval.")
        if title in seen_incidents:
            raise SecurityViolation("LLM returned a duplicate historical incident.")
        seen_incidents.add(title)
        if not isinstance(similar.get("match_reason"), str) or len(similar["match_reason"]) > MAX_MATCH_REASON_CHARS:
            raise SecurityViolation("The incident match_reason is missing or exceeds its safety length limit.")

        # Several catalog incidents can share a title. Group them so a page or
        # recommendation returned for any same-titled hit is accepted.
        matched_hits = hits_by_title[title]
        allowed_recommendations = [
            recommendation
            for hit in matched_hits
            for recommendation in recommendations_by_incident.get(str(hit.get("incident_id", "")), [])
        ]
        allowed_rec_ids = {
            str(x.get("recommendation_id", "")) for x in allowed_recommendations
        }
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
        allowed_pages = allowed_citation_pages(matched_hits)
        for citation in citations:
            if not citation_is_allowed(citation, allowed_pages, allowed_rec_ids):
                raise SecurityViolation(f"Citation is not an exact source page or recommendation returned by tools: {citation[:120]}")
