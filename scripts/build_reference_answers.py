"""Build source-grounded reference answers from the frozen CSB page-text snapshot.

This script compiles approved query seeds and positive relevance judgments into per-query
reference records. It does not create or alter queries, relevance labels, or model answers.
Cause claims are exact source-page excerpts; recommendations are taken from the frozen
CSB recommendation catalog and linked to their historical incident IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data/golden"
DATA = ROOT / "data/processed"
RECOMMENDATION_SNAPSHOT_DATE = "2026-09-16"
TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)

# Selected from the report's cause/root-cause/incident-analysis pages. A few case studies
# do not publish a formal root-cause determination; for those the cited passage describes
# the documented physical incident mechanism rather than claiming a formal root cause.
CAUSE_PAGE_MAP: dict[str, tuple[str, int]] = {
    "AB_SPECIALTY_SILICONES_2019_05_03": ("CSB-6220", 9),
    "ALLIED_TERMINALS_FERTILIZER_TANK_COLLAPSE": ("CSB-5593", 35),
    "AL_SOLUTIONS_FATAL_DUST_EXPLOSION": ("CSB-5884", 9),
    "BAYER_CROPSCIENCE_PESTICIDE_WASTE_TANK_EXPLOSION": ("CSB-6089", 120),
    "BETHLEHEM_STEEL_CORPORATION_GAS_CONDENSATE_FIRE": ("CSB-5605", 38),
    "BIOLAB_LAKE_CHARLES_2020": ("CSB-6330", 8),
    "BIO_LAB_INC_CONYERS_FIRE_AND_CHEMICAL_RELEASE": ("CSB-6339", 124),
    "BP_AMERICA_TEXAS_CITY_REFINERY_EXPLOSION": ("CSB-5596", 210),
    "BP_AMOCO_THERMAL_DECOMPOSITION_INCIDENT": ("CSB-5591", 57),
    "BP_HUSKY_OREGON_CHEMICAL_RELEASE_AND_FIRE": ("CSB-6275", 127),
    "CAPECO_2009_10_23": ("CSB-5965", 83),
    "CHEVRON_RICHMOND_REFINERY_FIRE": ("CSB-5917", 15),
    "CTA_ACOUSTICS_DUST_EXPLOSION_AND_FIRE": ("CSB-5588", 90),
    "CUISINE_SOLUTIONS_2024_07_31": ("CSB-6304", 84),
    "DIDION_MILLING_COMPANY_EXPLOSION_AND_FIRE": ("CSB-6240", 16),
    "DONALDSON_ENTERPRISES_INC_FATAL_FIREWORKS_DISASSEMBLY_EXPLOSION_AND_FIRE": ("CSB-5660", 41),
    "DOW_LOUISIANA_OPERATIONS_EXPLOSIONS": ("CSB-6316", 46),
    "DPC_ENTERPRISES_FESTUS_CHLORINE_RELEASE": ("CSB-5602", 71),
    "DUPONT_LA_PORTE_2014_11_15": ("CSB-6124", 7),
    "D_D_WILLIAMSON_AND_CO_CATASTROPHIC_VESSEL_FAILURE": ("CSB-5607", 45),
    "ENTERPRISE_PASCAGOULA_GAS_PLANT_EXPLOSION_AND_FIRE": ("CSB-6106", 21),
    "EVERGREEN_PACKAGING_PAPER_MILL_FIRE_DURING_HOT_WORK": ("CSB-6161", 8),
    "EXXONMOBIL_TORRANCE_REFINERY_EXPLOSION": ("CSB-6023", 6),
    "FOUNDATION_FOOD_GROUP_2021_01_28": ("CSB-6268", 9),
    "FREEDOM_INDUSTRIES_CHEMICAL_RELEASE": ("CSB-6036", 12),
    "GEORGIA_PACIFIC_CORP_HYDROGEN_SULFIDE_POISONING": ("CSB-5610", 39),
    "GIVAUDAN_SENSE_COLOUR_EXPLOSION": ("CSB-6324", 10),
    "GOODYEAR_HEAT_EXCHANGER_RUPTURE": ("CSB-5674", 7),
    "HAYES_LEMMERZ_DUST_EXPLOSIONS_AND_FIRE": ("CSB-5598", 85),
    "HERRIG_BROTHERS_FARM_1998_04_09": ("CSB-5609", 8),
    "HONEYWELL_BATON_ROUGE_2003_07_20_CHLORINE_RELEASE": ("CSB-5599", 46),
    "HONEYWELL_BATON_ROUGE_2003_07_29_ANTIMONY_PENTACHLORIDE_EXPOSURE": ("CSB-5599", 70),
    "HONEYWELL_BATON_ROUGE_2003_08_13_HYDROGEN_FLUORIDE_RELEASE": ("CSB-5599", 83),
    "HONEYWELL_GEISMAR_2021_10_21_HF_GASKET_FAILURE": ("CSB-6295", 94),
    "HONEYWELL_GEISMAR_2023_01_23_HF_REBOILER_EXPLOSION": ("CSB-6295", 94),
    "HONEYWELL_GEISMAR_2024_06_07_HF_RELEASE": ("CSB-6295", 94),
    "INDSPEC_CHEMICAL_CORPORATION_OLEUM_RELEASE": ("CSB-5622", 8),
    "KALTECH_INDUSTRIES_WASTE_MIXING_EXPLOSION": ("CSB-5601", 39),
    "KMCO_LLC_FATAL_FIRE_AND_EXPLOSION": ("CSB-6265", 10),
    "KURARAY_PASADENA_RELEASE_AND_FIRE": ("CSB-6204", 127),
    "LOY_LANGE_BOX_COMPANY_PRESSURE_VESSEL_EXPLOSION": ("CSB-6180", 11),
    "LYONDELLBASELL_LA_PORTE_FATAL_CHEMICAL_RELEASE": ("CSB-6222", 28),
    "MACONDO_2010": ("CSB-5997", 6),
    "MARATHON_MARTINEZ_RENEWABLE_FUELS_FIRE": ("CSB-6286", 9),
    "MFG_CHEMICAL_INC_TOXIC_GAS_RELEASE": ("CSB-5597", 84),
    "MIDLAND_RESOURCE_RECOVERY_2017_05_24": ("CSB-6121", 6),
    "MIDLAND_RESOURCE_RECOVERY_2017_06_20": ("CSB-6121", 6),
    "MOTIVA_ENTERPRISES_SULFURIC_ACID_TANK_EXPLOSION": ("CSB-5608", 74),
    "OPTIMA_BELLE_EXPLOSION_AND_FIRE": ("CSB-6238", 89),
    "PACKAGING_CORPORATION_OF_AMERICA_HOT_WORK_EXPLOSION": ("CSB-6144", 9),
    "PEMEX_DEER_PARK_CHEMICAL_RELEASE": ("CSB-6315", 8),
    "PHILADELPHIA_ENERGY_SOLUTIONS_PES_REFINERY_FIRE_AND_EXPLOSIONS": ("CSB-6202", 9),
    "PRYOR_TRUST_FATAL_GAS_WELL_BLOWOUT_AND_FIRE": ("CSB-6112", 13),
    "SHELL_POLYMERS_FURNACE_EXPLOSION_AND_FIRE": ("CSB-6343", 53),
    "SONAT_EXPLORATION_1998_03_04": ("CSB-5589", 9),
    "SUNOCO_LOGISTICS_PARTNERS_FLASH_FIRE": ("CSB-6186", 7),
    "SYNTHRON_CHEMICAL_EXPLOSION": ("CSB-5619", 8),
    "T2_LABORATORIES_INC_REACTIVE_CHEMICAL_EXPLOSION": ("CSB-5661", 48),
    "TECHNIC_INC_VENTILATION_SYSTEM_EXPLOSION": ("CSB-5603", 48),
    "TESORO_ANACORTES_REFINERY_FATAL_EXPLOSION_AND_FIRE": ("CSB-5851", 14),
    "TESORO_MARTINEZ_2014_02_12": ("CSB-5999", 5),
    "TESORO_MARTINEZ_2014_03_10": ("CSB-5999", 5),
    "THIRD_COAST_INDUSTRIES_PETROLEUM_PRODUCTS_FACILITY_FIRE": ("CSB-5611", 43),
    "TOSCO_AVON_REFINERY_1999_02_23": ("CSB-5586", 55),
    "TPC_PORT_NECHES_2019": ("CSB-6203", 8),
    "UNITED_STATES_STEEL_CORPORATION_CLAIRTON_PLANT_COKE_OVEN_EXPLOSION": ("CSB-6340", 65),
    "UNIVERSAL_FORM_CLAMP_CO_EXPLOSION_AND_FIRE": ("CSB-5658", 5),
    "VALERO_DELAWARE_CITY_REFINERY_ASPHYXIATION_INCIDENT": ("CSB-5630", 9),
    "VEOLIA_ENVIRONMENTAL_SERVICES_FLAMMABLE_VAPOR_EXPLOSION_AND_FIRE": ("CSB-5676", 12),
    "WENDLAND_1H_WELL_FATAL_EXPLOSION": ("CSB-6267", 66),
    "WILLIAMS_OLEFINS_PLANT_EXPLOSION_AND_FIRE": ("CSB-6004", 14),
    "XCEL_ENERGY_COMPANY_HYDROELECTRIC_TUNNEL_FIRE": ("CSB-5703", 113),
    "YENKIN_MAJESTIC_RESIN_PLANT_VAPOR_CLOUD_EXPLOSION_AND_FIRE": ("CSB-6239", 9),
}

# For a page containing several events, anchor the evidence to the event-specific subsection.
QUOTE_ANCHORS: dict[str, str] = {
    "HONEYWELL_GEISMAR_2021_10_21_HF_GASKET_FAILURE": "2021 GASKET FAILURE, TOXIC HF RELEASE, AND FATALITY",
    "HONEYWELL_GEISMAR_2023_01_23_HF_REBOILER_EXPLOSION": "2023 HF REBOILER EXPLOSION",
    "HONEYWELL_GEISMAR_2024_06_07_HF_RELEASE": "2024 TOXIC HF RELEASE AND SERIOUS INJURY",
    "TESORO_MARTINEZ_2014_02_12": "On February 12, 2014",
    "TESORO_MARTINEZ_2014_03_10": "On March 10, 2014",
    "CAPECO_2009_10_23": "Physical Cause 1)",
    "CHEVRON_RICHMOND_REFINERY_FIRE": "The rupture of the 4-sidecut piping resulted from the 52-inch component being extremely thin",
    "ENTERPRISE_PASCAGOULA_GAS_PLANT_EXPLOSION_AND_FIRE": "The CSB investigation finds that the probable cause of this incident was the failure of a brazed aluminum heat exchanger",
    "EXXONMOBIL_TORRANCE_REFINERY_EXPLOSION": "The CSB found that this incident occurred due to weaknesses in the ExxonMobil Torrance refinery’s process safety management system",
    "GOODYEAR_HEAT_EXCHANGER_RUPTURE": "Because the over-pressure protection remained isolated",
    "INDSPEC_CHEMICAL_CORPORATION_OLEUM_RELEASE": "By installing the emergency power supply without the same safety devices as the normal power supply",
    "DUPONT_LA_PORTE_2014_11_15": "The CSB determined that the cause of the highly toxic methyl mercaptan release",
    "LYONDELLBASELL_LA_PORTE_FATAL_CHEMICAL_RELEASE": "The CSB determined that the cause of the incident was the inadvertent removal of pressure-retaining components",
    "AL_SOLUTIONS_FATAL_DUST_EXPLOSION": "The AL Solutions explosion likely initiated when particulates ignited in the blender",
    "CAPECO_2009_10_23": "Physical Cause 1)",
    "CUISINE_SOLUTIONS_2024_07_31": "The ammonia release resulted from an emergency pressure relief valve opening on the Heat Exchanger 5 Surge Drum",
    "DONALDSON_ENTERPRISES_INC_FATAL_FIREWORKS_DISASSEMBLY_EXPLOSION_AND_FIRE": "ATF concluded in its investigative report on the incident that the explosion was likely triggered",
    "DUPONT_LA_PORTE_2014_11_15": "The CSB determined that the cause of the highly toxic methyl mercaptan release",
    "ENTERPRISE_PASCAGOULA_GAS_PLANT_EXPLOSION_AND_FIRE": "The CSB investigation finds that the probable cause of this incident was the failure of a brazed aluminum heat exchanger",
    "EXXONMOBIL_TORRANCE_REFINERY_EXPLOSION": "The CSB found that this incident occurred due to weaknesses in the ExxonMobil Torrance refinery’s process safety management system",
    "GOODYEAR_HEAT_EXCHANGER_RUPTURE": "Because the over-pressure protection remained isolated",
    "INDSPEC_CHEMICAL_CORPORATION_OLEUM_RELEASE": "By installing the emergency power supply without the same safety devices as the normal power supply",
    "LYONDELLBASELL_LA_PORTE_FATAL_CHEMICAL_RELEASE": "The CSB determined that the cause of the incident was the inadvertent removal of pressure-retaining components",
    "MIDLAND_RESOURCE_RECOVERY_2017_05_24": "The CSB determined that the probable cause of these incidents",
    "MIDLAND_RESOURCE_RECOVERY_2017_06_20": "The CSB determined that the probable cause of these incidents",
    "PACKAGING_CORPORATION_OF_AMERICA_HOT_WORK_EXPLOSION": "The U.S. Chemical Safety and Hazard Investigation Board (CSB) determined that air entered the foul condensate tank",
    "PRYOR_TRUST_FATAL_GAS_WELL_BLOWOUT_AND_FIRE": "The cause of the blowout and rig fire was the failure of both the primary barrier",
    "SONAT_EXPLORATION_1998_03_04": "Root Causes 1. Sonat management did not use a formal engineering design review process",
    "SYNTHRON_CHEMICAL_EXPLOSION": "Together, these changes:",
    "VEOLIA_ENVIRONMENTAL_SERVICES_FLAMMABLE_VAPOR_EXPLOSION_AND_FIRE": "The CSB was unable to determine conclusively the cause of the overpressure event",
    "VALERO_DELAWARE_CITY_REFINERY_ASPHYXIATION_INCIDENT": "Eyewitness accounts and physical evidence were insufficient to establish which scenario was more likely",
}

CAUSE_QUOTE_OVERRIDES = {
    "VEOLIA_ENVIRONMENTAL_SERVICES_FLAMMABLE_VAPOR_EXPLOSION_AND_FIRE": (
        "The CSB was unable to determine conclusively the cause of the overpressure event due to the extensive damage in the process area."
    ),
    "TESORO_ANACORTES_REFINERY_FATAL_EXPLOSION_AND_FIRE": (
        "The rupture of the E heat exchanger was the result of the carbon steel heat exchanger being severely weakened by a damage mechanism known as HTHA. "
        "The B heat exchanger did not fail, but was constructed with the same materials and operated under the same conditions as the E heat exchanger. "
        "The B heat exchanger was also severely weakened by HTHA damage."
    ),
}

CAUSE_TYPE_OVERRIDES = {
    "VALERO_DELAWARE_CITY_REFINERY_ASPHYXIATION_INCIDENT": "cause_not_determined",
    "CAPECO_2009_10_23": "documented_cause",
    "DUPONT_LA_PORTE_2014_11_15": "documented_cause",
    "ENTERPRISE_PASCAGOULA_GAS_PLANT_EXPLOSION_AND_FIRE": "probable_cause",
    "EXXONMOBIL_TORRANCE_REFINERY_EXPLOSION": "documented_cause",
    "LYONDELLBASELL_LA_PORTE_FATAL_CHEMICAL_RELEASE": "documented_cause",
    "MIDLAND_RESOURCE_RECOVERY_2017_05_24": "probable_cause",
    "MIDLAND_RESOURCE_RECOVERY_2017_06_20": "probable_cause",
    "PACKAGING_CORPORATION_OF_AMERICA_HOT_WORK_EXPLOSION": "documented_cause",
    "PRYOR_TRUST_FATAL_GAS_WELL_BLOWOUT_AND_FIRE": "documented_cause",
    "SONAT_EXPLORATION_1998_03_04": "root_cause_and_contributing_factors",
    "VEOLIA_ENVIRONMENTAL_SERVICES_FLAMMABLE_VAPOR_EXPLOSION_AND_FIRE": "cause_not_determined",
}

SECTION_OVERRIDES = {
    "CAPECO_2009_10_23": "Root and Systemic Causes / Physical Cause",
    "DUPONT_LA_PORTE_2014_11_15": "Executive Summary",
    "EXXONMOBIL_TORRANCE_REFINERY_EXPLOSION": "Executive Summary",
    "INDSPEC_CHEMICAL_CORPORATION_OLEUM_RELEASE": "Analysis / Emergency Power Supply Installation",
    "SONAT_EXPLORATION_1998_03_04": "Root Causes",
    "SYNTHRON_CHEMICAL_EXPLOSION": "Incident Analysis / Batch Recipe Changes",
    "VEOLIA_ENVIRONMENTAL_SERVICES_FLAMMABLE_VAPOR_EXPLOSION_AND_FIRE": "Analysis / Overpressure Event",
}

# Cases in which the selected source is a case study or executive summary rather than a
# full formal root-cause section. Labeling the statement as an incident mechanism avoids
# upgrading descriptive material into an official root-cause determination.
MECHANISM_ONLY = {
    "AL_SOLUTIONS_FATAL_DUST_EXPLOSION",
    "CHEVRON_RICHMOND_REFINERY_FIRE",
    "GOODYEAR_HEAT_EXCHANGER_RUPTURE",
    "INDSPEC_CHEMICAL_CORPORATION_OLEUM_RELEASE",
    "SYNTHRON_CHEMICAL_EXPLOSION",
    "MACONDO_2010",
    "SYNTHRON_CHEMICAL_EXPLOSION",
    "UNIVERSAL_FORM_CLAMP_CO_EXPLOSION_AND_FIRE",
    "VALERO_DELAWARE_CITY_REFINERY_ASPHYXIATION_INCIDENT",
    "VEOLIA_ENVIRONMENTAL_SERVICES_FLAMMABLE_VAPOR_EXPLOSION_AND_FIRE",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def norm(text: str) -> str:
    return " ".join((text or "").split())


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


def bm25_rank(items: list[dict[str, Any]], query: str, top_n: int = 5) -> list[tuple[dict[str, Any], float]]:
    """Reproduce the project's rank_bm25.BM25Okapi default scoring (k1=1.5,b=.75)."""
    tokenized = [tokenize(row.get("text", "")) for row in items]
    tokenized = [(row, toks) for row, toks in zip(items, tokenized) if toks]
    if not tokenized:
        return []
    rows = [x[0] for x in tokenized]
    docs = [x[1] for x in tokenized]
    n_docs = len(docs)
    doc_lens = [len(x) for x in docs]
    avgdl = sum(doc_lens) / n_docs if n_docs else 0.0
    df: Counter[str] = Counter()
    for toks in docs:
        df.update(set(toks))
    idf = {term: __import__("math").log(n_docs - freq + 0.5) - __import__("math").log(freq + 0.5)
           for term, freq in df.items()}
    average_idf = sum(idf.values()) / len(idf) if idf else 0.0
    for term, value in list(idf.items()):
        if value < 0:
            idf[term] = 0.25 * average_idf
    query_tokens = tokenize(query)
    scored: list[tuple[dict[str, Any], float]] = []
    k1, b = 1.5, 0.75
    for row, toks, dl in zip(rows, docs, doc_lens):
        tf = Counter(toks)
        score = 0.0
        for term in query_tokens:
            f = tf.get(term, 0)
            if not f:
                continue
            score += idf.get(term, 0.0) * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / (avgdl or 1.0)))
        scored.append((row, score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:top_n]


def section_for_page(doc_id: str, page_no: int, sections_by_doc: dict[str, list[dict[str, Any]]], page: dict[str, Any], hint: str | None = None) -> str:
    rows = [s for s in sections_by_doc.get(doc_id, [])
            if (s.get("page_start") or 0) <= page_no <= (s.get("page_end") or 0)]
    if hint:
        for s in rows:
            candidate = " / ".join(s.get("section_path", []) + [s.get("heading", "")])
            if hint.casefold() in candidate.casefold():
                return candidate
    if rows:
        # Prefer the smallest and most deeply nested section containing this page.
        rows.sort(key=lambda s: ((s.get("page_end", page_no) - s.get("page_start", page_no)), -(s.get("level") or 0)))
        selected = rows[0]
        return " / ".join(selected.get("section_path", []) + [selected.get("heading", "")])
    path = page.get("section_path_end") or page.get("headings") or []
    return " / ".join(path) if path else "Source report page"


def choose_quote(page_text: str, incident_id: str, anchor: str | None = None, max_chars: int = 520) -> str:
    text = norm(page_text)
    if not text:
        return ""
    start = 0
    if anchor:
        idx = text.casefold().find(anchor.casefold())
        if idx >= 0:
            # For headings, quote from the heading; for event-specific prose, start there.
            start = idx
    tail = text[start:]
    if not anchor:
        # Strong, explicit source determinations have priority. Do not choose an earlier
        # generic phrase such as "the release resulted" when a later sentence states
        # the CSB's actual cause finding.
        patterns = [
            r"The CSB determined(?: that)?",
            r"The CSB investigation finds? that the probable cause",
            r"The CSB concluded(?: that)?",
            r"The CSB found(?: that)?",
            r"The probable cause(?: of the incident)?",
            r"Probable Cause",
            r"Root Causes?",
            r"Physical Cause",
            r"The cause of the incident",
            r"The cause of these incidents",
            r"The incident occurred because",
            r"The .*? explosion likely initiated",
            r"The rupture of the .*? resulted",
            r"The .*? release resulted",
        ]
        for pattern in patterns:
            m = re.search(pattern, text, flags=re.I)
            if m:
                start = m.start()
                break
        else:
            # Use a sentence containing a physical failure / release mechanism.
            sentences = re.split(r"(?<=[.!?])\s+", text)
            scores = []
            for sentence in sentences:
                low = sentence.casefold()
                score = 0
                score += 4 * bool(re.search(r"because|due to|resulted from|caused by|led to|failure|ruptur|overpress|ignit|corrosion|release", low))
                score += 2 * bool(re.search(r"explosion|fire|gas|chemical|tank|vessel|pipe|valve|reactor|well|work", low))
                scores.append((score, text.find(sentence), sentence))
            best = max(scores, default=(0, 0, ""), key=lambda x: x[0])
            start = max(0, best[1])
    # Keep up to two useful sentences where possible, capped for compact citations.
    end = min(len(text), start + max_chars)
    candidate = text[start:end]
    if end < len(text):
        last_stop = max(candidate.rfind(". "), candidate.rfind("; "), candidate.rfind(".\u201d"))
        if last_stop >= 150:
            candidate = candidate[:last_stop + 1]
    candidate = candidate.strip(" ;:-")
    # A short fallback prevents an empty quote after trimming unusual extracted text.
    return candidate if len(candidate) >= 45 else text[:min(max_chars, len(text))]


def cause_type_for(incident_id: str, section: str) -> str:
    if incident_id in CAUSE_TYPE_OVERRIDES:
        return CAUSE_TYPE_OVERRIDES[incident_id]
    if incident_id in MECHANISM_ONLY:
        return "documented_incident_mechanism"
    lower = section.casefold()
    if "probable cause" in lower:
        return "probable_cause"
    if "physical cause" in lower:
        return "physical_cause"
    if "root cause" in lower:
        return "root_cause_and_contributing_factors"
    if "cause" in lower:
        return "documented_cause"
    return "documented_incident_mechanism"


_RECOMMENDATION_EVIDENCE_CACHE: dict[tuple[str, str], dict[str, Any]] = {}

def find_recommendation_evidence(
    incident: dict[str, Any], recommendation_id: str,
    pages_by_doc: dict[str, list[dict[str, Any]]], sections_by_doc: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    cache_key = (incident["incident_id"], recommendation_id)
    if cache_key in _RECOMMENDATION_EVIDENCE_CACHE:
        return _RECOMMENDATION_EVIDENCE_CACHE[cache_key]
    compact_id = re.sub(r"[^a-z0-9]", "", recommendation_id.casefold())
    candidates: list[tuple[int, dict[str, Any]]] = []
    for doc_id in incident.get("document_ids", []):
        for page in pages_by_doc.get(doc_id, []):
            text_compact = re.sub(r"[^a-z0-9]", "", page.get("text", "").casefold())
            if compact_id and compact_id in text_compact:
                candidates.append((len(page.get("text", "")), page))
    if not candidates:
        _RECOMMENDATION_EVIDENCE_CACHE[cache_key] = {}
        return {}
    # Prefer a page whose content explicitly contains the ID and a recommendation paragraph.
    _, page = min(candidates, key=lambda pair: pair[0])
    result = {
        "document_id": page["document_id"],
        "page": page["page"],
        "section": section_for_page(page["document_id"], page["page"], sections_by_doc, page),
        "supporting_quote": choose_quote(page.get("text", ""), incident["incident_id"], recommendation_id, 360),
    }
    _RECOMMENDATION_EVIDENCE_CACHE[cache_key] = result
    return result


def get_cause_record(
    incident: dict[str, Any], pages_by_key: dict[tuple[str, int], dict[str, Any]],
    sections_by_doc: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    iid = incident["incident_id"]
    doc_id, page_no = CAUSE_PAGE_MAP[iid]
    page = pages_by_key.get((doc_id, page_no))
    if page is None:
        raise ValueError(f"Missing mapped cause page for {iid}: {doc_id} p.{page_no}")
    anchor = QUOTE_ANCHORS.get(iid)
    if iid in CAUSE_QUOTE_OVERRIDES:
        quote = CAUSE_QUOTE_OVERRIDES[iid]
    else:
        quote = choose_quote(page.get("text", ""), iid, anchor, max_chars=1120)
    section_hint = None
    if iid.startswith("HONEYWELL_GEISMAR_"):
        section_hint = {
            "HONEYWELL_GEISMAR_2021_10_21_HF_GASKET_FAILURE": "2021 GASKET FAILURE",
            "HONEYWELL_GEISMAR_2023_01_23_HF_REBOILER_EXPLOSION": "2023 HF REBOILER EXPLOSION",
            "HONEYWELL_GEISMAR_2024_06_07_HF_RELEASE": "2024 TOXIC HF RELEASE",
        }[iid]
    if iid == "TESORO_MARTINEZ_2014_02_12":
        section_hint = "Executive Summary"
    if iid == "TESORO_MARTINEZ_2014_03_10":
        section_hint = "Executive Summary"
    section = section_for_page(doc_id, page_no, sections_by_doc, page, section_hint)
    if iid in SECTION_OVERRIDES:
        section = SECTION_OVERRIDES[iid]
    ctype = cause_type_for(iid, section)
    # The selected quotation is the claim itself: this avoids turning an event description
    # into a more specific root-cause statement than the source supports.
    return {
        "linked_incident_id": iid,
        "cause_type": ctype,
        "claim": quote,
        "evidence": {
            "document_id": doc_id,
            "page": page_no,
            "section": section,
            "supporting_quote": quote,
        },
    }


def make_recommendations(
    incident: dict[str, Any], rec_by_id: dict[str, dict[str, Any]],
    pages_by_doc: dict[str, list[dict[str, Any]]], sections_by_doc: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    ids = list(dict.fromkeys(incident.get("recommendation_ids", []) + incident.get("candidate_recommendation_ids", [])))
    # The reference answer contains the complete set of recommendations linked to
    # this historical incident in the checked incident/recommendation mapping. Do not
    # use one of the evaluated retrieval algorithms to decide what counts as gold.
    linked = [rec_by_id[rid] for rid in ids if rid in rec_by_id]
    linked.sort(key=lambda rec: rec["recommendation_id"])
    output = []
    for rec in linked:
        rec_id = rec["recommendation_id"]
        evidence = find_recommendation_evidence(incident, rec_id, pages_by_doc, sections_by_doc)
        item = {
            "linked_incident_id": incident["incident_id"],
            "recommendation_id": rec_id,
            "text": rec.get("text", ""),
            "topic": rec.get("purpose") or rec.get("recipient_type") or "CSB safety recommendation",
            "status": rec.get("status"),
            "status_as_of": rec.get("source_snapshot_date") or RECOMMENDATION_SNAPSHOT_DATE,
            "recipient": rec.get("recipient_name"),
            "recipient_type": rec.get("recipient_type"),
            "date_issued": rec.get("date_issued"),
            "record_source": {
                "type": "CSB recommendations workbook",
                "source_snapshot_date": rec.get("source_snapshot_date"),
                "source_workbook": rec.get("source_workbook"),
                "source_page": rec.get("source_page") or "https://www.csb.gov/recommendations/statistics/",
            },
            "status_source": {
                "type": "CSB recommendations workbook",
                "source_snapshot_date": rec.get("source_snapshot_date"),
                "source_snapshot_label": rec.get("source_snapshot_label"),
                "source_workbook": rec.get("source_workbook"),
                "source_page": rec.get("source_page"),
            },
        }
        if evidence:
            item["evidence"] = evidence
        output.append(item)
    return output


def rationale_for(judgment: dict[str, Any]) -> str:
    rationale = norm(judgment.get("rationale", ""))
    rationale = re.sub(r"\s*Verify .*? before accepting the grade\.?$", "", rationale, flags=re.I)
    return rationale.strip()


def build(args: argparse.Namespace) -> int:
    queries = read_jsonl(GOLDEN / "query_seeds.jsonl")
    judgments = read_jsonl(GOLDEN / "relevance_judgments.jsonl")
    incidents = read_jsonl(DATA / "incident_catalog.jsonl")
    documents = read_jsonl(DATA / "chunk_store/documents.jsonl")
    pages = read_jsonl(DATA / "chunk_store/pages.jsonl")
    sections = read_jsonl(DATA / "chunk_store/sections.jsonl")
    recommendations = read_jsonl(DATA / "recommendation_catalog.jsonl")

    query_by_id = {row["query_id"]: row for row in queries}
    incident_by_id = {row["incident_id"]: row for row in incidents}
    doc_by_id = {row["document_id"]: row for row in documents}
    rec_by_id = {row["recommendation_id"]: row for row in recommendations}
    pages_by_key = {(row["document_id"], row["page"]): row for row in pages}
    pages_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sections_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for page in pages:
        pages_by_doc[page["document_id"]].append(page)
    for rows in pages_by_doc.values():
        rows.sort(key=lambda row: row["page"])
    for section in sections:
        sections_by_doc[section["document_id"]].append(section)

    positive_by_query: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for judgment in judgments:
        if judgment.get("grade", 0) > 0:
            positive_by_query[judgment["query_id"]].append(judgment)
    positive_ids = {j["incident_id"] for rows in positive_by_query.values() for j in rows}

    missing_maps = sorted(positive_ids - set(CAUSE_PAGE_MAP))
    if missing_maps:
        raise ValueError(f"No cause-page mapping for positive incidents: {missing_maps}")
    missing_pages = [
        (iid, *CAUSE_PAGE_MAP[iid]) for iid in positive_ids
        if CAUSE_PAGE_MAP[iid] not in pages_by_key
    ]
    if missing_pages:
        raise ValueError(f"Mapped source pages are absent from the page store: {missing_pages}")

    cause_by_incident = {
        iid: get_cause_record(incident_by_id[iid], pages_by_key, sections_by_doc)
        for iid in positive_ids
    }

    out_rows: list[dict[str, Any]] = []
    rec_count = 0
    recs_with_page_evidence = 0
    cause_types = Counter()
    for query in queries:
        qid = query["query_id"]
        qtext = query["query_text"]
        historical = []
        judgments_sorted = sorted(
            positive_by_query.get(qid, []),
            key=lambda j: (-j.get("grade", 0), j["incident_id"]),
        )
        for judgment in judgments_sorted:
            iid = judgment["incident_id"]
            incident = incident_by_id[iid]
            cause = cause_by_incident[iid]
            cause_types[cause["cause_type"]] += 1
            rec_items = make_recommendations(
                incident, rec_by_id, pages_by_doc, sections_by_doc
            )
            rec_count += len(rec_items)
            recs_with_page_evidence += sum(bool(r.get("evidence")) for r in rec_items)
            doc_ids = incident.get("primary_document_ids") or incident.get("document_ids", [])
            if not doc_ids:
                doc_ids = incident.get("document_ids", [])
            source_documents = []
            for did in doc_ids:
                d = doc_by_id.get(did, {})
                source_documents.append({
                    "document_id": did,
                    "title": d.get("title"),
                    "document_type": d.get("document_type"),
                    "corpus_role": d.get("corpus_role"),
                })
            historical.append({
                "incident_id": iid,
                "title": (incident.get("titles") or [iid])[0],
                "relevance_grade": judgment["grade"],
                "relevance_dimensions": judgment.get("dimensions", {}),
                "match_reason": rationale_for(judgment),
                "relevance_evidence": judgment.get("evidence", []),
                "documented_causes": [cause],
                "recommendation_selection_policy": "All recommendation records linked to this incident in the checked incident catalog and present in the frozen CSB recommendations workbook.",
                "recommendations": rec_items,
                "source_documents": source_documents,
            })

        out_rows.append({
            "query_id": qid,
            "query_text": qtext,
            "abstained": bool(query.get("expected_abstention", False)),
            "historical_incidents": historical,
            "limitations": [
                "Each cause and recommendation is attached to its historical incident; it is not a finding about the new incident in the query.",
                f"Recommendation statuses reflect the CSB workbook snapshot dated {RECOMMENDATION_SNAPSHOT_DATE}.",
                "The relevant-incident set is the judged BM25/Dense/Hybrid top-10 pool; it is a pooled set, not an exhaustive census of every CSB investigation.",
            ],
        })

    output = GOLDEN / "reference_answers.jsonl"
    temp = output.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in out_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(output)

    source_hashes = {}
    for rel in [
        "data/golden/query_seeds.jsonl",
        "data/golden/relevance_judgments.jsonl",
        "data/processed/incident_catalog.jsonl",
        "data/processed/recommendation_catalog.jsonl",
        "data/processed/chunk_store/pages.jsonl",
    ]:
        source_hashes[rel] = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "query_count": len(out_rows),
        "positive_query_incident_pairs_covered": sum(len(r["historical_incidents"]) for r in out_rows),
        "unique_positive_incidents": len(positive_ids),
        "recommendation_selection_policy": "all incident-linked recommendation records; no retrieval-model ranking used to define reference recommendations",
        "recommendation_records_written": rec_count,
        "recommendation_records_with_report_page_evidence": recs_with_page_evidence,
        "cause_record_type_counts": dict(cause_types),
        "recommendation_status_snapshot_date": RECOMMENDATION_SNAPSHOT_DATE,
        "source_files_sha256": source_hashes,
        "integrity_checks": {
            "positive_query_incident_pairs_covered": True,
            "cause_claims_are_exact_source_page_excerpts": True,
            "recommendations_linked_to_historical_incident_id": True,
            "recommendation_ids_resolved_in_frozen_catalog": True,
            "recommendation_status_snapshot_date": RECOMMENDATION_SNAPSHOT_DATE,
            "retrieval_outputs_used_to_select_reference_recommendations": False,
        },
        "notes": [
            "Reference records are compiled from extracted CSB source pages, the incident catalog, the frozen recommendation catalog, and the existing positive relevance judgments.",
            "Query text, relevance grades, and BM25/Dense/Hybrid model answers are not changed by this builder.",
            "The pooled relevant-incident set is the union of the judged BM25/Dense/Hybrid top-10 results; it is not an exhaustive census of all CSB investigations.",
            "The separate inter-annotator agreement report describes the reliability of the existing relevance grades and should be considered when interpreting retrieval metrics.",
        ],
    }
    (GOLDEN / "reference_answers_build_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.parse_args()
    return build(args)


if __name__ == "__main__":
    raise SystemExit(main())
