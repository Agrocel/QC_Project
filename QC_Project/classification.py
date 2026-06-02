"""
classification.py — Phase 4
Classify extracted tables into industrial process categories using
weighted keyword matching (no AI/ML).
"""

# PEP 563 — defer annotation evaluation so PEP 604 unions work on Python 3.9.
from __future__ import annotations

import re
from typing import Optional

# ---------------------------------------------------------------------------
# Process definitions with weighted keyword sets
# ---------------------------------------------------------------------------

PROCESS_KEYWORDS: dict[str, dict[str, int]] = {
    "Mix Salt": {
        "mixed_salt": 10, "mix_salt": 10, "mixedsalt": 10, "raw_mix": 8,
        "mixed salt": 10, "mix salt": 10, "raw mix": 8,
        "caso4": 4, "mgso4": 4, "mgcl2": 4, "mgcl": 3,
        "kcl": 3, "k2so4": 3,
        "insoluble": 3, "insol": 3,
        "quantity": 2, "mt": 2,
        "heap": 5,
    },
    "NaCl": {
        "nacl": 10, "sodium chloride": 10,
        "50 tpd nacl": 10, "nacl_20": 8, "nacl_50": 8,
        "spgr": 4, "specific gravity": 4, "sp.gr": 4,
        "raw water": 4, "kl": 3,
        "baume": 3,
    },
    "ML": {
        "ml": 10, "mother liquor": 10, "mother_liquor": 10,
        "50 tpd ml": 10,
        "spgr": 4, "specific gravity": 4, "sp.gr": 4,
        "raw water": 4, "kl": 3,
        "baume": 3,
    },
    "Dry SOPM": {
        "dry_sopm": 10, "dry sopm": 10, "drysopm": 10,
        "k2so4": 5, "potassium sulphate": 5,
        "k2o": 5, "mgo": 5,
        "moisture": 4,
    },
    "FCO Dry SOPM": {
        "fco": 10, "f,c,o": 10, "f_c_o": 10, "fco_sopm": 10,
        "fco dry sopm": 10, "fco_dry_sopm": 10,
        "k2so4": 4, "k2o": 4, "mgo": 4,
        "moisture": 3,
    },
    "Granules": {
        # Final_SOPM in 2025-2026 is the granules product (has B.D column)
        "granule": 10, "granules": 10,
        "final_sopm": 10, "final sopm": 10,
        "b.d": 8, "bulk density": 8, "bd": 6,
        "k2so4": 4, "k2o": 4, "mgo": 4,
        "moisture": 3,
    },
}

# Canonical process order for output
PROCESS_ORDER = ["Mix Salt", "NaCl", "ML", "Dry SOPM", "FCO Dry SOPM", "Granules"]


def _normalize(text: str) -> str:
    """Lowercase, strip, collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower().strip())


def _score_process(sheet_name: str, columns: list[str], process: str) -> int:
    """Compute weighted keyword score for a given process."""
    keywords = PROCESS_KEYWORDS[process]
    score = 0

    # Score against sheet name
    sheet_norm = _normalize(sheet_name).replace(" ", "_")
    for kw, weight in keywords.items():
        kw_norm = _normalize(kw).replace(" ", "_")
        if kw_norm in sheet_norm:
            score += weight

    # Score against column names
    col_text = " ".join(_normalize(c) for c in columns)
    for kw, weight in keywords.items():
        kw_norm = _normalize(kw)
        if kw_norm in col_text:
            score += weight

    return score


def classify_table(sheet_name: str, columns: list[str]) -> Optional[str]:
    """
    Classify a table into one of the process categories.
    Returns the process name or None if no confident match.
    """
    scores: dict[str, int] = {}
    for process in PROCESS_KEYWORDS:
        scores[process] = _score_process(sheet_name, columns, process)

    best_process = max(scores, key=lambda p: scores[p])
    best_score = scores[best_process]

    # Require a minimum confidence threshold
    if best_score < 5:
        return None

    sheet_lower = _normalize(sheet_name)
    col_lower = " ".join(_normalize(c) for c in columns)

    # Granules: Final_SOPM sheet OR any sheet with B.D / Bulk Density column
    if "final_sopm" in sheet_lower or "final sopm" in sheet_lower:
        return "Granules"
    if any(kw in col_lower for kw in ["b.d", "bulk density", " bd "]):
        return "Granules"

    # FCO: must have explicit fco signal in sheet name
    if "fco" in sheet_lower or "f,c,o" in sheet_lower or "f_c_o" in sheet_lower:
        return "FCO Dry SOPM"

    # NaCl vs ML disambiguation — use sheet name as primary signal
    if best_process in ("NaCl", "ML"):
        if " ml" in sheet_lower or sheet_lower.startswith("ml") or "mother" in sheet_lower:
            return "ML"
        if "nacl" in sheet_lower or "sodium" in sheet_lower:
            return "NaCl"
        # Column-level tiebreak: SpGr present → ML (NaCl sheets don't have SpGr)
        if any(kw in col_lower for kw in ["spgr", "sp.gr", "specific grav", "gm/ml", "gm\\ml"]):
            return "ML"

    return best_process


def classify_all(extracted_tables: list[dict]) -> list[dict]:
    """
    Add 'process' key to each extracted table dict.
    Tables that cannot be classified are tagged as 'Unknown'.
    """
    for table in extracted_tables:
        sheet = table.get("sheet", "")
        cols = list(table["df"].columns)
        process = classify_table(sheet, cols)
        table["process"] = process or "Unknown"
        if process:
            print(f"  [CLASS] {table['file']} / '{sheet}' -> {process}")
        else:
            print(f"  [CLASS] {table['file']} / '{sheet}' -> UNKNOWN (skipped)")
    return extracted_tables
