"""
recommendation_utils.py
=======================
Parse and categorize industrial recommendations for dashboard display.
"""

import re
from typing import Dict, List

import pandas as pd

PRIORITY_PALETTE = {
    "LOW":      "#22c55e",
    "MEDIUM":   "#eab308",
    "HIGH":     "#f97316",
    "CRITICAL": "#ef4444",
}


def priority_mapping(risk_level: str) -> str:
    """Map PROCESS_RISK_LEVEL to display priority."""
    m = {
        "LOW": "LOW", "MEDIUM": "MEDIUM",
        "HIGH": "HIGH", "CRITICAL": "CRITICAL",
    }
    return m.get(str(risk_level).upper(), "MEDIUM")


def categorize_recommendations(df: pd.DataFrame) -> Dict[str, List[dict]]:
    """
    Group batch-level recommendations by risk level.
    Returns {risk_level: [{date, prob, recs, drivers}, ...]}
    """
    out: Dict[str, List[dict]] = {k: [] for k in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]}
    if df.empty or "RECOMMENDATIONS" not in df.columns:
        return out

    for _, row in df.iterrows():
        lvl = str(row.get("PROCESS_RISK_LEVEL", "LOW")).upper()
        if lvl not in out:
            lvl = "MEDIUM"
        rec_str = str(row.get("RECOMMENDATIONS", ""))
        recs = [r.strip() for r in rec_str.split(";") if r.strip()]
        out[lvl].append({
            "date":           row.get("normalized_date"),
            "prob":           row.get("failure_probability", 0),
            "risk_score":     row.get("COMPOSITE_RISK_SCORE", 0),
            "recommendations": recs,
            "drivers":        row.get("top_driver_str", ""),
            "warning":        row.get("WARNING_PRIORITY", ""),
        })
    return out


def filter_recommendations(
    categorized: Dict[str, List[dict]],
    levels: List[str] = None,
) -> Dict[str, List[dict]]:
    if not levels:
        return categorized
    return {k: v for k, v in categorized.items() if k in levels}


def parse_top_recommendations_from_text(text: str, n: int = 10) -> List[tuple]:
    """Extract frequency-ranked recommendations from recommendations_summary.txt."""
    if not text:
        return []
    lines = text.splitlines()
    results = []
    in_top = False
    for line in lines:
        if "TOP 10" in line.upper() or "frequency-ranked" in line.lower():
            in_top = True
            continue
        if in_top and line.strip().startswith("─"):
            break
        if in_top:
            m = re.match(r"\s*(\d+)\.\s*\[(\d+)\s+batches\]\s*(.+)", line)
            if m:
                results.append((int(m.group(2)), m.group(3).strip()))
    return results[:n]
