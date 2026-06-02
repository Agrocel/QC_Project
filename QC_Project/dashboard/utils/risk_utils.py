"""
risk_utils.py
=============
Risk classification helpers, color mapping, and alert summaries.
"""

from typing import Dict, List, Optional

import pandas as pd

# Industrial dark-theme palette
RISK_PALETTE = {
    "LOW":      "#22c55e",
    "MEDIUM":   "#eab308",
    "HIGH":     "#f97316",
    "CRITICAL": "#ef4444",
}

PRIORITY_PALETTE = {
    "INFO":            "#3b82f6",
    "WARNING":         "#eab308",
    "HIGH ALERT":      "#f97316",
    "CRITICAL ALERT":  "#ef4444",
}

RISK_ORDER = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def classify_risk(score: float) -> str:
    """Map composite risk score to level."""
    if score >= 0.75:
        return "CRITICAL"
    if score >= 0.50:
        return "HIGH"
    if score >= 0.25:
        return "MEDIUM"
    return "LOW"


def risk_color(level: str) -> str:
    """Hex color for a risk level."""
    return RISK_PALETTE.get(str(level).upper(), "#94a3b8")


def priority_color(priority: str) -> str:
    return PRIORITY_PALETTE.get(str(priority).upper(), "#94a3b8")


def compute_alert_summary(df: pd.DataFrame) -> Dict:
    """
    Aggregate KPIs for overview cards.

    All batch counts are batch-distinct (`batch_id.nunique()`) so a batch
    that emits multiple rows (one per process stage / parameter) is
    counted exactly once. Falls back to row counts only when the
    dataframe lacks a `batch_id` column.
    """
    if df is None or df.empty:
        return {
            "total_batches": 0, "pass_rate": 0.0, "at_risk": 0,
            "high_risk": 0, "critical": 0, "early_warnings": 0,
            "avg_fail_prob": 0.0, "risk_dist": {},
        }

    has_batch_id = "batch_id" in df.columns

    def _ucount(frame: pd.DataFrame) -> int:
        if has_batch_id:
            return int(frame["batch_id"].nunique())
        return len(frame)

    n = _ucount(df)

    # At-risk = batches with at least one fco_pass_flag==0 row.
    if "fco_pass_flag" in df.columns:
        at_risk = _ucount(df[df["fco_pass_flag"] == 0])
    else:
        at_risk = 0
    pass_rate = (1 - at_risk / n) * 100 if n else 0.0

    # Risk distribution as batch-distinct counts per level.
    risk_dist: Dict[str, int] = {}
    if "PROCESS_RISK_LEVEL" in df.columns:
        for lvl in RISK_ORDER:
            risk_dist[lvl] = _ucount(df[df["PROCESS_RISK_LEVEL"] == lvl])

    # Early warnings as a batch-distinct count.
    if "EARLY_WARNING_FLAG" in df.columns:
        early_warnings = _ucount(
            df[pd.to_numeric(df["EARLY_WARNING_FLAG"], errors="coerce") == 1]
        )
    else:
        early_warnings = 0

    # Warning-priority distribution: batch-distinct per priority.
    warning_dist: Dict[str, int] = {}
    if "WARNING_PRIORITY" in df.columns:
        for prio in df["WARNING_PRIORITY"].dropna().unique():
            warning_dist[str(prio)] = _ucount(df[df["WARNING_PRIORITY"] == prio])

    return {
        "total_batches":    n,
        "pass_rate":        round(pass_rate, 2),
        "at_risk":          at_risk,
        "high_risk":        risk_dist.get("HIGH", 0),
        "critical":         risk_dist.get("CRITICAL", 0),
        "early_warnings":   early_warnings,
        "avg_fail_prob":    round(float(df.get("failure_probability", pd.Series(0)).mean()), 4),
        "avg_risk_score":   round(float(df.get("COMPOSITE_RISK_SCORE", pd.Series(0)).mean()), 4),
        "risk_dist":        risk_dist,
        "warning_dist":     warning_dist,
    }


def filter_dataframe(
    df: pd.DataFrame,
    years: Optional[List] = None,
    seasons: Optional[List] = None,
    risk_levels: Optional[List] = None,
    stages: Optional[List] = None,
    date_range: Optional[tuple] = None,
    search: str = "",
) -> pd.DataFrame:
    """Apply sidebar filters."""
    out = df.copy()
    if years and "year" in out.columns:
        out = out[out["year"].isin(years)]
    if seasons and "season" in out.columns:
        out = out[out["season"].isin(seasons)]
    if risk_levels and "PROCESS_RISK_LEVEL" in out.columns:
        # Upstream rows (Mix Salt, Mother Liquor) carry NaN risk because
        # the FCO classifier does not score them. We let those rows pass
        # the risk filter so that selecting "Mix Salt" in the Process
        # Stage filter does not get silently zeroed out by the default
        # LOW/MEDIUM/HIGH risk selection.
        risk_col = out["PROCESS_RISK_LEVEL"]
        out = out[risk_col.isin(risk_levels) | risk_col.isna()]
    if stages and "process_stage" in out.columns:
        out = out[out["process_stage"].isin(stages)]
    if date_range and "normalized_date" in out.columns:
        start, end = date_range
        if start:
            out = out[out["normalized_date"] >= pd.Timestamp(start)]
        if end:
            out = out[out["normalized_date"] <= pd.Timestamp(end)]
    if search and search.strip():
        q = search.strip().lower()
        mask = pd.Series(False, index=out.index)
        for col in ["process_stage", "season", "top_driver_str", "RECOMMENDATIONS"]:
            if col in out.columns:
                mask |= out[col].astype(str).str.lower().str.contains(q, na=False)
        if "normalized_date" in out.columns:
            mask |= out["normalized_date"].astype(str).str.contains(q, na=False)
        out = out[mask]
    return out
