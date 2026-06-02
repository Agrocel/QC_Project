"""
human_language.py
=================
Convert technical feature names, risk scores, and explanations into
operator-friendly industrial language.

Used by every dashboard page so that no raw column names like
`mg_k_ratio` or `batch_stability_score` ever reach the operator.
"""

import re
from typing import List, Optional

import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Driver / feature  →  Plain English industrial phrase
# ─────────────────────────────────────────────────────────────────────────────
DRIVER_PLAIN_LANGUAGE = {
    # Chemistry rolling/lag features
    "moisture_percent_roll7_mean":  "Rising 7-day moisture trend",
    "moisture_percent_roll14_mean": "Rising 14-day moisture trend",
    "moisture_percent_roll7_std":   "Moisture fluctuation in last week",
    "moisture_percent_lag1":        "Previous batch moisture level",

    "nacl_percent_roll7_mean":  "Rising 7-day NaCl carryover",
    "nacl_percent_roll14_mean": "Rising 14-day NaCl trend",
    "nacl_percent_roll7_std":   "NaCl variability in last week",
    "nacl_percent_lag1":        "Previous batch NaCl level",

    "mg_percent_roll7_mean":  "Rising 7-day magnesium contamination",
    "mg_percent_roll14_mean": "Rising 14-day magnesium trend",
    "mg_percent_roll7_std":   "Magnesium variability in last week",
    "mg_percent_lag1":        "Previous batch magnesium level",

    "k_percent_roll7_mean":  "Declining 7-day potassium availability",
    "k_percent_roll14_mean": "Declining 14-day potassium trend",
    "k_percent_roll7_std":   "Potassium variability",
    "k_percent_lag1":        "Previous batch potassium level",

    "sulphate_percent_roll7_mean":  "Rising sulphate level (7-day)",
    "sulphate_percent_roll14_mean": "Rising sulphate level (14-day)",
    "sulphate_percent_roll7_std":   "Sulphate fluctuation",

    "insoluble_percent_roll7_mean": "Rising insolubles (feed contamination)",
    "insoluble_percent_roll14_mean":"Sustained insolubles in feed",

    # Upstream stage aggregates
    "avg_mixsalt_k_7d":      "Mix Salt potassium quality (7-day avg)",
    "avg_mixsalt_k_14d":     "Mix Salt potassium quality (14-day avg)",
    "avg_mixsalt_mg_7d":     "Mix Salt magnesium contamination (7-day)",
    "avg_mixsalt_nacl_7d":   "Mix Salt NaCl level (7-day)",
    "avg_mixsalt_cl_7d":     "Mix Salt chloride level (7-day)",
    "avg_mixsalt_so4_7d":    "Mix Salt sulphate level (7-day)",
    "std_mixsalt_nacl_7d":   "Mix Salt NaCl variability (7-day)",
    "max_mixsalt_cl_7d":     "Peak chloride in Mix Salt feed",
    "cv_mixsalt_k_7d":       "Mix Salt K consistency (7-day)",

    "avg_ml_specific_gravity_7d": "Mother Liquor density (7-day)",
    "avg_ml_k_7d":               "Mother Liquor potassium (7-day)",
    "avg_ml_mg_7d":              "Mother Liquor magnesium (7-day)",
    "avg_ml_nacl_7d":            "Mother Liquor NaCl (7-day)",
    "ml_variability_index_7d":   "Mother Liquor variability",

    "avg_nacl_rejection_7d":     "NaCl rejection efficiency (7-day)",
    "nacl_process_variability_7d":"NaCl rejection variability",

    # Process stability / drift
    "batch_stability_score":      "Batch stability index",
    "rolling_process_stability":  "Recent process stability trend",
    "Stability_Composite":        "Overall process stability",
    "process_drift_score":        "Process drift indicator",
    "drift_abs_roll7":            "Recent drift intensity",
    "impurity_variability_index": "Impurity variability",

    # Chain features
    "chain_completeness":        "Process traceability completeness",
    "chain_overall_confidence":  "Process chain confidence",
    "chain_nacl_removal_efficiency": "Chain-wide NaCl removal",
    "chain_k_recovery_efficiency":   "Chain-wide K recovery",
    "chain_yield_mix_to_ml":     "Mix Salt → ML yield",
    "chain_yield_ml_to_fco":     "ML → FCO yield",
    "chain_process_stability_index": "Chain stability",
    "Chain_Continuity_Score":    "Upstream chain continuity",
    "linkage_confidence_score":  "Batch linkage confidence",
    "process_influence_confidence_score": "Process influence confidence",
    "stages_skipped_to_upstream":"Missing upstream stage data",
    "stages_skipped_to_downstream":"Missing downstream stage data",

    # Recovery
    "rolling_potassium_recovery_index": "Potassium recovery index",
    "recovery_slope_5":          "Short-term recovery trend",

    # Seasonal
    "is_monsoon":  "Monsoon season effect",
    "is_summer":   "Summer season effect",
    "is_winter":   "Winter season effect",
    "month_sin":   "Seasonal cycle position",
    "month_cos":   "Seasonal cycle position",

    # Direct chemistry (only if leakage-safe model uses them)
    "moisture_percent":  "Upstream moisture level",
    "nacl_percent":      "Upstream NaCl level",
    "mg_percent":        "Upstream magnesium level",
    "k_percent":         "Upstream potassium level",
    "sulphate_percent":  "Upstream sulphate level",
    "insoluble_percent": "Feed insoluble matter",
    "mg_k_ratio":        "Magnesium-to-Potassium balance",
    "so4_cl_ratio":      "Sulphate-to-Chloride balance",

    # Composites
    "Impurity_Load":     "Composite impurity load",
    "Impurity_Composite":"Composite impurity index",
}


# ─────────────────────────────────────────────────────────────────────────────
# Driver  →  Operational issue category (for grouping)
# ─────────────────────────────────────────────────────────────────────────────
DRIVER_CATEGORY = {
    "moisture":      ["moisture", "drying"],
    "magnesium":     ["mg_", "magnesium", "mgo"],
    "nacl":          ["nacl", "salt"],
    "potassium":     ["k_percent", "potassium", "k2o", "recovery"],
    "stability":     ["stability", "batch_stab"],
    "drift":         ["drift"],
    "chain":         ["chain", "linkage", "stages_skipped"],
    "impurity":      ["impurity", "insoluble", "sulphate", "so4"],
    "seasonal":      ["month", "season", "monsoon", "summer", "winter"],
}


# ─────────────────────────────────────────────────────────────────────────────
# Operational issue  →  Industrial recommended actions
# ─────────────────────────────────────────────────────────────────────────────
ISSUE_PLAYBOOK = {
    "moisture": {
        "issue":  "Excess product moisture",
        "impact": "Risk of exceeding FCO moisture limit (1.5%); product may "
                   "fail packaging acceptance",
        "actions": [
            "Increase drying temperature by 3-5°C",
            "Extend drying cycle residence time",
            "Inspect dryer discharge belt speed and seals",
            "Tighten moisture sampling to every 2 hours",
        ],
        "urgency": "high",
    },
    "magnesium": {
        "issue":  "Elevated magnesium contamination",
        "impact": "Magnesium forms double salts with potassium, reducing "
                   "final K2O purity and FCO compliance",
        "actions": [
            "Inspect raw ore quality and source batch traceability",
            "Increase Mg removal efficiency in Mother Liquor circuit",
            "Consider additional Mg precipitation step if ratio > 0.8",
            "Tighten upstream Mg ore acceptance criteria",
        ],
        "urgency": "high",
    },
    "nacl": {
        "issue":  "Salt rejection degrading",
        "impact": "Residual NaCl in product approaching FCO upper limit (1.5%)",
        "actions": [
            "Increase wash water flow at crystallizer",
            "Verify crystallizer agitation speed and impeller condition",
            "Review NaCl rejection rate in Mother Liquor stage",
            "Schedule wash cycle review",
        ],
        "urgency": "high",
    },
    "potassium": {
        "issue":  "Low potassium recovery",
        "impact": "Below-target K2O concentration; product may not meet "
                   "FCO minimum 23% K2O standard",
        "actions": [
            "Inspect upstream chemistry feed rates",
            "Verify recovery loop temperature profile",
            "Review crystallization balance",
            "Check K2SO4 conversion efficiency",
        ],
        "urgency": "high",
    },
    "stability": {
        "issue":  "Process stability degradation",
        "impact": "Inconsistent batch chemistry will produce variable "
                   "compliance and reject risk",
        "actions": [
            "Schedule maintenance review on feed weighing systems",
            "Review inter-batch washing procedures",
            "Implement tighter SPC limits for upstream feed",
            "Investigate any equipment changes or operator handovers",
        ],
        "urgency": "medium",
    },
    "drift": {
        "issue":  "Process drift escalating",
        "impact": "Drift signals crystallization imbalance; if uncorrected, "
                   "will lead to compliance failure",
        "actions": [
            "Inspect crystallizer for fouling on walls",
            "Verify temperature profile in evaporation/drying stages",
            "Review salt feed flow rate stability",
            "Check for equipment vibration anomalies",
        ],
        "urgency": "medium",
    },
    "chain": {
        "issue":  "Weak process chain continuity",
        "impact": "Missing upstream/downstream linkage reduces traceability; "
                   "root-cause analysis becomes difficult on failures",
        "actions": [
            "Verify all upstream stage records are present and timestamps valid",
            "Review batch tracking system data entry compliance",
            "Reconcile missing samples with lab queue",
        ],
        "urgency": "low",
    },
    "impurity": {
        "issue":  "Rising impurity levels in feed",
        "impact": "Sustained impurity rise will trigger multiple downstream "
                   "FCO non-compliance events",
        "actions": [
            "Tighten raw material acceptance criteria",
            "Inspect raw feed pre-screening filters",
            "Increase impurity monitoring frequency to 2× per shift",
            "Consider pre-wash stage for high-impurity ore batches",
        ],
        "urgency": "medium",
    },
    "seasonal": {
        "issue":  "Seasonal condition affecting process",
        "impact": "Ambient conditions (humidity, temperature) shifting "
                   "process equilibrium",
        "actions": [
            "Adjust process parameters for current season",
            "Increase pre-drying capacity in monsoon",
            "Verify HVAC and dehumidification systems",
        ],
        "urgency": "low",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
def driver_to_plain(driver: str) -> str:
    """Convert a single driver feature name to an operator phrase."""
    if not driver:
        return ""
    driver = str(driver).strip()
    if driver in DRIVER_PLAIN_LANGUAGE:
        return DRIVER_PLAIN_LANGUAGE[driver]
    # Strip common suffixes for partial match
    d = driver.lower()
    for key, phrase in DRIVER_PLAIN_LANGUAGE.items():
        if d == key.lower():
            return phrase
    # Heuristic fallback
    pretty = driver.replace("_", " ").title()
    return pretty


def drivers_to_reasons(driver_str: str, max_n: int = 3) -> List[str]:
    """Convert pipe-separated driver string to a list of human reasons."""
    if not driver_str or pd.isna(driver_str):
        return []
    parts = [p.strip() for p in str(driver_str).split("|") if p.strip()]
    reasons = []
    seen = set()
    for p in parts[:max_n]:
        plain = driver_to_plain(p)
        if plain.lower() not in seen:
            reasons.append(plain)
            seen.add(plain.lower())
    return reasons


def categorize_driver(driver: str) -> str:
    """Map driver to operational issue category."""
    d = (driver or "").lower()
    for cat, keywords in DRIVER_CATEGORY.items():
        if any(k in d for k in keywords):
            return cat
    return "stability"


def get_playbook(category: str) -> dict:
    """Return playbook entry for an issue category."""
    return ISSUE_PLAYBOOK.get(category, ISSUE_PLAYBOOK["stability"])


def summarize_alerts(df: pd.DataFrame) -> dict:
    """
    Build a plant-health text summary in natural language for the
    Overview page. Examines top drivers and produces a 2-3 sentence
    operational summary.
    """
    if df is None or df.empty:
        return {
            "headline": "No data available",
            "summary":  "Run the inference pipeline or upload a QC file to begin.",
            "category": "none",
        }

    # Batch-distinct counts: row counts would over-state plant-health
    # severity by the multi-stage factor and put the headline in a
    # different bucket than the KPI cards on every page.
    from .metrics import (
        batch_count, batch_count_where, risk_level_counts, at_risk_count,
    )

    n_total    = batch_count(df)
    risk       = risk_level_counts(df)
    n_critical = risk.get("CRITICAL", 0)
    n_high     = risk.get("HIGH",     0)
    n_at_risk  = at_risk_count(df)
    at_risk_pct = (n_at_risk / max(n_total, 1)) * 100

    # Find dominant driver category among HIGH/CRITICAL
    hr = df[df.get("PROCESS_RISK_LEVEL", "").isin(["HIGH", "CRITICAL"])] \
         if "PROCESS_RISK_LEVEL" in df.columns else df.head(0)

    cat_counts = {}
    if not hr.empty and "top_driver_str" in hr.columns:
        for s in hr["top_driver_str"].dropna():
            parts = [p.strip() for p in str(s).split("|") if p.strip()]
            for p in parts[:2]:
                cat = categorize_driver(p)
                cat_counts[cat] = cat_counts.get(cat, 0) + 1

    dominant = max(cat_counts, key=cat_counts.get) if cat_counts else None

    # Build headline
    if at_risk_pct < 2:
        headline = "Plant operating normally"
        emoji_state = "healthy"
    elif at_risk_pct < 8:
        headline = "Plant operating with minor warnings"
        emoji_state = "minor"
    elif at_risk_pct < 15:
        headline = "Elevated quality risk detected"
        emoji_state = "elevated"
    else:
        headline = "High plant quality risk — intervention recommended"
        emoji_state = "high"

    if dominant:
        pb = get_playbook(dominant)
        issue_phrase = pb["issue"].lower()
        focus = pb["actions"][0].lower()
        # ``n_at_risk`` is the unique-batch count of HIGH+CRITICAL rows so
        # the wording matches the "At-Risk Batches" KPI on every page.
        summary = (
            f"Main current issue: {issue_phrase} observed across {n_at_risk} "
            f"recent batches. "
            f"Recommended focus: {focus}."
        )
    else:
        summary = (
            f"{n_total:,} batches analyzed. No dominant failure pattern detected. "
            f"Continue normal monitoring."
        )

    return {
        "headline":  headline,
        "summary":   summary,
        "category":  dominant or "stability",
        "n_critical": n_critical,
        "n_high":    n_high,
        "state":     emoji_state,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Build operator-readable alert card content
# ─────────────────────────────────────────────────────────────────────────────
def build_alert_card(row: pd.Series) -> dict:
    """
    Convert one batch row into a clean alert card payload:
    {
        "batch_id", "date", "risk_level", "probability_pct", "reasons", "actions"
    }
    """
    # Batch identifier — fall back to "—" so cards still render on legacy
    # rows that lack the column. Cast to str to defend against numeric IDs.
    raw_bid = row.get("batch_id", "")
    if pd.isna(raw_bid) or str(raw_bid).strip() in ("", "nan", "None"):
        batch_id = "—"
    else:
        batch_id = str(raw_bid).strip()

    date = row.get("normalized_date", "")
    try:
        date = pd.to_datetime(date).strftime("%Y-%m-%d")
    except Exception:
        date = str(date)

    level = str(row.get("PROCESS_RISK_LEVEL", "MEDIUM")).upper()
    prob  = float(row.get("failure_probability", 0))
    prob_pct = f"{prob * 100:.1f}%"

    drivers = drivers_to_reasons(row.get("top_driver_str", ""), max_n=3)

    # Collect playbook actions from top driver categories
    cats_seen = set()
    actions = []
    for driver in str(row.get("top_driver_str", "")).split("|")[:3]:
        cat = categorize_driver(driver.strip())
        if cat in cats_seen:
            continue
        cats_seen.add(cat)
        pb = get_playbook(cat)
        for act in pb["actions"][:2]:
            if act not in actions:
                actions.append(act)
    if not actions:
        actions = [
            "Increase QC sampling frequency for this batch",
            "Verify chemistry against upstream stage records",
        ]

    return {
        "batch_id":    batch_id,
        "date":        date,
        "risk_level":  level,
        "probability": prob,
        "probability_pct": prob_pct,
        "reasons":     drivers if drivers else ["Composite risk score elevated"],
        "actions":     actions[:4],
    }
