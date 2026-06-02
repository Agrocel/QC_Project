"""
3_Recommendation_Center.py — "What should operators do right now?"
==================================================================
The CORE page. Prioritized corrective actions grouped by chemistry
issue. Plain industrial language.
"""

import sys
from pathlib import Path
from collections import Counter

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.ui            import (inject_css, page_header, sidebar_data_status,
                                  render_health_bar,
                                  render_dashboard_validation_banner)
from utils.state         import (init_global_state, render_global_filter_sidebar,
                                  get_filtered_df, get_validation_report)
from utils.chart_builder import kpi_card
from utils.human_language import categorize_driver, get_playbook, ISSUE_PLAYBOOK
from utils.metrics       import batch_count, AT_RISK_LEVELS
from utils.validation_engine import STATUS_FAILED

# ────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Recommendations | QC Copilot",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()

# ── Single Source of Truth ─────────────────────────────────────────────────
init_global_state()
render_global_filter_sidebar()
with st.sidebar:
    st.markdown("---")
    sidebar_data_status()

page_header(
    "Recommendation Center",
    "Prioritized operational actions, grouped by chemistry issue. "
    "Based on the most recent validated risk analysis."
)

# Pull the active filtered DataFrame from session_state — never re-load or
# re-filter locally.
df     = get_filtered_df()
report = get_validation_report()
render_health_bar(report)
render_dashboard_validation_banner()

# Block this page if root-cause validation failed entirely
if report.status_of("Root Cause Integrity") == STATUS_FAILED:
    st.error("Root-cause validation failed — recommendations cannot be "
             "displayed. Re-run the inference pipeline.")
    st.stop()

if "PROCESS_RISK_LEVEL" not in df.columns or "top_driver_str" not in df.columns:
    st.warning("Risk-driver data not available. Re-run the inference pipeline.")
    st.stop()

at_risk = df[df["PROCESS_RISK_LEVEL"].isin(AT_RISK_LEVELS)].copy()
# Only consider batches with VALIDATED driver evidence — never fabricate recs.
_dr_clean = at_risk["top_driver_str"].astype(str).str.strip().str.lower()
_invalid  = _dr_clean.isin(["", "nan", "none", "—", "-"])

# Count dropped + retained as BATCH-DISTINCT so the caption matches the
# Risk Monitor "HIGH+CRITICAL" KPI card exactly. The previous row-based
# count over-stated both numbers by the multi-stage record factor.
if "batch_id" in at_risk.columns:
    n_dropped = int(at_risk.loc[_invalid, "batch_id"].nunique())
else:
    n_dropped = int(_invalid.sum())
at_risk = at_risk[~_invalid]
n_at_risk = batch_count(at_risk)
if n_dropped > 0:
    st.caption(f"{n_dropped} HIGH/CRITICAL batch(es) excluded from "
                f"recommendations — driver evidence did not pass validation.")

# Score each category by how many UNIQUE batches it implicates and how
# many of those are CRITICAL. Tracking sets of ``batch_id`` (rather than
# incrementing counters per row) ensures that a batch with several
# at-risk stage rows referencing the same chemistry issue contributes +1,
# not +N, to that category — so the recommendation totals reconcile with
# the at-risk batch KPI above.
cat_evidence = {cat: {"batches": set(), "critical_batches": set(), "examples": []}
                for cat in ISSUE_PLAYBOOK.keys()}
has_batch_id = "batch_id" in at_risk.columns

for _, row in at_risk.iterrows():
    drivers = str(row.get("top_driver_str", "")).split("|")[:3]
    bid = row.get("batch_id") if has_batch_id else None
    seen_cats = set()
    is_critical = row.get("PROCESS_RISK_LEVEL") == "CRITICAL"
    for d in drivers:
        cat = categorize_driver(d.strip())
        if cat in seen_cats:
            continue
        seen_cats.add(cat)
        # Unique-batch accumulation: dedupe via the batch's id (or row
        # index when batch_id is unavailable).
        bucket = cat_evidence[cat]
        key = bid if bid is not None else id(row)
        bucket["batches"].add(key)
        if is_critical:
            bucket["critical_batches"].add(key)
        if len(bucket["examples"]) < 5:
            date = row.get("normalized_date", "")
            try:
                date = pd.to_datetime(date).strftime("%Y-%m-%d")
            except Exception:
                date = str(date)
            if date not in bucket["examples"]:
                bucket["examples"].append(date)

# Materialise the unique-batch counts so downstream code can keep using
# integer ``count`` / ``critical_count`` keys without seeing the sets.
for _cat, _ev in cat_evidence.items():
    _ev["count"]          = len(_ev["batches"])
    _ev["critical_count"] = len(_ev["critical_batches"])

# Sort categories by severity (critical_count weighted higher)
def _score(c):
    return cat_evidence[c]["critical_count"] * 2 + cat_evidence[c]["count"]

active_cats = [c for c in cat_evidence if cat_evidence[c]["count"] > 0]
active_cats.sort(key=_score, reverse=True)

# ── Top KPI strip ────────────────────────────────────────────────────────────
# Each active category counts the unique at-risk batches it implicates;
# summing here is informational only. The headline "At-Risk Batches" KPI
# below comes from the canonical metrics module so it matches the Risk
# Monitor card for the same filters exactly.
n_high_urgency = sum(1 for c in active_cats
                      if get_playbook(c)["urgency"] == "high"
                      and cat_evidence[c]["count"] > 0)
distinct_issues = len(active_cats)

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(kpi_card("Distinct Issues", f"{distinct_issues}",
                          sub="Active chemistry problems",
                          tone="warning" if distinct_issues > 0 else "healthy"),
                unsafe_allow_html=True)
with c2:
    st.markdown(kpi_card("At-Risk Batches", f"{n_at_risk:,}",
                          sub="HIGH + CRITICAL combined",
                          tone="critical" if n_at_risk > 50 else "warning"),
                unsafe_allow_html=True)
with c3:
    st.markdown(kpi_card("High-Urgency Items", f"{n_high_urgency}",
                          sub="Address within current shift",
                          tone="danger" if n_high_urgency else "healthy"),
                unsafe_allow_html=True)
with c4:
    top = active_cats[0] if active_cats else None
    top_label = get_playbook(top)["issue"] if top else "All clear"
    st.markdown(kpi_card("Top Priority",
                          top_label[:24] if top else "—",
                          sub="Recommended focus area",
                          tone="critical" if top else "healthy"),
                unsafe_allow_html=True)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ── Empty state ──────────────────────────────────────────────────────────────
if not active_cats:
    st.success(
        "No chemistry-driven issues detected in the current analysis. "
        "Plant is operating within normal envelope — continue standard QC monitoring."
    )
    st.stop()

# ── Group selector ──────────────────────────────────────────────────────────
st.markdown("### Filter by urgency")
urgency_filter = st.radio(
    " ",
    ["All", "High urgency", "Medium urgency", "Low urgency"],
    horizontal=True,
    label_visibility="collapsed",
)

urgency_map = {"All": None, "High urgency": "high",
               "Medium urgency": "medium", "Low urgency": "low"}
target_urgency = urgency_map[urgency_filter]

# ── Render recommendation cards (one per issue category) ────────────────────
shown_any = False
for cat in active_cats:
    pb = get_playbook(cat)
    ev = cat_evidence[cat]
    urgency = pb["urgency"]
    if target_urgency and urgency != target_urgency:
        continue

    actions_html = "".join(f"<li>{a}</li>" for a in pb["actions"])
    examples = ", ".join(ev["examples"][:5]) if ev["examples"] else "—"

    severity_class = {"high": "high", "medium": "medium", "low": "low"}[urgency]
    urgency_label = urgency.upper()

    html = (
        f'<div class="rec-card {severity_class}">'
        f'<span class="rec-urgency {severity_class}">{urgency_label} URGENCY</span>'
        f'<div class="rec-issue">{pb["issue"]}</div>'
        f'<div class="rec-impact"><b>Operational impact:</b> {pb["impact"]}</div>'
        f'<div class="alert-section-label" style="margin-top:14px;">Recommended corrective actions</div>'
        f'<ul class="rec-actions">{actions_html}</ul>'
        f'<div class="alert-section-label" style="margin-top:14px;">Evidence</div>'
        f'<div class="muted small">Implicated in '
        f'<b style="color:#e8eef9">{ev["count"]}</b> at-risk batches '
        f'({ev["critical_count"]} CRITICAL). '
        f'Recent examples: {examples}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)
    shown_any = True

if not shown_any:
    st.info(f"No {urgency_filter.lower()} items in the current analysis.")
