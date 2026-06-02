"""
app.py — Industrial AI QC Copilot (Home / Overview)
====================================================
Agrocel Industries · Mahalaabh (FCO DRY SOPM) Manufacturing

Minimal, self-validating copilot home page.

Layout (the only 5 elements operators see):
   A. System Health bar
   B. Top KPI bar (4 metrics)
   C. AI Operational Summary card
   D. ONE validated trend chart
   E. Top 5 high-risk batches as compact cards
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.data_loader      import load_runtime_stats, data_freshness
from utils.chart_builder    import kpi_card, monthly_failure_trend
from utils.human_language   import summarize_alerts, build_alert_card
from utils.ui               import (inject_css,
                                     render_health_bar, render_date_warning,
                                     render_dashboard_validation_banner,
                                     validated_panel, sidebar_data_status)
from utils.state            import (init_global_state, render_global_filter_sidebar,
                                     get_master_df, get_filtered_df,
                                     get_filtered_temporal_df,
                                     get_validation_report)
from utils.metrics          import compute_dashboard_metrics, one_row_per_batch

# ────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Agrocel QC Copilot",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()

# ── Hero ────────────────────────────────────────────────────────────────────
st.markdown(
    '<div class="hero-banner">'
    '<div class="hero-title">Agrocel <span>QC Copilot</span></div>'
    '<p class="hero-tagline">Industrial AI for Mahalaabh (FCO DRY SOPM) — '
    'upload QC data, get validated risk analysis, plain-English root causes, '
    'and operator-ready actions.</p>'
    '</div>',
    unsafe_allow_html=True,
)

# ── Load + validate (via single source of truth) ─────────────────────────────
# All pages must initialise the global state before reading any data.
init_global_state()
df_master = get_master_df()
df        = get_filtered_df()   # honours the unified sidebar filters
df_temp   = get_filtered_temporal_df()
report    = get_validation_report()

# ── A. System Health bar ────────────────────────────────────────────────────
render_health_bar(report)
render_dashboard_validation_banner()
render_date_warning(report)

# Primary workflow: upload first
try:
    st.page_link("pages/1_📂_Data_Upload_&_Validation.py",
                 label="Upload QC file to analyze", icon="📂")
except Exception:
    st.info("**Start here:** open **Data Upload & Validation** in the sidebar to run a new QC file.")

# ── Sidebar: unified filters (Year / Season / Risk Level) + navigation ──────
render_global_filter_sidebar()
with st.sidebar:
    st.markdown("### Navigation Flow")
    st.markdown(
        "- **🏭 Plant Health Overview** — plant health at a glance\n"
        "- **📂 Data Upload & Validation** — drop a QC file for live analysis\n"
        "- **🚨 Early Warning System** — upstream Mix-Salt prediction gauge\n"
        "- **⚠️ Process Health Monitor** — operator action center\n"
        "- **🤖 AI Action Center** — what to do right now\n"
        "- **📈 Process Analytics** — deep diagnostics\n"
        "- **🧠 Model Intelligence Center** — composite risk model transparency"
    )
    sidebar_data_status()

# ── Re-derive KPIs from the single canonical metrics module ────────────────
kpi = compute_dashboard_metrics(df, df_temp)
ai_msg = summarize_alerts(df)

# ── C. AI Operational Summary card ──────────────────────────────────────────
state_class = ai_msg.get("state", "minor")
st.markdown(
    f'<div class="ai-summary {state_class}">'
    f'<div class="ai-headline">'
    f'<span class="ai-tag">AI SUMMARY</span>'
    f'{ai_msg["headline"]}'
    f'</div>'
    f'<p class="ai-text">{ai_msg["summary"]}</p>'
    f'</div>',
    unsafe_allow_html=True,
)

# ── B. Top KPI bar — 4 essentials only ─────────────────────────────────────
total      = kpi["total_batches"]
critical   = kpi["risk_counts"]["CRITICAL"]
high       = kpi["risk_counts"]["HIGH"]
health     = kpi["health_score"]

health_tone = ("healthy" if health >= 90 else
                "info"    if health >= 80 else
                "warning" if health >= 70 else "danger")

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(kpi_card("Batches Analyzed", f"{total:,}",
                          sub="Unique batches in filter scope", tone="info"),
                unsafe_allow_html=True)
with c2:
    st.markdown(kpi_card("Critical Batches", f"{critical:,}",
                          sub="Immediate response", tone="critical"),
                unsafe_allow_html=True)
with c3:
    st.markdown(kpi_card("High-Risk Batches", f"{high:,}",
                          sub="Investigate this shift", tone="danger"),
                unsafe_allow_html=True)
with c4:
    st.markdown(kpi_card("Plant Health Score", f"{health}%",
                          sub="Batches not HIGH/CRITICAL", tone=health_tone),
                unsafe_allow_html=True)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ── D. ONE validated trend chart ────────────────────────────────────────────
def _render_trend():
    st.markdown("### Monthly Quality Failure Trend")
    
    # Toggle for view mode
    view_mode = st.radio(
        "Chart View Mode",
        options=["Smoothed SPC Trend", "Raw Monthly"],
        horizontal=True,
        index=0,
        key="trend_view_mode_app"
    )
    
    fig, interpretation = monthly_failure_trend(df, title="", view_mode=view_mode, return_extra=True)
    
    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
    )
    
    # Render interpretation removed per user request

validated_panel(
    "Trend Integrity", report, _render_trend,
    fallback_message="Trend chart hidden — temporal data did not pass validation."
)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ── E. Top 5 critical/high batches ──────────────────────────────────────────
st.markdown("### Top Risk Batches")
st.caption("The most recent batches flagged HIGH or CRITICAL.")


def _render_top_risk():
    hr = df[df["PROCESS_RISK_LEVEL"].isin(["CRITICAL", "HIGH"])].copy()
    hr = one_row_per_batch(hr, rank_by="failure_probability", ascending=False)
    if "normalized_date" in hr.columns:
        hr = hr.sort_values("normalized_date", ascending=False)
    hr = hr.head(5)

    if hr.empty:
        st.success("No HIGH or CRITICAL batches in the validated dataset.")
        return

    for _, row in hr.iterrows():
        card = build_alert_card(row)
        lvl_class = card["risk_level"].lower()
        reasons_html = "".join(f"<li>{r}</li>" for r in card["reasons"][:3])
        html = (
            f'<div class="alert-card {lvl_class}">'
            f'<div class="alert-header">'
            f'<div>'
            f'<div class="alert-title {lvl_class}">{card["risk_level"]} QUALITY RISK</div>'
            f'<div class="alert-meta">Batch ID: '
            f'<b style="color:#e8eef9">{card["batch_id"]}</b>'
            f'<span style="opacity:0.55; margin:0 8px;">·</span>'
            f'Batch date: '
            f'<b style="color:#e8eef9">{card["date"]}</b></div>'
            f'</div>'
            f'<div style="text-align:right">'
            f'<div class="muted">At-risk probability</div>'
            f'<div class="alert-prob">{card["probability_pct"]}</div>'
            f'</div>'
            f'</div>'
            f'<div class="alert-section-label" style="margin-top:14px;">Top 3 reasons</div>'
            f'<ul class="alert-list">{reasons_html}</ul>'
            f'</div>'
        )
        st.markdown(html, unsafe_allow_html=True)


# Hide top-risk cards entirely if root-cause validation failed
validated_panel(
    "Root Cause Integrity", report, _render_top_risk,
    fallback_message="Top-risk cards hidden — root-cause data did not pass validation."
)

# ── Footer ──────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
stats = load_runtime_stats()
st.caption(
    f"Model: {stats.get('model_id', 'N/A')}  ·  "
    f"Calibrated probabilities  ·  "
    f"Last run: {data_freshness().get('runtime_stats.json', 'N/A')}"
)
