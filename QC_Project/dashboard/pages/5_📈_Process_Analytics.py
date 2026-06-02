"""
4_EDA.py — EDA Analytics Dashboard
=====================================================
Clean, business-friendly Exploratory Data Analysis page.
Designed for plant operators AND management — no engineering jargon.

Sections (tabbed layout):
   A. Overview KPIs
   B. Monthly Quality Trends
   C. Stage-wise Process Analysis
   D. Weather & Seasonal Impact
   E. Quality Risk Analysis
   F. Process Consistency
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.ui          import (inject_css, page_header, sidebar_data_status,
                                render_health_bar,
                                render_dashboard_validation_banner)
from utils.state       import (init_global_state, render_global_filter_sidebar,
                                get_master_df, get_filtered_df,
                                ensure_filtered_master_df,
                                get_filtered_temporal_df,
                                get_validation_report, get_filters,
                                CANONICAL_SEASONS)
from utils.metrics     import (
    compute_dashboard_metrics,
    batch_count,
    fco_subset,
    one_row_per_batch,
)
from utils.data_loader import load_runtime_stats
from utils.chart_builder import (
    # Legacy charts kept for data reuse patterns
    eda_monthly_trend_line,
    eda_monthly_yoy_comparison,
    eda_monthly_yoy_failure_rate,
    eda_stage_bar_comparison,
    eda_stage_yearly_line_comparison,
    eda_rainfall_correlation,
    eda_seasonal_recovery_comparison,
    eda_risk_distribution_pie,
    eda_risk_drivers_bar,
    eda_monthly_risk_trend,
    eda_consistency_histogram,
    eda_monthly_consistency_trend,
)

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EDA Analytics | QC Copilot",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_css()

# ── Single Source of Truth ─────────────────────────────────────────────────
# Every page initialises the unified state and renders the same sidebar
# filters; the page itself never re-loads CSVs or re-builds filtered frames.
init_global_state()
render_global_filter_sidebar()
with st.sidebar:
    st.markdown("---")
    sidebar_data_status()

df          = get_master_df()                  # Unfiltered (for filter dropdowns)
df_f        = ensure_filtered_master_df()       # Single source of truth — strict bind
df_temp     = get_filtered_temporal_df()        # Active filtered temporal DF
report      = get_validation_report()
filters     = get_filters()
sel_years   = filters["years"]
sel_seasons = filters["seasons"]
sel_risks   = filters["risk_levels"]


# ─────────────────────────────────────────────────────────────────────────────
# PAGE HEADER — KPIs from the single canonical metrics module
# ─────────────────────────────────────────────────────────────────────────────
_metrics = compute_dashboard_metrics(df_f, df_temp)

_years_str   = ", ".join(str(y) for y in sel_years) if sel_years else "All Years"
_seasons_str = ", ".join(sel_seasons) if sel_seasons else "All Seasons"
_n_batches   = _metrics["total_batches"]

st.markdown(
    '<div style="background:linear-gradient(135deg,#18233a 0%,#1f2b45 60%,#0d1421 100%);'
    'border:1px solid #2a3a5a;border-left:5px solid #38bdf8;border-radius:14px;'
    'padding:24px 32px 20px;margin-bottom:24px;box-shadow:0 4px 24px rgba(0,0,0,0.3);">'
    '<div style="display:flex;align-items:center;gap:14px;margin-bottom:8px;">'
    '<span style="font-size:2rem;">📊</span>'
    '<div>'
    '<h1 style="font-size:1.7rem;font-weight:800;color:#e8eef9;margin:0;letter-spacing:-0.01em;">EDA Analytics Dashboard</h1>'
    '<p style="color:#a4b5d2;font-size:0.93rem;margin:4px 0 0;">Exploratory Data Analysis — Quality, Process &amp; Risk Trends</p>'
    '</div></div>'
    '<div style="display:flex;gap:14px;flex-wrap:wrap;margin-top:10px;">'
    f'<span style="font-size:0.78rem;background:rgba(56,189,248,0.12);color:#38bdf8;padding:3px 10px;border-radius:20px;border:1px solid rgba(56,189,248,0.2);">📆 {_years_str}</span>'
    f'<span style="font-size:0.78rem;background:rgba(129,140,248,0.12);color:#818cf8;padding:3px 10px;border-radius:20px;border:1px solid rgba(129,140,248,0.2);">🌤️ {_seasons_str}</span>'
    f'<span style="font-size:0.78rem;background:rgba(34,197,94,0.12);color:#22c55e;padding:3px 10px;border-radius:20px;border:1px solid rgba(34,197,94,0.2);">✅ {_n_batches:,} batches loaded</span>'
    '</div></div>',
    unsafe_allow_html=True,
)

render_health_bar(report)
render_dashboard_validation_banner()


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: insight box renderer
# ─────────────────────────────────────────────────────────────────────────────
def insight_box(text: str, tone: str = "info", is_summary: bool = False):
    """Render a clean business-friendly interpretation card (compact HTML, no indentation)."""
    if not is_summary:
        return
    tone_map = {
        "info":    ("📌", "#38bdf8",  "rgba(56,189,248,0.08)",  "rgba(56,189,248,0.2)"),
        "healthy": ("✅", "#22c55e",  "rgba(34,197,94,0.08)",   "rgba(34,197,94,0.2)"),
        "warning": ("⚠️", "#f59e0b",  "rgba(245,158,11,0.08)",  "rgba(245,158,11,0.2)"),
        "danger":  ("🔴", "#ef4444",  "rgba(239,68,68,0.08)",   "rgba(239,68,68,0.2)"),
    }
    icon, color, bg, border = tone_map.get(tone, tone_map["info"])
    html = (
        f'<div style="background:{bg};border:1px solid {border};border-left:3px solid {color};'
        f'border-radius:8px;padding:12px 18px;margin:10px 0 4px;font-size:0.91rem;color:#c8d8f0;line-height:1.65;">'
        f'<span style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.09em;'
        f'color:{color};font-weight:700;display:block;margin-bottom:5px;">{icon} Insight</span>'
        f'{text}</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def section_header(icon: str, title: str, subtitle: str = ""):
    """Render a styled EDA section header (compact single-line HTML)."""
    sub_html = (f'<div style="font-size:0.82rem;color:#6f81a4;margin-top:2px;">{subtitle}</div>'
                if subtitle else "")
    html = (
        f'<div style="display:flex;align-items:center;gap:12px;padding:13px 20px;'
        f'background:linear-gradient(90deg,#18233a 0%,rgba(24,35,58,0.3) 100%);'
        f'border-left:4px solid #38bdf8;border-radius:0 8px 8px 0;margin:10px 0 20px;">'
        f'<span style="font-size:1.5rem;">{icon}</span>'
        f'<div><div style="font-size:1.05rem;font-weight:700;color:#e8eef9;margin:0;">{title}</div>'
        f'{sub_html}</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# KPI CALCULATIONS (done once, used across tabs)
# All headline figures come from ``compute_dashboard_metrics`` so this page
# reconciles exactly with Overview / Risk Monitor / Recommendation Center.
# ─────────────────────────────────────────────────────────────────────────────
fco_df = fco_subset(df_f)

total_batches = _metrics["total_batches"]
passed        = _metrics["fco_pass_batches"]
failed        = _metrics["fco_fail_batches"]
pass_rate     = _metrics["fco_pass_rate"]
risky_count   = _metrics["at_risk_batches"]
avg_recovery  = _metrics["avg_recovery_index"] or 0.0

# FCO chemistry means — row-level over the FCO stage subset (one row per
# batch at FCO, so this is effectively per-batch chemistry).
if not fco_df.empty:
    avg_moisture = round(
        float(pd.to_numeric(fco_df.get("moisture_percent", pd.Series()),
                            errors="coerce").mean() or 0), 3)
    avg_nacl = round(
        float(pd.to_numeric(fco_df.get("nacl_percent", pd.Series()),
                            errors="coerce").mean() or 0), 3)
else:
    avg_moisture = 0.0
    avg_nacl = 0.0

# Tag FCO rows with strict pass/fail for charts that need a boolean mask.
if not fco_df.empty:
    from utils.metrics import fco_fail_mask
    fco_df = fco_df.copy()
    fco_df["__fco_fail__"] = fco_fail_mask(fco_df)

# Pass rate tone
pass_tone   = "healthy" if pass_rate >= 90 else "warning" if pass_rate >= 75 else "danger"
risky_tone  = "healthy" if risky_count == 0 else "warning" if risky_count < total_batches * 0.1 else "danger"

# ─────────────────────────────────────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────────────────────────────────────
tab_overview, tab_trends, tab_stages, tab_weather, tab_risk, tab_consistency = st.tabs([
    "📊 Overview",
    "📈 Monthly Trends",
    "🔬 Stage Analysis",
    "🌧️ Weather Impact",
    "⚠️ Quality Risk",
    "🔁 Consistency",
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB A — OVERVIEW KPIs
# ═══════════════════════════════════════════════════════════════════════════
with tab_overview:
    section_header("📊", "Key Performance Indicators",
                   "Summary of batch quality, recovery, and risk for the selected filters")

    # ── KPI cards — use st.columns to avoid Markdown code-block indentation bug ──
    def _render_kpi_card(col, icon, label, value, sub, tone="info"):
        """Render a single KPI card into a Streamlit column via st.markdown."""
        tone_color = {
            "info":    "#38bdf8",
            "healthy": "#22c55e",
            "warning": "#f59e0b",
            "danger":  "#ef4444",
            "purple":  "#818cf8",
        }.get(tone, "#38bdf8")
        # Build compact single-line HTML — no indentation that could trigger Markdown code blocks
        html = (
            f'<div style="background:#18233a;border:1px solid #2a3a5a;border-radius:12px;'
            f'padding:18px 20px 16px;position:relative;overflow:hidden;'
            f'box-shadow:0 2px 10px rgba(0,0,0,0.2);min-height:130px;">'
            f'<div style="position:absolute;top:0;left:0;right:0;height:3px;'
            f'background:{tone_color};border-radius:12px 12px 0 0;"></div>'
            f'<div style="font-size:1.4rem;margin-bottom:8px;">{icon}</div>'
            f'<div style="font-size:0.72rem;color:#6f81a4;text-transform:uppercase;'
            f'letter-spacing:0.07em;font-weight:600;margin-bottom:5px;">{label}</div>'
            f'<div style="font-size:1.85rem;font-weight:800;color:{tone_color};line-height:1.1;">{value}</div>'
            f'<div style="font-size:0.78rem;color:#6f81a4;margin-top:6px;">{sub}</div>'
            f'</div>'
        )
        col.markdown(html, unsafe_allow_html=True)

    kpi_cols = st.columns(6)
    _render_kpi_card(kpi_cols[0], "📦", "Total Batches",  f"{total_batches:,}",
                     f"across {len(sel_years)} year(s)", "info")
    _render_kpi_card(kpi_cols[1], "✅", "Pass Rate",       f"{pass_rate:.1f}%",
                     f"{passed:,} passed / {failed:,} failed", pass_tone)
    _render_kpi_card(kpi_cols[2], "⚗️", "Avg Recovery",   f"{avg_recovery:.1f}",
                     "Potassium Recovery Index", "purple")
    _render_kpi_card(kpi_cols[3], "💧", "Avg Moisture",   f"{avg_moisture:.3f}%",
                     "FCO stage (limit: 1.5%)", "info")
    _render_kpi_card(kpi_cols[4], "🧂", "Avg NaCl",       f"{avg_nacl:.3f}%",
                     "FCO stage (limit: 1.5%)", "info")
    _render_kpi_card(kpi_cols[5], "🔴", "Risky Batches",  f"{risky_count:,}",
                     "HIGH + CRITICAL risk", risky_tone)

    st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:18px 0 26px;"></div>', unsafe_allow_html=True)


    # ── Summary insight ────────────────────────────────────────────────────────
    section_header("🧠", "Quick Process Summary", "Auto-generated overview based on filtered data")

    col1, col2 = st.columns(2)
    with col1:
        if pass_rate >= 90:
            insight_box(
                f"The process is operating <strong>well within quality targets</strong>. "
                f"Pass rate of <strong>{pass_rate}%</strong> reflects strong process stability. "
                f"Continue routine monitoring.",
                tone="healthy",
                is_summary=True
            )
        elif pass_rate >= 75:
            insight_box(
                f"Pass rate of <strong>{pass_rate}%</strong> is <strong>acceptable but below optimal</strong>. "
                f"{failed} batches failed FCO quality criteria. "
                f"Review moisture and NaCl trends for corrective opportunities.",
                tone="warning",
                is_summary=True
            )
        else:
            insight_box(
                f"Pass rate of <strong>{pass_rate}%</strong> is <strong>below the expected threshold</strong>. "
                f"{failed} batches failed FCO quality criteria. "
                f"Immediate review of process conditions is recommended.",
                tone="danger",
                is_summary=True
            )

    with col2:
        if risky_count == 0:
            insight_box(
                "No HIGH or CRITICAL risk batches detected in the current filter selection. "
                "Process risk is within the safe operating envelope.",
                tone="healthy",
                is_summary=True
            )
        elif risky_count < total_batches * 0.1:
            insight_box(
                f"<strong>{risky_count}</strong> batch(es) are flagged as HIGH or CRITICAL risk "
                f"({risky_count/total_batches*100:.1f}% of total). "
                f"These batches should be investigated further in the Risk tab.",
                tone="warning",
                is_summary=True
            )
        else:
            insight_box(
                f"<strong>{risky_count}</strong> batch(es) ({risky_count/total_batches*100:.1f}%) "
                f"are HIGH or CRITICAL risk. "
                f"This level of risk concentration warrants urgent process review.",
                tone="danger",
                is_summary=True
            )

    st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:20px 0;"></div>', unsafe_allow_html=True)

    # ── Pass/Fail donut + Risk donut ───────────────────────────────────────────
    section_header("📉", "Distribution Snapshot", "Overall quality and risk classification split")
    col_a, col_b = st.columns(2)

    import plotly.graph_objects as go
    with col_a:
        if not fco_df.empty:
            fig_pf = go.Figure(go.Pie(
                labels=["Passed", "Failed"],
                values=[passed, failed],
                hole=0.58,
                marker=dict(colors=["#22c55e", "#ef4444"], line=dict(color="#0d1421", width=2)),
                textinfo="label+percent",
                textfont=dict(size=13, color="#e8eef9"),
                hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
            ))
            fig_pf.update_layout(
                paper_bgcolor="#0d1421", plot_bgcolor="#18233a",
                font=dict(color="#e8eef9", family="Inter, Segoe UI, sans-serif"),
                title=dict(text=f"FCO Product Quality<br><sup>Pass Rate: {pass_rate:.1f}%</sup>",
                           font=dict(size=16, color="#e8eef9"), x=0.02),
                legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h",
                            yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
                margin=dict(l=20, r=20, t=70, b=60),
                height=320,
            )
            st.plotly_chart(fig_pf, use_container_width=True)
        else:
            st.info("No FCO DRY SOPM data available in the current filter selection.")

    with col_b:
        if "PROCESS_RISK_LEVEL" in df_f.columns:
            risk_map = {"LOW": "#22c55e", "MEDIUM": "#f59e0b", "HIGH": "#f97316", "CRITICAL": "#ef4444"}
            # Batch-distinct counts per level so a multi-stage batch is not
            # counted twice in the donut.
            rc = _metrics["risk_counts"]
            order = [lvl for lvl in ["LOW", "MEDIUM", "HIGH", "CRITICAL"] if rc[lvl] > 0]
            fig_risk = go.Figure(go.Pie(
                labels=order,
                values=[rc[lvl] for lvl in order],
                hole=0.58,
                marker=dict(colors=[risk_map[r] for r in order], line=dict(color="#0d1421", width=2)),
                textinfo="label+percent",
                textfont=dict(size=13, color="#e8eef9"),
                hovertemplate="<b>%{label}</b><br>Batches: %{value}<br>Share: %{percent}<extra></extra>",
            ))
            fig_risk.update_layout(
                paper_bgcolor="#0d1421", plot_bgcolor="#18233a",
                font=dict(color="#e8eef9", family="Inter, Segoe UI, sans-serif"),
                title=dict(text="Risk Level Distribution<br><sup>All process stages</sup>",
                           font=dict(size=16, color="#e8eef9"), x=0.02),
                legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h",
                            yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
                margin=dict(l=20, r=20, t=70, b=60),
                height=320,
            )
            st.plotly_chart(fig_risk, use_container_width=True)
        else:
            st.info("Risk level data not available.")

# ═══════════════════════════════════════════════════════════════════════════
# TAB B — MONTHLY QUALITY TRENDS
# ═══════════════════════════════════════════════════════════════════════════
with tab_trends:
    section_header("📈", "Monthly Quality Trends",
                   "How key quality parameters have changed month-by-month")

    # Add view mode toggle (Fix: YoY comparison monthly averages)
    trend_view_mode = st.radio(
        "Trend View Mode",
        options=["Continuous Timeline", "Year-over-Year Comparison"],
        horizontal=True,
        index=0,
        key="trend_view_mode_select"
    )

    df_rec = df_temp if not df_temp.empty else df_f

    if trend_view_mode == "Year-over-Year Comparison":
        # 1. Recovery Trend YoY
        fig_rec, interp_rec = eda_monthly_yoy_comparison(
            df_rec,
            value_col="rolling_potassium_recovery_index",
            title="Monthly Average K2O Recovery Index (YoY)",
            subtitle="K2O recovery performance compared across years (all stages combined)",
            color="#22c55e",
            y_label="K2O Recovery Index",
        )
        st.plotly_chart(fig_rec, use_container_width=True)
        insight_box(interp_rec, tone="info")

        st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:18px 0;"></div>', unsafe_allow_html=True)

        # Two column row — Moisture & Failure Rate YoY
        col1, col2 = st.columns(2)
        with col1:
            fig_moist, interp_moist = eda_monthly_yoy_comparison(
                df_f,
                value_col="moisture_percent",
                title="Monthly Avg Moisture % (YoY)",
                subtitle="FCO DRY SOPM stage only — limit: 1.5%",
                color="#38bdf8",
                y_label="Moisture %",
                stage_filter="FCO DRY SOPM",
            )
            st.plotly_chart(fig_moist, use_container_width=True)
            insight_box(interp_moist, tone="info")

        with col2:
            if not fco_df.empty and "normalized_date" in fco_df.columns:
                fig_fail, interp_fail = eda_monthly_yoy_failure_rate(
                    fco_df,
                    title="Monthly Failure Rate % (YoY)",
                    subtitle="FCO DRY SOPM stage — strict India FCO limits",
                )
                st.plotly_chart(fig_fail, use_container_width=True)
                insight_box(interp_fail, tone="warning")
            else:
                st.info("Failure trend data not available — FCO stage data missing.")

        st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:18px 0;"></div>', unsafe_allow_html=True)

        # Two column row — NaCl & Mg% YoY
        col3, col4 = st.columns(2)
        with col3:
            fig_nacl, interp_nacl = eda_monthly_yoy_comparison(
                df_f,
                value_col="nacl_percent",
                title="Monthly Avg NaCl % (YoY)",
                subtitle="FCO DRY SOPM stage — limit: 1.5%",
                color="#f59e0b",
                y_label="NaCl %",
                stage_filter="FCO DRY SOPM",
            )
            st.plotly_chart(fig_nacl, use_container_width=True)
            insight_box(interp_nacl, tone="info")

        with col4:
            fig_mg, interp_mg = eda_monthly_yoy_comparison(
                df_f,
                value_col="mg_percent",
                title="Monthly Avg Mg % (YoY)",
                subtitle="FCO DRY SOPM stage — limit: 6.63%",
                color="#818cf8",
                y_label="Mg %",
                stage_filter="FCO DRY SOPM",
            )
            st.plotly_chart(fig_mg, use_container_width=True)
            insight_box(interp_mg, tone="info")

    else:
        # Recovery trend — from temporal dataset (all stages)
        fig_rec, interp_rec = eda_monthly_trend_line(
            df_rec,
            value_col="rolling_potassium_recovery_index",
            title="Monthly Average K2O Recovery Index",
            subtitle="K2O recovery performance over time (all stages combined)",
            color="#22c55e",
            y_label="K2O Recovery Index",
        )
        st.plotly_chart(fig_rec, use_container_width=True)
        insight_box(interp_rec, tone="healthy" if "📈" not in interp_rec and "📉" not in interp_rec else
                    ("danger" if "📉" in interp_rec else "info"))

        st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:18px 0;"></div>', unsafe_allow_html=True)

        # Two column row — Moisture & Failure Rate
        col1, col2 = st.columns(2)
        with col1:
            fig_moist, interp_moist = eda_monthly_trend_line(
                df_f,
                value_col="moisture_percent",
                title="Monthly Avg Moisture %",
                subtitle="FCO DRY SOPM stage only — limit: 1.5%",
                color="#38bdf8",
                y_label="Moisture %",
                stage_filter="FCO DRY SOPM",
            )
            st.plotly_chart(fig_moist, use_container_width=True)
            insight_box(interp_moist, tone="info")

        with col2:
            # Failure Rate — compute manually
            if not fco_df.empty and "normalized_date" in fco_df.columns:
                import plotly.express as px
                fco_tmp = fco_df.copy()
                fco_tmp["ym"] = fco_tmp["normalized_date"].dt.to_period("M").dt.to_timestamp()
                fco_tmp["fail"] = (
                    (fco_tmp["moisture_percent"].fillna(0) > 1.5) |
                    (fco_tmp["nacl_percent"].fillna(0) > 1.5) |
                    (fco_tmp["mg_percent"].fillna(0) > 6.63)
                ).astype(int)
                fail_monthly = fco_tmp.groupby("ym").agg(
                    total=("fail", "count"), failed=("fail", "sum")
                ).reset_index()
                fail_monthly["fail_rate"] = (fail_monthly["failed"] / fail_monthly["total"] * 100).round(2)
                fail_monthly = fail_monthly.sort_values("ym")
                avg_fail = fail_monthly["fail_rate"].mean()

                fig_fail = go.Figure()
                fig_fail.add_trace(go.Scatter(
                    x=fail_monthly["ym"], y=fail_monthly["fail_rate"],
                    mode="lines+markers",
                    line=dict(color="#ef4444", width=3, shape="spline"),
                    marker=dict(size=7, color="#ef4444", line=dict(color="#0d1421", width=1.5)),
                    fill="tozeroy", fillcolor="rgba(239,68,68,0.07)",
                    hovertemplate="<b>%{x|%b %Y}</b><br>Failure Rate: %{y:.1f}%<extra></extra>",
                    name="Failure Rate %",
                ))
                fig_fail.add_hline(y=avg_fail, line_dash="dot", line_color="#a4b5d2",
                                   line_width=1.5,
                                   annotation_text=f"Avg: {avg_fail:.1f}%",
                                   annotation_font_color="#a4b5d2", annotation_font_size=11)
                fig_fail.update_layout(
                    paper_bgcolor="#0d1421", plot_bgcolor="#18233a",
                    font=dict(color="#e8eef9", family="Inter, Segoe UI, sans-serif", size=13),
                    title=dict(text="Monthly Failure Rate %<br><sup>FCO DRY SOPM stage — strict quality limits</sup>",
                               font=dict(size=17, color="#e8eef9"), x=0.02),
                    xaxis=dict(gridcolor="#2a3a5a", tickfont=dict(color="#a4b5d2"), title="Month"),
                    yaxis=dict(gridcolor="#2a3a5a", tickfont=dict(color="#a4b5d2"), title="Failure Rate (%)"),
                    margin=dict(l=55, r=30, t=70, b=55), showlegend=False, hovermode="x unified",
                )
                st.plotly_chart(fig_fail, use_container_width=True)
                fail_dir = "📈 rising" if fail_monthly["fail_rate"].iloc[-1] > avg_fail * 1.1 else "📉 falling" if fail_monthly["fail_rate"].iloc[-1] < avg_fail * 0.9 else "➡️ stable"
                insight_box(
                    f"Monthly failure rate is {fail_dir} relative to the overall average of <strong>{avg_fail:.1f}%</strong>. "
                    f"Failure is defined as any batch exceeding FCO limits: Moisture > 1.5%, NaCl > 1.5%, or Mg > 6.63%.",
                    tone="warning" if avg_fail > 5 else "healthy"
                )
            else:
                st.info("Failure trend data not available — FCO stage data missing.")

        st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:18px 0;"></div>', unsafe_allow_html=True)

        # Two column row — NaCl & Mg%
        col3, col4 = st.columns(2)
        with col3:
            fig_nacl, interp_nacl = eda_monthly_trend_line(
                df_f,
                value_col="nacl_percent",
                title="Monthly Avg NaCl %",
                subtitle="FCO DRY SOPM stage — limit: 1.5%",
                color="#f59e0b",
                y_label="NaCl %",
                stage_filter="FCO DRY SOPM",
            )
            st.plotly_chart(fig_nacl, use_container_width=True)
            insight_box(interp_nacl, tone="info")

        with col4:
            fig_mg, interp_mg = eda_monthly_trend_line(
                df_f,
                value_col="mg_percent",
                title="Monthly Avg Mg %",
                subtitle="FCO DRY SOPM stage — limit: 6.63%",
                color="#818cf8",
                y_label="Mg %",
                stage_filter="FCO DRY SOPM",
            )
            st.plotly_chart(fig_mg, use_container_width=True)
            insight_box(interp_mg, tone="info")

# ═══════════════════════════════════════════════════════════════════════════
# TAB C — STAGE-WISE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
with tab_stages:
    section_header("🔬", "Stage-wise Process Analysis",
                   "Input feed (Mix Salt) · waste byproduct (NaCl Stream) · intermediate (Dry SOPM) · final product (FCO DRY SOPM)")

    # Use temporal dataset for richer stage coverage
    df_stages = df_temp if not df_temp.empty else df_f

    # View toggle to support both line graphs for yearly averages and standard stage-wise bar charts
    stage_view_mode = st.radio(
        "Stage Chart View Mode",
        options=["Yearly Average (Line Graph)", "Stage-wise Summary (Bar Chart)"],
        horizontal=True,
        index=0,
        key="stage_view_mode"
    )

    if stage_view_mode == "Yearly Average (Line Graph)":
        # Row 1: K% and NaCl% yearly average line graphs
        col1, col2 = st.columns(2)
        with col1:
            col_k = "k_percent" if "k_percent" in df_stages.columns else "rolling_potassium_recovery_index"
            fig_k, interp_k = eda_stage_yearly_line_comparison(
                df_stages, col_k,
                title="Yearly Average K% Across Stages",
                subtitle="Potassium content at each process stage over time",
                y_label="K (%)",
            )
            st.plotly_chart(fig_k, use_container_width=True)
            insight_box(interp_k, tone="info")

        with col2:
            fig_sn, interp_sn = eda_stage_yearly_line_comparison(
                df_stages, "nacl_percent",
                title="Yearly Average NaCl% Across Stages",
                subtitle="Salt (NaCl) content at each process stage over time",
                y_label="NaCl (%)",
            )
            st.plotly_chart(fig_sn, use_container_width=True)
            insight_box(interp_sn, tone="info")

        st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:18px 0;"></div>', unsafe_allow_html=True)

        # Row 2: Moisture% and Mg% yearly average line graphs
        col3, col4 = st.columns(2)
        with col3:
            fig_sm, interp_sm = eda_stage_yearly_line_comparison(
                df_stages, "moisture_percent",
                title="Yearly Average Moisture% Across Stages",
                subtitle="Process moisture at each stage over time",
                y_label="Moisture (%)",
            )
            st.plotly_chart(fig_sm, use_container_width=True)
            insight_box(interp_sm, tone="info")

        with col4:
            fig_smg, interp_smg = eda_stage_yearly_line_comparison(
                df_stages, "mg_percent",
                title="Yearly Average Mg% Across Stages",
                subtitle="Magnesium content at each process stage over time",
                y_label="Mg (%)",
            )
            st.plotly_chart(fig_smg, use_container_width=True)
            insight_box(interp_smg, tone="info")
    else:
        # Row 1: K% and NaCl% bar charts
        col1, col2 = st.columns(2)
        with col1:
            col_k = "k_percent" if "k_percent" in df_stages.columns else "rolling_potassium_recovery_index"
            fig_k, interp_k = eda_stage_bar_comparison(
                df_stages, col_k,
                title="Average K% Across Stages",
                subtitle="Potassium content at each process stage",
                y_label="K (%)",
            )
            st.plotly_chart(fig_k, use_container_width=True)
            insight_box(interp_k, tone="info")

        with col2:
            fig_sn, interp_sn = eda_stage_bar_comparison(
                df_stages, "nacl_percent",
                title="Average NaCl% Across Stages",
                subtitle="Salt (NaCl) content at each process stage",
                y_label="NaCl (%)",
            )
            st.plotly_chart(fig_sn, use_container_width=True)
            insight_box(interp_sn, tone="info")

        st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:18px 0;"></div>', unsafe_allow_html=True)

        # Row 2: Moisture% and Mg% bar charts
        col3, col4 = st.columns(2)
        with col3:
            fig_sm, interp_sm = eda_stage_bar_comparison(
                df_stages, "moisture_percent",
                title="Average Moisture% Across Stages",
                subtitle="Process moisture at each stage",
                y_label="Moisture (%)",
            )
            st.plotly_chart(fig_sm, use_container_width=True)
            insight_box(interp_sm, tone="info")

        with col4:
            fig_smg, interp_smg = eda_stage_bar_comparison(
                df_stages, "mg_percent",
                title="Average Mg% Across Stages",
                subtitle="Magnesium content at each process stage",
                y_label="Mg (%)",
            )
            st.plotly_chart(fig_smg, use_container_width=True)
            insight_box(interp_smg, tone="info")

    st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:18px 0;"></div>', unsafe_allow_html=True)

    # Stage data summary table — same NULL-safe mean logic as the bar charts
    section_header("📋", "Stage Summary Table",
                   "Per-stage means over non-null samples only (missing ≠ zero)")
    stage_list = ["Mix Salt", "NaCl Stream", "Dry SOPM", "FCO DRY SOPM"]
    numeric_cols = [c for c in ["k_percent", "nacl_percent", "moisture_percent", "mg_percent"]
                    if c in df_stages.columns]
    if numeric_cols and "process_stage" in df_stages.columns:
        summary_rows = []
        for stage in stage_list:
            sub = df_stages[df_stages["process_stage"] == stage]
            if sub.empty:
                continue
            row = {"Stage": stage}
            sample_n = 0
            for col in numeric_cols:
                label = col.replace("_percent", " %").replace("_", " ").title()
                vals = pd.to_numeric(sub[col], errors="coerce").dropna()
                if vals.empty:
                    row[label] = "—"
                else:
                    row[label] = f"{vals.mean():.3f}"
                    sample_n = max(sample_n, len(vals))
            row["Valid Samples"] = sample_n
            summary_rows.append(row)
        if summary_rows:
            st.dataframe(
                pd.DataFrame(summary_rows).set_index("Stage"),
                use_container_width=True,
            )
        else:
            st.info("No stage rows match the current filter selection.")
    else:
        st.info("Stage summary not available — process stage or numeric columns missing.")

# ═══════════════════════════════════════════════════════════════════════════
# TAB D — WEATHER & SEASONAL IMPACT
# ═══════════════════════════════════════════════════════════════════════════
with tab_weather:
    section_header("🌧️", "Weather & Seasonal Impact",
                   "How rainfall and seasons influence product quality and recovery")

    # Seasonal performance comparison — pass the SAME filtered temporal DF
    # used by the Recovery KPI so the two widgets are mathematically aligned.
    fig_seas, interp_seas = eda_seasonal_recovery_comparison(df_f, df_temp=df_temp)
    st.plotly_chart(fig_seas, use_container_width=True)
    insight_box(interp_seas, tone="info")

    st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:18px 0;"></div>', unsafe_allow_html=True)

    # Rainfall correlation
    section_header("🌦️", "Rainfall Correlation",
                   "Impact of rainfall intensity on Mg% and Moisture% in final product")

    fig_rain, interp_rain = eda_rainfall_correlation(df_f)
    st.plotly_chart(fig_rain, use_container_width=True)
    insight_box(interp_rain, tone="info")

    st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:18px 0;"></div>', unsafe_allow_html=True)

    # Seasonal failure rate — simple bar
    if not fco_df.empty and "season" in fco_df.columns:
        section_header("📊", "Seasonal Failure Rate Comparison",
                       "Which season produces the most out-of-spec batches?")
        fco_seas = fco_df.copy()
        fco_seas["fail"] = (
            (fco_seas["moisture_percent"].fillna(0) > 1.5) |
            (fco_seas["nacl_percent"].fillna(0) > 1.5) |
            (fco_seas["mg_percent"].fillna(0) > 6.63)
        ).astype(int)
        seas_agg = fco_seas.groupby("season").agg(
            total=("fail", "count"), failed=("fail", "sum")
        ).reindex(["Summer", "Monsoon", "Winter"]).reset_index().fillna(0)
        seas_agg["fail_rate"] = (seas_agg["failed"] / seas_agg["total"] * 100).fillna(0)

        import plotly.express as px
        fig_sf = px.bar(
            seas_agg, x="season", y="fail_rate",
            color="season",
            color_discrete_map={"Summer": "#f97316", "Monsoon": "#38bdf8", "Winter": "#818cf8"},
            text=seas_agg["fail_rate"].apply(lambda v: f"{v:.1f}%"),
            labels={"season": "Season", "fail_rate": "Failure Rate (%)"},
        )
        fig_sf.update_traces(textposition="outside", marker_line_color="#0d1421", marker_line_width=0.8)
        fig_sf.update_layout(
            paper_bgcolor="#0d1421", plot_bgcolor="#18233a",
            font=dict(color="#e8eef9", family="Inter, Segoe UI, sans-serif", size=13),
            title=dict(text="Seasonal Quality Failure Rate<br><sup>FCO DRY SOPM stage — % batches failing FCO limits</sup>",
                       font=dict(size=17, color="#e8eef9"), x=0.02),
            xaxis=dict(gridcolor="#2a3a5a", tickfont=dict(color="#a4b5d2"), title="Season"),
            yaxis=dict(gridcolor="#2a3a5a", tickfont=dict(color="#a4b5d2"), title="Failure Rate (%)"),
            margin=dict(l=55, r=30, t=70, b=55),
            showlegend=False, bargap=0.4,
        )
        st.plotly_chart(fig_sf, use_container_width=True)
        worst_seas = seas_agg.loc[seas_agg["fail_rate"].idxmax(), "season"] if not seas_agg.empty else "N/A"
        worst_rate = seas_agg["fail_rate"].max()
        insight_box(
            f"<strong>{worst_seas}</strong> season shows the highest failure rate "
            f"(<strong>{worst_rate:.1f}%</strong>). This may be driven by ambient temperature, "
            "humidity, or feedstock quality changes during that period.",
            tone="warning" if worst_rate > 5 else "healthy"
        )
    else:
        st.info("Seasonal failure data not available — season column missing or no FCO stage data.")

# ═══════════════════════════════════════════════════════════════════════════
# TAB E — QUALITY RISK ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════
with tab_risk:
    section_header("⚠️", "Quality Risk Analysis",
                   "Risk distribution, drivers, and trends across the production period")

    # Row 1: Pie + Drivers bar
    # BOTH widgets are now bound directly to the filtered master dataframe
    # (`df_f`). They no longer read from the separate analytics CSV, so the
    # Overview "High Risk Batches" KPI, the Risk Distribution donut, the
    # Drivers bar and the Monthly Risk Trend below are all guaranteed to be
    # mathematically reconciled — they all derive from the same record set.
    col1, col2 = st.columns(2)
    with col1:
        fig_pie, interp_pie = eda_risk_distribution_pie(df_f)
        st.plotly_chart(fig_pie, use_container_width=True)
        insight_box(interp_pie, tone="info")

    with col2:
        fig_drv, interp_drv = eda_risk_drivers_bar(df_f)
        st.plotly_chart(fig_drv, use_container_width=True)
        insight_box(interp_drv, tone="warning" if not df_f.empty else "info")

    st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:22px 0;"></div>', unsafe_allow_html=True)

    # Row 2: Monthly risk trend (full width) — also bound to filtered_master_df
    # so the monthly batch counts cannot exceed the High Risk Batches KPI.
    section_header("📉", "Monthly Risk Trend",
                   "Unique HIGH/CRITICAL batches per month — bound to the filtered master dataframe")
    fig_rt, interp_rt = eda_monthly_risk_trend(df_f)
    st.plotly_chart(fig_rt, use_container_width=True)
    insight_box(
        interp_rt,
        tone="danger"  if "increasing" in interp_rt else
             "healthy" if "decreasing" in interp_rt else "info",
    )


    st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:22px 0;"></div>', unsafe_allow_html=True)

    # ── Row 3: High-risk batch timeline scatter ──────────────────────────────
    # Strict bind to `filtered_master_df` — this scatter shows EXACTLY the
    # batches in the active global filter scope and nothing else.
    if (
        not df_f.empty
        and "normalized_date" in df_f.columns
        and "failure_probability" in df_f.columns
        and "PROCESS_RISK_LEVEL" in df_f.columns
    ):
        section_header("🗓️", "High-Risk Batch Timeline",
                       "Every dot is a batch in the active global filter — "
                       "coloured by risk level, Y-axis = failure probability")

        plot_df = one_row_per_batch(
            df_f.dropna(subset=["normalized_date"]),
            rank_by="failure_probability",
            ascending=False,
        )

        master_risk_colors = {
            "LOW":      "#22c55e",
            "MEDIUM":   "#f59e0b",
            "HIGH":     "#f97316",
            "CRITICAL": "#ef4444",
        }

        if not plot_df.empty:
            fig_tl = go.Figure()
            for lvl in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
                sub = plot_df[plot_df["PROCESS_RISK_LEVEL"] == lvl]
                if sub.empty:
                    continue
                fig_tl.add_trace(go.Scatter(
                    x=sub["normalized_date"],
                    y=sub["failure_probability"],
                    mode="markers",
                    name=lvl,
                    marker=dict(color=master_risk_colors.get(lvl, "#38bdf8"), size=7,
                                line=dict(color="#0d1421", width=0.8)),
                    hovertemplate="<b>%{text}</b><br>Date: %{x|%Y-%m-%d}<br>Failure Prob: %{y:.3f}<extra></extra>",
                    text=sub.get("batch_id", sub.index),
                ))
            fig_tl.update_layout(
                paper_bgcolor="#0d1421", plot_bgcolor="#18233a",
                font=dict(color="#e8eef9", family="Inter, Segoe UI, sans-serif", size=13),
                title=dict(text=f"Batch Risk Timeline<br><sup>{batch_count(plot_df):,} batches in active filter scope</sup>",
                           font=dict(size=17, color="#e8eef9"), x=0.02),
                xaxis=dict(gridcolor="#2a3a5a", tickfont=dict(color="#a4b5d2"), title="Date"),
                yaxis=dict(gridcolor="#2a3a5a", tickfont=dict(color="#a4b5d2"), title="Failure Probability"),
                legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h",
                            yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=55, r=30, t=70, b=55),
                height=380,
            )
            st.plotly_chart(fig_tl, use_container_width=True)
        else:
            st.info("No batches match the current global filter selection.")

    st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:22px 0;"></div>', unsafe_allow_html=True)

    # ── Top Risky Batch List ─────────────────────────────────────────────────
    # STRICT BIND to `filtered_master_df`. Whatever the user has selected in
    # the sidebar (Year + Season + Risk Level) is exactly the record set
    # rendered here — no localised CSV read, no parallel filter widget.
    # If the operator filters down to 7 batches on the Overview, this list
    # shows those EXACT 7 rows.
    if not df_f.empty:
        section_header("📋", "Top Risky Batch List",
                       "Batches in the active global filter — sorted by "
                       "failure probability (highest risk first)")

        tbl = one_row_per_batch(df_f, rank_by="failure_probability", ascending=False)
        tbl_display = pd.DataFrame({
            "Batch ID":            tbl.get("batch_id",  pd.Series(dtype=str)),
            "Date":                pd.to_datetime(
                                       tbl.get("normalized_date", pd.Series(dtype="datetime64[ns]")),
                                       errors="coerce",
                                   ).dt.strftime("%Y-%m-%d"),
            "Failure Probability": pd.to_numeric(
                                       tbl.get("failure_probability", pd.Series(dtype=float)),
                                       errors="coerce",
                                   ).round(3),
            "Risk Level":          tbl.get("PROCESS_RISK_LEVEL", pd.Series(dtype=str)),
            "Primary Risk Drivers": tbl.get("top_driver_str", pd.Series(dtype=str)),
        })

        # Sort: highest failure probability first (highest risk on top).
        if "Failure Probability" in tbl_display.columns:
            tbl_display = tbl_display.sort_values(
                "Failure Probability", ascending=False, na_position="last",
            )

        st.dataframe(tbl_display, use_container_width=True, hide_index=True)
        st.caption(
            f"Showing **{batch_count(tbl):,}** batch(es) — bound directly to "
            f"the global filter selection (`filtered_master_df`). Adjust the "
            f"sidebar filters to widen or narrow this list."
        )
    else:
        st.info("No batches match the active global filter selection.")

# ═══════════════════════════════════════════════════════════════════════════
# TAB F — PROCESS CONSISTENCY
# ═══════════════════════════════════════════════════════════════════════════
with tab_consistency:
    section_header("🔁", "Process Consistency",
                   "Distribution and trends of process stability within the active filter")

    # Consistency analytics are derived from the filtered master frame —
    # never from ``risky_batches_analysis_v2.csv``. We prefer a dedicated
    # stability column when the inference pipeline provides one; otherwise
    # we use ``1 - failure_probability`` as a stability proxy so the
    # histogram and monthly trend always reconcile with the same filter
    # scope as every other widget on this page.
    _STABILITY_COLS = [
        "batch_stability_score",
        "Stability_Composite",
        "rolling_process_stability",
    ]
    _stab_col = next((c for c in _STABILITY_COLS if c in df_f.columns), None)

    df_cons = one_row_per_batch(df_f, rank_by="failure_probability", ascending=False)
    if not df_cons.empty:
        if _stab_col:
            df_cons = df_cons.copy()
            df_cons["Consistency Score"] = pd.to_numeric(
                df_cons[_stab_col], errors="coerce")
        elif "failure_probability" in df_cons.columns:
            df_cons = df_cons.copy()
            df_cons["Consistency Score"] = (
                1.0 - pd.to_numeric(df_cons["failure_probability"], errors="coerce")
            )
        if "normalized_date" in df_cons.columns:
            df_cons["Date"] = pd.to_datetime(
                df_cons["normalized_date"], errors="coerce")

    _has_consistency = (
        not df_cons.empty
        and "Consistency Score" in df_cons.columns
        and df_cons["Consistency Score"].notna().any()
    )

    if _has_consistency:
        col1, col2 = st.columns(2)
        with col1:
            fig_hist, interp_hist = eda_consistency_histogram(df_cons)
            st.plotly_chart(fig_hist, use_container_width=True)
            insight_box(interp_hist,
                        tone="warning" if "below" in interp_hist and "%" in interp_hist else "info")

        with col2:
            fig_ctrend, interp_ctrend = eda_monthly_consistency_trend(df_cons)
            st.plotly_chart(fig_ctrend, use_container_width=True)
            insight_box(interp_ctrend,
                        tone="danger" if "declining" in interp_ctrend else
                        "healthy" if "improving" in interp_ctrend else "info")

        st.markdown('<div style="height:1px;background:linear-gradient(90deg,transparent,#2a3a5a,transparent);margin:22px 0;"></div>', unsafe_allow_html=True)
    else:
        st.info(
            "Process stability metrics are not available in the current "
            "inference dataset for the active filter selection. The outlier "
            "table below is still bound to the global filter."
        )

    # ── Outlier batches — bound to filtered_master_df ────────────────────
    section_header("🚨", "Top Outlier Batches",
                   "Up to 10 unique batches with the highest failure probability "
                   "within the active global filter — review these first")

    if not df_cons.empty and "failure_probability" in df_cons.columns:
        outliers = df_cons.nlargest(10, "failure_probability")
        outlier_disp = pd.DataFrame({
            "Batch ID":             outliers.get("batch_id", pd.Series(dtype=str)),
            "Date":                 pd.to_datetime(
                                        outliers.get("normalized_date", pd.Series(dtype="datetime64[ns]")),
                                        errors="coerce",
                                    ).dt.strftime("%Y-%m-%d"),
            "Failure Probability":  pd.to_numeric(
                                        outliers.get("failure_probability", pd.Series(dtype=float)),
                                        errors="coerce",
                                    ).round(3),
            "Risk Level":           outliers.get("PROCESS_RISK_LEVEL", pd.Series(dtype=str)),
            "Primary Risk Drivers": outliers.get("top_driver_str", pd.Series(dtype=str)),
        })

        def _highlight_risk(val):
            color_map = {
                "CRITICAL": "background-color:#2d0b0b; color:#fca5a5;",
                "HIGH":     "background-color:#2d1200; color:#fdba74;",
                "MEDIUM":   "background-color:#292100; color:#fde047;",
                "LOW":      "background-color:#0b2315; color:#86efac;",
            }
            return color_map.get(val, "")

        if "Risk Level" in outlier_disp.columns:
            st.dataframe(
                outlier_disp.style.map(_highlight_risk, subset=["Risk Level"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.dataframe(outlier_disp, use_container_width=True, hide_index=True)

        insight_box(
            f"The <strong>{batch_count(outliers)}</strong> batch(es) above have the "
            "highest failure probability inside the active global filter. "
            "Inspect the 'Primary Risk Drivers' column to identify the most "
            "impactful corrective actions.",
            tone="warning"
        )
    else:
        st.info("No batches match the active global filter selection.")
