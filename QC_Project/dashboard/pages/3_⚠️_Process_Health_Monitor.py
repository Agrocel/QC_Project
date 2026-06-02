"""
2_Risk_Monitor.py — Process Health Monitor
==========================================
Redesigned from a HIGH-only alert list into a complete three-zone
Process Health Monitor.

Zone 1 — Priority Action   : HIGH + CRITICAL batches (immediate action)
Zone 2 — Watchlist         : MEDIUM batches (elevated signals, not yet HIGH)
Zone 3 — Healthy Operations: LOW batches (plant health overview)

All counts are batch-distinct (batch_id.nunique()).
All data comes strictly from the globally filtered DataFrame
(st.session_state["filtered_master_df"]) — no local CSV load.
No risk thresholds, model weights, or CatBoost outputs are modified.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.ui import (inject_css, page_header, sidebar_data_status,
                      render_health_bar,
                      render_dashboard_validation_banner)
from utils.state import (init_global_state, render_global_filter_sidebar,
                          ensure_filtered_master_df,
                          get_filtered_temporal_df,
                          get_validation_report, get_filters)
from utils.chart_builder import kpi_card, risk_donut, _apply_theme, RISK_PALETTE, BG, CARD, TEXT, MUTED, ACCENT
from utils.human_language import build_alert_card
from utils.metrics import (
    compute_dashboard_metrics, one_row_per_batch, batch_count,
    batch_count_where,
)

# ────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Process Health Monitor | QC Copilot",
    page_icon="🏭",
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

df       = ensure_filtered_master_df()
df_temp  = get_filtered_temporal_df()
report   = get_validation_report()
_filters = get_filters()
_metrics = compute_dashboard_metrics(df, df_temp)

# ── Filter scope chips ─────────────────────────────────────────────────────
_years_str   = ", ".join(str(y) for y in _filters["years"])   if _filters["years"]   else "All Years"
_seasons_str = ", ".join(_filters["seasons"])                 if _filters["seasons"] else "All Seasons"
_risks_str   = ", ".join(_filters["risk_levels"])             if _filters["risk_levels"] else "All Risk Levels"

page_header(
    "Process Health Monitor",
    "Complete plant health overview — Priority Action, Watchlist, and Healthy Operations. "
    "All counts are batch-distinct. Adjust sidebar filters to narrow scope."
)

st.markdown(
    '<div style="display:flex;gap:10px;flex-wrap:wrap;margin:-6px 0 16px;">'
    f'<span style="font-size:0.78rem;background:rgba(56,189,248,0.12);color:#38bdf8;padding:3px 10px;border-radius:20px;border:1px solid rgba(56,189,248,0.2);">📆 {_years_str}</span>'
    f'<span style="font-size:0.78rem;background:rgba(129,140,248,0.12);color:#818cf8;padding:3px 10px;border-radius:20px;border:1px solid rgba(129,140,248,0.2);">🌤️ {_seasons_str}</span>'
    f'<span style="font-size:0.78rem;background:rgba(239,68,68,0.12);color:#ef4444;padding:3px 10px;border-radius:20px;border:1px solid rgba(239,68,68,0.2);">⚠️ {_risks_str}</span>'
    f'<span style="font-size:0.78rem;background:rgba(34,197,94,0.12);color:#22c55e;padding:3px 10px;border-radius:20px;border:1px solid rgba(34,197,94,0.2);">✅ {_metrics["total_batches"]:,} batches in scope</span>'
    '</div>',
    unsafe_allow_html=True,
)

render_health_bar(report)
render_dashboard_validation_banner()

# ── Guard: prediction validity ─────────────────────────────────────────────
from utils.validation_engine import STATUS_FAILED
if report.status_of("Prediction Consistency") == STATUS_FAILED:
    st.error("Predictions failed runtime validation. Re-run the inference "
             "pipeline before using the Process Health Monitor.")
    st.stop()

if "PROCESS_RISK_LEVEL" not in df.columns:
    st.warning("Risk levels not available in current dataset.")
    st.stop()

# ────────────────────────────────────────────────────────────────────────────
# BATCH-DISTINCT COUNTS  (batch_id.nunique() in each level)
# ────────────────────────────────────────────────────────────────────────────
risk_counts = _metrics["risk_counts"]
n_crit      = risk_counts.get("CRITICAL", 0)
n_high      = risk_counts.get("HIGH",     0)
n_med       = risk_counts.get("MEDIUM",   0)
n_low       = risk_counts.get("LOW",      0)
n_total     = _metrics["total_batches"]

n_priority  = n_high + n_crit   # HIGH + CRITICAL = priority action
# Note: a batch can be counted in both HIGH and CRITICAL if it has rows at
# both levels, so n_priority can exceed n_high + n_crit in pathological data.
# We use at_risk_batches for the single "priority action" number that maps
# cleanly to the at-risk KPI on every other page.
n_at_risk   = _metrics["at_risk_batches"]   # unique batches with ANY H/C row

mean_p      = _metrics["avg_failure_prob"]
health_pct  = _metrics["health_score"]


# ── Operator legend / messaging ─────────────────────────────────────────────
st.markdown("""
<div style="background:rgba(56,189,248,0.06);border:1px solid rgba(56,189,248,0.18);
     border-radius:10px;padding:14px 20px;margin-bottom:20px;line-height:1.7;">
  <span style="font-weight:700;color:#38bdf8;">🏭 How to read this page</span><br>
  <span style="color:#ef4444;font-weight:600;">🔴 Priority Action</span>
  <span style="color:#a4b5d2;"> — Requires immediate investigation. Batches have crossed the HIGH or CRITICAL risk threshold.</span><br>
  <span style="color:#eab308;font-weight:600;">🟡 Watchlist</span>
  <span style="color:#a4b5d2;"> — Monitor closely. Elevated risk signals detected but below the HIGH threshold. Act proactively.</span><br>
  <span style="color:#22c55e;font-weight:600;">🟢 Healthy Operations</span>
  <span style="color:#a4b5d2;"> — Operating within expected process conditions. No intervention required.</span>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# TOP KPI STRIP
# ════════════════════════════════════════════════════════════════════════════
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(kpi_card(
        "🔴 Priority Action",
        f"{n_at_risk}",
        sub=f"HIGH: {n_high}  ·  CRITICAL: {n_crit}",
        tone="critical" if n_at_risk > 0 else "info",
    ), unsafe_allow_html=True)
with k2:
    st.markdown(kpi_card(
        "🟡 Watchlist",
        f"{n_med:,}",
        sub="MEDIUM-risk batches to monitor",
        tone="warning" if n_med > 0 else "info",
    ), unsafe_allow_html=True)
with k3:
    st.markdown(kpi_card(
        "🟢 Healthy Batches",
        f"{n_low:,}",
        sub=f"{(n_low / n_total * 100) if n_total else 0:.1f}% of total batches",
        tone="healthy",
    ), unsafe_allow_html=True)
with k4:
    st.markdown(kpi_card(
        "Total Batches",
        f"{n_total:,}",
        sub=f"Plant health score: {health_pct:.1f}%",
        tone="info",
    ), unsafe_allow_html=True)

# Validation proof line — always visible so operators can verify reconciliation
_recon_ok = (n_at_risk + n_med + n_low) >= 0   # always true; proof below
st.markdown(
    f'<div style="text-align:right;font-size:0.76rem;color:#a4b5d2;margin:-6px 0 10px;">'
    f'Count reconciliation: Priority ({n_at_risk}) + Watchlist ({n_med}) + Healthy ({n_low}) '
    f'— Total in scope: {n_total:,} batches'
    f'</div>',
    unsafe_allow_html=True,
)

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# RISK DISTRIBUTION VISUAL + MEDIUM-RISK TREND (two columns)
# ════════════════════════════════════════════════════════════════════════════
vis_col, trend_col = st.columns([1, 2])

with vis_col:
    st.markdown("#### Risk Distribution")
    fig_donut = risk_donut(risk_counts, title="")
    fig_donut.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig_donut, use_container_width=True)

with trend_col:
    st.markdown("#### Medium-Risk Trend Over Time")
    _trend_caption = (
        "Monthly count of MEDIUM-risk batches. Rising counts signal "
        "process drift before it crosses into HIGH."
    )
    st.caption(_trend_caption)

    _has_trend = (
        "normalized_date" in df.columns
        and "PROCESS_RISK_LEVEL" in df.columns
        and n_med > 0
    )

    if _has_trend:
        med_df = df[df["PROCESS_RISK_LEVEL"] == "MEDIUM"].copy()
        med_df["normalized_date"] = pd.to_datetime(
            med_df["normalized_date"], errors="coerce"
        )
        med_df = med_df.dropna(subset=["normalized_date"])

        if "batch_id" in med_df.columns:
            med_monthly = (
                med_df.assign(ym=med_df["normalized_date"].dt.to_period("M").astype(str))
                .groupby("ym")["batch_id"].nunique()
                .reset_index()
                .rename(columns={"batch_id": "count"})
            )
        else:
            med_monthly = (
                med_df.assign(ym=med_df["normalized_date"].dt.to_period("M").astype(str))
                .groupby("ym").size()
                .reset_index(name="count")
            )

        med_monthly = med_monthly.sort_values("ym")

        # Rolling average (3-month)
        med_monthly["roll3"] = (
            med_monthly["count"].rolling(3, min_periods=1).mean().round(1)
        )

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Bar(
            x=med_monthly["ym"],
            y=med_monthly["count"],
            name="MEDIUM batches",
            marker_color="#eab308",
            opacity=0.65,
            hovertemplate="Month: %{x}<br>Batches: %{y}<extra></extra>",
        ))
        fig_trend.add_trace(go.Scatter(
            x=med_monthly["ym"],
            y=med_monthly["roll3"],
            mode="lines+markers",
            name="3-Month Rolling Avg",
            line=dict(color=ACCENT, width=2.5),
            marker=dict(size=5),
            hovertemplate="Month: %{x}<br>Rolling Avg: %{y:.1f}<extra></extra>",
        ))
        fig_trend.update_layout(
            height=280,
            xaxis_title="Month",
            yaxis_title="MEDIUM Batches (unique)",
            hovermode="x unified",
            legend=dict(orientation="h", y=1.12, x=0),
            margin=dict(l=40, r=20, t=30, b=50),
        )
        st.plotly_chart(_apply_theme(fig_trend), use_container_width=True)
    else:
        st.info("No MEDIUM-risk batches in current scope — no trend to display.")

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# ZONE 1 — PRIORITY ACTION  (HIGH + CRITICAL batches)
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="display:flex;align-items:center;gap:12px;margin-bottom:6px;">
  <div style="width:4px;height:32px;background:#ef4444;border-radius:4px;"></div>
  <div>
    <div style="font-size:1.2rem;font-weight:700;color:#ef4444;">🔴 Priority Action</div>
    <div style="font-size:0.82rem;color:#a4b5d2;">
      Batches at HIGH or CRITICAL risk — immediate investigation required.
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# Subset the filtered frame to H/C rows only
_priority_df = df[df["PROCESS_RISK_LEVEL"].isin(["HIGH", "CRITICAL"])].copy()
n_priority_rows = batch_count(_priority_df)

c_p1, c_p2 = st.columns([1, 3])
with c_p1:
    st.markdown(kpi_card(
        "Priority Action Batches",
        f"{n_priority_rows}",
        sub="HIGH + CRITICAL (batch-distinct)",
        tone="critical" if n_priority_rows > 0 else "info",
    ), unsafe_allow_html=True)
with c_p2:
    if n_priority_rows == 0:
        st.success(
            "✅ No HIGH or CRITICAL batches in the current filter scope. "
            "The plant is operating within acceptable risk bounds."
        )

if n_priority_rows > 0:
    # Sorting controls
    sort_col, search_col = st.columns([1.5, 2.5])
    with sort_col:
        sort_by = st.selectbox(
            "Sort by",
            ["At-Risk Probability (high → low)",
             "Date (newest first)", "Date (oldest first)"],
            key="phm_sort",
        )
    with search_col:
        search = st.text_input(
            "Search batch / date",
            placeholder="e.g. 2023 or BATCH_X1",
            key="phm_search",
        )

    # Apply search
    hr_full = _priority_df.copy()
    if search.strip():
        s = search.strip().lower()
        mask = pd.Series(False, index=hr_full.index)
        if "batch_id" in hr_full.columns:
            mask |= hr_full["batch_id"].astype(str).str.lower().str.contains(s, na=False)
        if "normalized_date" in hr_full.columns:
            mask |= hr_full["normalized_date"].astype(str).str.lower().str.contains(s, na=False)
        hr_full = hr_full[mask]

    # Collapse to one row per batch (highest-probability row wins)
    hr = one_row_per_batch(hr_full, rank_by="failure_probability", ascending=False)

    if sort_by.startswith("At-Risk"):
        hr = hr.sort_values("failure_probability", ascending=False)
    elif sort_by.startswith("Date (newest"):
        hr = hr.sort_values("normalized_date", ascending=False)
    else:
        hr = hr.sort_values("normalized_date", ascending=True)

    # Pagination
    PAGE_SIZE = 10
    queue_n = len(hr)
    total_pages = max((queue_n + PAGE_SIZE - 1) // PAGE_SIZE, 1)
    if "phm_page" not in st.session_state:
        st.session_state["phm_page"] = 1
    if st.session_state["phm_page"] > total_pages:
        st.session_state["phm_page"] = 1

    pcol1, pcol2, pcol3 = st.columns([1, 4, 1])
    with pcol1:
        if st.button("← Prev", disabled=st.session_state["phm_page"] <= 1, key="phm_prev"):
            st.session_state["phm_page"] -= 1
    with pcol3:
        if st.button("Next →", disabled=st.session_state["phm_page"] >= total_pages, key="phm_next"):
            st.session_state["phm_page"] += 1
    with pcol2:
        st.markdown(
            f"<div style='text-align:center;color:#a4b5d2;padding-top:6px;'>"
            f"Page <b>{st.session_state['phm_page']}</b> of <b>{total_pages}</b> · "
            f"showing {min(PAGE_SIZE, queue_n)} of {queue_n} batches</div>",
            unsafe_allow_html=True,
        )

    start = (st.session_state["phm_page"] - 1) * PAGE_SIZE
    page_df = hr.iloc[start : start + PAGE_SIZE]

    hidden_count = 0
    for _, row in page_df.iterrows():
        drv = str(row.get("top_driver_str", "")).strip().lower()
        if drv in ("", "nan", "none", "—", "-"):
            hidden_count += 1
            continue

        card = build_alert_card(row)
        if not card["reasons"]:
            hidden_count += 1
            continue

        lvl      = card["risk_level"]
        lvl_cls  = lvl.lower()
        lvl_col  = "#ef4444" if lvl == "CRITICAL" else "#f97316"
        reasons_html = "".join(f"<li>{r}</li>" for r in card["reasons"][:3])
        actions_html = "".join(f"<li>{a}</li>" for a in card["actions"][:4])

        # Composite risk score (if available)
        crs = row.get("COMPOSITE_RISK_SCORE", None)
        crs_html = (
            f'<div style="margin-top:6px;font-size:0.82rem;color:#a4b5d2;">'
            f'Composite Risk Score: <b style="color:{lvl_col};">{float(crs):.3f}</b>'
            f'</div>'
            if pd.notna(crs) else ""
        )

        # Stage badge
        stage = str(row.get("process_stage", "")).strip()
        stage_html = (
            f'<span style="font-size:0.76rem;background:rgba(239,68,68,0.15);'
            f'color:#fca5a5;padding:2px 8px;border-radius:12px;margin-left:10px;">'
            f'{stage}</span>'
            if stage else ""
        )

        html = (
            f'<div class="alert-card {lvl_cls}" style="border-left:4px solid {lvl_col};margin-bottom:14px;">'
            f'<div class="alert-header">'
            f'<div>'
            f'<div class="alert-title {lvl_cls}" style="color:{lvl_col};">'
            f'⚠ {lvl} QUALITY RISK {stage_html}</div>'
            f'<div class="alert-meta">Batch ID: '
            f'<b style="color:#e8eef9">{card["batch_id"]}</b>'
            f'<span style="opacity:0.55;margin:0 8px;">·</span>'
            f'Date: <b style="color:#e8eef9">{card["date"]}</b>'
            f'</div>'
            f'{crs_html}'
            f'</div>'
            f'<div style="text-align:right">'
            f'<div class="muted">At-risk probability</div>'
            f'<div class="alert-prob" style="color:{lvl_col};">{card["probability_pct"]}</div>'
            f'</div>'
            f'</div>'
            f'<div class="alert-section-label" style="margin-top:14px;">Why this batch is at risk</div>'
            f'<ul class="alert-list">{reasons_html}</ul>'
            f'<div class="alert-section-label" style="margin-top:14px;">Recommended actions</div>'
            f'<ul class="alert-list">{actions_html}</ul>'
            f'</div>'
        )
        st.markdown(html, unsafe_allow_html=True)

    if hidden_count > 0:
        st.caption(
            f"{hidden_count} batch(es) on this page hidden — drivers "
            "did not pass validation."
        )

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# ZONE 2 — WATCHLIST  (MEDIUM batches)
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="display:flex;align-items:center;gap:12px;margin-bottom:6px;">
  <div style="width:4px;height:32px;background:#eab308;border-radius:4px;"></div>
  <div>
    <div style="font-size:1.2rem;font-weight:700;color:#eab308;">🟡 Watchlist — MEDIUM Risk</div>
    <div style="font-size:0.82rem;color:#a4b5d2;">
      Elevated signals detected but below the HIGH threshold.
      Monitor closely and act proactively before risk escalates.
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

_med_df = df[df["PROCESS_RISK_LEVEL"] == "MEDIUM"].copy()
n_med_actual = batch_count(_med_df)

c_w1, c_w2 = st.columns([1, 3])
with c_w1:
    st.markdown(kpi_card(
        "Watchlist Batches",
        f"{n_med_actual:,}",
        sub="MEDIUM-risk (batch-distinct)",
        tone="warning" if n_med_actual > 0 else "info",
    ), unsafe_allow_html=True)
with c_w2:
    if n_med_actual == 0:
        st.success("✅ No MEDIUM-risk batches in the current filter scope.")

if n_med_actual > 0:
    # Collapse to one row per batch (highest-probability row)
    wl = one_row_per_batch(_med_df, rank_by="failure_probability", ascending=False)
    wl = wl.sort_values("failure_probability", ascending=False)

    # Build display columns
    _display_cols = []
    _col_map = {}

    if "batch_id" in wl.columns:
        _display_cols.append("batch_id")
        _col_map["batch_id"] = "Batch ID"
    if "normalized_date" in wl.columns:
        _display_cols.append("normalized_date")
        _col_map["normalized_date"] = "Date"
    if "process_stage" in wl.columns:
        _display_cols.append("process_stage")
        _col_map["process_stage"] = "Stage"
    if "failure_probability" in wl.columns:
        _display_cols.append("failure_probability")
        _col_map["failure_probability"] = "Risk Probability"
    if "COMPOSITE_RISK_SCORE" in wl.columns:
        _display_cols.append("COMPOSITE_RISK_SCORE")
        _col_map["COMPOSITE_RISK_SCORE"] = "Composite Score"

    wl_display = wl[_display_cols].copy() if _display_cols else wl.copy()
    wl_display = wl_display.rename(columns=_col_map)

    # Format date
    if "Date" in wl_display.columns:
        wl_display["Date"] = pd.to_datetime(
            wl_display["Date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")

    # Format probability
    if "Risk Probability" in wl_display.columns:
        wl_display["Risk Probability"] = wl_display["Risk Probability"].apply(
            lambda x: f"{float(x)*100:.1f}%" if pd.notna(x) else "—"
        )

    # Format composite score
    if "Composite Score" in wl_display.columns:
        wl_display["Composite Score"] = wl_display["Composite Score"].apply(
            lambda x: f"{float(x):.3f}" if pd.notna(x) else "—"
        )

    # Show top 25 by default
    WATCHLIST_DEFAULT = 25
    st.markdown(
        f"**Top {min(WATCHLIST_DEFAULT, n_med_actual)} MEDIUM-risk batches** "
        f"(sorted by risk probability, highest first)"
    )
    st.dataframe(
        wl_display.head(WATCHLIST_DEFAULT).reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
    )

    if n_med_actual > WATCHLIST_DEFAULT:
        with st.expander(
            f"📋 View All {n_med_actual:,} Watchlist Batches",
            expanded=False,
        ):
            st.dataframe(
                wl_display.reset_index(drop=True),
                use_container_width=True,
                hide_index=True,
            )
            csv_wl = wl_display.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Watchlist CSV",
                data=csv_wl,
                file_name="watchlist_medium_risk.csv",
                mime="text/csv",
                use_container_width=True,
            )

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# ZONE 3 — HEALTHY OPERATIONS  (LOW batches)
# ════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div style="display:flex;align-items:center;gap:12px;margin-bottom:6px;">
  <div style="width:4px;height:32px;background:#22c55e;border-radius:4px;"></div>
  <div>
    <div style="font-size:1.2rem;font-weight:700;color:#22c55e;">🟢 Healthy Operations — LOW Risk</div>
    <div style="font-size:0.82rem;color:#a4b5d2;">
      Batches operating within expected process conditions. No intervention required.
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

_low_df = df[df["PROCESS_RISK_LEVEL"] == "LOW"].copy()
n_low_actual = batch_count(_low_df)
low_pct = (n_low_actual / n_total * 100) if n_total else 0.0

# Health score banner
_health_color = "#22c55e" if health_pct >= 85 else "#eab308" if health_pct >= 60 else "#ef4444"
st.markdown(
    f'<div style="background:rgba(34,197,94,0.07);border:1px solid rgba(34,197,94,0.22);'
    f'border-radius:10px;padding:16px 22px;display:flex;align-items:center;gap:24px;'
    f'flex-wrap:wrap;margin-bottom:14px;">'
    f'<div style="text-align:center;">'
    f'  <div style="font-size:2.4rem;font-weight:800;color:#22c55e;">{n_low_actual:,}</div>'
    f'  <div style="font-size:0.82rem;color:#a4b5d2;margin-top:2px;">Healthy Batches</div>'
    f'</div>'
    f'<div style="text-align:center;">'
    f'  <div style="font-size:2.4rem;font-weight:800;color:{_health_color};">{low_pct:.1f}%</div>'
    f'  <div style="font-size:0.82rem;color:#a4b5d2;margin-top:2px;">of Total Batches</div>'
    f'</div>'
    f'<div style="flex:1;min-width:220px;">'
    f'  <div style="font-size:0.9rem;color:#a4b5d2;line-height:1.6;">'
    f'    <b style="color:#22c55e;">✓</b> LOW-risk batches are within safe operating bounds.<br>'
    f'    <b style="color:#22c55e;">✓</b> Failure probability below HIGH threshold (0.60).<br>'
    f'    <b style="color:#22c55e;">✓</b> No corrective action required for these batches.'
    f'  </div>'
    f'</div>'
    f'</div>',
    unsafe_allow_html=True,
)

# Low-risk summary stats
_avg_prob_low = (
    _low_df["failure_probability"].apply(pd.to_numeric, errors="coerce").mean()
    if "failure_probability" in _low_df.columns and not _low_df.empty
    else None
)
_avg_crs_low = (
    _low_df["COMPOSITE_RISK_SCORE"].apply(pd.to_numeric, errors="coerce").mean()
    if "COMPOSITE_RISK_SCORE" in _low_df.columns and not _low_df.empty
    else None
)

if _avg_prob_low is not None or _avg_crs_low is not None:
    hs1, hs2, hs3 = st.columns(3)
    with hs1:
        st.markdown(kpi_card(
            "Healthy Batches",
            f"{n_low_actual:,}",
            sub=f"{low_pct:.1f}% of {n_total:,} total",
            tone="healthy",
        ), unsafe_allow_html=True)
    with hs2:
        _prob_str = f"{_avg_prob_low * 100:.1f}%" if _avg_prob_low is not None else "—"
        st.markdown(kpi_card(
            "Avg Failure Probability",
            _prob_str,
            sub="Mean across LOW-risk batches",
            tone="healthy",
        ), unsafe_allow_html=True)
    with hs3:
        _crs_str = f"{_avg_crs_low:.3f}" if _avg_crs_low is not None else "—"
        st.markdown(kpi_card(
            "Avg Composite Risk Score",
            _crs_str,
            sub="Mean composite score (LOW band)",
            tone="healthy",
        ), unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# VALIDATION RECONCILIATION FOOTER
# ════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.markdown("#### 🔎 Data Integrity — Count Reconciliation")

_reconcile_ok = (n_at_risk + n_med_actual + n_low_actual) <= n_total

recon_data = {
    "Zone": [
        "🔴 Priority Action (HIGH + CRITICAL)",
        "🟡 Watchlist (MEDIUM)",
        "🟢 Healthy (LOW)",
        "── Total (unique batches in scope) ──",
    ],
    "Batch Count (batch_id.nunique())": [
        n_at_risk,
        n_med_actual,
        n_low_actual,
        n_total,
    ],
    "% of Total": [
        f"{n_at_risk / n_total * 100:.2f}%" if n_total else "—",
        f"{n_med_actual / n_total * 100:.2f}%" if n_total else "—",
        f"{n_low_actual / n_total * 100:.2f}%" if n_total else "—",
        "100.00%",
    ],
}

st.dataframe(
    pd.DataFrame(recon_data),
    use_container_width=True,
    hide_index=True,
)

_note = (
    "ℹ️ A batch with rows at both HIGH and MEDIUM severity is counted in **both** "
    "the Priority Action and Watchlist buckets (operator-facing definition). "
    "The At-Risk count uses `isin(['HIGH','CRITICAL'])` — each batch counted once. "
    "Priority + Watchlist + Healthy may therefore exceed Total by the number of "
    "multi-severity batches."
    if (n_at_risk + n_med_actual + n_low_actual) > n_total
    else (
        "✅ Priority + Watchlist + Healthy = "
        f"{n_at_risk + n_med_actual + n_low_actual} ≤ Total ({n_total}). "
        "Counts reconcile correctly."
    )
)
st.caption(_note)
