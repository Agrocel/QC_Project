"""
5_Early_Warning.py — Live Early-Warning Prediction Page (Dual-Layer)
=====================================================================
Industrial Predictive Quality Intelligence Platform.

ARCHITECTURE:
    ┌─────────────────────────────────────────────────────────────────┐
    │  SECTION A — Historical Early-Warning Analytics (always visible) │
    │  Source: early_warning_dashboard_dataset.csv (training baseline) │
    │  NEVER mixed with live upload data.                              │
    ├─────────────────────────────────────────────────────────────────┤
    │  SECTION B — Live AI Prediction (upload-driven)                  │
    │  Source: st.session_state["live_predictions"]                    │
    │  Falls back to early_warning_predictions.csv (cache-cleared)    │
    │  Inline upload widget for one-click workflow.                    │
    └─────────────────────────────────────────────────────────────────┘

Data separation guarantee:
    - Historical KPIs  → ONLY historical_dashboard_dataset.csv
    - Live KPIs        → ONLY session_state["live_predictions"]
    These are NEVER merged.
"""

from __future__ import annotations

import sys
import json
import datetime
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "QC_Project"))

from utils.ui import inject_css, page_header, sidebar_data_status, render_dashboard_validation_banner
from utils.state import (
    init_global_state,
    invalidate_global_state,
    render_global_filter_sidebar,
    get_filters,
)
from utils.data_loader import (
    INFERENCE_DIR,
    load_early_warning_history,
    load_early_warning_predictions,
    load_early_warning_feature_importance,
    load_early_warning_metrics,
)
from utils.dashboard_validation import filter_early_warning_frame
from utils.chart_builder import kpi_card

# ────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parents[3]

TMP_UPLOAD_DIR = PROJECT_ROOT / "QC_Project" / "output" / "uploads"
TMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ── Theme ────────────────────────────────────────────────────────────────────
BG, CARD, GRID = "#0d1421", "#18233a", "#2a3a5a"
TEXT, MUTED, ACCENT = "#e8eef9", "#a4b5d2", "#38bdf8"
ACCENT2 = "#818cf8"
COLORS = {
    "SAFE":     "#22c55e",
    "MODERATE": "#facc15",
    "HIGH":     "#fb923c",
    "CRITICAL": "#ef4444",
    "UNKNOWN":  "#a4b5d2",
}
RISK_BAND_CSS = {
    "SAFE":     "border-left: 5px solid #22c55e;",
    "MODERATE": "border-left: 5px solid #facc15;",
    "HIGH":     "border-left: 5px solid #fb923c;",
    "CRITICAL": "border-left: 5px solid #ef4444;",
    "UNKNOWN":  "border-left: 5px solid #a4b5d2;",
}

# ────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Early Warning | QC Copilot",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()

init_global_state()
render_global_filter_sidebar()
with st.sidebar:
    st.markdown("---")
    sidebar_data_status()

_filters = get_filters()
_sel_years = _filters["years"]
_sel_seasons = _filters["seasons"]

page_header(
    "Early Warning Prediction",
    "Industrial AI — upstream Mix Salt analytics · historical process intelligence · "
    "live CatBoost risk scoring."
)

st.caption(
    "Early-Warning risk labels (SAFE / MODERATE / HIGH / CRITICAL) describe "
    "**upstream Mix-Salt** signals — separate from FCO process risk "
    "(LOW / MEDIUM / HIGH / CRITICAL) on other pages. Year and Season "
    "sidebar filters apply to both sections below."
)

render_dashboard_validation_banner()

# ─────────────────────────────────────────────────────────────────────────────
# RESOLVE DATA — loaders in data_loader.py; filters from global sidebar
# ─────────────────────────────────────────────────────────────────────────────
df_hist = filter_early_warning_frame(
    load_early_warning_history(),
    years=_sel_years or None,
    seasons=_sel_seasons or None,
)
df_imp  = load_early_warning_feature_importance()
df_met  = load_early_warning_metrics()

df_pred = st.session_state.get("live_predictions")
live_from_session = df_pred is not None and not df_pred.empty
upload_ts = st.session_state.get("live_upload_timestamp")
upload_fn = st.session_state.get("live_upload_filename")

if not live_from_session:
    load_early_warning_predictions.clear()
    df_pred = load_early_warning_predictions()

if df_pred is not None and not df_pred.empty:
    df_pred = filter_early_warning_frame(
        df_pred,
        years=_sel_years or None,
        seasons=_sel_seasons or None,
    )

live_data_available = df_pred is not None and not df_pred.empty


# ─────────────────────────────────────────────────────────────────────────────
# SECTION DIVIDER HELPER
# ─────────────────────────────────────────────────────────────────────────────
def _section_header(icon: str, title: str, subtitle: str = ""):
    sub = f"<p style='margin:4px 0 0 0; color:{MUTED}; font-size:0.9rem;'>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"<div style='border-left:4px solid {ACCENT}; padding:10px 18px; "
        f"background:{CARD}; border-radius:8px; margin:28px 0 18px 0;'>"
        f"<div style='font-size:1.25rem; font-weight:700; color:{TEXT};'>"
        f"{icon} {title}</div>{sub}</div>",
        unsafe_allow_html=True,
    )


def _divider():
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
# ██ SECTION A — HISTORICAL EARLY-WARNING ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════
_section_header(
    "📊", "Historical Early-Warning Analytics",
    "Based exclusively on the historical Mix Salt training dataset. "
    "Independent of any uploaded file."
)

if df_hist.empty:
    st.info(
        "Historical training dataset not found. "
        "Run `python train_early_warning.py` to generate the model bundle and dataset."
    )
else:
    # ── Historical KPI strip ─────────────────────────────────────────────────
    # Batch counts MUST be distinct over `batch_id` — multi-stage records can
    # otherwise inflate every figure shown on this strip.
    if "batch_id" in df_hist.columns:
        h_total = int(df_hist["batch_id"].nunique())
        if "EARLY_WARNING_LABEL" in df_hist.columns:
            h_at_risk = int(
                df_hist.loc[df_hist["EARLY_WARNING_LABEL"] == "AT_RISK",
                            "batch_id"].nunique()
            )
        else:
            h_at_risk = 0
    else:
        h_total = len(df_hist)
        h_at_risk = int((df_hist.get("EARLY_WARNING_LABEL", pd.Series(dtype=str)) == "AT_RISK").sum()) \
                    if "EARLY_WARNING_LABEL" in df_hist.columns else 0

    h_mean_prob = float(pd.to_numeric(
        df_hist.get("FAILURE_PROBABILITY", pd.Series()), errors="coerce"
    ).mean() or 0.0) if "FAILURE_PROBABILITY" in df_hist.columns else 0.0
    h_mean_rec = None
    if "EXPECTED_RECOVERY_INDEX" in df_hist.columns:
        v = pd.to_numeric(df_hist["EXPECTED_RECOVERY_INDEX"], errors="coerce").dropna()
        h_mean_rec = float(v.mean()) if len(v) > 0 else None

    hc1, hc2, hc3, hc4 = st.columns(4)
    with hc1:
        st.markdown(kpi_card("Historical Batches", f"{h_total:,}",
                              sub="Total Mix Salt records", tone="info"),
                    unsafe_allow_html=True)
    with hc2:
        h_risk_pct = h_at_risk / max(h_total, 1) * 100
        st.markdown(kpi_card("Historical AT_RISK", f"{h_at_risk:,}",
                              sub=f"{h_risk_pct:.1f}% of historical batches",
                              tone="warning" if h_at_risk > 0 else "healthy"),
                    unsafe_allow_html=True)
    with hc3:
        st.markdown(kpi_card("Hist. Mean Failure Prob", f"{h_mean_prob:.3f}",
                              sub="Training dataset baseline",
                              tone="warning" if h_mean_prob > 0.4 else "info"),
                    unsafe_allow_html=True)
    with hc4:
        rec_lbl = f"{h_mean_rec:.1f}" if h_mean_rec is not None else "n/a"
        st.markdown(kpi_card("Hist. Mean Recovery Index", rec_lbl,
                              sub="Training baseline average", tone="info"),
                    unsafe_allow_html=True)

    _divider()

    # ── Historical AT_RISK trend over time ───────────────────────────────────
    if "normalized_date" in df_hist.columns and "FAILURE_PROBABILITY" in df_hist.columns:
        st.markdown("#### Historical Failure Probability Trend")
        st.caption("30-day rolling mean of upstream Mix Salt failure probability across all historical batches.")
        d_hist_sorted = df_hist.dropna(subset=["normalized_date", "FAILURE_PROBABILITY"]).copy()
        d_hist_sorted = d_hist_sorted.sort_values("normalized_date")
        d_hist_sorted["FAILURE_PROBABILITY"] = pd.to_numeric(
            d_hist_sorted["FAILURE_PROBABILITY"], errors="coerce")
        roll = d_hist_sorted.set_index("normalized_date")["FAILURE_PROBABILITY"] \
                             .rolling("30D", min_periods=3).mean()

        fig_trend = go.Figure()
        fig_trend.add_trace(go.Scatter(
            x=d_hist_sorted["normalized_date"],
            y=d_hist_sorted["FAILURE_PROBABILITY"],
            mode="markers",
            name="Daily probability",
            marker=dict(size=4, color=MUTED, opacity=0.4),
            hovertemplate="Date: %{x}<br>Prob: %{y:.3f}<extra></extra>",
        ))
        fig_trend.add_trace(go.Scatter(
            x=roll.index, y=roll.values,
            mode="lines", name="30-day rolling mean",
            line=dict(color=ACCENT, width=2.5),
        ))
        fig_trend.add_hline(y=0.5, line_dash="dash",
                             line_color=COLORS["CRITICAL"],
                             annotation_text="AT_RISK threshold",
                             annotation_font_color=COLORS["CRITICAL"])
        fig_trend.update_layout(
            paper_bgcolor=BG, plot_bgcolor=CARD,
            font=dict(color=TEXT), height=340,
            xaxis=dict(gridcolor=GRID, title="Date"),
            yaxis=dict(gridcolor=GRID, title="Failure Probability", range=[0, 1]),
            legend=dict(bgcolor="rgba(0,0,0,0)"),
            margin=dict(l=50, r=30, t=30, b=40),
        )
        st.plotly_chart(fig_trend, use_container_width=True, config={"displayModeBar": False})

    _divider()

    # ── Seasonal AT_RISK distribution ────────────────────────────────────────
    if "season" in df_hist.columns and "EARLY_WARNING_LABEL" in df_hist.columns:
        st.markdown("#### Seasonal Risk Distribution")
        season_order = ["Summer", "Monsoon", "Winter"]
        seas_agg = []
        for s in season_order:
            sub = df_hist[df_hist["season"] == s]
            if sub.empty:
                continue
            if "batch_id" in sub.columns:
                total_s = int(sub["batch_id"].nunique())
                at_risk_s = int(
                    sub.loc[sub["EARLY_WARNING_LABEL"] == "AT_RISK", "batch_id"].nunique()
                )
            else:
                total_s = len(sub)
                at_risk_s = int((sub["EARLY_WARNING_LABEL"] == "AT_RISK").sum())
            seas_agg.append({
                "Season": s,
                "Total": total_s,
                "AT_RISK": at_risk_s,
                "Rate (%)": round(at_risk_s / max(total_s, 1) * 100, 1),
            })

        if seas_agg:
            df_seas = pd.DataFrame(seas_agg)
            season_colors = {"Summer": "#f97316", "Monsoon": "#38bdf8", "Winter": "#818cf8"}
            fig_seas = go.Figure()
            for _, sr in df_seas.iterrows():
                fig_seas.add_trace(go.Bar(
                    x=[sr["Season"]],
                    y=[sr["Rate (%)"]],
                    name=sr["Season"],
                    marker_color=season_colors.get(sr["Season"], ACCENT),
                    text=[f"{sr['Rate (%)']}%<br>n={sr['AT_RISK']}/{sr['Total']}"],
                    textposition="auto",
                    hovertemplate=f"Season: {sr['Season']}<br>AT_RISK Rate: {sr['Rate (%)']}%<br>Batches: {sr['AT_RISK']}/{sr['Total']}<extra></extra>",
                ))
            fig_seas.update_layout(
                paper_bgcolor=BG, plot_bgcolor=CARD,
                font=dict(color=TEXT), height=300,
                xaxis=dict(gridcolor=GRID, title="Season"),
                yaxis=dict(gridcolor=GRID, title="AT_RISK Rate (%)", range=[0, 100]),
                showlegend=False,
                margin=dict(l=50, r=30, t=20, b=40),
            )
            st.plotly_chart(fig_seas, use_container_width=True, config={"displayModeBar": False})

    _divider()

    # ── Historical chemistry safe ranges (reference table) ───────────────────
    # Operator-friendly: a single "Safe Range" string per chemical (low – high)
    # so anyone can read it at a glance, regardless of statistical literacy.
    st.markdown("#### Healthy Range for Each Chemical")
    st.caption(
        "These are the values typically seen in good production batches. "
        "If a new batch falls inside this range, the chemistry looks normal."
    )

    chem_ref_cols = [c for c in
                     ["mg_percent", "nacl_percent", "insoluble_percent",
                      "sulphate_percent", "k_percent", "ca_percent",
                      "moisture_percent", "instability_index"]
                     if c in df_hist.columns]
    if chem_ref_cols:
        def _fmt_range(col: str, low: float, high: float) -> str:
            if col.endswith("_percent"):
                return f"{low:.2f}% – {high:.2f}%"
            return f"{low:.2f} – {high:.2f}"

        ref_rows = []
        for c in chem_ref_cols:
            s = pd.to_numeric(df_hist[c], errors="coerce").dropna()
            if len(s) < 5:
                continue
            low  = float(s.quantile(0.05))
            high = float(s.quantile(0.95))
            ref_rows.append({
                "Chemical": c.replace("_percent", " (%)").replace("_", " ").title(),
                "Healthy Range": _fmt_range(c, low, high),
            })
        if ref_rows:
            st.dataframe(
                pd.DataFrame(ref_rows),
                use_container_width=True,
                hide_index=True,
            )

    _divider()

    # ── Historical snapshot table (last 20 rows) ─────────────────────────────
    with st.expander("Historical Early-Warning Snapshot (last 20 records)", expanded=False):
        disp_cols = [c for c in
                     ["batch_id", "normalized_date", "EARLY_WARNING_LABEL",
                      "RISK_LEVEL", "FAILURE_PROBABILITY", "EXPECTED_RECOVERY_INDEX"]
                     if c in df_hist.columns]
        st.dataframe(df_hist[disp_cols].tail(20) if disp_cols else df_hist.tail(20),
                     use_container_width=True, hide_index=True)


# ═════════════════════════════════════════════════════════════════════════════
# ██ SECTION B — LIVE AI PREDICTION
# ═════════════════════════════════════════════════════════════════════════════
_section_header(
    "🚦", "Live AI Prediction",
    "Upload a Mix Salt Excel file to run the CatBoost early-warning engine instantly. "
    "Results are completely separate from historical analytics above."
)

# ── Inline Upload Widget ─────────────────────────────────────────────────────
with st.expander(
    "📤 Upload Mix Salt File for Live Prediction"
    + (" — ✓ results loaded" if live_data_available else " — no predictions yet"),
    expanded=not live_data_available,
):
    if upload_fn and upload_ts:
        ts_fmt = upload_ts[:19].replace("T", " ")
        st.success(f"✓ **{upload_fn}** scored at {ts_fmt}")

    ew_uploader = st.file_uploader(
        "Upload Mix Salt Excel / CSV",
        type=["xlsx", "xls", "csv"],
        key="ew_inline_uploader",
        help="Drop a Mix Salt workbook — inference runs instantly and updates all panels below.",
        label_visibility="collapsed",
    )

    if ew_uploader is not None:
        _file_id = f"{ew_uploader.name}_{ew_uploader.size}"
        _already = (
            st.session_state.get("ew_processed_file_id") == _file_id
            and live_from_session
        )
        if not _already:
            with st.spinner("Running live CatBoost inference…"):
                try:
                    # Save to temp file
                    _suffix = Path(ew_uploader.name).suffix.lower()
                    _up_path = TMP_UPLOAD_DIR / f"ew_upload_{int(time.time())}{_suffix}"
                    with open(_up_path, "wb") as _fh:
                        _fh.write(ew_uploader.getbuffer())

                    # Run the live inference pipeline (handles EW routing)
                    from live_inference_pipeline import run as _run_pipeline, MODEL_BUNDLE as _MB
                    _result = _run_pipeline(
                        input_file=_up_path,
                        model_bundle=_MB,
                        output_dir=INFERENCE_DIR,
                    )

                    _pb   = _result.get("per_batch_df")
                    _shap  = _result.get("shap_vals")
                    _fc    = _result.get("feature_cols", [])
                    _sum   = _result.get("early_warning_summary")
                    _mode  = _result.get("mode", "UNKNOWN")
                    _status = _result.get("status", "")
                    _ew_status = _result.get("early_warning_status", "")

                    if _pb is not None and not _pb.empty:
                        st.session_state["live_predictions"]      = _pb
                        st.session_state["live_ew_summary"]       = _sum
                        st.session_state["live_shap_vals"]        = _shap
                        st.session_state["live_feat_cols"]        = _fc
                        st.session_state["live_upload_timestamp"] = datetime.datetime.now().isoformat()
                        st.session_state["live_upload_filename"]  = ew_uploader.name
                        st.session_state["ew_processed_file_id"]  = _file_id
                        # If the pipeline also wrote a fresh dashboard CSV,
                        # invalidate the global cache so other pages refresh.
                        invalidate_global_state()
                        df_pred = _pb
                        live_data_available = True
                        live_from_session = True
                        upload_fn = ew_uploader.name
                        n_new = len(_pb)
                        n_risk = int((_pb.get("EARLY_WARNING_LABEL", pd.Series()) == "AT_RISK").sum())
                        st.success(
                            f"✓ **{n_new} Mix Salt batches scored** · "
                            f"AT_RISK: **{n_risk}** · "
                            f"Mode: `{_mode}`. Scroll down for results."
                        )
                        st.rerun()
                    elif _mode == "FCO_DOWNSTREAM":
                        st.warning(
                            "**No Mix Salt rows found in this file.** "
                            "The file was processed as a downstream FCO/Granules file — "
                            "Early Warning predictions require **Mix Salt stage rows**. "
                            "\n\n"
                            "👉 Upload a Mix Salt workbook (with `process_stage = Mix Salt` rows). "
                            "Check the **Upload & Analyze** page for FCO quality risk results from this file."
                        )
                    elif _mode == "FCO + EARLY_WARNING" and _ew_status != "success":
                        st.warning(
                            f"**FCO file processed, but Mix Salt early-warning sub-run failed** "
                            f"(status: `{_ew_status}`). "
                            "The FCO risk analysis ran successfully — check the Risk Monitor page."
                        )
                    elif _status == "aborted":
                        st.error(
                            f"**Pipeline aborted:** {_result.get('reason', 'unknown reason')}. "
                            "Ensure the file has valid QC rows."
                        )
                    elif _ew_status == "model_missing":
                        st.error(
                            "**Early-Warning model bundle not found.** "
                            "Run `python train_early_warning.py` in the project root to train the model first."
                        )
                    else:
                        st.warning(
                            "Pipeline completed but returned no Mix Salt predictions. "
                            f"Mode: `{_mode}` · EW status: `{_ew_status}`. "
                            "Check that your file contains rows with process stage = **Mix Salt**."
                        )
                except Exception as _exc:
                    st.error(f"Inference failed: {_exc}")

# ── No predictions yet ───────────────────────────────────────────────────────
if not live_data_available:
    st.info(
        "**No live predictions yet.** Upload a Mix Salt file using the panel above — "
        "or use the **Upload & Analyze** page in the sidebar."
    )
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# LIVE DATA: ensure date column is parsed
# ─────────────────────────────────────────────────────────────────────────────
df_pred = df_pred.copy()
if "normalized_date" in df_pred.columns:
    df_pred["normalized_date"] = pd.to_datetime(
        df_pred["normalized_date"], errors="coerce")

# Source badge
_src_label = (
    f"📡 Live — from **{upload_fn}**"
    if live_from_session
    else "💾 From disk (last pipeline run)"
)
st.markdown(
    f"<div style='background:{CARD}; border:1px solid {GRID}; border-radius:8px; "
    f"padding:8px 16px; margin-bottom:16px; font-size:0.88rem; color:{MUTED};'>"
    f"{_src_label}</div>",
    unsafe_allow_html=True,
)

# ── Live KPI Cards ───────────────────────────────────────────────────────────
# Batch-distinct counts — same reasoning as Section A above.
if "batch_id" in df_pred.columns:
    n_total   = int(df_pred["batch_id"].nunique())
    if "EARLY_WARNING_LABEL" in df_pred.columns:
        n_at_risk = int(
            df_pred.loc[df_pred["EARLY_WARNING_LABEL"] == "AT_RISK",
                        "batch_id"].nunique()
        )
    else:
        n_at_risk = 0
else:
    n_total   = len(df_pred)
    n_at_risk = int((df_pred["EARLY_WARNING_LABEL"] == "AT_RISK").sum()) \
                if "EARLY_WARNING_LABEL" in df_pred.columns else 0

mean_prob = float(pd.to_numeric(df_pred.get("FAILURE_PROBABILITY", pd.Series()),
                                errors="coerce").mean() or 0.0)
mean_rec  = None
if "EXPECTED_RECOVERY_INDEX" in df_pred.columns:
    rv = pd.to_numeric(df_pred["EXPECTED_RECOVERY_INDEX"], errors="coerce").dropna()
    mean_rec = float(rv.mean()) if len(rv) > 0 else None

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(kpi_card("Uploaded Batches", f"{n_total:,}",
                          sub="Scored in this upload", tone="info"),
                unsafe_allow_html=True)
with c2:
    st.markdown(kpi_card("AT_RISK Batches", f"{n_at_risk}",
                          sub=f"{n_at_risk/max(n_total,1)*100:.1f}% of uploaded",
                          tone="critical" if n_at_risk > 0 else "healthy"),
                unsafe_allow_html=True)
with c3:
    st.markdown(kpi_card("Mean Failure Probability", f"{mean_prob:.3f}",
                          sub="Across uploaded batches",
                          tone="warning" if mean_prob > 0.4 else "info"),
                unsafe_allow_html=True)
with c4:
    rec_lbl = f"{mean_rec:.1f}" if mean_rec is not None else "n/a"
    st.markdown(kpi_card("Predicted Recovery Index", rec_lbl,
                          sub="Mean model prediction", tone="info"),
                unsafe_allow_html=True)

_divider()

# ── Batch Selector ───────────────────────────────────────────────────────────
df_pred["__label__"] = (
    df_pred.get("batch_id", pd.Series("BATCH", index=df_pred.index)).fillna("UNKNOWN").astype(str)
    + "  ·  "
    + (df_pred["normalized_date"].dt.strftime("%Y-%m-%d").fillna("date n/a")
       if "normalized_date" in df_pred.columns
       else pd.Series("n/a", index=df_pred.index))
    + "  ·  "
    + df_pred.get("EARLY_WARNING_LABEL", pd.Series("UNKNOWN", index=df_pred.index)).astype(str)
)
# Sort by failure probability (highest risk first) so first entry is most urgent
if "FAILURE_PROBABILITY" in df_pred.columns:
    df_pred_sorted = df_pred.sort_values("FAILURE_PROBABILITY", ascending=False).reset_index(drop=True)
else:
    df_pred_sorted = df_pred.reset_index(drop=True)

sel_label = st.selectbox(
    "Select a batch to inspect (sorted by risk — highest first)",
    options=df_pred_sorted["__label__"].tolist(),
    index=0,
)
sel = df_pred_sorted[df_pred_sorted["__label__"] == sel_label].iloc[0]

# ── Selected Batch Card ───────────────────────────────────────────────────────
risk_lvl   = str(sel.get("RISK_LEVEL", "UNKNOWN"))
risk_color = COLORS.get(risk_lvl, COLORS["UNKNOWN"])
conf       = float(sel.get("CONFIDENCE_PCT", 0) or 0)
prob       = float(sel.get("FAILURE_PROBABILITY", 0) or 0)
rec_pred   = sel.get("EXPECTED_RECOVERY_INDEX")
batch_id   = sel.get("batch_id", "n/a")
batch_date = sel.get("normalized_date")
date_lbl   = (pd.Timestamp(batch_date).strftime("%Y-%m-%d")
              if pd.notna(batch_date) else "n/a")

st.markdown(f"""
<div class="kpi-card" style="padding: 22px; {RISK_BAND_CSS.get(risk_lvl, '')}">
    <div style="display:flex; justify-content:space-between; align-items:center;">
      <div>
        <div style="font-size:0.82rem; color:{MUTED}; text-transform:uppercase;
                     letter-spacing:0.08em;">EARLY WARNING PREDICTION</div>
        <div style="font-size:1.55rem; font-weight:700; margin-top:2px;">
          Batch <span style="color:{ACCENT}">{batch_id}</span>
          <span style="color:{MUTED}; font-size:0.95rem; margin-left:8px;">{date_lbl}</span>
        </div>
      </div>
      <div style="text-align:right;">
        <div style="font-size:0.82rem; color:{MUTED};">Operational Risk</div>
        <div style="font-size:1.4rem; font-weight:700; color:{risk_color};">{risk_lvl}</div>
      </div>
    </div>
    <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:14px; margin-top:20px;">
      <div>
        <div style="font-size:0.75rem; color:{MUTED}; text-transform:uppercase;">Predicted Risk</div>
        <div style="font-size:1.2rem; font-weight:700;">{sel.get("EARLY_WARNING_LABEL", "—")}</div>
      </div>
      <div>
        <div style="font-size:0.75rem; color:{MUTED}; text-transform:uppercase;">Failure Probability</div>
        <div style="font-size:1.2rem; font-weight:700;">{prob:.3f}</div>
      </div>
      <div>
        <div style="font-size:0.75rem; color:{MUTED}; text-transform:uppercase;">Confidence</div>
        <div style="font-size:1.2rem; font-weight:700;">{conf:.1f}%</div>
      </div>
      <div>
        <div style="font-size:0.75rem; color:{MUTED}; text-transform:uppercase;">Expected Recovery</div>
        <div style="font-size:1.2rem; font-weight:700;">
          {("%.1f" % rec_pred) if pd.notna(rec_pred) else "n/a"}
        </div>
      </div>
    </div>
</div>
""", unsafe_allow_html=True)

_divider()

# ── Risk Gauge ───────────────────────────────────────────────────────────────
gc1, gc2 = st.columns([1, 1])
with gc1:
    st.markdown("#### Risk Gauge")
    gauge_value = prob * 100
    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=gauge_value,
        number={"suffix": "%", "font": {"color": TEXT, "size": 36}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1,
                     "tickcolor": MUTED, "tickfont": {"color": MUTED}},
            "bar":  {"color": risk_color, "thickness": 0.28},
            "bgcolor": CARD,
            "borderwidth": 1, "bordercolor": GRID,
            "steps": [
                {"range": [0,  25], "color": "rgba(34,197,94,0.18)"},
                {"range": [25, 50], "color": "rgba(250,204,21,0.18)"},
                {"range": [50, 75], "color": "rgba(251,146,60,0.20)"},
                {"range": [75,100], "color": "rgba(239,68,68,0.25)"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 3},
                "thickness": 0.78,
                "value": gauge_value,
            },
        },
        title={"text": f"Failure Probability — {risk_lvl}",
               "font": {"color": TEXT, "size": 14}},
    ))
    gauge.update_layout(
        paper_bgcolor=BG, font={"color": TEXT},
        height=320, margin=dict(l=30, r=30, t=70, b=20))
    st.plotly_chart(gauge, use_container_width=True,
                    config={"displayModeBar": False})

with gc2:
    # ── All-batch risk distribution mini-chart ───────────────────────────────
    st.markdown("#### Uploaded Batch Risk Distribution")
    if "RISK_LEVEL" in df_pred.columns:
        dist = df_pred["RISK_LEVEL"].value_counts()
        lvl_order = ["CRITICAL", "HIGH", "MODERATE", "SAFE", "UNKNOWN"]
        dist = dist.reindex([l for l in lvl_order if l in dist.index])
        fig_dist = go.Figure(go.Bar(
            x=dist.index,
            y=dist.values,
            marker_color=[COLORS.get(l, MUTED) for l in dist.index],
            text=[f"{v}" for v in dist.values],
            textposition="auto",
            hovertemplate="Risk: %{x}<br>Count: %{y}<extra></extra>",
        ))
        fig_dist.update_layout(
            paper_bgcolor=BG, plot_bgcolor=CARD,
            font=dict(color=TEXT), height=300,
            xaxis=dict(gridcolor=GRID, title="Risk Level"),
            yaxis=dict(gridcolor=GRID, title="Batches"),
            margin=dict(l=40, r=20, t=20, b=40),
        )
        st.plotly_chart(fig_dist, use_container_width=True,
                        config={"displayModeBar": False})
    else:
        # Fallback: AT_RISK vs PASS
        if "EARLY_WARNING_LABEL" in df_pred.columns:
            lbl_dist = df_pred["EARLY_WARNING_LABEL"].value_counts()
            fig_lbl = go.Figure(go.Bar(
                x=lbl_dist.index, y=lbl_dist.values,
                marker_color=[COLORS["CRITICAL"] if l == "AT_RISK" else COLORS["SAFE"]
                               for l in lbl_dist.index],
                text=lbl_dist.values, textposition="auto",
            ))
            fig_lbl.update_layout(
                paper_bgcolor=BG, plot_bgcolor=CARD,
                font=dict(color=TEXT), height=300,
                xaxis=dict(gridcolor=GRID), yaxis=dict(gridcolor=GRID),
                margin=dict(l=40, r=20, t=20, b=40),
            )
            st.plotly_chart(fig_lbl, use_container_width=True,
                            config={"displayModeBar": False})

_divider()

# ── Operator Recommendations ─────────────────────────────────────────────────
st.markdown("#### Operator Recommendations")
recs_raw = str(sel.get("RECOMMENDATIONS", ""))
recs = [r.strip() for r in recs_raw.split(" | ") if r.strip()]
if not recs:
    recs = ["No corrective actions required — chemistry within safe limits."]

rec_html = "".join(f"<li>{r}</li>" for r in recs)
icon = "⚠️" if n_at_risk > 0 else "✅"
st.markdown(f"""
<div class="kpi-card" style="padding:18px; {RISK_BAND_CSS.get(risk_lvl, '')}">
  <div style="font-size:0.8rem; color:{MUTED}; text-transform:uppercase;
               letter-spacing:0.08em; margin-bottom:10px;">{icon} Recommended Actions — Batch {batch_id}</div>
  <ul style="margin:0 0 0 18px; padding:0; color:{TEXT}; line-height:1.65;">
      {rec_html}
  </ul>
</div>
""", unsafe_allow_html=True)

_divider()

# ── All Uploaded Batches Table ────────────────────────────────────────────────
st.markdown("#### All Uploaded Batches — Prediction Table")
display_cols = [c for c in
                 ["batch_id", "normalized_date", "EARLY_WARNING_LABEL", "RISK_LEVEL",
                  "FAILURE_PROBABILITY", "CONFIDENCE_PCT",
                  "EXPECTED_RECOVERY_INDEX", "RECOMMENDATIONS"]
                 if c in df_pred.columns]
table_df = df_pred_sorted[display_cols].copy() if display_cols else df_pred_sorted.copy()
if "normalized_date" in table_df.columns:
    table_df["normalized_date"] = pd.to_datetime(
        table_df["normalized_date"], errors="coerce").dt.strftime("%Y-%m-%d")
# Colour-code the RISK_LEVEL / EARLY_WARNING_LABEL column via a style note
st.dataframe(table_df, use_container_width=True, hide_index=True)

_divider()

# ── Model Details ─────────────────────────────────────────────────────────────
with st.expander("Model performance & feature importance", expanded=False):
    if not df_met.empty:
        st.markdown("**Test-set metrics (training validation)**")
        st.dataframe(df_met, use_container_width=True, hide_index=True)
    if not df_imp.empty:
        st.markdown("**Top global feature importance (Classifier)**")
        top_imp = df_imp.head(20).copy()
        bar = go.Figure(go.Bar(
            x=top_imp["importance"][::-1],
            y=top_imp["feature"][::-1],
            orientation="h",
            marker=dict(color=ACCENT),
        ))
        bar.update_layout(
            paper_bgcolor=BG, plot_bgcolor=CARD,
            font=dict(color=TEXT),
            xaxis=dict(gridcolor=GRID, title="Importance"),
            yaxis=dict(gridcolor=GRID),
            height=440, margin=dict(l=150, r=20, t=20, b=40),
        )
        st.plotly_chart(bar, use_container_width=True,
                        config={"displayModeBar": False})

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
st.caption(
    "Model: EarlyWarning_Classifier_v1 (CatBoost · upstream-only) · "
    "Section A uses historical training baseline only · "
    "Section B uses live uploaded predictions only · "
    "Historical and live datasets are never merged."
)
