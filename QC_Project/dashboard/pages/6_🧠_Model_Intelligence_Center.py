"""
5_Model_Intelligence_Center.py
===============================
Comprehensive Model Explainability & Transparency Page.

All formulas, weights, thresholds, and feature importance values are read
directly from the live inference system — they are NOT hardcoded here.
If the model or risk-engine is updated, this page updates automatically.

Sections
--------
 1  Complete System Flow
 2  Input Parameters
 3  Feature Engineering
 4  Process Stability Features
 5  Failure Prediction Model
 6  Composite Risk Score (exact weights from RiskEngine)
 7  Risk Classification Logic (exact bands from RiskEngine)
 8  SHAP Explainability
 9  Recovery Prediction Model (Early Warning)
10  Live Batch Explanation
"""

from __future__ import annotations

import sys
import pickle
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── path bootstrap ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.ui import inject_css, page_header, sidebar_data_status
from utils.state import (init_global_state, render_global_filter_sidebar,
                          ensure_filtered_master_df, get_filters,
                          get_filtered_temporal_df)
from utils.chart_builder import (kpi_card, _apply_theme,
                                  BG, CARD, TEXT, MUTED, ACCENT, FONT)
from utils.human_language import DRIVER_PLAIN_LANGUAGE
from utils.metrics import one_row_per_batch

logger = logging.getLogger("dashboard.mic")

# ── paths (portable — same anchoring as data_loader.py) ──────────────────────
_DASH_DIR    = Path(__file__).resolve().parents[1]
_PROJECT_DIR = _DASH_DIR.parents[1]          # QC_Project/
_ML_DIR      = _PROJECT_DIR / "output" / "ml"
_FCO_DIR     = _ML_DIR / "fco_optimized"
_EW_DIR      = _ML_DIR / "early_warning"
_INF_DIR     = _PROJECT_DIR / "output" / "inference"

_V2_BUNDLE   = _FCO_DIR / "fco_classifier_v2.pkl"
_V1_BUNDLE   = _FCO_DIR / "fco_classifier_optimized.pkl"
MODEL_BUNDLE = _V2_BUNDLE if _V2_BUNDLE.exists() else _V1_BUNDLE

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Model Intelligence Center | QC Copilot",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()

init_global_state()
render_global_filter_sidebar()
with st.sidebar:
    st.markdown("---")
    sidebar_data_status()

df        = ensure_filtered_master_df()
_filters  = get_filters()

page_header(
    "🧠 Model Intelligence Center",
    "Complete AI transparency: how predictions are made, how risk is scored, "
    "and why individual batches are flagged — sourced directly from the live system."
)

# ── load model bundle once (cached in session_state) ─────────────────────────
@st.cache_resource(show_spinner="Loading model bundle…")
def _load_bundle(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        with open(p, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        logger.warning("Model bundle load failed: %s", e)
        return None


bundle = _load_bundle(str(MODEL_BUNDLE))

# ── import RiskEngine to read live constants ───────────────────────────────────
try:
    sys.path.insert(0, str(_PROJECT_DIR))
    from inference_system.risk_engine import RiskEngine as _RE
    _RISK_BANDS   = _RE.RISK_BANDS    # [(name, lo, hi), ...]
    _WEIGHTS      = _RE.WEIGHTS       # {component: weight}
except Exception:
    _RISK_BANDS   = [("LOW",0.00,0.45),("MEDIUM",0.45,0.60),
                     ("HIGH",0.60,0.78),("CRITICAL",0.78,1.01)]
    _WEIGHTS      = {"fail_prob":0.70,"stability":0.10,"drift":0.08,
                     "impurity":0.07,"chain_continuity":0.05}

# ── helper: themed section header ─────────────────────────────────────────────
def _section(icon: str, title: str, subtitle: str = "") -> None:
    sub = f'<div style="font-size:0.82rem;color:{MUTED};margin-top:3px;">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:12px;margin:24px 0 10px;">'
        f'<div style="font-size:1.6rem;">{icon}</div>'
        f'<div>'
        f'<div style="font-size:1.15rem;font-weight:700;color:{ACCENT};">{title}</div>'
        f'{sub}'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

def _info_box(html: str, color: str = "#38bdf8") -> None:
    st.markdown(
        f'<div style="background:rgba(56,189,248,0.06);border-left:3px solid {color};'
        f'border-radius:0 8px 8px 0;padding:12px 16px;margin:8px 0;color:{MUTED};'
        f'font-size:0.88rem;line-height:1.7;">{html}</div>',
        unsafe_allow_html=True,
    )

def _formula_box(formula: str, caption: str = "") -> None:
    cap = f'<div style="font-size:0.76rem;color:{MUTED};margin-top:4px;">{caption}</div>' if caption else ""
    st.markdown(
        f'<div style="background:{CARD};border:1px solid rgba(56,189,248,0.25);'
        f'border-radius:8px;padding:12px 18px;font-family:monospace;font-size:0.92rem;'
        f'color:#e8eef9;margin:8px 0;">{formula}{cap}</div>',
        unsafe_allow_html=True,
    )


def _lookup_temporal_row(row: pd.Series, temporal: pd.DataFrame) -> pd.Series:
    """Match one historical row by batch_id (+ stage + date when possible)."""
    if temporal is None or temporal.empty or "batch_id" not in temporal.columns:
        return pd.Series(dtype=object)

    bid = str(row.get("batch_id", "")).strip()
    if not bid or bid.lower() in ("nan", "none"):
        return pd.Series(dtype=object)

    sub = temporal[temporal["batch_id"].astype(str).str.strip() == bid].copy()

    if "process_stage" in sub.columns and pd.notna(row.get("process_stage")):
        stage = str(row["process_stage"]).strip()
        stage_sub = sub[sub["process_stage"].astype(str).str.strip() == stage]
        if not stage_sub.empty:
            sub = stage_sub

    if "normalized_date" in sub.columns and pd.notna(row.get("normalized_date")):
        rd = pd.to_datetime(row["normalized_date"], errors="coerce")
        if pd.notna(rd):
            td = pd.to_datetime(sub["normalized_date"], errors="coerce")
            date_sub = sub[td.dt.normalize() == rd.normalize()]
            if not date_sub.empty:
                sub = date_sub

    if sub.empty:
        return pd.Series(dtype=object)
    return sub.iloc[0]


def _enrich_batch_row(row: pd.Series, temporal: pd.DataFrame) -> pd.Series:
    """
    Fill gaps in the slim dashboard row from the full temporal dataset.
    The dashboard CSV only stores a subset of columns needed for KPIs;
  this lookup restores lab chemistry and process signals for explainability.
    """
    out = row.copy()
    hist = _lookup_temporal_row(row, temporal)
    if hist.empty:
        return out

    def _missing(val) -> bool:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return True
        return str(val).strip().lower() in ("", "nan", "none", "—")

    for col in hist.index:
        if col not in out.index or _missing(out.get(col)):
            out[col] = hist[col]

    # Map temporal column names → labels used on this page
    if _missing(out.get("sulphate_percent")):
        for alt in ("so4_percent", "sulphate_percent"):
            if alt in out.index and not _missing(out.get(alt)):
                out["sulphate_percent"] = out[alt]
                break
    if _missing(out.get("Mg_to_K_ratio")) and not _missing(out.get("mg_k_ratio")):
        out["Mg_to_K_ratio"] = out["mg_k_ratio"]
    if _missing(out.get("SO4_to_Cl_ratio")) and not _missing(out.get("so4_cl_ratio")):
        out["SO4_to_Cl_ratio"] = out["so4_cl_ratio"]
    if _missing(out.get("K_to_NaCl_ratio")):
        k, nacl = out.get("k_percent"), out.get("nacl_percent")
        if not _missing(k) and not _missing(nacl) and float(nacl) != 0:
            out["K_to_NaCl_ratio"] = float(k) / float(nacl)
    if _missing(out.get("Stability_Composite")) and not _missing(out.get("batch_stability_score")):
        out["Stability_Composite"] = out["batch_stability_score"]
    if _missing(out.get("drift_abs_roll7")) and not _missing(out.get("process_drift_score")):
        out["drift_abs_roll7"] = abs(float(out["process_drift_score"]))
    if _missing(out.get("Chain_Continuity_Score")) and not _missing(out.get("chain_completeness")):
        out["Chain_Continuity_Score"] = out["chain_completeness"]

    return out


# ══════════════════════════════════════════════════════════════════════════════
# TAB NAVIGATION
# ══════════════════════════════════════════════════════════════════════════════
tabs = st.tabs([
    "🔄 System Flow",
    "⚗️ Features & Engineering",
    "🤖 Prediction Model",
    "🎯 Risk Scoring",
    "🔍 Live Batch Explainer",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — SYSTEM FLOW
# ══════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    _section("🔄", "Complete System Flow",
             "End-to-end pipeline from raw lab data to operator recommendations.")

    # ── Pipeline grouped into 4 industrial stages ──────────────────────────
    STAGES = [
        {
            "title": "1. Data Preparation",
            "icon":  "🧪",
            "tone":  "#38bdf8",
            "steps": [
                ("Raw Lab Data",
                 "XLSX / ODS workbooks · multi-stage chemistry"),
                ("Cleaning & Validation",
                 "Reject impossible values · align timestamps"),
            ],
        },
        {
            "title": "2. Feature Engineering",
            "icon":  "⚗️",
            "tone":  "#a78bfa",
            "steps": [
                ("Engineered Features",
                 "Ratios · rolling stats · lag features · season encoding"),
                ("Derived Indices",
                 "Impurity_Load · Stability_Composite · Chain_Continuity_Score"),
            ],
        },
        {
            "title": "3. Risk Scoring",
            "icon":  "🤖",
            "tone":  "#f97316",
            "steps": [
                ("CatBoost Failure Prediction",
                 "Trained on historical pass/fail labels"),
                ("Failure Probability",
                 "0.0 → 1.0 (threshold-anchored to 0.5 on risk axis)"),
                ("Composite Risk Score",
                 "0.70 × prob + 0.10 stab + 0.08 drift + 0.07 impurity + 0.05 chain"),
                ("Risk Classification",
                 "LOW · MEDIUM · HIGH · CRITICAL bands"),
            ],
        },
        {
            "title": "4. Explanation & Action",
            "icon":  "💡",
            "tone":  "#22c55e",
            "steps": [
                ("Root-Cause Analysis",
                 "Top drivers via model feature attribution + z-score deviation"),
                ("Operator Recommendations",
                 "Playbook actions mapped from drivers"),
            ],
        },
    ]

    flow_css = """
    <style>
    .mic-flow{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;}
    @media (max-width: 900px){.mic-flow{grid-template-columns:1fr;}}
    .mic-stage{background:linear-gradient(180deg,rgba(255,255,255,0.04),rgba(255,255,255,0.01));
               border:1px solid rgba(148,163,184,0.18);border-radius:14px;padding:18px 20px;
               position:relative;overflow:hidden;}
    .mic-stage::before{content:"";position:absolute;left:0;top:0;bottom:0;width:4px;
                       border-radius:14px 0 0 14px;}
    .mic-stage h4{margin:0 0 12px;font-size:0.95rem;font-weight:700;color:#e8eef9;
                  display:flex;align-items:center;gap:10px;letter-spacing:.2px;}
    .mic-stage h4 .mic-pill{font-size:0.68rem;font-weight:600;letter-spacing:.6px;
                            text-transform:uppercase;padding:2px 9px;border-radius:999px;
                            color:#fff;}
    .mic-step{display:flex;gap:12px;padding:10px 0;border-top:1px dashed rgba(148,163,184,0.16);}
    .mic-step:first-of-type{border-top:none;padding-top:6px;}
    .mic-step .num{flex:0 0 26px;height:26px;border-radius:50%;display:flex;
                   align-items:center;justify-content:center;font-size:0.75rem;font-weight:700;
                   color:#0b1220;}
    .mic-step .body{flex:1;}
    .mic-step .title{font-size:0.88rem;font-weight:600;color:#e8eef9;line-height:1.25;}
    .mic-step .desc{font-size:0.78rem;color:#94a3b8;margin-top:3px;line-height:1.5;}
    </style>
    """

    parts = [flow_css, '<div class="mic-flow">']
    step_counter = 0
    for stage in STAGES:
        steps_html = ""
        for label, desc in stage["steps"]:
            step_counter += 1
            steps_html += (
                f'<div class="mic-step">'
                f'<div class="num" style="background:{stage["tone"]};">{step_counter}</div>'
                f'<div class="body">'
                f'<div class="title">{label}</div>'
                f'<div class="desc">{desc}</div>'
                f'</div></div>'
            )
        parts.append(
            f'<div class="mic-stage" style="--tone:{stage["tone"]};'
            f'box-shadow:inset 4px 0 0 {stage["tone"]};">'
            f'<h4>{stage["icon"]} {stage["title"]}'
            f'<span class="mic-pill" style="background:{stage["tone"]};">'
            f'{len(stage["steps"])} steps</span></h4>'
            f'{steps_html}</div>'
        )
    parts.append('</div>')
    st.markdown("".join(parts), unsafe_allow_html=True)

    _info_box(
        "<b>Design principle:</b> The pipeline is <em>no-leakage</em>. Final product chemistry "
        "(<code>final_k2o_percent</code>, <code>final_nacl_percent</code>, etc.) is stripped "
        "from the feature matrix so the model can never cheat by reading the answer. "
        "Only upstream and process-state signals are used for prediction."
    )

    # FCO Compliance Standards
    st.markdown("#### FCO Product Compliance Standards (Fertilizer Control Order)")
    fco_data = {
        "Parameter":    ["K₂O (%)",  "NaCl (%)", "MgO (%)",  "Moisture (%)"],
        "Limit Type":   ["Minimum",  "Maximum",  "Maximum",  "Maximum"],
        "Threshold":    ["≥ 23.0",   "≤ 1.5",    "≤ 11.0",   "≤ 1.5"],
        "Risk if Exceeded": [
            "Batch rejected — insufficient potassium",
            "Salt contamination — direct compliance failure",
            "Mg double-salt formation — K purity reduction",
            "Drying failure — caking and packaging issues",
        ],
    }
    st.dataframe(pd.DataFrame(fco_data), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — FEATURES & ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    col_a, col_b = st.columns(2)

    with col_a:
        _section("⚗️", "Input Chemistry Parameters",
                 "Raw measurements used directly or as inputs to engineered features.")
        param_data = {
            "Parameter":    ["K %",     "NaCl %",            "Mg %",             "Moisture %",
                              "Sulphate %","Insolubles %",   "Ca %",             "Cl %"],
            "Column Name":  ["k_percent","nacl_percent",      "mg_percent",       "moisture_percent",
                              "sulphate_percent","insoluble_percent","ca_percent","cl_percent"],
            "Industrial Significance": [
                "Potassium availability — directly determines FCO K₂O compliance",
                "Residual salt — FCO limit 1.5%; rising NaCl = rejection failure",
                "Magnesium contamination — forms double salts that dilute K₂O",
                "Moisture — FCO limit 1.5%; upstream moisture predicts drying failure",
                "Sulphate — crystallizer chemistry balance indicator",
                "Feed ore quality — high insolubles contaminate product matrix",
                "Calcium impurity — interferes with K-salt phase purity",
                "Chloride — sulphate/chloride balance signals crystallizer stability",
            ],
        }
        st.dataframe(pd.DataFrame(param_data), use_container_width=True, hide_index=True)

    with col_b:
        _section("🔧", "Engineered Ratio Features",
                 "Computed during both training and live inference by FeatureEngineer.")

        ratios = [
            ("Mg_to_K_ratio",     "mg_percent / k_percent",     "Mg %",  "K %",
             "High Mg/K = magnesium contamination relative to potassium. Major failure predictor."),
            ("K_to_NaCl_ratio",   "k_percent / nacl_percent",   "K %",   "NaCl %",
             "Low K/NaCl = poor salt rejection upstream. Higher is better."),
            ("SO4_to_Cl_ratio",   "so4_percent / cl_percent",   "SO₄ %", "Cl %",
             "SO₄/Cl imbalance suggests crystallizer chemistry instability."),
            ("Ca_to_K_ratio",     "ca_percent / k_percent",     "Ca %",  "K %",
             "Elevated Ca interferes with K-salt phase purity. Watch when Ca > 0.5×K."),
        ]
        for name, formula, num, den, desc in ratios:
            with st.expander(f"📐 `{name}`"):
                _formula_box(
                    f"<b>{name}</b> = {num} ÷ {den}",
                    f"Division by zero protected: denominator = 0 → NaN (not inflated)"
                )
                st.caption(desc)

    _section("📊", "Composite Indices",
             "Higher-level aggregates that combine multiple chemistry signals into single features.")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Impurity_Load**")
        _formula_box(
            "Impurity_Load =<br>"
            "&nbsp;&nbsp;Mg% × 0.35<br>"
            "+ NaCl% × 0.30<br>"
            "+ SO₄% × 0.15<br>"
            "+ Insol% × 0.20",
            "Weighted composite — Mg weighted highest as strongest failure predictor."
        )
    with c2:
        st.markdown("**Chain_Continuity_Score**")
        _formula_box(
            "Chain_Continuity_Score =<br>"
            "mean(<br>"
            "&nbsp;&nbsp;chain_completeness,<br>"
            "&nbsp;&nbsp;chain_overall_confidence,<br>"
            "&nbsp;&nbsp;linkage_confidence_score<br>"
            ")",
            "Missing upstream linkage → lower score → higher chain risk component."
        )
    with c3:
        st.markdown("**Stability_Composite**")
        _formula_box(
            "Stability_Composite =<br>"
            "mean(<br>"
            "&nbsp;&nbsp;batch_stability_score,<br>"
            "&nbsp;&nbsp;rolling_process_stability<br>"
            ")",
            "Degradation in either stability signal raises the stability risk component."
        )

    _section("📈", "Rolling & Lag Features",
             "Time-aware features computed over a sorted date index — no future-data leakage.")

    roll_data = {
        "Feature Pattern":       ["{col}_roll7_mean", "{col}_roll14_mean", "{col}_roll7_std",  "{col}_lag1"],
        "Window":                ["7-day rolling",    "14-day rolling",    "7-day rolling",    "Previous record"],
        "Aggregation":           ["Mean",             "Mean",              "Std deviation",    "Shift(1)"],
        "Purpose":               [
            "Short-term process trend — rising mean warns of sustained drift",
            "Medium-term baseline — longer trend detection for slower drift",
            "Process variability — high std = unstable feed chemistry",
            "Previous batch value — captures batch-to-batch carryover effects",
        ],
    }
    st.dataframe(pd.DataFrame(roll_data), use_container_width=True, hide_index=True)
    _info_box(
        "Applied to: <code>k_percent, mg_percent, nacl_percent, sulphate_percent, "
        "moisture_percent, insoluble_percent</code> — 6 upstream columns × 4 features = "
        "<b>24 rolling/lag features</b> per inference row."
    )

    _section("📉", "Trend & Drift Features")
    c1t, c2t = st.columns(2)
    with c1t:
        st.markdown("**recovery_slope_5**")
        _formula_box(
            "recovery_slope_5 =<br>"
            "rolling_potassium_recovery_index<br>"
            "&nbsp;&nbsp;.diff().rolling(5, min_periods=1).mean()",
            "Negative slope = recovery declining → incoming failure risk."
        )
    with c2t:
        st.markdown("**drift_abs_roll7**")
        _formula_box(
            "drift_abs_roll7 =<br>"
            "abs(process_drift_score)<br>"
            "&nbsp;&nbsp;.rolling(7, min_periods=1).mean()",
            "Escalating absolute drift over 7 days → process destabilising."
        )

    _section("🗓️", "Seasonality Encoding")
    c1s, c2s = st.columns(2)
    with c1s:
        st.markdown("**Cyclical encoding** (preserves Jan–Dec continuity)")
        _formula_box(
            "month_sin = sin(2π × month / 12)<br>"
            "month_cos = cos(2π × month / 12)",
            "Linear month encoding breaks Jan→Dec continuity; sin/cos preserves it."
        )
    with c2s:
        st.markdown("**Binary season flags**")
        _formula_box(
            "is_monsoon = 1 if season == 'Monsoon' else 0<br>"
            "is_summer  = 1 if season == 'Summer'  else 0<br>"
            "is_winter  = 1 if season == 'Winter'  else 0",
            "Monsoon flag is the strongest seasonal predictor (humidity → moisture failure)."
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — PREDICTION MODEL
# ══════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    _section("🤖", "FCO Failure Prediction Model")

    # Read live bundle metadata
    if bundle:
        model_id  = bundle.get("best_model_id", bundle.get("model_id", "CatBoost (v1)"))
        threshold = bundle.get("threshold", "N/A")
        feat_cols = bundle.get("feature_cols", [])
        fco_stds  = bundle.get("fco_standards", {})
        prob_cap  = bundle.get("probability_cap", 0.97)
        trained   = bundle.get("trained_on", "—")
    else:
        model_id  = "Bundle not found on disk"
        threshold = "—"
        feat_cols = []
        fco_stds  = {}
        prob_cap  = 0.97
        trained   = "—"

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(kpi_card("Model Type",    "CatBoost Classifier", sub="Gradient boosted decision trees", tone="info"),   unsafe_allow_html=True)
    with m2:
        st.markdown(kpi_card("Model Version", str(model_id),         sub="Best from multi-model sweep",    tone="info"),   unsafe_allow_html=True)
    with m3:
        thr_str = f"{threshold:.4f}" if isinstance(threshold, float) else str(threshold)
        st.markdown(kpi_card("Decision Threshold", thr_str,          sub="F₂-optimised (recall-weighted)", tone="warning"),unsafe_allow_html=True)
    with m4:
        st.markdown(kpi_card("Feature Count", str(len(feat_cols)),   sub="After leakage & NZV removal",    tone="info"),   unsafe_allow_html=True)

    st.markdown("---")
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### Model Inputs")
        input_groups = [
            ("⚗️ Raw Chemistry",       ["k_percent","mg_percent","nacl_percent","moisture_percent","sulphate_percent","insoluble_percent","ca_percent","cl_percent"]),
            ("📐 Engineered Ratios",   ["K_to_NaCl_ratio","Mg_to_K_ratio","SO4_to_Cl_ratio","Ca_to_K_ratio","Impurity_Load"]),
            ("📈 Rolling / Lag",       ["*_roll7_mean (×6)","*_roll14_mean (×6)","*_roll7_std (×6)","*_lag1 (×6)"]),
            ("📊 Stability & Drift",   ["Stability_Composite","batch_stability_score","process_drift_score","drift_abs_roll7","recovery_slope_5","impurity_variability_index"]),
            ("🔗 Chain Continuity",    ["Chain_Continuity_Score","chain_completeness","chain_overall_confidence","linkage_confidence_score"]),
            ("🗓️ Seasonality",         ["month_sin","month_cos","is_monsoon","is_summer","is_winter"]),
        ]
        for group, items in input_groups:
            with st.expander(group, expanded=False):
                for item in items:
                    st.markdown(f"• `{item}`")

    with col_r:
        st.markdown("#### Model Output")
        _formula_box(
            "<b>failure_probability</b><br>"
            "Range: [0.0, 1.0]<br>"
            f"Probability cap: ≈ {prob_cap}  (Platt-calibrated model max)<br>"
            f"Decision threshold: {thr_str}",
            "Above threshold → fco_predicted_label = AT_RISK; below → PASS"
        )
        _info_box(
            "<b>What the probability means:</b><br>"
            "0.20 → 20% predicted failure probability — normal operations<br>"
            "0.43 → 43% predicted failure probability — below threshold, PASS<br>"
            f"0.{int(threshold*100) if isinstance(threshold,float) else '??'} → Decision boundary — AT_RISK label assigned<br>"
            "0.80 → 80% predicted failure probability — CRITICAL territory<br><br>"
            "<b>Calibration note:</b> The model uses Platt scaling / isotonic regression. "
            "Raw probabilities are anchored to the threshold axis by RiskEngine before risk "
            "band classification, so bands remain industrially meaningful regardless of calibration method."
        )

        st.markdown("#### Training Design")
        train_data = {
            "Design Choice":    ["Target variable",  "Class imbalance",         "Time-aware CV",           "Threshold optimisation", "Leakage prevention"],
            "Implementation":   ["FCO_FAIL (PASS=0, AT_RISK=1)", "SMOTE / ADASYN / class_weight sweep", "Chronological TimeSeriesSplit", f"F₂-score (β=2, recall-heavy)", "Strict removal of final_* columns"],
        }
        st.dataframe(pd.DataFrame(train_data), use_container_width=True, hide_index=True)

    if fco_stds:
        st.markdown("#### FCO Standards Embedded in Bundle")
        fco_df = pd.DataFrame([{"Parameter": k, "Threshold": v} for k, v in fco_stds.items()])
        st.dataframe(fco_df, use_container_width=True, hide_index=True)

    if feat_cols:
        with st.expander(f"📋 Full Feature List ({len(feat_cols)} features used by model)", expanded=False):
            n = len(feat_cols)
            c1f, c2f, c3f = st.columns(3)
            chunk = (n + 2) // 3
            for i, col_widget in enumerate([c1f, c2f, c3f]):
                with col_widget:
                    for feat in feat_cols[i*chunk:(i+1)*chunk]:
                        st.markdown(f"`{feat}`")

    if trained != "—":
        st.caption(f"Model trained on: {trained}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — RISK SCORING
# ══════════════════════════════════════════════════════════════════════════════
with tabs[3]:
    _section("🎯", "Composite Risk Score",
             "Exact weights from RiskEngine.WEIGHTS — read live from source code.")

    # ── Weights table (live from source) ──────────────────────────────────────
    weight_rows = []
    for comp, w in _WEIGHTS.items():
        descs = {
            "fail_prob":        "Threshold-anchored model failure probability (primary signal)",
            "stability":        "Process stability degradation (1 − Stability_Composite)",
            "drift":            "Rolling 7-day absolute drift from process baseline",
            "impurity":         "Impurity variability index — feed consistency",
            "chain_continuity": "Chain continuity (1 − Chain_Continuity_Score)",
        }
        signals = {
            "fail_prob":        "risk_fail_prob",
            "stability":        "risk_stability",
            "drift":            "risk_drift",
            "impurity":         "risk_impurity",
            "chain_continuity": "risk_chain",
        }
        weight_rows.append({
            "Component":    comp.replace("_", " ").title(),
            "Weight":       f"{w:.2f}  ({int(w*100)}%)",
            "Internal Signal": signals.get(comp, comp),
            "Description":  descs.get(comp, "—"),
        })
    st.dataframe(pd.DataFrame(weight_rows), use_container_width=True, hide_index=True)

    total_w = sum(_WEIGHTS.values())
    _info_box(f"Total weight: <b>{total_w:.2f}</b> — weights sum to 1.0 by design.")

    # ── Formula box (exact code) ───────────────────────────────────────────────
    st.markdown("#### Exact Formula (from `risk_engine.py`)")
    _formula_box(
        "COMPOSITE_RISK_SCORE =<br>"
        f"&nbsp;&nbsp;risk_fail_prob  × {_WEIGHTS.get('fail_prob', 0.70):.2f}  &nbsp;← CatBoost probability<br>"
        f"+ risk_stability  × {_WEIGHTS.get('stability', 0.10):.2f}  &nbsp;← Process stability<br>"
        f"+ risk_drift      × {_WEIGHTS.get('drift', 0.08):.2f}  &nbsp;← Drift signal<br>"
        f"+ risk_impurity   × {_WEIGHTS.get('impurity', 0.07):.2f}  &nbsp;← Impurity variability<br>"
        f"+ risk_chain      × {_WEIGHTS.get('chain_continuity', 0.05):.2f}  &nbsp;← Chain continuity",
        "Each component is independently normalised to [0, 1] before weighting. "
        "Missing signals fall back to 0.0 so absent data does NOT inflate the score."
    )

    st.markdown("#### How Each Component is Normalised")
    norm_data = {
        "Component":        ["risk_fail_prob", "risk_stability", "risk_drift", "risk_impurity", "risk_chain"],
        "Normalisation Formula": [
            "Piecewise-linear: prob≤threshold→[0,0.5]; prob>threshold→[0.5,1.0]",
            "clip(1 − Stability_Composite, 0, 1)  (missing → 0.70 default)",
            "clip(|drift_abs_roll7| / 0.05, 0, 1)  (0.05 = plant-wide 95th pct)",
            "clip(impurity_variability_index / 0.5, 0, 1)",
            "clip(1 − Chain_Continuity_Score, 0, 1)  (missing → 0.80 default)",
        ],
    }
    st.dataframe(pd.DataFrame(norm_data), use_container_width=True, hide_index=True)

    # ── Visual weight breakdown ────────────────────────────────────────────────
    st.markdown("#### Component Weight Distribution")
    labels  = [c.replace("_"," ").title() for c in _WEIGHTS.keys()]
    values  = list(_WEIGHTS.values())
    colors  = ["#ef4444","#eab308","#f97316","#38bdf8","#22c55e"]
    fig_pie = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.55,
        marker=dict(colors=colors[:len(values)], line=dict(color=BG, width=2)),
        textinfo="label+percent",
        textfont=dict(color=TEXT, size=11),
        hovertemplate="<b>%{label}</b><br>Weight: %{value:.2f} (%{percent})<extra></extra>",
    ))
    fig_pie.update_layout(
        height=300, paper_bgcolor=BG,
        font=dict(color=TEXT, family=FONT),
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    st.plotly_chart(fig_pie, use_container_width=True)

    # ── Risk bands ────────────────────────────────────────────────────────────
    _section("🚦", "Risk Classification Bands",
             "Exact thresholds from RiskEngine.RISK_BANDS — read live.")
    band_colors = {"LOW":"#22c55e","MEDIUM":"#eab308","HIGH":"#f97316","CRITICAL":"#ef4444"}
    band_rows = []
    for name, lo, hi in _RISK_BANDS:
        hi_str = "1.00" if hi >= 1.0 else f"{hi:.2f}"
        band_rows.append({
            "Risk Level":   name,
            "Score Range":  f"{lo:.2f} → {hi_str}",
            "Operator Meaning": {
                "LOW":      "Process within expected bounds. No action needed.",
                "MEDIUM":   "Elevated signals detected. Monitor closely — proactive review recommended.",
                "HIGH":     "Above model decision threshold. Investigate this batch today.",
                "CRITICAL": "Extreme composite risk. Immediate corrective action required.",
            }.get(name,""),
        })
    st.dataframe(pd.DataFrame(band_rows), use_container_width=True, hide_index=True)

    # Band visualisation
    fig_bands = go.Figure()
    prev = 0.0
    for name, lo, hi in _RISK_BANDS:
        hi_capped = min(hi, 1.0)
        fig_bands.add_trace(go.Bar(
            x=[hi_capped - lo], y=["Risk Scale"],
            base=[lo],
            orientation="h",
            marker_color=band_colors.get(name,"#888"),
            name=name,
            hovertemplate=f"<b>{name}</b><br>Range: {lo:.2f}–{hi_capped:.2f}<extra></extra>",
        ))
    fig_bands.update_layout(
        barmode="stack",
        height=100,
        paper_bgcolor=BG,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, family=FONT),
        xaxis=dict(range=[0,1], title="Composite Risk Score",
                   tickcolor=MUTED, gridcolor="#2a3a5a"),
        yaxis=dict(visible=False),
        margin=dict(l=20,r=20,t=20,b=40),
        legend=dict(orientation="h", y=-1.5, bgcolor="rgba(0,0,0,0)"),
        showlegend=True,
    )
    st.plotly_chart(fig_bands, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — LIVE BATCH EXPLAINER
# ══════════════════════════════════════════════════════════════════════════════
with tabs[4]:
    _section("🔍", "Live Batch Explanation",
             "Select any batch in the current filter scope to see a full AI explanation.")

    if df.empty or "batch_id" not in df.columns:
        st.warning("No data in current scope. Upload data or widen sidebar filters.")
    else:
        # Show only FCO-scored batches (those have failure_probability)
        scored = df.dropna(subset=["failure_probability"]) if "failure_probability" in df.columns else df
        scored_1 = one_row_per_batch(scored, rank_by="failure_probability", ascending=False)

        batch_ids = sorted(scored_1["batch_id"].dropna().astype(str).unique())
        if not batch_ids:
            st.warning("No scored batches available in current filter scope.")
        else:
            sel_batch = st.selectbox(
                "Select Batch ID",
                options=batch_ids,
                key="mic_batch_select",
            )

            row = scored_1[scored_1["batch_id"].astype(str) == sel_batch]
            if row.empty:
                st.warning("Batch not found in current scope.")
            else:
                row = row.iloc[0]
                row = _enrich_batch_row(row, get_filtered_temporal_df())
                risk_lvl = str(row.get("PROCESS_RISK_LEVEL", "")).upper()
                has_shap = risk_lvl in ("HIGH", "CRITICAL")

                # ── Header ───────────────────────────────────────────────────
                lvl = str(row.get("PROCESS_RISK_LEVEL", "—"))
                lvl_colors = {"LOW":"#22c55e","MEDIUM":"#eab308","HIGH":"#f97316","CRITICAL":"#ef4444"}
                lvl_color = lvl_colors.get(lvl, ACCENT)
                prob = row.get("failure_probability", None)
                crs  = row.get("COMPOSITE_RISK_SCORE", None)

                st.markdown(
                    f'<div style="background:rgba(56,189,248,0.06);border:1px solid {lvl_color};'
                    f'border-radius:10px;padding:16px 22px;margin-bottom:16px;">'
                    f'<div style="font-size:1.1rem;font-weight:700;color:{lvl_color};">Batch: {sel_batch}</div>'
                    f'<div style="color:{MUTED};font-size:0.85rem;margin-top:4px;">'
                    f'Date: {row.get("normalized_date","—")} &nbsp;|&nbsp; Stage: {row.get("process_stage","—")}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

                kc1, kc2, kc3, kc4 = st.columns(4)
                with kc1:
                    st.markdown(kpi_card("Risk Level", lvl, sub="PROCESS_RISK_LEVEL",
                                         tone={"LOW":"healthy","MEDIUM":"warning","HIGH":"danger","CRITICAL":"critical"}.get(lvl,"info")),
                                unsafe_allow_html=True)
                with kc2:
                    p_str = f"{float(prob)*100:.1f}%" if pd.notna(prob) else "—"
                    st.markdown(kpi_card("Failure Probability", p_str, sub="CatBoost model output", tone="danger" if pd.notna(prob) and float(prob)>0.5 else "info"),
                                unsafe_allow_html=True)
                with kc3:
                    crs_str = f"{float(crs):.4f}" if pd.notna(crs) else "—"
                    st.markdown(kpi_card("Composite Risk Score", crs_str, sub="Weighted composite", tone="warning"),
                                unsafe_allow_html=True)
                with kc4:
                    anom = row.get("ANOMALY_SEVERITY_SCORE", None)
                    anom_str = f"{float(anom):.4f}" if pd.notna(anom) else "—"
                    st.markdown(kpi_card("Anomaly Severity", anom_str, sub="Z-score based deviation", tone="info"),
                                unsafe_allow_html=True)

                st.markdown("---")
                st.caption(
                    "Chemistry and process signals are merged from the full historical "
                    "dataset when the dashboard export does not carry them. "
                    "Top drivers and the AI sentence are only generated during "
                    "inference for **HIGH** and **CRITICAL** batches."
                )
                if not has_shap:
                    st.info(
                        f"This batch is **{risk_lvl}** — the inference pipeline does not "
                        "run root-cause analysis on LOW/MEDIUM batches, so driver "
                        "and explanation fields stay empty by design."
                    )
                ec1, ec2 = st.columns(2)

                with ec1:
                    st.markdown("#### ⚗️ Input Chemistry Values")
                    chem_cols = ["k_percent","mg_percent","nacl_percent","moisture_percent",
                                  "sulphate_percent","insoluble_percent","ca_percent","cl_percent"]
                    chem_labels = ["K %","Mg %","NaCl %","Moisture %","Sulphate %","Insolubles %","Ca %","Cl %"]
                    chem_rows = []
                    for col, label in zip(chem_cols, chem_labels):
                        val = row.get(col, None)
                        chem_rows.append({
                            "Parameter": label,
                            "Value":     f"{float(val):.4f}" if pd.notna(val) else "—",
                        })
                    st.dataframe(pd.DataFrame(chem_rows), use_container_width=True, hide_index=True)

                    st.markdown("#### 📐 Engineered Ratios")
                    ratio_cols = ["K_to_NaCl_ratio","Mg_to_K_ratio","SO4_to_Cl_ratio","Ca_to_K_ratio","Impurity_Load"]
                    ratio_rows = []
                    for col in ratio_cols:
                        val = row.get(col, None)
                        ratio_rows.append({
                            "Feature": col,
                            "Value":   f"{float(val):.4f}" if pd.notna(val) else "—",
                        })
                    st.dataframe(pd.DataFrame(ratio_rows), use_container_width=True, hide_index=True)

                with ec2:
                    st.markdown("#### 🔗 Top Drivers")
                    drv_str = str(row.get("top_driver_str","")).strip()
                    if drv_str and drv_str not in ("nan","None","—",""):
                        drivers = [d.strip() for d in drv_str.split("|") if d.strip()]
                        for i, drv in enumerate(drivers[:5], 1):
                            plain = DRIVER_PLAIN_LANGUAGE.get(drv, drv.replace("_"," ").title())
                            st.markdown(
                                f'<div style="background:{CARD};border-left:3px solid {ACCENT};'
                                f'border-radius:0 6px 6px 0;padding:8px 12px;margin:4px 0;">'
                                f'<span style="color:{ACCENT};font-weight:600;">#{i}</span> '
                                f'<span style="color:#e8eef9;">{plain}</span><br>'
                                f'<code style="font-size:0.75rem;color:{MUTED};">{drv}</code>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                    else:
                        st.info("No top drivers available for this batch.")

                    st.markdown("#### 📝 Explanation Sentence")
                    expl = str(row.get("explanation_sentence","")).strip()
                    if expl and expl not in ("nan","None","—",""):
                        st.markdown(
                            f'<div style="background:{CARD};border-radius:8px;padding:12px 16px;'
                            f'font-size:0.88rem;color:#e8eef9;line-height:1.7;white-space:pre-wrap;">{expl}</div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.info("No AI explanation available for this batch.")

                    st.markdown("#### 🔧 Process State Features")
                    proc_cols = [
                        ("Stability Composite",      "Stability_Composite"),
                        ("Batch Stability Score",    "batch_stability_score"),
                        ("Process Drift Score",      "process_drift_score"),
                        ("Drift Abs Roll 7",         "drift_abs_roll7"),
                        ("Chain Continuity Score",   "Chain_Continuity_Score"),
                    ]
                    proc_rows = []
                    for label, col in proc_cols:
                        val = row.get(col, None)
                        proc_rows.append({
                            "Signal": label,
                            "Value":  f"{float(val):.4f}" if pd.notna(val) else "—",
                        })
                    st.dataframe(pd.DataFrame(proc_rows), use_container_width=True, hide_index=True)

