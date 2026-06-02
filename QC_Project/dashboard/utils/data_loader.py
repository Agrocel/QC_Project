"""
data_loader.py
==============
Cached data loaders for the Industrial AI Dashboard. All loaders use
Streamlit cache for fast re-render.
"""

from pathlib import Path
import json
import logging

import pandas as pd
import streamlit as st

logger = logging.getLogger("dashboard.data_loader")


# Project paths — anchored to QC_Project/output
PROJECT_ROOT   = Path(__file__).resolve().parents[3]
INFERENCE_DIR  = PROJECT_ROOT / "QC_Project" / "output" / "inference"
ANALYTICS_DIR  = PROJECT_ROOT / "QC_Project" / "output" / "analytics"
ADV_EDA_DIR    = PROJECT_ROOT / "QC_Project" / "output" / "advanced_eda"
ML_DIR         = PROJECT_ROOT / "QC_Project" / "output" / "ml"
FCO_DIR        = ML_DIR / "fco_optimized"


# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dashboard inference dataset...")
def load_dashboard_data() -> pd.DataFrame:
    """Primary inference dataset with risk + predictions + recommendations."""
    import numpy as np
    p = INFERENCE_DIR / "dashboard_inference_dataset.csv"
    df = pd.DataFrame()
    
    use_fallback = True
    if p.exists() and p.stat().st_size > 0:
        try:
            df = pd.read_csv(p)
            if not df.empty:
                use_fallback = False
        except Exception:
            pass
            
    if use_fallback:
        fallback_path = ML_DIR / "dashboard_dataset.csv"
        if fallback_path.exists():
            try:
                df = pd.read_csv(fallback_path)
                # Map historical columns to the formats expected by the dashboard
                if "predicted_fco_fail_prob" in df.columns and "failure_probability" not in df.columns:
                    df["failure_probability"] = df["predicted_fco_fail_prob"]
                if "failure_probability" in df.columns:
                    df["failure_probability"] = df["failure_probability"].fillna(0.0)
                else:
                    df["failure_probability"] = 0.0
                    
                if "fco_predicted_label" not in df.columns:
                    df["fco_predicted_label"] = np.where(df["failure_probability"] >= 0.5, "AT_RISK", "PASS")
                    
                if "fco_pass_flag" not in df.columns:
                    df["fco_pass_flag"] = np.where(df["fco_predicted_label"] == "PASS", 1, 0)
                    
                if "PROCESS_RISK_LEVEL" in df.columns:
                    df["PROCESS_RISK_LEVEL"] = df["PROCESS_RISK_LEVEL"].fillna("LOW")
                else:
                    df["PROCESS_RISK_LEVEL"] = np.where(df["failure_probability"] >= 0.7, "CRITICAL",
                                                        np.where(df["failure_probability"] >= 0.5, "HIGH",
                                                        np.where(df["failure_probability"] >= 0.3, "MEDIUM", "LOW")))
                                                        
                if "COMPOSITE_RISK_SCORE" not in df.columns:
                    df["COMPOSITE_RISK_SCORE"] = df["failure_probability"] * 100
                else:
                    df["COMPOSITE_RISK_SCORE"] = df["COMPOSITE_RISK_SCORE"].fillna(df["failure_probability"] * 100)
                    
                if "top_driver_str" not in df.columns:
                    df["top_driver_str"] = "N/A"
                if "explanation_sentence" not in df.columns:
                    df["explanation_sentence"] = "No historical root cause data available."
            except Exception:
                df = pd.DataFrame()

    # Augment with upstream Mix Salt rows from the historical analytics
    # dataset. Mix Salt is the raw input to the SOP/FCO process and the
    # FCO classifier cannot score it (no FCO target), so it is absent
    # from `dashboard_inference_dataset.csv`. We surface it here as a
    # filterable stage so operators can analyse upstream chemistry side-
    # by-side with downstream risk batches. Mix Salt rows carry no
    # PROCESS_RISK_LEVEL / fco_pass_flag and are therefore neutral to
    # risk-distribution and pass-rate KPIs (those stage-restrict their
    # math).
    if not df.empty:
        try:
            df = _augment_with_mix_salt(df)
        except Exception as e:
            logger.warning("Mix Salt augmentation skipped: %s", e)

    from .master_schema import normalize_master_dataframe
    return normalize_master_dataframe(df)


def _augment_with_mix_salt(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Append upstream Mix Salt rows from the historical temporal CSV.

    The appended rows expose only chemistry + identifiers — risk and
    prediction columns are left as NaN. ``master_schema`` keeps those
    NaN values for upstream rows so the risk-distribution donut and the
    pass-rate KPI are not artificially inflated.
    """
    p = ANALYTICS_DIR / "temporal_process_dataset.csv"
    if not p.exists():
        return scored_df

    cols_needed = [
        "batch_id", "sample_id", "normalized_date", "year", "season",
        "process_stage", "process_type",
        "k_percent", "mg_percent", "nacl_percent", "moisture_percent",
        "ca_percent", "cl_percent", "so4_percent", "sulphate_percent",
        "Impurity_Load",
    ]
    try:
        hist = pd.read_csv(p, low_memory=False, usecols=lambda c: c in cols_needed)
    except Exception:
        hist = pd.read_csv(p, low_memory=False)
        keep = [c for c in cols_needed if c in hist.columns]
        hist = hist[keep]

    if "process_stage" not in hist.columns:
        return scored_df
    mix = hist[hist["process_stage"].astype(str).str.lower() == "mix salt"].copy()
    if mix.empty:
        return scored_df

    if "process_type" not in mix.columns:
        mix["process_type"] = "Upstream Input"
    else:
        mix["process_type"] = mix["process_type"].fillna("Upstream Input")

    # Ensure schema parity with the scored frame so the concat is clean.
    for col in scored_df.columns:
        if col not in mix.columns:
            mix[col] = pd.NA
    mix = mix[scored_df.columns]

    return pd.concat([scored_df, mix], ignore_index=True)


@st.cache_data(show_spinner=False)
def load_runtime_stats() -> dict:
    """Pipeline runtime statistics."""
    p = INFERENCE_DIR / "runtime_stats.json"
    if not p.exists():
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_rootcause_data() -> tuple:
    """Driver-frequency and per-batch-driver tables from rootcause_summary.xlsx."""
    p = INFERENCE_DIR / "rootcause_summary.xlsx"
    if not p.exists():
        return pd.DataFrame(), pd.DataFrame()
    try:
        freq    = pd.read_excel(p, sheet_name="Driver Frequency")
    except Exception:
        freq    = pd.DataFrame()
    try:
        detail  = pd.read_excel(p, sheet_name="Per-Batch Drivers")
        if "Date" in detail.columns:
            detail["Date"] = pd.to_datetime(detail["Date"], errors="coerce")
    except Exception:
        detail  = pd.DataFrame()
    return freq, detail


@st.cache_data(show_spinner=False)
def load_recommendations() -> str:
    """Plain text recommendations summary (legacy)."""
    p = INFERENCE_DIR / "recommendations_summary.txt"
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_stability_data() -> tuple:
    """Stability stats — returns empty if minimal-output mode is active."""
    p = INFERENCE_DIR / "process_stability_summary.xlsx"
    if not p.exists():
        return pd.DataFrame(), pd.DataFrame()
    try:
        stats   = pd.read_excel(p, sheet_name="Stability Stats")
    except Exception:
        stats   = pd.DataFrame()
    try:
        by_risk = pd.read_excel(p, sheet_name="By Risk Level")
    except Exception:
        by_risk = pd.DataFrame()
    return stats, by_risk


@st.cache_data(show_spinner=False)
def load_validation_summary() -> dict:
    """Load the runtime validation summary JSON written by ReportingEngine."""
    import json as _json
    p = INFERENCE_DIR / "validation_summary.json"
    if not p.exists():
        return {}
    try:
        return _json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_data(show_spinner=False)
def load_executive_summary() -> str:
    """Executive summary text."""
    p = INFERENCE_DIR / "executive_summary.txt"
    if not p.exists():
        return ""
    return p.read_text(encoding="utf-8")


@st.cache_data(show_spinner=False)
def load_rainfall_daily() -> pd.DataFrame:
    """
    Daily rainfall environmental dataset used by the Weather/Rainfall
    Impact widgets. Cached so every page rerender does not hit disk.

    This is *environmental* data (a meteorological feed), not a
    derivative of the master inference DataFrame, so it is loaded as
    a separate cached frame rather than passed through ``filter_dataframe``.
    Any chart that consumes it must merge on ``date_only`` against the
    already-filtered master frame, so the rainfall context is implicitly
    restricted to the dates surviving the active sidebar filter.
    """
    p = INFERENCE_DIR / "master_rainfall_daily.csv"
    if not p.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(p)
    except Exception:
        return pd.DataFrame()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


@st.cache_data(show_spinner="Loading historical temporal dataset...")
def load_temporal_dataset() -> pd.DataFrame:
    """
    Underlying temporal-process dataset (with recovery, drift, stability cols).
    Used for Recovery Analytics + Anomaly Monitor pages where deeper
    columns are needed.

    Future-dated rows are stripped here for the same reason
    `load_dashboard_data()` strips them — a future timestamp is always a
    data-entry mistake and otherwise inflates trend tails.
    """
    p = ANALYTICS_DIR / "temporal_process_dataset.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, low_memory=False)
    if "normalized_date" in df.columns:
        df["normalized_date"] = pd.to_datetime(
            df["normalized_date"], errors="coerce", dayfirst=True, format="mixed",
        )
        future_cutoff = pd.Timestamp.now().normalize()
        future_mask = df["normalized_date"] > future_cutoff
        n_future = int(future_mask.sum())
        if n_future > 0:
            logger.warning(
                "[load_temporal_dataset] Dropping %d/%d rows with future-dated "
                "`normalized_date` (> %s).",
                n_future, len(df), future_cutoff.date(),
            )
            df = df.loc[~future_mask].reset_index(drop=True)
        df["year"] = df["normalized_date"].dt.year
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
    return df


EW_DIR = ML_DIR / "early_warning"


@st.cache_data(show_spinner=False)
def load_early_warning_history() -> pd.DataFrame:
    """Historical EW training baseline — filtered by pages via global filters."""
    p = EW_DIR / "early_warning_dashboard_dataset.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, low_memory=False)
    if "normalized_date" in df.columns:
        df["normalized_date"] = pd.to_datetime(
            df["normalized_date"], errors="coerce", dayfirst=True, format="mixed",
        )
    return df


@st.cache_data(show_spinner=False)
def load_early_warning_predictions() -> pd.DataFrame:
    """Disk-cached EW predictions (fallback when session upload absent)."""
    p = INFERENCE_DIR / "early_warning_predictions.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    if "normalized_date" in df.columns:
        df["normalized_date"] = pd.to_datetime(
            df["normalized_date"], errors="coerce", dayfirst=True, format="mixed",
        )
    return df


@st.cache_data(show_spinner=False)
def load_early_warning_feature_importance() -> pd.DataFrame:
    p = EW_DIR / "upstream_feature_importance.xlsx"
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_excel(p, sheet_name="Classifier")
    except Exception:
        return pd.DataFrame()


@st.cache_data(show_spinner=False)
def load_early_warning_metrics() -> pd.DataFrame:
    p = EW_DIR / "upstream_model_metrics.xlsx"
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_excel(p)
    except Exception:
        return pd.DataFrame()


# Convenience: data freshness indicator
def data_freshness() -> dict:
    """Return last-modified times of key inference outputs."""
    import datetime as _dt
    out = {}
    files = [
        ("dashboard_inference_dataset.csv", INFERENCE_DIR / "dashboard_inference_dataset.csv"),
        ("runtime_stats.json",             INFERENCE_DIR / "runtime_stats.json"),
        ("executive_summary.txt",          INFERENCE_DIR / "executive_summary.txt"),
    ]
    for name, p in files:
        if p.exists():
            out[name] = _dt.datetime.fromtimestamp(p.stat().st_mtime).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
        else:
            out[name] = "missing"
    return out
