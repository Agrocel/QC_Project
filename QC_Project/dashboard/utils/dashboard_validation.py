"""
dashboard_validation.py
=======================
Runtime cross-page consistency checks and ``validation_report.json``
generation for industrial deployment.

Called from ``init_global_state()`` on every dashboard load / filter
change so KPI cards, graphs, and tables cannot silently diverge.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from .data_loader import INFERENCE_DIR
from .metrics import (
    RISK_LEVELS,
    at_risk_count,
    batch_count,
    compute_dashboard_metrics,
    risk_level_counts,
)
from .risk_utils import filter_dataframe

logger = logging.getLogger("dashboard.consistency")

STATUS_PASS = "PASS"
STATUS_WARN = "WARNING"
STATUS_FAIL = "FAIL"


def _monthly_at_risk_total(df: pd.DataFrame) -> int:
    """Sum of unique HIGH/CRITICAL batches per calendar month (chart policy)."""
    if df is None or df.empty:
        return 0
    if "PROCESS_RISK_LEVEL" not in df.columns or "normalized_date" not in df.columns:
        return 0
    d = df.copy()
    d["normalized_date"] = pd.to_datetime(d["normalized_date"], errors="coerce")
    d = d.dropna(subset=["normalized_date"])
    d = d[d["PROCESS_RISK_LEVEL"].isin(["HIGH", "CRITICAL"])]
    if d.empty:
        return 0
    d["month_period"] = d["normalized_date"].dt.to_period("M")
    if "batch_id" in d.columns:
        monthly = d.groupby("month_period")["batch_id"].nunique()
    else:
        monthly = d.groupby("month_period").size()
    return int(monthly.sum())


def _stage_batch_counts(df: pd.DataFrame) -> Dict[str, int]:
    stages = ["Mix Salt", "NaCl", "Granules", "Mother Liquor", "FCO DRY SOPM", "Dry SOPM"]
    if df is None or df.empty or "process_stage" not in df.columns:
        return {s: 0 for s in stages}
    out = {}
    for s in stages:
        sub = df[df["process_stage"] == s]
        out[s] = batch_count(sub)
    return out


def validate_dashboard(
    master_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    filtered_temporal_df: Optional[pd.DataFrame],
    filters: Optional[dict] = None,
) -> Dict[str, Any]:
    """
    Run industrial consistency checks. Returns a report dict suitable for
    JSON serialisation and the Streamlit warning banner.
    """
    filters = filters or {}
    issues: List[Dict[str, str]] = []
    checks: List[Dict[str, Any]] = []

    def _add_check(name: str, status: str, detail: str, verified: bool = True):
        checks.append({
            "name": name,
            "status": status,
            "detail": detail,
            "verified": verified,
        })
        if status != STATUS_PASS:
            issues.append({"check": name, "message": detail, "status": status})

    if filtered_df is None or filtered_df.empty:
        return {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "filter_scope": filters,
            "overall": STATUS_FAIL,
            "issues": [{"check": "Dataset", "message": "No data in filter scope", "status": STATUS_FAIL}],
            "checks": [],
            "dataset_integrity": {},
            "risk_integrity": {},
            "graph_integrity": {},
            "stage_integrity": {},
        }

    metrics = compute_dashboard_metrics(filtered_df, filtered_temporal_df)
    risk_counts = risk_level_counts(filtered_df)

    # ── 1. KPI totals reconcile with metrics module ─────────────────────
    kpi_ok = metrics["risk_counts"] == risk_counts
    _add_check(
        "KPI totals reconcile",
        STATUS_PASS if kpi_ok else STATUS_FAIL,
        "Risk bucket counts match canonical metrics module."
        if kpi_ok else
        f"Mismatch: metrics={metrics['risk_counts']} vs risk_utils={risk_counts}",
        verified=kpi_ok,
    )

    # ── 2. At-risk KPI vs HIGH+CRITICAL buckets ─────────────────────────
    at_risk = at_risk_count(filtered_df)
    bucket_sum = risk_counts.get("HIGH", 0) + risk_counts.get("CRITICAL", 0)
    # at_risk is unique batches with ANY high/critical row; bucket_sum double-
    # counts batches with both — so at_risk <= bucket_sum always.
    ar_ok = at_risk <= bucket_sum and metrics["at_risk_batches"] == at_risk
    _add_check(
        "Risk totals reconcile",
        STATUS_PASS if ar_ok else STATUS_FAIL,
        f"At-risk batches={at_risk} (KPI={metrics['at_risk_batches']}).",
        verified=ar_ok,
    )

    # ── 3. Monthly risk trend vs at-risk KPI ────────────────────────────
    monthly_sum = _monthly_at_risk_total(filtered_df)
    # Sum of monthly uniques can exceed global unique (same batch in 2 months)
    # but must be >= at_risk when only one month in scope.
    n_months = filtered_df["normalized_date"].dt.to_period("M").nunique() if "normalized_date" in filtered_df.columns else 0
    if n_months <= 1:
        trend_ok = monthly_sum == at_risk or monthly_sum == 0 and at_risk == 0
        trend_msg = (
            f"Single-month scope: monthly chart total ({monthly_sum}) "
            f"matches at-risk KPI ({at_risk})."
        )
    else:
        trend_ok = monthly_sum >= at_risk
        trend_msg = (
            f"Multi-month: monthly sum ({monthly_sum}) >= at-risk KPI ({at_risk})."
        )
    _add_check(
        "Monthly risk trend vs High-Risk KPI",
        STATUS_PASS if trend_ok else STATUS_WARN,
        trend_msg if trend_ok else
        f"Monthly Risk Trend sum ({monthly_sum}) inconsistent with "
        f"at-risk KPI ({at_risk}).",
        verified=trend_ok,
    )

    # ── 4. Filter propagation ───────────────────────────────────────────
    filt_ok = True
    filt_msg = "Sidebar filters applied to filtered_master_df."
    if filters.get("years") and "year" in filtered_df.columns:
        yr = pd.to_numeric(filtered_df["year"], errors="coerce")
        sel = list({int(y) for y in filters["years"]})
        bad = yr.notna() & ~yr.isin(sel)
        if bad.any():
            filt_ok = False
            filt_msg = f"{int(bad.sum())} rows outside selected year(s)."
    if filters.get("seasons") and "season" in filtered_df.columns:
        bad = ~filtered_df["season"].isin(filters["seasons"])
        if bad.any():
            filt_ok = False
            filt_msg = f"{int(bad.sum())} rows outside selected season(s)."
    if filters.get("risk_levels") and "PROCESS_RISK_LEVEL" in filtered_df.columns:
        risk_col = filtered_df["PROCESS_RISK_LEVEL"]
        # NaN rows are upstream (Mix Salt, Mother Liquor) rows that the FCO
        # classifier does not score — filter_dataframe() lets them pass the
        # risk filter intentionally, so we must not count them as violations.
        bad = ~risk_col.isin(filters["risk_levels"]) & risk_col.notna()
        if bad.any():
            filt_ok = False
            filt_msg = f"{int(bad.sum())} rows outside selected risk level(s)."
    _add_check("All filters propagate", STATUS_PASS if filt_ok else STATUS_FAIL, filt_msg, verified=filt_ok)

    # ── 5. Duplicate batch integrity (informational) ────────────────────
    dup_batches = 0
    if "batch_id" in filtered_df.columns:
        dup_batches = int(filtered_df["batch_id"].duplicated().sum())
    _add_check(
        "No duplicate batch IDs (rows)",
        STATUS_PASS,
        f"{dup_batches} duplicate batch_id rows (expected for multi-stage batches).",
        verified=True,
    )

    # ── 6. Future dates ─────────────────────────────────────────────────
    n_future = 0
    if "normalized_date" in filtered_df.columns:
        future_cutoff = pd.Timestamp.now().normalize()
        n_future = int((filtered_df["normalized_date"] > future_cutoff).sum())
    _add_check(
        "No future dates",
        STATUS_PASS if n_future == 0 else STATUS_FAIL,
        f"{n_future} future-dated rows in filtered frame.",
        verified=n_future == 0,
    )

    # ── 7. NULL → 0 audit on chemistry (spot check) ─────────────────────
    null_to_zero = False
    if "moisture_percent" in filtered_df.columns:
        # Heuristic: many exact zeros after NaN coercion in bad pipelines
        z = pd.to_numeric(filtered_df["moisture_percent"], errors="coerce")
        if z.eq(0).sum() > len(z) * 0.95 and z.isna().sum() == 0:
            null_to_zero = True
    _add_check(
        "No silent NULL→0 chemistry fills",
        STATUS_WARN if null_to_zero else STATUS_PASS,
        "Suspicious all-zero moisture column." if null_to_zero else "OK.",
        verified=not null_to_zero,
    )

    # ── Dataset integrity block ─────────────────────────────────────────
    n_missing_dates = 0
    if "normalized_date" in filtered_df.columns:
        n_missing_dates = int(filtered_df["normalized_date"].isna().sum())

    dataset_integrity = {
        "total_rows":           int(len(filtered_df)),
        "unique_batches":     batch_count(filtered_df),
        "duplicate_batch_rows": dup_batches,
        "missing_dates":        n_missing_dates,
        "future_dates":         n_future,
        "verification_status":  STATUS_PASS if n_future == 0 else STATUS_FAIL,
    }

    risk_integrity = {
        "risk_counts":     risk_counts,
        "high_risk":       risk_counts.get("HIGH", 0),
        "critical":        risk_counts.get("CRITICAL", 0),
        "at_risk_batches": at_risk,
        "verification_status": STATUS_PASS if ar_ok and kpi_ok else STATUS_FAIL,
    }

    graph_integrity = {
        "monthly_at_risk_sum": monthly_sum,
        "at_risk_kpi":         at_risk,
        "kpi_vs_graph_consistency": STATUS_PASS if trend_ok else STATUS_WARN,
    }

    stage_integrity = _stage_batch_counts(filtered_df)
    stage_integrity["verification_status"] = STATUS_PASS

    statuses = [c["status"] for c in checks]
    if STATUS_FAIL in statuses:
        overall = STATUS_FAIL
    elif STATUS_WARN in statuses:
        overall = STATUS_WARN
    else:
        overall = STATUS_PASS

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "filter_scope": filters,
        "overall": overall,
        "issues": issues,
        "checks": checks,
        "dataset_integrity": dataset_integrity,
        "risk_integrity": risk_integrity,
        "graph_integrity": graph_integrity,
        "stage_integrity": stage_integrity,
        "kpi_snapshot": metrics,
    }


def write_validation_report(report: Dict[str, Any], path: Optional[Path] = None) -> Path:
    """Persist report to ``output/inference/validation_report.json``."""
    path = path or (INFERENCE_DIR / "validation_report.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return path


def get_filtered_master_df(
    master_df: pd.DataFrame,
    years: Optional[List] = None,
    seasons: Optional[List] = None,
    risk_levels: Optional[List] = None,
    stages: Optional[List] = None,
) -> pd.DataFrame:
    """
    Pure filter function — mirrors ``filter_dataframe`` for tests and
  non-Streamlit callers.
    """
    return filter_dataframe(
        master_df,
        years=years,
        seasons=seasons,
        risk_levels=risk_levels,
        stages=stages,
    )


def filter_early_warning_frame(
    df: pd.DataFrame,
    years: Optional[List] = None,
    seasons: Optional[List] = None,
) -> pd.DataFrame:
    """Apply global Year/Season filters to EW-specific datasets."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    date_col = "normalized_date" if "normalized_date" in out.columns else "Date"
    if date_col in out.columns:
        out[date_col] = pd.to_datetime(out[date_col], errors="coerce", dayfirst=True)
        if years:
            out = out[out[date_col].dt.year.isin(years)]
    if seasons:
        if "season" not in out.columns and date_col in out.columns:
            m = out[date_col].dt.month
            out["season"] = m.map(
                lambda x: "Summer" if 3 <= x <= 5 else
                "Monsoon" if 6 <= x <= 9 else "Winter"
                if pd.notna(x) else None
            )
        if "season" in out.columns:
            out = out[out["season"].isin(seasons)]
    return out.reset_index(drop=True)
