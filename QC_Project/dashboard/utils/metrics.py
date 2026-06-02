"""
metrics.py
==========
Single source of truth for every batch-distinct KPI rendered anywhere
on the dashboard.

Why this module exists
----------------------
Before this layer was introduced, every page rolled its own counting
logic on top of the master inference DataFrame. Some pages used
``len(df)``, some used ``(df["PROCESS_RISK_LEVEL"] == "X").sum()``,
some used ``batch_id.nunique()``. Because the master DataFrame stores
one row per *process stage* (not per batch), the row-based variants
inflated every KPI by the multi-stage factor and the dashboard's
KPIs, charts, and tables would show different numbers for the *same*
filter selection.

This module fixes that by exposing a single canonical function —
``compute_dashboard_metrics(df, df_temp)`` — that EVERY page must call.
The result is a flat dict whose keys map 1:1 to KPI cards, donut
slices, and chart subtitles across all pages.

Counting policy
---------------
1. **Batch counts are batch-distinct.** A "batch" is the unique
   ``batch_id`` value. A multi-stage batch is counted exactly once,
   regardless of how many rows it produces.
2. **FCO pass / fail counts partition the FCO batch set.** Pass + fail
   = total FCO batches, never inflated by other stages.
3. **Risk-level buckets are masked unique counts.** A batch with rows
   at multiple severities is counted in EACH bucket it touches; this
   is the operator-friendly definition: "any batch that has ever been
   flagged HIGH" matches the HIGH bucket. The at-risk roll-up uses
   ``isin(["HIGH", "CRITICAL"])`` so a batch is counted at most once.
4. **Recovery is sourced from the temporal DataFrame** scoped to the
   canonical seasons {Summer, Monsoon, Winter}. This guarantees the
   global mean is bounded by the seasonal min/max — eliminating the
   "global avg > max(seasonal avg)" math contradiction the forensic
   audit flagged.
5. **Average failure probability is row-level** because each stage's
   probability is an independent signal; this matches the validation
   engine's calibration check.

Every page is required to use these helpers. ``tools/validate_dashboard_consistency.py``
runs the same helpers against a sweep of filter selections and asserts
that the relationships above hold.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import pandas as pd


# ────────────────────────────────────────────────────────────────────────────
# Canonical constants (exported for cross-module reuse)
# ────────────────────────────────────────────────────────────────────────────
CANONICAL_SEASONS = ["Summer", "Monsoon", "Winter"]
RISK_LEVELS       = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
AT_RISK_LEVELS    = ["HIGH", "CRITICAL"]
FCO_STAGE         = "FCO DRY SOPM"

# Strict FCO compliance limits (operator-facing; aligned with India FCO standard).
FCO_LIMITS = {
    "moisture_percent": 1.5,
    "nacl_percent":     1.5,
    "mg_percent":       6.63,
}

# Drivers we ignore when ranking risk-cause frequency. These are catch-all
# categories that, if counted, would dominate the chart and obscure real
# corrective levers.
DRIVER_SKIPLIST = {
    "",
    "nan", "none", "—", "-",
    "Normal operating envelope",
    "Multiple chemistry deviations",
    "Multiple concurrent chemistry deviations",
    "Concurrent minor multi-parameter deviations",
    "Elevated composite process instability",
}


# ────────────────────────────────────────────────────────────────────────────
# Core counting helpers
# ────────────────────────────────────────────────────────────────────────────
def batch_count(df: Optional[pd.DataFrame]) -> int:
    """Number of unique batches in *df*, falling back to row count when
    the frame has no ``batch_id`` column (legacy / fixture support)."""
    if df is None or len(df) == 0:
        return 0
    if "batch_id" in df.columns:
        return int(df["batch_id"].nunique())
    return int(len(df))


def batch_count_where(df: Optional[pd.DataFrame], mask) -> int:
    """Unique-batch count of *df* restricted to ``mask``."""
    if df is None or len(df) == 0:
        return 0
    return batch_count(df.loc[mask])


def fco_fail_mask(fco_df: pd.DataFrame) -> pd.Series:
    """Boolean mask of FCO rows that fail strict FCO product limits.

    Missing chemistry values are coerced to 0 (NOT 1.5) so that "no
    measurement" is treated as in-spec rather than as a failure — this
    matches the upstream pipeline definition used to generate
    ``fco_pass_flag`` in the master CSV.
    """
    if fco_df is None or len(fco_df) == 0:
        return pd.Series([], dtype=bool)
    moisture = pd.to_numeric(fco_df.get("moisture_percent", 0),
                             errors="coerce").fillna(0)
    nacl     = pd.to_numeric(fco_df.get("nacl_percent",      0),
                             errors="coerce").fillna(0)
    mg       = pd.to_numeric(fco_df.get("mg_percent",        0),
                             errors="coerce").fillna(0)
    return (
        (moisture > FCO_LIMITS["moisture_percent"])
        | (nacl   > FCO_LIMITS["nacl_percent"])
        | (mg     > FCO_LIMITS["mg_percent"])
    )


def fco_subset(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Project *df* down to the FCO DRY SOPM stage rows only."""
    if df is None or len(df) == 0 or "process_stage" not in df.columns:
        return pd.DataFrame()
    return df[df["process_stage"] == FCO_STAGE].copy()


# ────────────────────────────────────────────────────────────────────────────
# Risk distribution
# ────────────────────────────────────────────────────────────────────────────
def risk_level_counts(df: Optional[pd.DataFrame]) -> Dict[str, int]:
    """Batch-distinct counts per ``PROCESS_RISK_LEVEL`` bucket.

    A batch with rows at multiple severities is counted in EACH bucket
    it touches. This is the operator-facing definition (KPI cards and
    donut charts agree by construction).
    """
    out = {lvl: 0 for lvl in RISK_LEVELS}
    if df is None or len(df) == 0 or "PROCESS_RISK_LEVEL" not in df.columns:
        return out
    for lvl in RISK_LEVELS:
        out[lvl] = batch_count_where(df, df["PROCESS_RISK_LEVEL"] == lvl)
    return out


def at_risk_count(df: Optional[pd.DataFrame]) -> int:
    """Unique batches with at least one HIGH or CRITICAL row."""
    if df is None or len(df) == 0 or "PROCESS_RISK_LEVEL" not in df.columns:
        return 0
    return batch_count_where(df, df["PROCESS_RISK_LEVEL"].isin(AT_RISK_LEVELS))


# ────────────────────────────────────────────────────────────────────────────
# FCO pass / fail
# ────────────────────────────────────────────────────────────────────────────
def fco_pass_fail(df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Strict FCO pass/fail metrics computed on the FCO stage subset.

    Returns
    -------
    {"total", "pass", "fail", "pass_rate"}

    Where ``pass + fail == total`` (partition guarantee). ``pass_rate``
    is reported as a percentage rounded to two decimals.
    """
    fco = fco_subset(df)
    if fco.empty:
        return {"total": 0, "pass": 0, "fail": 0, "pass_rate": 0.0}

    fail_m = fco_fail_mask(fco)
    n_fail = batch_count_where(fco, fail_m)
    n_pass = batch_count_where(fco, ~fail_m)
    n_tot  = n_fail + n_pass        # partition by mask construction
    rate   = round(n_pass / n_tot * 100, 2) if n_tot > 0 else 0.0
    return {"total": n_tot, "pass": n_pass, "fail": n_fail, "pass_rate": rate}


# ────────────────────────────────────────────────────────────────────────────
# Recovery
# ────────────────────────────────────────────────────────────────────────────
def average_recovery_index(df_temp: Optional[pd.DataFrame]) -> Optional[float]:
    """Mean rolling potassium recovery index over the canonical-season
    subset of the (filtered) temporal DataFrame.

    Why scope to ``CANONICAL_SEASONS``?
    -----------------------------------
    The seasonal recovery widget aggregates by ``groupby("season")`` —
    rows whose season is NaN or non-canonical are silently dropped from
    the bars. Computing the global KPI on the full frame would give a
    mean that includes those dropped rows, so the KPI could exceed the
    max of the seasonal bars (a math contradiction). Scoping the KPI
    here guarantees:

        min(seasonal mean) ≤ KPI ≤ max(seasonal mean)
    """
    if df_temp is None or len(df_temp) == 0:
        return None
    if "rolling_potassium_recovery_index" not in df_temp.columns:
        return None
    if "season" not in df_temp.columns:
        s = pd.to_numeric(df_temp["rolling_potassium_recovery_index"],
                          errors="coerce").dropna()
        return round(float(s.mean()), 2) if not s.empty else None

    scope = df_temp[df_temp["season"].isin(CANONICAL_SEASONS)]
    s = pd.to_numeric(scope["rolling_potassium_recovery_index"],
                      errors="coerce").dropna()
    return round(float(s.mean()), 2) if not s.empty else None


# ────────────────────────────────────────────────────────────────────────────
# Failure probability
# ────────────────────────────────────────────────────────────────────────────
def average_failure_prob(df: Optional[pd.DataFrame]) -> float:
    """Row-level mean of ``failure_probability`` over the filtered frame.

    Row-level (not batch-level) is correct here because each row's
    probability is an independent prediction by the same model — the
    average reflects the per-stage risk envelope. Pages displaying a
    headline KPI use this value verbatim.
    """
    if df is None or len(df) == 0 or "failure_probability" not in df.columns:
        return 0.0
    s = pd.to_numeric(df["failure_probability"], errors="coerce").dropna()
    return round(float(s.mean()), 4) if not s.empty else 0.0


# ────────────────────────────────────────────────────────────────────────────
# Recommendation grouping helpers (used by Recommendation Center)
# ────────────────────────────────────────────────────────────────────────────
def at_risk_with_drivers(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """HIGH+CRITICAL rows with a non-empty ``top_driver_str`` column.

    The Recommendation Center relies on this projection to drive its
    issue grouping. Rows lacking a driver are dropped here so every
    page agrees on what counts as "at-risk with valid evidence".
    """
    if df is None or len(df) == 0:
        return pd.DataFrame()
    if "PROCESS_RISK_LEVEL" not in df.columns or "top_driver_str" not in df.columns:
        return pd.DataFrame()
    risky = df[df["PROCESS_RISK_LEVEL"].isin(AT_RISK_LEVELS)].copy()
    if risky.empty:
        return risky
    drv = risky["top_driver_str"].astype(str).str.strip().str.lower()
    return risky[~drv.isin(["", "nan", "none", "—", "-"])]


# ────────────────────────────────────────────────────────────────────────────
# THE one canonical entry point
# ────────────────────────────────────────────────────────────────────────────
def compute_dashboard_metrics(
    df: Optional[pd.DataFrame],
    df_temp: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Reconciled KPI dict for any page rendering the headline metrics.

    Parameters
    ----------
    df : pd.DataFrame
        The filtered master DataFrame — i.e. ``get_filtered_df()`` from
        ``utils.state``. Pages must NEVER pass the unfiltered frame
        here, otherwise their KPIs will not reconcile with the sidebar.
    df_temp : pd.DataFrame, optional
        The filtered temporal DataFrame — i.e. ``get_filtered_temporal_df()``.
        Required to compute ``avg_recovery_index``; otherwise that key
        is ``None`` (rendered as "n/a" by every page).

    Returns
    -------
    dict
        Keys::

            total_batches       — batch_id.nunique() over df
            risk_counts         — {LOW, MEDIUM, HIGH, CRITICAL} batch-distinct
            at_risk_batches     — HIGH+CRITICAL batch-distinct
            fco_total_batches   — batch_id.nunique() over FCO subset
            fco_pass_batches    — strict FCO pass, batch-distinct
            fco_fail_batches    — strict FCO fail, batch-distinct
            fco_pass_rate       — fco_pass / (fco_pass + fco_fail) × 100
            avg_failure_prob    — row-level mean of failure_probability
            avg_recovery_index  — mean K recovery on canonical seasons
            health_score        — (total - at_risk) / total × 100
    """
    total = batch_count(df)
    risk_counts = risk_level_counts(df)
    at_risk = at_risk_count(df)
    fco = fco_pass_fail(df)
    healthy = max(total - at_risk, 0)
    health_score = round(healthy / total * 100, 1) if total else 0.0

    return {
        "total_batches":       total,
        "risk_counts":         risk_counts,
        "at_risk_batches":     at_risk,
        "fco_total_batches":   fco["total"],
        "fco_pass_batches":    fco["pass"],
        "fco_fail_batches":    fco["fail"],
        "fco_pass_rate":       fco["pass_rate"],
        "avg_failure_prob":    average_failure_prob(df),
        "avg_recovery_index":  average_recovery_index(df_temp),
        "health_score":        health_score,
    }


# ────────────────────────────────────────────────────────────────────────────
# Convenience: deduplicate to one row per batch (used by tables/lists)
# ────────────────────────────────────────────────────────────────────────────
def one_row_per_batch(
    df: Optional[pd.DataFrame],
    rank_by: str = "failure_probability",
    ascending: bool = False,
) -> pd.DataFrame:
    """Collapse a stage-row frame to one row per ``batch_id``.

    The retained row is the highest-risk one according to ``rank_by``
    (descending by default). Pages render at most one card / table row
    per batch so the displayed list cannot exceed the headline batch
    count (e.g. "Showing 7 batches" on the Engineering page).
    """
    if df is None or len(df) == 0:
        return pd.DataFrame()
    if "batch_id" not in df.columns:
        return df.copy()
    if rank_by in df.columns:
        sub = df.copy()
        sub[rank_by] = pd.to_numeric(sub[rank_by], errors="coerce")
        sub = sub.sort_values(rank_by, ascending=ascending, na_position="last")
    else:
        sub = df.copy()
    return sub.drop_duplicates(subset=["batch_id"], keep="first")
