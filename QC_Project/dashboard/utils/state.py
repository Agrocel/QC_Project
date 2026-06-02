"""
utils/state.py
==============
Single Source of Truth for the dashboard.

Owns every shared object that more than one page reads:

    • Master validated DataFrame              (st.session_state[SS_MASTER_DF])
    • Master historical temporal DataFrame    (st.session_state[SS_TEMPORAL_DF])
    • Validation report                       (st.session_state[SS_VAL_REPORT])
    • Active filter selections                (Year / Season / Risk Level)
    • Derived filtered DataFrames             (master + temporal)

All pages must read data through the public accessors:

    from utils.state import (
        init_global_state,                # call once at the top of every page
        render_global_filter_sidebar,     # call once to draw the sidebar
        get_master_df,
        get_filtered_df,
        get_temporal_df,
        get_filtered_temporal_df,
        get_validation_report,
        get_filters,
        invalidate_global_state,          # call after a new upload completes
    )

By centralising load + filter logic here we guarantee:

  1.  Every page sees the *same* batch count for the same filter selection.
  2.  KPI cards and chart widgets on the same page operate on the *same*
      filtered DataFrame — eliminating math contradictions such as the
      "Avg Recovery > max(seasonal Avg Recovery)" bug.
  3.  Sidebar filter changes propagate automatically across all pages
      through Streamlit's session_state.
"""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
import streamlit as st

from .data_loader import load_dashboard_data, load_temporal_dataset
from .risk_utils import filter_dataframe


# ────────────────────────────────────────────────────────────────────────────
# Canonical session_state keys (namespaced to avoid collisions with page-level
# session_state entries already used elsewhere — e.g. "rm_page" on
# 2_Risk_Monitor.py or the "live_predictions" upload payload on
# 1_Upload_and_Analyze.py).
# ────────────────────────────────────────────────────────────────────────────
SS_MASTER_DF        = "global_master_df"
SS_TEMPORAL_DF      = "global_temporal_df"
SS_VAL_REPORT       = "global_validation_report"
SS_FILTER_YEARS     = "global_filter_years"
SS_FILTER_SEASONS   = "global_filter_seasons"
SS_FILTER_RISK      = "global_filter_risk_levels"
SS_FILTERED_DF      = "global_filtered_df"
SS_FILTERED_TEMP_DF = "global_filtered_temporal_df"
SS_INITIALIZED      = "global_state_initialized"

# Public mirror key — every list / table / chart on every page MUST
# read from this exact session_state entry. It always holds the
# master DataFrame restricted to the active Year / Season / Risk Level
# selection, identical to `get_filtered_df()`.
SS_FILTERED_MASTER  = "filtered_master_df"
SS_DASH_VALIDATION  = "global_dashboard_validation"

# Canonical season order — used everywhere both subsets and the KPI line up
# against the same set of records.
CANONICAL_SEASONS = ["Summer", "Monsoon", "Winter"]


# ────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ────────────────────────────────────────────────────────────────────────────
def _available_years(df: pd.DataFrame) -> List[int]:
    if "year" not in df.columns:
        return []
    return sorted(df["year"].dropna().unique().astype(int).tolist())


def _available_seasons(df: pd.DataFrame) -> List[str]:
    if "season" not in df.columns:
        return list(CANONICAL_SEASONS)
    found = [s for s in df["season"].dropna().unique().tolist()]
    # Preserve canonical order where possible, append any extras at the end.
    ordered = [s for s in CANONICAL_SEASONS if s in found]
    extras  = [s for s in found if s not in CANONICAL_SEASONS]
    return ordered + extras


def _available_risk_levels(df: pd.DataFrame) -> List[str]:
    levels = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    series = df.get("PROCESS_RISK_LEVEL", pd.Series(dtype=object))
    # Drop NaN before unique() — Mix Salt rows have NaN risk and pandas
    # raises "boolean value of NA is ambiguous" on `in` against an array
    # that contains pd.NA. Convert the survivors to plain strings so the
    # membership test is unambiguous.
    present = {str(v) for v in series.dropna().unique()}
    return [r for r in levels if r in present]


def _apply_filters_to_temporal(
    df_temp: pd.DataFrame,
    years: Optional[List[int]],
    seasons: Optional[List[str]],
) -> pd.DataFrame:
    """
    The temporal dataset has no PROCESS_RISK_LEVEL column, so the risk filter
    does not apply to it. Year/Season filters do.
    """
    if df_temp is None or df_temp.empty:
        return pd.DataFrame()
    out = df_temp
    if years and "normalized_date" in out.columns:
        out = out[out["normalized_date"].dt.year.isin(years)]
    if seasons and "season" in out.columns:
        out = out[out["season"].isin(seasons)]
    return out


def _rebuild_filtered_dataframes() -> None:
    """
    Recompute filtered_df + filtered_temporal_df from the master DataFrames
    and the current filter selection in session_state. Idempotent and cheap;
    safe to call from any code path that mutates a filter.

    The canonical filtered DataFrame is written to TWO session_state keys
    (`global_filtered_df` and the public mirror `filtered_master_df`) so
    every page can rely on one strict source of truth regardless of how
    they choose to access it.
    """
    master = st.session_state.get(SS_MASTER_DF)
    if master is None or master.empty:
        empty = pd.DataFrame()
        st.session_state[SS_FILTERED_DF]      = empty
        st.session_state[SS_FILTERED_TEMP_DF] = empty
        st.session_state[SS_FILTERED_MASTER]  = empty
        return

    years   = st.session_state.get(SS_FILTER_YEARS)   or None
    seasons = st.session_state.get(SS_FILTER_SEASONS) or None
    risks   = st.session_state.get(SS_FILTER_RISK)    or None

    filtered = filter_dataframe(
        master,
        years=years,
        seasons=seasons,
        risk_levels=risks,
    )
    st.session_state[SS_FILTERED_DF]     = filtered
    st.session_state[SS_FILTERED_MASTER] = filtered

    temp = st.session_state.get(SS_TEMPORAL_DF, pd.DataFrame())
    st.session_state[SS_FILTERED_TEMP_DF] = _apply_filters_to_temporal(
        temp, years=years, seasons=seasons,
    )


def _run_consistency_validation() -> None:
    """Recompute cross-page KPI/graph consistency report."""
    from .dashboard_validation import validate_dashboard, write_validation_report

    master = st.session_state.get(SS_MASTER_DF, pd.DataFrame())
    filtered = st.session_state.get(SS_FILTERED_MASTER, pd.DataFrame())
    temp = st.session_state.get(SS_FILTERED_TEMP_DF, pd.DataFrame())
    report = validate_dashboard(
        master,
        filtered,
        temp,
        filters=get_filters(),
    )
    st.session_state[SS_DASH_VALIDATION] = report
    try:
        write_validation_report(report)
    except Exception:
        pass


def _on_filter_change() -> None:
    """Streamlit on_change callback for the sidebar filter widgets."""
    _rebuild_filtered_dataframes()
    _run_consistency_validation()


# ────────────────────────────────────────────────────────────────────────────
# Public API
# ────────────────────────────────────────────────────────────────────────────
def init_global_state(force_reload: bool = False) -> None:
    """
    Idempotent initialiser. Must be called once at the top of every page,
    *before* any code that reads master/filtered DataFrames.

    Behaviour:
        • First call in a session → loads master + temporal datasets, runs
          validation, seeds default filter selections (all values selected),
          and computes initial filtered DataFrames.
        • Subsequent calls → no-op unless `force_reload=True` (used after a
          new file upload to refresh from disk).
    """
    already = st.session_state.get(SS_INITIALIZED, False)
    if already and not force_reload:
        return

    # Lazy import to avoid circular dependency with ui.py (which itself imports
    # from state.py in the new architecture).
    from .ui import ensure_validated_data

    df_master, report = ensure_validated_data()
    df_temporal = load_temporal_dataset()

    st.session_state[SS_MASTER_DF]   = df_master
    st.session_state[SS_TEMPORAL_DF] = df_temporal
    st.session_state[SS_VAL_REPORT]  = report

    # Seed defaults (keep operator's existing selection if reloading from
    # upload — but trim it down to values that still exist in the new data).
    avail_years   = _available_years(df_master)
    avail_seasons = _available_seasons(df_master)
    avail_risks   = _available_risk_levels(df_master)

    if force_reload:
        prev_years   = st.session_state.get(SS_FILTER_YEARS,   avail_years)
        prev_seasons = st.session_state.get(SS_FILTER_SEASONS, avail_seasons)
        prev_risks   = st.session_state.get(SS_FILTER_RISK,    avail_risks)
        st.session_state[SS_FILTER_YEARS]   = [y for y in prev_years   if y in avail_years]   or avail_years
        st.session_state[SS_FILTER_SEASONS] = [s for s in prev_seasons if s in avail_seasons] or avail_seasons
        st.session_state[SS_FILTER_RISK]    = [r for r in prev_risks   if r in avail_risks]   or avail_risks
    else:
        st.session_state.setdefault(SS_FILTER_YEARS,   avail_years)
        st.session_state.setdefault(SS_FILTER_SEASONS, avail_seasons)
        st.session_state.setdefault(SS_FILTER_RISK,    avail_risks)

    _rebuild_filtered_dataframes()
    _run_consistency_validation()
    st.session_state[SS_INITIALIZED] = True


def invalidate_global_state() -> None:
    """
    Drop master/temporal DataFrames so the next `init_global_state()` call
    reloads from disk. Use this after a successful upload that rewrites the
    underlying CSV files.
    """
    # Also clear data-loader caches so reloads see the fresh CSVs.
    try:
        load_dashboard_data.clear()
        load_temporal_dataset.clear()
    except Exception:
        # `.clear()` only exists on @st.cache_data wrapped functions.
        pass

    for k in (SS_MASTER_DF, SS_TEMPORAL_DF, SS_VAL_REPORT,
              SS_FILTERED_DF, SS_FILTERED_TEMP_DF,
              SS_FILTERED_MASTER, SS_DASH_VALIDATION, SS_INITIALIZED):
        st.session_state.pop(k, None)


def render_global_filter_sidebar() -> None:
    """
    Render the unified Year / Season / Risk Level filter widgets in the
    sidebar. Every page calls this *after* `init_global_state()`. Filter
    changes are persisted in session_state and automatically applied to
    every page on the next rerun via `_on_filter_change`.
    """
    df = st.session_state.get(SS_MASTER_DF)
    if df is None or df.empty:
        return

    avail_years   = _available_years(df)
    avail_seasons = _available_seasons(df)
    avail_risks   = _available_risk_levels(df)

    with st.sidebar:
        st.markdown("### 🔎 Data Filters")
        st.caption("Filters apply consistently across every page.")

        st.multiselect(
            "📅 Year",
            options=avail_years,
            key=SS_FILTER_YEARS,
            on_change=_on_filter_change,
            help="Restrict every chart / KPI / table to the selected year(s).",
        )
        st.multiselect(
            "🌤️ Season",
            options=avail_seasons,
            key=SS_FILTER_SEASONS,
            on_change=_on_filter_change,
            help="Restrict every chart / KPI / table to the selected season(s).",
        )
        st.multiselect(
            "⚠️ Risk Level",
            options=avail_risks,
            key=SS_FILTER_RISK,
            on_change=_on_filter_change,
            help="Restrict the master DataFrame to the selected risk levels "
                 "(does not apply to the historical temporal dataset, which "
                 "has no risk classification column).",
        )

        # Live count — batch-distinct so the sidebar caption matches the
        # KPI cards on every page (the master frame stores one row per
        # process stage, so ``len(df)`` would over-count by the multi-stage
        # factor and disagree with every "Total Batches" KPI).
        from .metrics import batch_count
        n_full = batch_count(df)
        n_filt = batch_count(st.session_state.get(SS_FILTERED_DF, df))
        st.markdown("---")
        st.caption(f"Showing **{n_filt:,} / {n_full:,}** batches "
                   f"({(n_filt / n_full * 100) if n_full else 0:.1f}%)")


# ────────────────────────────────────────────────────────────────────────────
# Read-only accessors. ALL pages should pull data through these.
# ────────────────────────────────────────────────────────────────────────────
def get_master_df() -> pd.DataFrame:
    """Unfiltered master inference DataFrame (cached for the session)."""
    return st.session_state.get(SS_MASTER_DF, pd.DataFrame())


def get_filtered_df() -> pd.DataFrame:
    """
    Master inference DataFrame after applying the active sidebar filters
    (Year / Season / Risk Level). This is the canonical record set for
    every KPI, chart, and table on every page.

    Reads from the public mirror `st.session_state["filtered_master_df"]`
    so accessors and direct session-state look-ups always agree.
    """
    return st.session_state.get(
        SS_FILTERED_MASTER,
        st.session_state.get(SS_FILTERED_DF, pd.DataFrame()),
    )


def ensure_filtered_master_df() -> pd.DataFrame:
    """
    Defensive accessor for any list / table / chart that must be bound to
    the globally filtered DataFrame.

    Behaviour:
        • If the global state has never been initialised (e.g. operator
          opened a deep-link page like /Risk_Monitor before visiting the
          Overview), this triggers `init_global_state()` so the default
          filters and master DataFrame are seeded.
        • If for any reason `filtered_master_df` is missing from
          session_state after init, recomputes it from the master frame
          and current filter selection.
        • Returns the canonical filtered DataFrame.
    """
    if not st.session_state.get(SS_INITIALIZED, False):
        init_global_state()

    df = st.session_state.get(SS_FILTERED_MASTER)
    if df is None:
        _rebuild_filtered_dataframes()
        df = st.session_state.get(SS_FILTERED_MASTER, pd.DataFrame())
    return df


def get_temporal_df() -> pd.DataFrame:
    """Unfiltered historical temporal dataset."""
    return st.session_state.get(SS_TEMPORAL_DF, pd.DataFrame())


def get_filtered_temporal_df() -> pd.DataFrame:
    """
    Historical temporal dataset after applying the Year / Season filters
    (the Risk Level filter is not applicable). Use this whenever a chart
    needs deep temporal columns (e.g. `rolling_potassium_recovery_index`).
    """
    return st.session_state.get(SS_FILTERED_TEMP_DF, pd.DataFrame())


def get_validation_report():
    """The active validation report (or None before init)."""
    return st.session_state.get(SS_VAL_REPORT)


def get_filters() -> dict:
    """
    Snapshot of the current filter selection — useful for page headers
    that want to display the active scope.
    """
    return {
        "years":       list(st.session_state.get(SS_FILTER_YEARS,   []) or []),
        "seasons":     list(st.session_state.get(SS_FILTER_SEASONS, []) or []),
        "risk_levels": list(st.session_state.get(SS_FILTER_RISK,    []) or []),
    }


def get_dashboard_validation() -> dict:
    """Cross-page consistency report from ``validate_dashboard()``."""
    return st.session_state.get(SS_DASH_VALIDATION, {})


def get_filtered_master_df(
    years=None,
    seasons=None,
    risk_levels=None,
    stages=None,
) -> pd.DataFrame:
    """
    Pure filter accessor — applies Year/Season/Risk/Stage to the session
    master frame without mutating session_state. The ``stages`` argument
    remains supported for page-local stage filtering even though the
    global sidebar no longer exposes a Process Stage widget.
    """
    from .dashboard_validation import get_filtered_master_df as _filter
    master = st.session_state.get(SS_MASTER_DF, pd.DataFrame())
    return _filter(master, years=years, seasons=seasons,
                   risk_levels=risk_levels, stages=stages)
