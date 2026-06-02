"""
ui.py
=====
Shared UI helpers: CSS injection, sidebar filters, page headers.
"""

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import streamlit as st

from .data_loader import data_freshness, load_dashboard_data
from .risk_utils import filter_dataframe

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"


def inject_css():
    """Load industrial dark theme CSS."""
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>",
                    unsafe_allow_html=True)
    else:
        st.markdown(_INLINE_CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    sub = f'<p class="page-subtitle">{subtitle}</p>' if subtitle else ""
    st.markdown(f"""
    <div class="page-header">
        <h1 class="page-title">{title}</h1>
        {sub}
    </div>
    """, unsafe_allow_html=True)


def render_sidebar_filters(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Standard sidebar filters; returns filtered df and filter state dict."""
    st.sidebar.markdown("### Filters")
    state = {}

    years = sorted(df["year"].dropna().unique().astype(int).tolist()) if "year" in df.columns else []
    state["years"] = st.sidebar.multiselect("Year", years, default=years)

    seasons = sorted(df["season"].dropna().unique().tolist()) if "season" in df.columns else []
    state["seasons"] = st.sidebar.multiselect("Season", seasons, default=seasons)

    risks = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    avail_risks = [r for r in risks if r in df.get("PROCESS_RISK_LEVEL", pd.Series()).unique()]
    state["risk_levels"] = st.sidebar.multiselect(
        "Risk Level", avail_risks, default=avail_risks
    )

    stages = sorted(df["process_stage"].dropna().unique().tolist()) if "process_stage" in df.columns else []
    state["stages"] = st.sidebar.multiselect("Process Stage", stages, default=stages)

    if "normalized_date" in df.columns:
        min_d = df["normalized_date"].min()
        max_d = df["normalized_date"].max()
        if pd.notna(min_d) and pd.notna(max_d):
            dr = st.sidebar.date_input(
                "Date Range",
                value=(min_d.date(), max_d.date()),
                min_value=min_d.date(),
                max_value=max_d.date(),
            )
            state["date_range"] = dr if len(dr) == 2 else (None, None)
        else:
            state["date_range"] = (None, None)
    else:
        state["date_range"] = (None, None)

    state["search"] = st.sidebar.text_input("Search batches", "")

    filtered = filter_dataframe(
        df,
        years=state["years"] or None,
        seasons=state["seasons"] or None,
        risk_levels=state["risk_levels"] or None,
        stages=state["stages"] or None,
        date_range=state["date_range"],
        search=state["search"],
    )
    st.sidebar.markdown("---")
    # Batch-distinct caption — multi-stage rows would otherwise inflate the
    # "showing N / M" count and disagree with the KPI cards on every page.
    from .metrics import batch_count
    st.sidebar.caption(
        f"Showing **{batch_count(filtered):,}** / {batch_count(df):,} batches"
    )
    return filtered, state


def sidebar_data_status():
    """Show data freshness in sidebar."""
    fresh = data_freshness()
    with st.sidebar.expander("Data Status"):
        for k, v in fresh.items():
            st.caption(f"{k}: {v}")


def ensure_data() -> pd.DataFrame:
    """Load dashboard data or show error."""
    df = load_dashboard_data()
    if df.empty:
        st.error("Dashboard data not found. Run `live_inference_pipeline.py` first.")
        st.stop()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Validated data + System Health bar
# ─────────────────────────────────────────────────────────────────────────────
def ensure_validated_data():
    """
    Load dashboard data, run the runtime ValidationEngine, and return
    the cleaned DataFrame plus the report.

    Every dashboard page should call this instead of ensure_data().
    """
    from .validation_engine import validate, STATUS_FAILED

    df_raw = ensure_data()
    report = validate(df_raw)

    df_clean = report.cleaned_df if report.cleaned_df is not None else df_raw

    # Hard-fail: data simply unusable
    if report.status_of("Date Integrity") == STATUS_FAILED \
       and len(df_clean) == 0:
        st.error(
            "**Data validation failed.** The current dataset has no usable rows. "
            "Re-run the inference pipeline or upload a clean QC file."
        )
        st.stop()
    return df_clean, report


def render_health_bar(report) -> None:
    """
    Compact, single-row health bar at the top of every page.
    Shows the status of each validation subsystem with a coloured dot.
    """
    from .validation_engine import (STATUS_VERIFIED, STATUS_WARNING, STATUS_FAILED)

    color_map = {
        STATUS_VERIFIED: "#22c55e",
        STATUS_WARNING:  "#f59e0b",
        STATUS_FAILED:   "#ef4444",
    }
    icon_map = {
        STATUS_VERIFIED: "●",
        STATUS_WARNING:  "▲",
        STATUS_FAILED:   "✕",
    }

    pills = []
    for name, check in report.checks.items():
        c = color_map.get(check.status, "#a4b5d2")
        icon = icon_map.get(check.status, "·")
        title = check.message.replace('"', "'") if check.message else check.status
        pills.append(
            f'<div class="hb-pill" title="{title}">'
            f'  <span class="hb-dot" style="background:{c}"></span>'
            f'  <span class="hb-label">{name}</span>'
            f'  <span class="hb-icon" style="color:{c}">{icon}</span>'
            f'</div>'
        )

    overall = report.overall()
    badge_color = color_map.get(overall, "#a4b5d2")
    overall_html = (
        f'<div class="hb-overall" style="border-color:{badge_color}; color:{badge_color}">'
        f'  System Health: <b>{overall}</b>'
        f'</div>'
    )

    st.markdown(
        '<div class="health-bar">' + overall_html
        + '<div class="hb-pills">' + "".join(pills) + '</div>'
        + '</div>',
        unsafe_allow_html=True,
    )

    # Surface actionable warnings/failures as a compact banner
    bad = [c for c in report.checks.values() if c.status != STATUS_VERIFIED]
    if bad:
        lines = []
        for c in bad:
            lines.append(f"- **{c.name}** — {c.message}")
        with st.expander(f"Validation details ({len(bad)} item{'s' if len(bad)>1 else ''})",
                          expanded=False):
            st.markdown("\n".join(lines))


def render_dashboard_validation_banner() -> None:
    """
    Sticky warning when cross-page KPI/graph consistency checks fail.
    """
    from .state import get_dashboard_validation

    dash_report = get_dashboard_validation()
    if not dash_report:
        return

    overall = dash_report.get("overall", "PASS")
    if overall == "PASS":
        return

    issues = dash_report.get("issues", [])
    lines = [f"**{i['check']}** — {i['message']}" for i in issues[:5]]
    extra = len(issues) - 5
    if extra > 0:
        lines.append(f"_…and {extra} more check(s). See validation_report.json._")

    title = "Dashboard Validation Failed" if overall == "FAILED" else "Dashboard Validation Warning"
    st.markdown(
        f'<div style="background:rgba(239,68,68,0.12);border:1px solid rgba(239,68,68,0.35);'
        f'border-left:4px solid #ef4444;border-radius:8px;padding:12px 16px;margin:0 0 16px;">'
        f'<div style="font-weight:700;color:#fca5a5;margin-bottom:6px;">⚠ {title}</div>'
        f'<div style="font-size:0.88rem;color:#e8eef9;line-height:1.5;">'
        + "<br>".join(lines)
        + "</div></div>",
        unsafe_allow_html=True,
    )


def render_date_warning(report) -> None:
    """Compact banner when invalid dates were removed from analytics."""
    from .validation_engine import STATUS_VERIFIED, STATUS_FAILED
    check = report.checks.get("Date Integrity")
    if not check or check.status == STATUS_VERIFIED:
        return
    if check.status == STATUS_FAILED:
        st.warning(f"**Date validation failed.** {check.message} — trends use validated rows only.")
    else:
        st.warning(f"**Date notice:** {check.message} — trends use validated rows only.")


def validated_panel(name: str, report, render_fn, fallback_message: str = None):
    """
    Render a panel only if its supporting validator passed (or is WARNING).
    Otherwise show a clean "Insufficient validated data" placeholder.

    Args:
        name: validator name (e.g. "Trend Integrity")
        report: ValidationReport
        render_fn: callable that renders the panel when validation passes
        fallback_message: optional override message
    """
    if report.usable(name):
        render_fn()
    else:
        msg = fallback_message or "Insufficient validated data — panel hidden."
        check = report.checks.get(name)
        detail = f"  \n_{check.message}_" if check else ""
        st.info(f"**{msg}**{detail}")


_INLINE_CSS = """
<style>
.stApp { background-color: #0d1421; color: #e8eef9; }
</style>
"""
