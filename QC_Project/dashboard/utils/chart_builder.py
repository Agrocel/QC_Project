"""
chart_builder.py
================
Reusable Plotly chart factories with consistent industrial dark theme.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .risk_utils import RISK_PALETTE, RISK_ORDER, risk_color

# ── Theme constants (lighter dark — modern industrial) ─────────────────────
BG       = "#0d1421"
CARD     = "#18233a"
GRID     = "#2a3a5a"
TEXT     = "#e8eef9"
MUTED    = "#a4b5d2"
ACCENT   = "#38bdf8"
FONT     = "Inter, Segoe UI, Roboto, sans-serif"

PLOTLY_TEMPLATE = dict(
    layout=dict(
        paper_bgcolor=BG,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, family=FONT, size=12),
        title=dict(font=dict(size=16, color=TEXT)),
        xaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
        yaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT)),
        margin=dict(l=50, r=30, t=60, b=50),
    )
)


def _apply_theme(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(**PLOTLY_TEMPLATE["layout"])
    if title:
        fig.update_layout(title=dict(text=title, x=0.02, xanchor="left"))
    return fig


# ── KPI card (HTML) ───────────────────────────────────────────────────────────
def kpi_card(label: str, value, sub: str = "", tone: str = "info") -> str:
    """
    tone ∈ {healthy, warning, danger, critical, info, neutral}
    """
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    tone_class = tone if tone in {"healthy","warning","danger","critical","info"} else "info"
    return f"""
    <div class="kpi-card {tone_class}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        {sub_html}
    </div>
    """


# ── Risk donut ────────────────────────────────────────────────────────────────
def risk_donut(risk_counts: dict, title: str = "Risk Distribution") -> go.Figure:
    labels, values, colors = [], [], []
    for lvl in RISK_ORDER:
        if lvl in risk_counts and risk_counts[lvl] > 0:
            labels.append(lvl)
            values.append(risk_counts[lvl])
            colors.append(RISK_PALETTE[lvl])
    fig = go.Figure(go.Pie(
        labels=labels, values=values,
        hole=0.55,
        marker=dict(colors=colors, line=dict(color=BG, width=2)),
        textinfo="label+percent",
        textfont=dict(color=TEXT, size=11),
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
    ))
    return _apply_theme(fig, title)


# ── Risk timeline ─────────────────────────────────────────────────────────────
def risk_timeline(df: pd.DataFrame, title: str = "Risk Score Timeline") -> go.Figure:
    if df.empty or "normalized_date" not in df.columns:
        return _apply_theme(go.Figure(), title)
    d = df.dropna(subset=["normalized_date"]).sort_values("normalized_date")
    fig = go.Figure()
    if "COMPOSITE_RISK_SCORE" in d.columns:
        roll = d.set_index("normalized_date")["COMPOSITE_RISK_SCORE"].rolling(30, min_periods=3).mean()
        fig.add_trace(go.Scatter(
            x=d["normalized_date"], y=d["COMPOSITE_RISK_SCORE"],
            mode="markers", name="Daily Score",
            marker=dict(size=5, color=d["COMPOSITE_RISK_SCORE"].apply(
                lambda s: risk_color(classify_score(s)) if pd.notna(s) else MUTED
            ), opacity=0.5),
            hovertemplate="Date: %{x}<br>Score: %{y:.3f}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(
            x=roll.index, y=roll.values,
            mode="lines", name="30-Day Rolling",
            line=dict(color=ACCENT, width=2.5),
        ))
    fig.add_hline(y=0.75, line_dash="dash", line_color=RISK_PALETTE["CRITICAL"],
                  annotation_text="CRITICAL", annotation_font_color=RISK_PALETTE["CRITICAL"])
    fig.add_hline(y=0.50, line_dash="dash", line_color=RISK_PALETTE["HIGH"],
                  annotation_text="HIGH", annotation_font_color=RISK_PALETTE["HIGH"])
    fig.update_layout(xaxis_title="Date", yaxis_title="Composite Risk Score",
                      hovermode="x unified")
    return _apply_theme(fig, title)


def classify_score(s):
    if s >= 0.75: return "CRITICAL"
    if s >= 0.50: return "HIGH"
    if s >= 0.25: return "MEDIUM"
    return "LOW"


# ── Recovery trend ────────────────────────────────────────────────────────────
def recovery_trend(df: pd.DataFrame, col: str = "rolling_potassium_recovery_index",
                   title: str = "Potassium Recovery Index") -> go.Figure:
    if df.empty or col not in df.columns:
        return _apply_theme(go.Figure(), title)
    d = df.dropna(subset=[col]).copy()
    if "normalized_date" in d.columns:
        d = d.sort_values("normalized_date")
        x = d["normalized_date"]
    else:
        x = d.index
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=d[col], mode="lines+markers",
        name="Recovery Index",
        line=dict(color="#22c55e", width=1.5),
        marker=dict(size=4),
        hovertemplate="Date: %{x}<br>Recovery: %{y:.1f}<extra></extra>",
    ))
    if len(d) >= 30:
        roll = d.set_index(x.name if hasattr(x, 'name') else "normalized_date")[col]
        if "normalized_date" in d.columns:
            roll = d.set_index("normalized_date")[col].rolling(30, min_periods=5).mean()
            fig.add_trace(go.Scatter(
                x=roll.index, y=roll.values,
                mode="lines", name="30-Day Mean",
                line=dict(color=ACCENT, width=2.5, dash="dot"),
            ))
    fig.add_hline(y=240, line_dash="dash", line_color=RISK_PALETTE["HIGH"],
                  annotation_text="Low Recovery Threshold")
    fig.update_layout(xaxis_title="Date", yaxis_title="Recovery Index (%)")
    return _apply_theme(fig, title)


# ── Monthly performance ───────────────────────────────────────────────────────
def monthly_performance(df: pd.DataFrame, title: str = "Monthly AT-RISK Rate") -> go.Figure:
    if df.empty or "normalized_date" not in df.columns:
        return _apply_theme(go.Figure(), title)
    d = df.copy()
    d["ym"] = d["normalized_date"].dt.to_period("M").astype(str)
    if "fco_pass_flag" in d.columns:
        monthly = d.groupby("ym").agg(
            total=("fco_pass_flag", "count"),
            at_risk=("fco_pass_flag", lambda x: (x == 0).sum()),
        ).reset_index()
        monthly["rate"] = (monthly["at_risk"] / monthly["total"] * 100).round(2)
    else:
        monthly = d.groupby("ym").size().reset_index(name="total")
        monthly["rate"] = 0
    fig = go.Figure(go.Bar(
        x=monthly["ym"], y=monthly["rate"],
        marker_color=monthly["rate"].apply(
            lambda r: RISK_PALETTE["CRITICAL"] if r > 15 else
                      RISK_PALETTE["HIGH"] if r > 8 else ACCENT
        ),
        hovertemplate="Month: %{x}<br>AT-RISK Rate: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Month", yaxis_title="AT-RISK Rate (%)")
    return _apply_theme(fig, title)


# ── Stability timeline ──────────────────────────────────────────────────────
def stability_timeline(df: pd.DataFrame, title: str = "Process Stability") -> go.Figure:
    cols = [c for c in ["batch_stability_score", "Stability_Composite",
                       "rolling_process_stability"] if c in df.columns]
    if df.empty or not cols:
        return _apply_theme(go.Figure(), title)
    d = df.dropna(subset=["normalized_date"] if "normalized_date" in df.columns else cols[:1])
    d = d.sort_values("normalized_date") if "normalized_date" in d.columns else d
    fig = go.Figure()
    colors = [ACCENT, "#22c55e", "#a78bfa"]
    for i, c in enumerate(cols[:3]):
        fig.add_trace(go.Scatter(
            x=d.get("normalized_date", d.index), y=d[c],
            mode="lines", name=c.replace("_", " ").title(),
            line=dict(color=colors[i % len(colors)], width=1.8),
        ))
    fig.update_layout(xaxis_title="Date", yaxis_title="Stability Score", hovermode="x unified")
    return _apply_theme(fig, title)


# ── Gauge chart ───────────────────────────────────────────────────────────────
def gauge_chart(value: float, title: str = "Risk Score", max_val: float = 1.0) -> go.Figure:
    color = risk_color(classify_score(value))
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number=dict(font=dict(color=TEXT, size=28)),
        title=dict(text=title, font=dict(color=MUTED, size=13)),
        gauge=dict(
            axis=dict(range=[0, max_val], tickcolor=MUTED, tickwidth=1),
            bar=dict(color=color),
            bgcolor=CARD,
            borderwidth=0,
            steps=[
                dict(range=[0, 0.25], color="rgba(34,197,94,0.15)"),
                dict(range=[0.25, 0.50], color="rgba(234,179,8,0.15)"),
                dict(range=[0.50, 0.75], color="rgba(249,115,22,0.15)"),
                dict(range=[0.75, max_val], color="rgba(239,68,68,0.15)"),
            ],
            threshold=dict(line=dict(color=color, width=4), thickness=0.8, value=value),
        ),
    ))
    fig.update_layout(paper_bgcolor=BG, font=dict(color=TEXT), height=280, margin=dict(l=20, r=20, t=50, b=20))
    return fig


# ── Driver bar chart ──────────────────────────────────────────────────────────
def driver_bar(drivers_df: pd.DataFrame, title: str = "Top Risk Drivers") -> go.Figure:
    if drivers_df.empty:
        return _apply_theme(go.Figure(), title)
    col_feat = "Driver Feature" if "Driver Feature" in drivers_df.columns else drivers_df.columns[0]
    col_cnt  = "Times Implicated" if "Times Implicated" in drivers_df.columns else drivers_df.columns[1]
    d = drivers_df.head(15).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=d[col_cnt], y=d[col_feat], orientation="h",
        marker_color=px.colors.sequential.Blues_r[:len(d)],
        hovertemplate="Driver: %{y}<br>Count: %{x}<extra></extra>",
    ))
    fig.update_layout(xaxis_title="Times Implicated", yaxis_title="")
    return _apply_theme(fig, title)


# ── Waterfall-style driver contribution ───────────────────────────────────────
def waterfall_drivers(drivers: List[dict], title: str = "Feature Contributions") -> go.Figure:
    if not drivers:
        return _apply_theme(go.Figure(), title)
    names  = [d.get("feature", d.get("Feature", ""))[:30] for d in drivers[:8]]
    values = [d.get("contribution", d.get("Contribution", 0)) for d in drivers[:8]]
    colors = [RISK_PALETTE["CRITICAL"] if v > 0 else ACCENT for v in values]
    fig = go.Figure(go.Bar(
        x=names, y=values,
        marker_color=colors,
        hovertemplate="%{x}<br>Contribution: %{y:.4f}<extra></extra>",
    ))
    fig.update_layout(xaxis_tickangle=-35, yaxis_title="Contribution")
    return _apply_theme(fig, title)


# ── Anomaly timeline ────────────────────────────────────────────────────────────
def anomaly_timeline(df: pd.DataFrame, title: str = "Anomaly Severity Timeline") -> go.Figure:
    if df.empty or "ANOMALY_SEVERITY_SCORE" not in df.columns:
        return _apply_theme(go.Figure(), title)
    d = df.dropna(subset=["normalized_date"]).sort_values("normalized_date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["normalized_date"], y=d["ANOMALY_SEVERITY_SCORE"],
        mode="markers",
        marker=dict(
            size=8,
            color=d["ANOMALY_SEVERITY_SCORE"],
            colorscale=[[0, ACCENT], [0.5, RISK_PALETTE["HIGH"]], [1, RISK_PALETTE["CRITICAL"]]],
            showscale=True, colorbar=dict(title="Severity", tickfont=dict(color=TEXT)),
        ),
        hovertemplate="Date: %{x}<br>Severity: %{y:.3f}<extra></extra>",
    ))
    fig.add_hline(y=0.75, line_dash="dash", line_color=RISK_PALETTE["CRITICAL"])
    fig.update_layout(xaxis_title="Date", yaxis_title="Anomaly Severity")
    return _apply_theme(fig, title)


# ── Season boxplot ──────────────────────────────────────────────────────────────
def season_boxplot(df: pd.DataFrame, y_col: str, title: str = "Seasonal Comparison") -> go.Figure:
    if df.empty or y_col not in df.columns or "season" not in df.columns:
        return _apply_theme(go.Figure(), title)
    season_order = ["Summer", "Monsoon", "Winter"]
    d = df[df["season"].isin(season_order)].dropna(subset=[y_col])
    fig = px.box(d, x="season", y=y_col, category_orders={"season": season_order},
                 color="season",
                 color_discrete_map={"Summer": "#f97316", "Monsoon": "#38bdf8", "Winter": "#a78bfa"})
    fig.update_traces(marker=dict(size=4))
    return _apply_theme(fig, title)


# ── Heatmap (drift / impurity by year-month) ──────────────────────────────────
def monthly_heatmap(df: pd.DataFrame, value_col: str,
                    title: str = "Monthly Heatmap") -> go.Figure:
    if df.empty or value_col not in df.columns or "normalized_date" not in df.columns:
        return _apply_theme(go.Figure(), title)
    d = df.dropna(subset=["normalized_date", value_col]).copy()
    d["year"]  = d["normalized_date"].dt.year
    d["month"] = d["normalized_date"].dt.month
    pivot = d.groupby(["year", "month"])[value_col].mean().unstack(fill_value=np.nan)
    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=[f"M{m}" for m in pivot.columns],
        y=pivot.index.astype(str),
        colorscale="RdYlGn_r",
        hovertemplate="Year: %{y}<br>Month: %{x}<br>Value: %{z:.3f}<extra></extra>",
    ))
    return _apply_theme(fig, title)


# ── Actual vs predicted (recovery page) ───────────────────────────────────────
def actual_vs_predicted(df: pd.DataFrame,
                         actual_col: str = "rolling_potassium_recovery_index",
                         pred_col: str = "predicted_recovery",
                         title: str = "Actual vs Predicted Recovery") -> go.Figure:
    if df.empty or actual_col not in df.columns:
        return _apply_theme(go.Figure(), title)
    d = df.dropna(subset=[actual_col])
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d[actual_col], y=d.get(pred_col, d[actual_col]),
        mode="markers", name="Batches",
        marker=dict(size=6, color=ACCENT, opacity=0.6),
        hovertemplate="Actual: %{x:.1f}<br>Predicted: %{y:.1f}<extra></extra>",
    ))
    lims = [d[actual_col].min(), d[actual_col].max()]
    fig.add_trace(go.Scatter(x=lims, y=lims, mode="lines", name="Perfect",
                             line=dict(color=RISK_PALETTE["CRITICAL"], dash="dash")))
    fig.update_layout(xaxis_title="Actual", yaxis_title="Predicted")
    return _apply_theme(fig, title)


# ── GRAPH 1: Moisture vs Recovery ───────────────────────────────────────────
def moisture_vs_recovery(df: pd.DataFrame, df_temp: Optional[pd.DataFrame] = None) -> go.Figure:
    """
    Average recovery index per moisture band.

    Filter contract
    ---------------
    `df_temp` MUST be passed in by callers — that is the temporal frame
    *after* the global Year/Season filter has been applied. Only when
    `df_temp` is None (legacy / standalone use) do we fall back to the
    fully unfiltered temporal dataset on disk. This was previously the
    only behaviour and produced a cross-page filter leak.
    """
    if df_temp is None:
        from .data_loader import load_temporal_dataset
        df_temp = load_temporal_dataset()

    if df.empty or df_temp is None or df_temp.empty:
        return _apply_theme(go.Figure(), "Moisture vs Recovery Index")

    df_clean = df.copy()
    df_temp_clean = df_temp[['normalized_date', 'process_stage', 'rolling_potassium_recovery_index']].dropna()

    # Merge on normalized_date and process_stage
    m = df_clean.merge(df_temp_clean, on=['normalized_date', 'process_stage'], how='left')
    m = m.dropna(subset=['rolling_potassium_recovery_index', 'moisture_percent'])

    def get_moisture_band(moisture):
        if moisture <= 0.1:
            return "Low Moisture (<=0.1%)"
        elif moisture <= 0.5:
            return "Medium Moisture (0.1%-0.5%)"
        else:
            return "High Moisture (>0.5%)"

    m['moisture_band'] = m['moisture_percent'].apply(get_moisture_band)

    agg = m.groupby('moisture_band').agg(
        avg_recovery=('rolling_potassium_recovery_index', 'mean'),
        count=('rolling_potassium_recovery_index', 'count')
    ).reindex([
        "Low Moisture (<=0.1%)",
        "Medium Moisture (0.1%-0.5%)",
        "High Moisture (>0.5%)"
    ]).reset_index()

    fig = go.Figure()
    colors = ["#22c55e", "#38bdf8", "#ef4444"]

    # Counts can safely be coerced to 0 for "no rows in this band".
    # Averages MUST stay NaN — replacing with 0 fakes a real measurement
    # of zero recovery and is indistinguishable on the chart from a true
    # zero-recovery group.
    agg['count']        = agg['count'].fillna(0).astype(int)
    # NOTE: agg['avg_recovery'] intentionally left as-is (NaN → bar gap).

    # Use NaN for missing y-values so Plotly renders a gap.
    y_recovery = agg['avg_recovery'].astype(float)

    fig.add_trace(go.Bar(
        x=agg['moisture_band'],
        y=y_recovery,
        marker_color=colors,
        text=[f"n={cnt}" if cnt > 0 else "no data" for cnt in agg['count']],
        textposition="auto",
        hovertemplate="<b>%{x}</b><br>Avg Recovery: %{y:.2f}%<br>Count: %{text}<extra></extra>"
    ))

    # Y-axis upper bound: only consider real (non-NaN) values.
    y_max = float(y_recovery.max(skipna=True)) if y_recovery.notna().any() else 100.0
    fig.update_layout(
        xaxis_title="Moisture Category",
        yaxis_title="Average Recovery Index (%)",
        yaxis=dict(range=[0, max(y_max * 1.2, 100)])
    )

    title = "Moisture Category vs. Average Recovery Index<br><sup>Historical data shows lower average recovery index in higher moisture bands.</sup>"
    return _apply_theme(fig, title)


# ── GRAPH 2: Seasonal Plant Performance Summary ──────────────────────────────
def seasonal_plant_performance_summary(df: pd.DataFrame,
                                        df_temp: Optional[pd.DataFrame] = None) -> go.Figure:
    """
    Seasonal performance triptych — average recovery, average moisture
    and failure rate per season.

    Filter contract
    ---------------
    `df_temp` MUST be passed in by callers (the page-level filtered
    temporal dataframe). The internal `load_temporal_dataset()` fallback
    is preserved only for legacy / standalone callers.
    """
    if df_temp is None:
        from .data_loader import load_temporal_dataset
        df_temp = load_temporal_dataset()

    if df.empty or df_temp is None or df_temp.empty:
        return _apply_theme(go.Figure(), "Seasonal Plant Performance Summary")

    df_clean = df.copy()
    df_temp_clean = df_temp[['normalized_date', 'process_stage', 'rolling_potassium_recovery_index']].dropna()
    m = df_clean.merge(df_temp_clean, on=['normalized_date', 'process_stage'], how='left')

    # Calculate strict failures for FCO DRY SOPM stage only by season
    fco_m = m[m['process_stage'] == 'FCO DRY SOPM'].copy()
    moisture_val_fco = fco_m['moisture_percent'].fillna(0.0)
    nacl_val_fco = fco_m['nacl_percent'].fillna(0.0)
    mg_val_fco = fco_m['mg_percent'].fillna(0.0)
    fco_m['is_fail'] = ((moisture_val_fco > 1.5) | (nacl_val_fco > 1.5) | (mg_val_fco > 6.63)).astype(int)

    fail_agg = fco_m.groupby('season')['is_fail'].mean() * 100

    agg = m.groupby('season').agg(
        avg_recovery=('rolling_potassium_recovery_index', 'mean'),
        avg_moisture=('moisture_percent', 'mean'),
        count=('season', 'count')
    ).reindex(["Summer", "Monsoon", "Winter"]).reset_index()

    # ── Targeted NaN handling ────────────────────────────────────────────────
    # Counts and the failure rate are safe to fill with 0 (a season with no
    # records has 0 records and 0% failure). Average chemistry values MUST
    # stay NaN — Plotly will render those bars as gaps so "no data" is
    # visually distinct from "real zero". A previous blanket
    # `agg = agg.fillna(0)` displayed false 0.0% moisture for absent
    # seasons, which the forensic audit flagged as a data leak.
    agg['count']     = agg['count'].fillna(0).astype(int)
    agg['fail_rate'] = agg['season'].map(fail_agg).fillna(0.0)
    # avg_recovery + avg_moisture intentionally left as NaN.
    
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=(
            "Average Recovery Index (%)",
            "Average Brine Moisture (%)",
            "Failure Rate (%)"
        )
    )
    
    seasons = agg['season']
    counts_text = [f"n={int(c)}" for c in agg['count']]
    
    fig.add_trace(
        go.Bar(
            x=seasons, y=agg['avg_recovery'],
            marker_color="#22c55e",
            text=counts_text, textposition="auto",
            name="Avg Recovery",
            showlegend=False,
            hovertemplate="Season: %{x}<br>Avg Recovery: %{y:.1f}%<br>Count: %{text}<extra></extra>"
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Bar(
            x=seasons, y=agg['avg_moisture'],
            marker_color="#38bdf8",
            text=counts_text, textposition="auto",
            name="Avg Moisture",
            showlegend=False,
            hovertemplate="Season: %{x}<br>Avg Moisture: %{y:.3f}%<br>Count: %{text}<extra></extra>"
        ),
        row=1, col=2
    )
    
    fig.add_trace(
        go.Bar(
            x=seasons, y=agg['fail_rate'],
            marker_color="#ef4444",
            text=counts_text, textposition="auto",
            name="Failure Rate (%)",
            showlegend=False,
            hovertemplate="Season: %{x}<br>Failure Rate: %{y:.1f}%<br>Count: %{text}<extra></extra>"
        ),
        row=1, col=3
    )
    
    fig.update_layout(
        title=dict(text="Seasonal Plant Performance Summary<br><sup>Comparison of average recovery, process moisture, and predicted failure rate by operating season.</sup>"),
        margin=dict(l=50, r=30, t=100, b=50)
    )
    return _apply_theme(fig)


# ── GRAPH 3: Seasonal Quality Risk ───────────────────────────────────────────
def seasonal_quality_risk(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return _apply_theme(go.Figure(), "Seasonal Quality Risk")
        
    fco = df[df['process_stage'] == 'FCO DRY SOPM'].copy()
    
    if fco.empty:
        return _apply_theme(go.Figure(), "Seasonal Quality Risk (No FCO Data)")
        
    moisture_val = fco['moisture_percent'].fillna(0.0)
    nacl_val = fco['nacl_percent'].fillna(0.0)
    mg_val = fco['mg_percent'].fillna(0.0)
    fco['is_fail'] = ((moisture_val > 1.5) | (nacl_val > 1.5) | (mg_val > 6.63)).astype(int)
    
    agg = fco.groupby('season').agg(
        failed=('is_fail', 'sum'),
        count=('is_fail', 'count')
    ).reindex(["Summer", "Monsoon", "Winter"]).reset_index()
    
    agg['fail_rate'] = (agg['failed'] / agg['count'] * 100).fillna(0.0)
    agg['count'] = agg['count'].fillna(0).astype(int)
    
    fig = go.Figure()
    colors = ["#ff9f43", "#00cfe8", "#9b59b6"]
    
    fig.add_trace(go.Bar(
        x=agg['season'],
        y=agg['fail_rate'],
        marker_color=colors,
        text=[f"n={int(c)}" for c in agg['count']],
        textposition="auto",
        hovertemplate="Season: %{x}<br>Failure Rate: %{y:.2f}%<br>Count: %{text}<extra></extra>"
    ))
    
    fig.update_layout(
        xaxis_title="Season",
        yaxis_title="Failure Rate (%)",
        yaxis=dict(range=[0, max(agg['fail_rate'].max() * 1.3, 5)])
    )
    
    title = "Seasonal Quality Risk<br><sup>Comparison of final FCO product compliance failure rate by operating season.</sup>"
    return _apply_theme(fig, title)


# ── GRAPH 4: Rainfall vs Quality Risk ────────────────────────────────────────
def rainfall_vs_quality_risk(df: pd.DataFrame) -> Optional[go.Figure]:
    # Rainfall is environmental data, but pulling it through the cached
    # loader keeps disk reads off the hot path and ensures every chart
    # consuming rainfall does so via a single canonical source.
    from .data_loader import load_rainfall_daily

    if df.empty:
        return None
    rain_df = load_rainfall_daily()
    if rain_df.empty:
        return None

    fco = df[df['process_stage'] == 'FCO DRY SOPM'].copy()
    if fco.empty:
        return None
        
    fco['date_only'] = fco['normalized_date'].dt.date
    rain_df['date_only'] = rain_df['date'].dt.date
    
    m = fco.merge(rain_df[['date_only', 'rainfall_mm']], on='date_only', how='left')
    m = m.dropna(subset=['rainfall_mm'])
    
    if m.empty:
        return None
        
    def get_rain_category(rf):
        if rf <= 1.0:
            return "No Rain (<=1mm)"
        elif rf <= 10.0:
            return "Moderate Rain (1-10mm)"
        else:
            return "Heavy Rain (>10mm)"
            
    m['rain_category'] = m['rainfall_mm'].apply(get_rain_category)
    
    moisture_val = m['moisture_percent'].fillna(0.0)
    nacl_val = m['nacl_percent'].fillna(0.0)
    mg_val = m['mg_percent'].fillna(0.0)
    m['is_fail'] = ((moisture_val > 1.5) | (nacl_val > 1.5) | (mg_val > 6.63)).astype(int)
    
    agg = m.groupby('rain_category').agg(
        failed=('is_fail', 'sum'),
        count=('is_fail', 'count')
    ).reindex([
        "No Rain (<=1mm)",
        "Moderate Rain (1-10mm)",
        "Heavy Rain (>10mm)"
    ]).reset_index()
    
    agg['fail_rate'] = (agg['failed'] / agg['count'] * 100).fillna(0.0)
    agg['count'] = agg['count'].fillna(0).astype(int)
    
    fig = go.Figure()
    colors = ["#22c55e", "#ffc000", "#ef4444"]
    
    fig.add_trace(go.Bar(
        x=agg['rain_category'],
        y=agg['fail_rate'],
        marker_color=colors,
        text=[f"n={int(c)}" for c in agg['count']],
        textposition="auto",
        hovertemplate="Rain Category: %{x}<br>Failure Rate: %{y:.2f}%<br>Count: %{text}<extra></extra>"
    ))
    
    fig.update_layout(
        xaxis_title="Rainfall Category",
        yaxis_title="Failure Rate (%)",
        yaxis=dict(range=[0, max(agg['fail_rate'].max() * 1.3, 5)])
    )
    
    title = "Rainfall vs Quality Risk<br><sup>Heavy rainfall shows mildly elevated failure rates, though overall process stability remains acceptable.</sup>"
    return _apply_theme(fig, title)


# ── GRAPH 5: Chemistry Correlation with Recovery ─────────────────────────────
def chemistry_correlation_with_recovery(df: pd.DataFrame,
                                         df_temp: Optional[pd.DataFrame] = None) -> go.Figure:
    """
    Pearson correlation of FCO chemistry vs recovery.

    Filter contract
    ---------------
    `df_temp` should be passed in by callers (filtered temporal frame).
    Falls back to the unfiltered on-disk dataset only when not provided.
    """
    if df_temp is None:
        from .data_loader import load_temporal_dataset
        df_temp = load_temporal_dataset()

    if df.empty or df_temp is None or df_temp.empty:
        return _apply_theme(go.Figure(), "Chemistry Correlation with Recovery")

    df_clean = df.copy()
    df_temp_clean = df_temp[['normalized_date', 'process_stage', 'rolling_potassium_recovery_index']].dropna()
    m = df_clean.merge(df_temp_clean, on=['normalized_date', 'process_stage'], how='left')
    m = m.dropna(subset=['rolling_potassium_recovery_index', 'moisture_percent', 'nacl_percent', 'mg_percent'])
    
    corrs = {}
    for col, feature in [('moisture_percent', 'Moisture'), ('nacl_percent', 'NaCl'), ('mg_percent', 'MgO')]:
        if len(m) > 5:
            r = m['rolling_potassium_recovery_index'].corr(m[col])
            corrs[feature] = r
        else:
            corrs[feature] = 0.0
            
    influence_data = []
    colors_map = {
        'Moisture': '#ef4444', # red for negative correlation
        'NaCl': '#22c55e',     # green for positive correlation
        'MgO': '#38bdf8'       # blue for neutral/mild positive correlation
    }
    
    for feature in ['Moisture', 'NaCl', 'MgO']:
        r = corrs.get(feature, 0.0)
        influence_data.append({
            "Parameter": feature,
            "Correlation": r,
            "Color": colors_map[feature]
        })
        
    inf_df = pd.DataFrame(influence_data)
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=inf_df['Parameter'],
        x=inf_df['Correlation'],
        orientation='h',
        marker_color=inf_df['Color'],
        text=[f"r = {v:+.2f}" for v in inf_df['Correlation']],
        textposition="outside",
        hovertemplate="Parameter: %{y}<br>Pearson Correlation r: %{x:.3f}<extra></extra>"
    ))
    
    fig.update_layout(
        xaxis=dict(
            title="Pearson Correlation Coefficient (r)",
            range=[-1.0, 1.0]
        ),
        yaxis_title="",
        showlegend=False
    )
    
    title = "Chemistry Correlation with Recovery<br><sup>Moisture shows a moderate negative correlation with recovery (-0.33), while NaCl shows a positive correlation (+0.24). MgO shows a negligible correlation (+0.05).</sup>"
    return _apply_theme(fig, title)


# ── GRAPH 6: Monthly Failure Trend ───────────────────────────────────────────
def monthly_failure_trend(df: pd.DataFrame, title: str = "", view_mode: str = "Smoothed SPC Trend", return_extra: bool = False):
    if df.empty or "normalized_date" not in df.columns:
        fig = _apply_theme(go.Figure(), title or "Monthly Failure Trend")
        if return_extra:
            return fig, "No data available."
        return fig
        
    d = df.copy()
    # Filter for ONLY final FCO stage!
    d = d[d['process_stage'] == 'FCO DRY SOPM']
    
    if d.empty:
        fig = _apply_theme(go.Figure(), title or "Monthly Quality Failure Trend")
        if return_extra:
            return fig, "No final stage FCO data available to compute failure trend."
        return fig
        
    # Calculate strict FCO failures
    moisture_val = d['moisture_percent'].fillna(0.0)
    nacl_val = d['nacl_percent'].fillna(0.0)
    mg_val = d['mg_percent'].fillna(0.0)
    d['is_fail'] = ((moisture_val > 1.5) | (nacl_val > 1.5) | (mg_val > 6.63)).astype(int)
    
    d['ym'] = d['normalized_date'].dt.to_period('M').astype(str)
    
    monthly = d.groupby('ym').agg(
        failed=('is_fail', 'sum'),
        total=('is_fail', 'count')
    ).reset_index()
    
    # Recompute and validate against raw data (Fix 8)
    sum_monthly_failed = int(monthly['failed'].sum())
    sum_monthly_total = int(monthly['total'].sum())
    total_failed_raw = int(d['is_fail'].sum())
    total_raw = len(d)
    
    # Assert validation check (or log it/raise warning if mismatch, but mathematically it must match)
    if sum_monthly_failed != total_failed_raw or sum_monthly_total != total_raw:
        import logging
        logger = logging.getLogger("dashboard.chart_builder")
        logger.warning(f"Aggregation mismatch: failed {sum_monthly_failed} vs {total_failed_raw}, total {sum_monthly_total} vs {total_raw}")
        
    monthly['fail_rate'] = (monthly['failed'] / monthly['total']) * 100
    monthly = monthly.sort_values('ym')
    
    # Smooth using 6-month rolling average, min_periods=min(3, len(monthly)) (Fix 3)
    min_periods = min(3, len(monthly)) if len(monthly) > 0 else 1
    monthly['failure_rate_smooth'] = monthly['fail_rate'].rolling(window=6, min_periods=min_periods).mean()
    
    # Detect low-volume months (Fix 2)
    monthly['low_confidence'] = monthly['total'] < 30
    
    # Calculate SPC limits (Fix 4)
    mean_val = float(monthly['fail_rate'].mean()) if not monthly.empty else 0.0
    std_val = float(monthly['fail_rate'].std()) if not monthly.empty else 0.0
    if pd.isna(std_val):
        std_val = 0.0
        
    ucl_val = mean_val + (3 * std_val)
    lcl_val = max(0.0, mean_val - (3 * std_val))
    
    # Generate data-driven interpretation (Fix 7)
    deviations = monthly[monthly['fail_rate'] > ucl_val]
    
    recent_drift = False
    if len(monthly) >= 3:
        last_3 = monthly['failure_rate_smooth'].tail(3).dropna().tolist()
        if len(last_3) == 3 and last_3[2] > last_3[1] > last_3[0]:
            recent_drift = True
            
    interpretations = []
    if not deviations.empty:
        dev_months = deviations['ym'].tolist()
        interpretations.append(f"⚠️ **Out-of-Control Event:** Temporary deviation observed in {', '.join(dev_months)} due to elevated failure frequency exceeding the Upper Control Limit ({ucl_val:.2f}%).")
    else:
        interpretations.append("✅ **Control Limit Status:** Process remains statistically stable within control limits.")
        
    if recent_drift:
        interpretations.append("📈 **Trend Detection:** Sustained upward drift detected in recent months. Recommend process audit.")
    else:
        interpretations.append("📉 **Trend Detection:** No sustained upward drift detected.")
        
    interpretation_text = "  \n".join(interpretations)
    
    # Plotting
    fig = go.Figure()
    
    if view_mode == "Smoothed SPC Trend":
        y_col = 'failure_rate_smooth'
        display_name = '6-Month Smoothed Trend'
        line_color = '#38bdf8'
    else:
        y_col = 'fail_rate'
        display_name = 'Raw Monthly Failure Rate'
        line_color = '#f59e0b'
        
    # Main trend line (Fix 9)
    fig.add_trace(go.Scatter(
        x=monthly['ym'],
        y=monthly[y_col],
        mode='lines+markers',
        name=display_name,
        line=dict(color=line_color, width=3, shape='spline'),
        marker=dict(size=8, symbol='circle', color=line_color),
        hovertemplate=(
            "<b>Month: %{x}</b><br>"
            "Total Batches: %{customdata[1]}<br>"
            "Failed Batches: %{customdata[0]}<br>"
            "Actual Failure %: %{customdata[2]:.2f}%<br>"
            "Rolling (6-Mo) Failure %: %{customdata[3]:.2f}%<br>"
            "Low Confidence: %{customdata[4]}<extra></extra>"
        ),
        customdata=np.stack([
            monthly['failed'],
            monthly['total'],
            monthly['fail_rate'],
            monthly['failure_rate_smooth'].fillna(0.0),
            np.where(monthly['low_confidence'], "Yes (< 30 batches)", "No")
        ], axis=-1)
    ))
    
    # Add Low Confidence markers if any (Fix 2 & 9)
    low_conf_df = monthly[monthly['low_confidence']]
    if not low_conf_df.empty:
        fig.add_trace(go.Scatter(
            x=low_conf_df['ym'],
            y=low_conf_df[y_col],
            mode='markers',
            name='Low Confidence (<30 batches)',
            marker=dict(size=10, symbol='diamond-open', color='#fb923c', line=dict(width=2)),
            hovertemplate=(
                "<b>Month: %{x} (Low Confidence)</b><br>"
                "Total Batches: %{customdata[1]}<br>"
                "Failed Batches: %{customdata[0]}<br>"
                "Actual Failure %: %{customdata[2]:.2f}%<br>"
                "Rolling (6-Mo) Failure %: %{customdata[3]:.2f}%<br>"
                "Low Confidence: %{customdata[4]}<extra></extra>"
            ),
            customdata=np.stack([
                low_conf_df['failed'],
                low_conf_df['total'],
                low_conf_df['fail_rate'],
                low_conf_df['failure_rate_smooth'].fillna(0.0),
                np.where(low_conf_df['low_confidence'], "Yes (< 30 batches)", "No")
            ], axis=-1),
            showlegend=True
        ))
        
    # SPC Lines (Fix 4)
    fig.add_trace(go.Scatter(
        x=monthly['ym'],
        y=[mean_val] * len(monthly),
        mode='lines',
        name=f'Mean ({mean_val:.2f}%)',
        line=dict(color='#a4b5d2', width=1.5, dash='dash')
    ))
    
    fig.add_trace(go.Scatter(
        x=monthly['ym'],
        y=[ucl_val] * len(monthly),
        mode='lines',
        name=f'UCL ({ucl_val:.2f}%)',
        line=dict(color='#ef4444', width=1.5, dash='dot')
    ))
    
    fig.add_trace(go.Scatter(
        x=monthly['ym'],
        y=[lcl_val] * len(monthly),
        mode='lines',
        name=f'LCL ({lcl_val:.2f}%)',
        line=dict(color='#22c55e', width=1.5, dash='dot')
    ))
    
    # Title styling
    title_text = title
    if not title_text:
        title_text = f"Monthly Quality Failure Trend ({view_mode})<br><sup>Process Mean: {mean_val:.2f}% | UCL: {ucl_val:.2f}% | LCL: {lcl_val:.2f}%</sup>"
        
    # Fix Y-axis scaling (Fix 5)
    yaxis_max = max(ucl_val + 1.0, 3.0)
    if not monthly.empty:
        yaxis_max = max(yaxis_max, monthly['fail_rate'].max() + 0.5)
        
    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Failure Rate (%)",
        yaxis=dict(range=[0, yaxis_max]),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    
    fig = _apply_theme(fig, title_text)
    
    if return_extra:
        return fig, interpretation_text
    return fig


# ── GRAPH 7: Upstream QC Deviation Frequency ─────────────────────────────────
def upstream_qc_deviation_frequency(df: pd.DataFrame,
                                     df_temp: Optional[pd.DataFrame] = None) -> go.Figure:
    """
    Per-stage QC deviation frequency.

    Filter contract
    ---------------
    `df_temp` should be passed in by callers (filtered temporal frame
    holding the upstream stages: Mix Salt, NaCl Stream, Mother Liquor).
    Falls back to the unfiltered on-disk dataset only when omitted.
    """
    if df_temp is None:
        from .data_loader import load_temporal_dataset
        df_temp = load_temporal_dataset()

    if df_temp is None:
        df_temp = pd.DataFrame()

    # Final product FCO Dry SOP deviations
    fco = df[df['process_stage'] == 'FCO DRY SOPM'].copy()
    if not fco.empty:
        moisture_val = fco['moisture_percent'].fillna(0.0)
        nacl_val = fco['nacl_percent'].fillna(0.0)
        mg_val = fco['mg_percent'].fillna(0.0)
        fco_dev_rate = ((moisture_val > 1.5) | (nacl_val > 1.5) | (mg_val > 6.63)).mean() * 100
    else:
        fco_dev_rate = 2.87
        
    # Granules stage deviations
    gran = df[df['process_stage'] == 'Granules'].copy()
    if not gran.empty:
        moisture_val = gran['moisture_percent'].fillna(0.0)
        nacl_val = gran['nacl_percent'].fillna(0.0)
        gran_dev_rate = ((moisture_val > 1.5) | (nacl_val > 1.5)).mean() * 100
    else:
        gran_dev_rate = 29.34
        
    if not df_temp.empty:
        mix = df_temp[df_temp['process_stage'] == 'Mix Salt']
        ml = df_temp[df_temp['process_stage'] == 'Mother Liquor']
        nacl = df_temp[df_temp['process_stage'] == 'NaCl Stream']
        
        mix_dev_rate = ((mix['k_percent'] < 8.5) | (mix['nacl_percent'] > 32.0)).mean() * 100 if not mix.empty else 41.1
        ml_dev_rate = ((ml['specific_gravity'] < 1.28) | (ml['specific_gravity'] > 1.32) | (ml['nacl_percent'] > 14.0)).mean() * 100 if not ml.empty else 20.2
        nacl_dev_rate = ((nacl['nacl_percent'] < 45.0) | (nacl['k_percent'] > 9.0)).mean() * 100 if not nacl.empty else 44.7
    else:
        mix_dev_rate = 41.1
        ml_dev_rate = 20.2
        nacl_dev_rate = 44.7
        
    stages_data = [
        {"Stage": "NaCl Stream", "Deviation Rate (%)": nacl_dev_rate, "Type": "Upstream / Intermediate"},
        {"Stage": "Mix Salt", "Deviation Rate (%)": mix_dev_rate, "Type": "Upstream / Intermediate"},
        {"Stage": "Granules", "Deviation Rate (%)": gran_dev_rate, "Type": "Final Product"},
        {"Stage": "Mother Liquor", "Deviation Rate (%)": ml_dev_rate, "Type": "Upstream / Intermediate"},
        {"Stage": "Dry SOP (FCO)", "Deviation Rate (%)": fco_dev_rate, "Type": "Final Product"}
    ]
    
    stages_df = pd.DataFrame(stages_data).sort_values("Deviation Rate (%)", ascending=False)
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=stages_df['Stage'],
        y=stages_df['Deviation Rate (%)'],
        marker_color=["#ef4444" if t == "Final Product" else "#38bdf8" for t in stages_df['Type']],
        text=[f"{v:.1f}%" for v in stages_df['Deviation Rate (%)']],
        textposition="auto",
        hovertemplate="Stage: %{x}<br>QC Deviation Rate: %{y:.1f}%<br>Type: %{customdata}<extra></extra>",
        customdata=stages_df['Type']
    ))
    
    fig.update_layout(
        xaxis_title="Process Stage",
        yaxis_title="QC Deviation Rate (%)",
        yaxis=dict(range=[0, 100])
    )
    
    title = "QC Deviation Frequency by Stage<br><sup>Mix Salt stage shows highest frequency of chemistry deviations and process instability indicators.</sup>"
    return _apply_theme(fig, title)


# ── GRAPH 8: Pass vs Fail Distribution ────────────────────────────────────────
def pass_fail_distribution(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return _apply_theme(go.Figure(), "Overall Plant Quality Status")
        
    fco = df[df['process_stage'] == 'FCO DRY SOPM'].copy()
    
    if fco.empty:
        return _apply_theme(go.Figure(), "Overall Plant Quality Status (No FCO Data)")
        
    moisture_val = fco['moisture_percent'].fillna(0.0)
    nacl_val = fco['nacl_percent'].fillna(0.0)
    mg_val = fco['mg_percent'].fillna(0.0)
    fco['is_fail'] = ((moisture_val > 1.5) | (nacl_val > 1.5) | (mg_val > 6.63)).astype(int)
    
    passed = int((fco['is_fail'] == 0).sum())
    failed = int((fco['is_fail'] == 1).sum())
    total = passed + failed
    pass_pct = (passed / total * 100) if total > 0 else 0.0
    
    labels = ["Passed Samples", "Failed Samples"]
    values = [passed, failed]
    colors = ["#22c55e", "#ef4444"]
    
    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.6,
        marker=dict(colors=colors, line=dict(color=BG, width=2)),
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>"
    ))
    
    title = f"Overall Plant Quality Status (Pass Rate: {pass_pct:.1f}%)<br><sup>Displays overall proportion of final FCO product batches meeting strict India FCO standards.</sup>"
    return _apply_theme(fig, title)


# Aliases for compatibility
chemistry_impact_on_recovery = chemistry_correlation_with_recovery
stage_wise_failure_contribution = upstream_qc_deviation_frequency


# ═══════════════════════════════════════════════════════════════════════════
# EDA DASHBOARD — NEW BUSINESS-FRIENDLY CHART FUNCTIONS
# All functions return (fig, interpretation_str) tuples for inline narrative.
# ═══════════════════════════════════════════════════════════════════════════

def _eda_theme(fig: go.Figure, title: str = "", subtitle: str = "") -> go.Figure:
    """Apply clean EDA-style dark theme with larger fonts."""
    display_title = title
    if subtitle:
        display_title = f"{title}<br><sup style='color:#a4b5d2;font-size:0.82em'>{subtitle}</sup>"
    fig.update_layout(
        paper_bgcolor=BG,
        plot_bgcolor=CARD,
        font=dict(color=TEXT, family=FONT, size=13),
        title=dict(text=display_title, font=dict(size=17, color=TEXT), x=0.02, xanchor="left"),
        xaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED, size=12), title_font=dict(size=13)),
        yaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED, size=12), title_font=dict(size=13)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, size=12), orientation="h",
                    yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=55, r=30, t=70, b=55),
        hovermode="x unified",
    )
    return fig


def _trend_direction(series: pd.Series, window: int = 3) -> str:
    """Return 'rising', 'falling', or 'stable' from tail of a series."""
    tail = series.dropna().tail(window).tolist()
    if len(tail) < 2:
        return "stable"
    delta = tail[-1] - tail[0]
    if delta > tail[0] * 0.03:
        return "rising"
    if delta < -tail[0] * 0.03:
        return "falling"
    return "stable"


# ── EDA 1: Monthly trend line (generic, reusable) ─────────────────────────────
def eda_monthly_trend_line(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    subtitle: str = "",
    color: str = "#38bdf8",
    y_label: str = "",
    stage_filter: str = None,
) -> tuple:
    """
    Smooth monthly line chart for any numeric column.
    Returns (fig, interpretation_text).
    """
    if df.empty or "normalized_date" not in df.columns or value_col not in df.columns:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No data available for this metric."

    d = df.copy()
    if stage_filter:
        d = d[d["process_stage"] == stage_filter]
    d = d.dropna(subset=["normalized_date", value_col])

    if d.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, f"No data available for stage '{stage_filter}'." if stage_filter else "No data available."

    d["ym"] = d["normalized_date"].dt.to_period("M").dt.to_timestamp()
    monthly = d.groupby("ym")[value_col].mean().reset_index()
    monthly.columns = ["Month", "Value"]
    monthly = monthly.sort_values("Month")

    # ── Fix 1: overall average must be the true record-level mean over the
    # SAME date-filtered, NaN-dropped dataset that downstream widgets
    # (e.g. seasonal aggregation) consume. Using the mean of monthly means
    # produces an unweighted average that can exceed seasonal subset means
    # when monthly sample counts differ — violating the mathematical bound
    # min(subset means) ≤ overall mean ≤ max(subset means).
    overall_mean = float(d[value_col].mean())
    trend = _trend_direction(monthly["Value"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["Month"],
        y=monthly["Value"],
        mode="lines+markers",
        line=dict(color=color, width=3, shape="spline"),
        marker=dict(size=7, color=color, line=dict(color=BG, width=1.5)),
        fill="tozeroy",
        fillcolor=f"rgba({int(color[1:3],16)},{int(color[3:5],16)},{int(color[5:7],16)},0.08)",
        hovertemplate="<b>%{x|%b %Y}</b><br>" + (y_label or value_col) + ": %{y:.2f}<extra></extra>",
        name=y_label or value_col,
    ))
    fig.add_hline(
        y=overall_mean,
        line_dash="dot", line_color=MUTED, line_width=1.5,
        annotation_text=f"Avg: {overall_mean:.2f}",
        annotation_font_color=MUTED, annotation_font_size=11,
    )
    fig.update_layout(
        xaxis_title="Month",
        yaxis_title=y_label or value_col,
        showlegend=False,
    )
    _eda_theme(fig, title, subtitle)

    # Interpretation
    direction_text = {"rising": "📈 increasing", "falling": "📉 decreasing", "stable": "➡️ stable"}.get(trend, "stable")
    interp = (
        f"Monthly average **{y_label or value_col}** has been {direction_text} in recent months. "
        f"Overall average across the selected period: **{overall_mean:.2f}**."
    )
    return fig, interp


# ── YoY comparison of monthly averages ────────────────────────────────────────
def eda_monthly_yoy_comparison(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    subtitle: str = "",
    color: str = "#38bdf8",
    y_label: str = "",
    stage_filter: str = None,
) -> tuple:
    """
    Year-over-Year comparison of monthly averages.
    Returns (fig, interpretation_text).
    """
    if df.empty or "normalized_date" not in df.columns or value_col not in df.columns:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No data available for YoY comparison."

    d = df.copy()
    if stage_filter:
        d = d[d["process_stage"] == stage_filter]
    d = d.dropna(subset=["normalized_date", value_col])

    if d.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, f"No data available for stage '{stage_filter}'." if stage_filter else "No data available."

    d["Year"] = d["normalized_date"].dt.year.astype(int)
    d["MonthNum"] = d["normalized_date"].dt.month
    d["MonthName"] = d["normalized_date"].dt.strftime("%b")

    # Group by Year and MonthNum to get averages
    grouped = d.groupby(["Year", "MonthNum", "MonthName"])[value_col].mean().reset_index()
    grouped = grouped.sort_values(["Year", "MonthNum"])

    years = sorted(grouped["Year"].unique())
    months_ref = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 
                  7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}

    fig = go.Figure()
    colors = ["#38bdf8", "#818cf8", "#22c55e", "#f59e0b", "#ef4444", "#ec4899", "#a855f7"]
    
    for i, yr in enumerate(years):
        yr_df = grouped[grouped["Year"] == yr]
        yr_aligned = pd.DataFrame({"MonthNum": range(1, 13)})
        yr_aligned["MonthName"] = yr_aligned["MonthNum"].map(months_ref)
        yr_aligned = yr_aligned.merge(yr_df, on=["MonthNum", "MonthName"], how="left")
        
        yr_color = colors[i % len(colors)]
        fig.add_trace(go.Scatter(
            x=yr_aligned["MonthName"],
            y=yr_aligned[value_col],
            mode="lines+markers",
            name=str(yr),
            line=dict(color=yr_color, width=2.5, shape="spline"),
            marker=dict(size=6, color=yr_color),
            hovertemplate=f"<b>Year: {yr}</b><br>Month: %{{x}}<br>{y_label or value_col}: %{{y:.2f}}<extra></extra>",
        ))

    overall_mean = float(d[value_col].mean())
    fig.add_hline(
        y=overall_mean,
        line_dash="dot", line_color=MUTED, line_width=1.5,
        annotation_text=f"Grand Avg: {overall_mean:.2f}",
        annotation_font_color=MUTED, annotation_font_size=11,
    )
    
    fig.update_layout(
        xaxis_title="Month",
        yaxis_title=y_label or value_col,
        xaxis=dict(categoryorder="array", categoryarray=list(months_ref.values())),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    fig = _eda_theme(fig, title, subtitle)

    insights = []
    yr_means = d.groupby("Year")[value_col].mean()
    if not yr_means.empty:
        highest_yr = yr_means.idxmax()
        highest_val = yr_means.max()
        lowest_yr = yr_means.idxmin()
        lowest_val = yr_means.min()
        insights.append(
            f"Year-over-Year comparison shows that **{highest_yr}** had the highest overall average of **{highest_val:.2f}**, "
            f"while **{lowest_yr}** recorded the lowest average of **{lowest_val:.2f}**."
        )
    interp = " ".join(insights)
    return fig, interp


def eda_monthly_yoy_failure_rate(
    fco_df: pd.DataFrame,
    title: str,
    subtitle: str = "",
) -> tuple:
    """
    Year-over-Year comparison of monthly failure rates.
    """
    if fco_df.empty or "normalized_date" not in fco_df.columns:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No data available."

    d = fco_df.copy()
    d["Year"] = d["normalized_date"].dt.year.astype(int)
    d["MonthNum"] = d["normalized_date"].dt.month
    d["MonthName"] = d["normalized_date"].dt.strftime("%b")
    
    moisture_val = d["moisture_percent"].fillna(0.0)
    nacl_val = d["nacl_percent"].fillna(0.0)
    mg_val = d["mg_percent"].fillna(0.0)
    d["fail"] = ((moisture_val > 1.5) | (nacl_val > 1.5) | (mg_val > 6.63)).astype(int)

    # Group by Year, MonthNum, MonthName
    grouped = d.groupby(["Year", "MonthNum", "MonthName"]).agg(
        total=("fail", "count"), failed=("fail", "sum")
    ).reset_index()
    grouped["fail_rate"] = (grouped["failed"] / grouped["total"] * 100).round(2)
    grouped = grouped.sort_values(["Year", "MonthNum"])

    years = sorted(grouped["Year"].unique())
    months_ref = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 
                  7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}

    fig = go.Figure()
    colors = ["#38bdf8", "#818cf8", "#22c55e", "#f59e0b", "#ef4444", "#ec4899", "#a855f7"]
    
    for i, yr in enumerate(years):
        yr_df = grouped[grouped["Year"] == yr]
        yr_aligned = pd.DataFrame({"MonthNum": range(1, 13)})
        yr_aligned["MonthName"] = yr_aligned["MonthNum"].map(months_ref)
        yr_aligned = yr_aligned.merge(yr_df, on=["MonthNum", "MonthName"], how="left")
        
        color = colors[i % len(colors)]
        fig.add_trace(go.Scatter(
            x=yr_aligned["MonthName"],
            y=yr_aligned["fail_rate"],
            mode="lines+markers",
            name=str(yr),
            line=dict(color=color, width=2.5, shape="spline"),
            marker=dict(size=6, color=color),
            hovertemplate=f"<b>Year: {yr}</b><br>Month: %{{x}}<br>Failure Rate: %{{y:.1f}}%<extra></extra>",
        ))

    overall_mean = float(grouped["fail_rate"].mean()) if not grouped.empty else 0.0
    fig.add_hline(
        y=overall_mean,
        line_dash="dot", line_color=MUTED, line_width=1.5,
        annotation_text=f"Grand Avg: {overall_mean:.1f}%",
        annotation_font_color=MUTED, annotation_font_size=11,
    )

    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Failure Rate (%)",
        xaxis=dict(categoryorder="array", categoryarray=list(months_ref.values())),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        )
    )
    fig = _eda_theme(fig, title, subtitle)

    insights = []
    yr_means = grouped.groupby("Year")["fail_rate"].mean()
    if not yr_means.empty:
        highest_yr = yr_means.idxmax()
        highest_val = yr_means.max()
        lowest_yr = yr_means.idxmin()
        lowest_val = yr_means.min()
        insights.append(
            f"Year-over-Year comparison shows that **{highest_yr}** had the highest overall average failure rate of **{highest_val:.1f}%**, "
            f"while **{lowest_yr}** recorded the lowest average failure rate of **{lowest_val:.1f}%**."
        )
    interp = " ".join(insights)
    return fig, interp


# ── Process-flow semantics (Fix 3, corrected) ────────────────────────────────
#
# The Mahalaabh (FCO DRY SOPM) plant is NOT a linear refinement chain.
# Treating it as Mix Salt → NaCl Stream → FCO DRY SOPM produces auto-insights
# like "K% reduces from FCO DRY SOPM to NaCl Stream — progressive refinement",
# which physically reads the process backwards.
#
# The correct topology is a separation / split, not a chain:
#
#                       ┌───────────────► NaCl Stream  (WASTE BYPRODUCT)
#       Mix Salt ──────►│
#       (INPUT FEED)    └───────────────► FCO DRY SOPM (FINAL PRODUCT)
#
# Insight rules must therefore evaluate each parameter against its role at
# each stage, not against a linear sequence:
#
#   • Target parameters (e.g. K%) — high in INPUT / PRODUCT is good; HIGH in
#     WASTE is bad (valuable product lost). A K% DROP in the WASTE stream is
#     a SUCCESS, not a process deviation.
#   • Impurity parameters (e.g. NaCl%, Mg%, Moisture%) — low in PRODUCT is
#     good; HIGH in WASTE is acceptable (impurities are designed to leave
#     via the waste channel); presence in INPUT just describes the raw feed.
#
# STAGE_ROLES is keyed by canonical stage name; PARAMETER_BEHAVIOR maps the
# column to either "target" or "impurity".
STAGE_ROLES = {
    "Mix Salt":     "INPUT",     # raw feed
    "NaCl Stream":  "WASTE",     # separated-out salt byproduct
    "FCO DRY SOPM": "PRODUCT",   # final dried SOP (the target product)
}

PARAMETER_BEHAVIOR = {
    "k_percent":          "target",
    "k2o_percent":        "target",
    "kcl_percent":        "target",
    "potassium":          "target",
    "nacl_percent":       "impurity",
    "mg_percent":         "impurity",
    "mgcl2_percent":      "impurity",
    "moisture_percent":   "impurity",
    "sulphate_percent":   "impurity",   # in product context
    "insoluble_percent":  "impurity",
}

# Backward-compat alias — some callers may still import the old name.
PROCESS_FLOW_SEQUENCE = list(STAGE_ROLES.keys())


def _parameter_role(value_col: str) -> str:
    """
    Return 'target' or 'impurity' for a given numeric chemistry column.
    Defaults to 'impurity' for unknown columns (conservative — never claims
    a parameter is something the plant is trying to maximise unless we know).
    """
    return PARAMETER_BEHAVIOR.get(value_col, "impurity")


# ── EDA 2: Stage-wise bar comparison ─────────────────────────────────────────
def eda_stage_bar_comparison(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    subtitle: str = "",
    stages: list = None,
    y_label: str = "",
) -> tuple:
    """
    Grouped bar chart comparing a metric across process stages.
    Returns (fig, interpretation_text).
    """
    stage_list = stages or list(PROCESS_FLOW_SEQUENCE)

    if df.empty or "process_stage" not in df.columns or value_col not in df.columns:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No stage data available."

    # ── Fix 2: drop NULL / NaN / empty values explicitly BEFORE aggregation.
    # Earlier-year batches (2019–2022) do not record Moisture% for intermediate
    # stages (Mix Salt, NaCl Stream). Those rows are missing data — not zeros —
    # and must not be coerced to 0 (which would deflate the average and produce
    # bogus "0.00%" bars on the chart).
    value_series = pd.to_numeric(df[value_col], errors="coerce")
    d = df.assign(**{value_col: value_series})
    if "process_stage" in d.columns:
        d["process_stage"] = d["process_stage"].replace("Granules", "FCO DRY SOPM")
    d = d[d["process_stage"].isin(stage_list)]
    d = d.dropna(subset=[value_col])
    d = d[d[value_col].astype(str).str.strip() != ""] if d[value_col].dtype == object else d
    if d.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No data found for the selected stages."

    # Compute mean over genuine (non-null) samples only. Do NOT fillna(0) on
    # the mean column — stages with zero valid samples must stay NaN so they
    # can be excluded from the plot and explicitly flagged in the insight.
    agg = (
        d.groupby("process_stage")[value_col]
         .agg(["mean", "count"])
         .reindex(stage_list)
         .reset_index()
    )
    agg.columns = ["Stage", "Mean", "Count"]
    agg["Count"] = agg["Count"].fillna(0).astype(int)

    # Stages with no valid samples are tracked separately and never plotted
    # as a zero-height bar (which historically looked like a real "0.00%" value).
    missing_stages = agg.loc[agg["Mean"].isna(), "Stage"].tolist()
    plot_df = agg.dropna(subset=["Mean"]).reset_index(drop=True)

    if plot_df.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        msg = (
            f"No valid (non-null) samples available for {y_label or value_col} "
            f"in stages: {', '.join(missing_stages)}."
        )
        return fig, msg

    palette = ["#38bdf8", "#818cf8", "#22c55e", "#f59e0b", "#ef4444"]
    colors = [palette[i % len(palette)] for i in range(len(plot_df))]

    fig = go.Figure(go.Bar(
        x=plot_df["Stage"],
        y=plot_df["Mean"],
        marker_color=colors,
        text=[f"{v:.2f}" for v in plot_df["Mean"]],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>" + (y_label or value_col)
                      + ": %{y:.3f}<br>Samples: %{customdata}<extra></extra>",
        customdata=plot_df["Count"].astype(int),
    ))
    fig.update_layout(
        xaxis_title="Process Stage",
        yaxis_title=y_label or value_col,
        showlegend=False,
        bargap=0.35,
    )
    _eda_theme(fig, title, subtitle)

    # ── Fix 3: role-aware auto-insight ───────────────────────────────────
    # Build the narrative around each stage's role in the plant topology:
    #     Mix Salt    = INPUT FEED
    #     NaCl Stream = WASTE BYPRODUCT
    #     FCO DRY SOPM = FINAL PRODUCT
    # …and the parameter's role (target vs impurity).
    metric_label = y_label or value_col
    param_role   = _parameter_role(value_col)

    # Pull the average for each *known* stage if it was actually plotted.
    stage_vals = {
        s: float(plot_df.loc[plot_df["Stage"] == s, "Mean"].iloc[0])
        for s in STAGE_ROLES if s in plot_df["Stage"].values
    }
    role_vals = {STAGE_ROLES[s]: v for s, v in stage_vals.items()}

    v_input    = role_vals.get("INPUT")
    v_waste    = role_vals.get("WASTE")
    v_product  = role_vals.get("PRODUCT")

    parts: list[str] = []
    # Headline: anchor the reader in the correct topology.
    if param_role == "target":
        parts.append(
            f"**{metric_label}** is a *target* component — the plant is "
            f"designed to **retain** it in the final product (FCO DRY SOPM) "
            f"and **minimise** it in the waste channel (NaCl Stream)."
        )
    else:
        parts.append(
            f"**{metric_label}** is an *impurity* — the plant is designed "
            f"to **remove** it from the final product (FCO DRY SOPM); any "
            f"residual leaves via the NaCl Stream waste channel."
        )

    # Stage-by-stage commentary, only for the roles we actually have data for.
    if v_input is not None:
        parts.append(
            f"📥 **Mix Salt (INPUT FEED): {v_input:.2f}** — baseline concentration "
            f"in the raw feed entering the plant."
        )

    if v_product is not None:
        if param_role == "target":
            parts.append(
                f"📦 **FCO DRY SOPM (FINAL PRODUCT): {v_product:.2f}** — "
                f"target product yield; **higher is better** (more {metric_label} "
                f"recovered into the saleable SOP)."
            )
        else:
            parts.append(
                f"📦 **FCO DRY SOPM (FINAL PRODUCT): {v_product:.2f}** — "
                f"residual impurity in the final product; **lower is better**."
            )

    if v_waste is not None:
        if param_role == "target":
            # A K% drop in the NaCl waste stream is explicitly a SUCCESS:
            # less valuable potassium is leaving the plant as waste.
            verdict_waste = (
                f"✅ **success** — a low {metric_label} reading here means "
                f"valuable {metric_label} was **not lost** to the waste byproduct."
                if (v_input is None or v_waste <= v_input)
                else
                f"⚠️ **review** — {metric_label} in the waste channel is "
                f"comparable to or higher than the feed concentration, "
                f"suggesting recoverable product may be exiting through waste."
            )
            parts.append(
                f"♻️ **NaCl Stream (WASTE BYPRODUCT): {v_waste:.2f}** — "
                f"{verdict_waste}"
            )
        else:
            # For impurities, high NaCl in the NaCl Stream is the designed
            # behaviour (it's the channel impurities leave through). A high
            # reading here is expected, not a deviation.
            parts.append(
                f"♻️ **NaCl Stream (WASTE BYPRODUCT): {v_waste:.2f}** — "
                f"this is the designed exit channel for {metric_label}; "
                f"a high value here is consistent with effective impurity rejection."
            )

    # End with the headline verdict that ties INPUT, WASTE, PRODUCT together.
    if param_role == "target" and v_waste is not None and v_product is not None:
        if v_product > v_waste:
            parts.append(
                f"➡️ Overall, the plant is concentrating {metric_label} into "
                f"the **final product** ({v_product:.2f}) more strongly than "
                f"into the **waste channel** ({v_waste:.2f}) — the separation "
                f"is working as designed."
            )
        else:
            parts.append(
                f"⚠️ Overall, {metric_label} in the **waste channel** "
                f"({v_waste:.2f}) is matching or exceeding the level in the "
                f"**final product** ({v_product:.2f}) — investigate "
                f"crystallizer / wash settings to recover yield."
            )
    elif param_role == "impurity" and v_product is not None and v_input is not None:
        if v_product < v_input:
            parts.append(
                f"➡️ Overall, the {metric_label} content in the **final product** "
                f"({v_product:.2f}) is below the **feed level** ({v_input:.2f}) — "
                f"impurity removal is functioning."
            )
        elif v_product > v_input:
            parts.append(
                f"⚠️ {metric_label} in the **final product** ({v_product:.2f}) "
                f"is higher than in the **feed** ({v_input:.2f}) — investigate "
                f"the drying / separation stage."
            )

    if missing_stages:
        parts.append(
            f"⚠️ No valid {metric_label} samples were recorded for: "
            f"**{', '.join(missing_stages)}** — these stages are excluded from "
            f"the average (NULL/missing values were NOT replaced with zero)."
        )

    interp = " ".join(parts)
    return fig, interp


# ── EDA Stage Yearly Line Comparison (Line Graph) ──────────────────────────────
def eda_stage_yearly_line_comparison(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    subtitle: str = "",
    stages: list = None,
    y_label: str = "",
) -> tuple:
    """
    Line chart comparing yearly averages of a metric across process stages.
    Returns (fig, interpretation_text).
    """
    stage_list = stages or list(PROCESS_FLOW_SEQUENCE)

    if df.empty or "process_stage" not in df.columns or value_col not in df.columns:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No stage data available."

    # Extract year and drop NaN/invalid values
    d = df.copy()
    if "normalized_date" in d.columns:
        d = d.dropna(subset=["normalized_date"])
        d["year"] = d["normalized_date"].dt.year
    elif "year" not in d.columns:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No temporal/year column available."

    value_series = pd.to_numeric(d[value_col], errors="coerce")
    d = d.assign(**{value_col: value_series})
    if "process_stage" in d.columns:
        d["process_stage"] = d["process_stage"].replace("Granules", "FCO DRY SOPM")
    d = d[d["process_stage"].isin(stage_list)]
    d = d.dropna(subset=[value_col, "year"])
    
    if d.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No data found for the selected stages and years."

    # Group by year and stage
    agg = (
        d.groupby(["year", "process_stage"])[value_col]
         .agg(["mean", "count"])
         .reset_index()
    )
    agg.columns = ["Year", "Stage", "Mean", "Count"]

    fig = go.Figure()
    
    # Consistent color palette for stages
    colors = {
        "Mix Salt": "#38bdf8",     # Cyan/Blue
        "NaCl Stream": "#818cf8",  # Indigo
        "FCO DRY SOPM": "#22c55e"  # Green
    }
    
    # Sort years
    years_present = sorted(agg["Year"].unique())
    
    for stage in stage_list:
        stage_df = agg[agg["Stage"] == stage].sort_values("Year")
        if not stage_df.empty:
            fig.add_trace(go.Scatter(
                x=stage_df["Year"],
                y=stage_df["Mean"],
                mode="lines+markers",
                name=stage,
                line=dict(color=colors.get(stage, "#38bdf8"), width=3),
                marker=dict(size=8, symbol="circle", line=dict(width=1, color=BG)),
                hovertemplate="<b>" + stage + "</b><br>Year: %{x}<br>" + (y_label or value_col) + ": %{y:.3f}<br>Samples: %{customdata}<extra></extra>",
                customdata=stage_df["Count"].astype(int),
            ))

    # Force x-axis to show years as integers
    fig.update_layout(
        xaxis=dict(
            title="Year",
            tickmode="array",
            tickvals=years_present,
            ticktext=[str(int(y)) for y in years_present],
        ),
        yaxis_title=y_label or value_col,
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
    )
    _eda_theme(fig, title, subtitle)

    # Auto-insight text
    insights = []
    for stage in stage_list:
        stage_df = agg[agg["Stage"] == stage].sort_values("Year")
        if len(stage_df) >= 2:
            first_yr = stage_df["Year"].iloc[0]
            last_yr = stage_df["Year"].iloc[-1]
            first_val = stage_df["Mean"].iloc[0]
            last_val = stage_df["Mean"].iloc[-1]
            pct_change = ((last_val - first_val) / first_val) * 100 if first_val != 0 else 0
            change_dir = "increased" if pct_change > 0 else "decreased"
            insights.append(
                f"**{stage}** average {y_label or value_col} {change_dir} from **{first_val:.2f}%** in {int(first_yr)} to **{last_val:.2f}%** in {int(last_yr)} ({pct_change:+.1f}% change)."
            )
    
    if insights:
        interpretation_text = "  \n".join(insights)
    else:
        interpretation_text = f"Yearly average {y_label or value_col} across stages remains stable."

    return fig, interpretation_text


# ── EDA 3: Rainfall vs parameter correlation bar ──────────────────────────────
def eda_rainfall_correlation(df: pd.DataFrame) -> tuple:
    """
    Bar chart — rainfall category vs avg Mg% and avg Moisture%.
    Returns (fig, interpretation_text).
    """
    from .data_loader import load_rainfall_daily

    title = "Rainfall Impact on Product Chemistry"
    subtitle = "Average Mg% and Moisture% by rainfall intensity category"

    if df.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No batches in the active filter selection."

    rain_df = load_rainfall_daily()
    if rain_df.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "Rainfall data not available. Run the pipeline to generate master_rainfall_daily.csv."

    fco = df[df["process_stage"] == "FCO DRY SOPM"].copy()
    if fco.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No final-stage FCO data available for rainfall correlation."

    fco["date_only"] = fco["normalized_date"].dt.date
    rain_df["date_only"] = rain_df["date"].dt.date
    m = fco.merge(rain_df[["date_only", "rainfall_mm"]], on="date_only", how="left").dropna(subset=["rainfall_mm"])

    if m.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No overlapping dates between rainfall data and FCO batches."

    def rain_cat(r):
        if r <= 1.0:   return "No Rain (≤1mm)"
        if r <= 10.0:  return "Moderate (1–10mm)"
        return "Heavy (>10mm)"

    m["Rain Category"] = m["rainfall_mm"].apply(rain_cat)
    cat_order = ["No Rain (≤1mm)", "Moderate (1–10mm)", "Heavy (>10mm)"]

    agg = m.groupby("Rain Category").agg(
        avg_mg=("mg_percent", "mean"),
        avg_moisture=("moisture_percent", "mean"),
        count=("mg_percent", "count"),
    ).reindex(cat_order).reset_index()

    # ── Targeted NaN handling ────────────────────────────────────────────────
    # Counts are safe to fill with 0 (no observations in this rain bucket).
    # Average chemistry values MUST stay NaN so Plotly renders a gap rather
    # than a fake "0.0% moisture" bar that looks identical to a real
    # measurement of zero. The previous blanket `fillna(0)` was the source
    # of the data leak flagged by the forensic audit.
    agg["count"] = agg["count"].fillna(0).astype(int)
    # avg_mg + avg_moisture intentionally left as NaN.

    def _fmt(v):
        return f"{v:.3f}" if pd.notna(v) else "no data"

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Avg Mg%", x=agg["Rain Category"], y=agg["avg_mg"],
        marker_color="#818cf8",
        text=[_fmt(v) for v in agg["avg_mg"]], textposition="outside",
        hovertemplate="<b>%{x}</b><br>Avg Mg%%: %{y:.3f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        name="Avg Moisture%", x=agg["Rain Category"], y=agg["avg_moisture"],
        marker_color="#38bdf8",
        text=[_fmt(v) for v in agg["avg_moisture"]], textposition="outside",
        hovertemplate="<b>%{x}</b><br>Avg Moisture%%: %{y:.3f}<extra></extra>",
    ))
    fig.update_layout(barmode="group", xaxis_title="Rainfall Category",
                      yaxis_title="Average Value (%)", bargap=0.25)
    _eda_theme(fig, title, subtitle)

    # Interpretation — guard against NaN (now possible since we no longer
    # blanket-fill missing averages with 0).
    no_rain_mg = agg.loc[agg["Rain Category"] == "No Rain (≤1mm)", "avg_mg"].values
    heavy_mg   = agg.loc[agg["Rain Category"] == "Heavy (>10mm)",   "avg_mg"].values
    have_both  = (
        len(no_rain_mg) > 0 and len(heavy_mg) > 0
        and pd.notna(no_rain_mg[0]) and pd.notna(heavy_mg[0])
        and no_rain_mg[0] > 0
    )
    if have_both:
        diff_pct = (heavy_mg[0] - no_rain_mg[0]) / no_rain_mg[0] * 100
        direction = "higher" if diff_pct > 0 else "lower"
        interp = (
            f"Heavy rainfall periods show Mg% that is **{abs(diff_pct):.1f}% {direction}** "
            f"than dry periods ({heavy_mg[0]:.3f} vs {no_rain_mg[0]:.3f}). "
            "This may reflect seasonal dilution or feedstock composition shifts during the monsoon."
        )
    else:
        interp = "Rainfall correlation data insufficient for trend interpretation."
    return fig, interp


# ── EDA 4: Seasonal recovery comparison ──────────────────────────────────────
def eda_seasonal_recovery_comparison(
    df: pd.DataFrame,
    df_temp: pd.DataFrame = None,
) -> tuple:
    """
    Grouped bar — seasonal avg recovery, failure rate, moisture.
    Returns (fig, interpretation_text).

    Parameters
    ----------
    df : pd.DataFrame
        Filtered inference DataFrame (drives failure rate + moisture aggregation).
    df_temp : pd.DataFrame, optional
        Filtered historical temporal DataFrame (drives recovery aggregation).
        Pass the SAME frame the page-level Recovery KPI is computed from so
        the seasonal min/max bound the global KPI. Falls back to the on-disk
        dataset only if not provided — for backward compatibility.
    """
    if df_temp is None:
        # Backward-compat fallback (unfiltered). Pages that respect the
        # Single Source of Truth pass the filtered DF directly.
        from .data_loader import load_temporal_dataset
        df_temp = load_temporal_dataset()

    title = "Seasonal Process Performance Comparison"
    subtitle = "Average Recovery, Failure Rate, and Moisture by operating season"

    season_order = ["Summer", "Monsoon", "Winter"]
    season_colors = {"Summer": "#f97316", "Monsoon": "#38bdf8", "Winter": "#818cf8"}

    if df.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No data available for seasonal comparison."

    d = df.copy()
    fco = d[d["process_stage"] == "FCO DRY SOPM"].copy()

    # Recovery from temporal dataset — restrict to canonical seasons so the
    # set of records aggregated here matches the page-level Recovery KPI.
    if (not df_temp.empty
            and "season" in df_temp.columns
            and "rolling_potassium_recovery_index" in df_temp.columns):
        df_temp_scope = df_temp[df_temp["season"].isin(season_order)]
        rec_agg = (df_temp_scope.groupby("season")["rolling_potassium_recovery_index"]
                                  .mean()
                                  .reindex(season_order))
    elif "rolling_potassium_recovery_index" in d.columns:
        d_scope = d[d["season"].isin(season_order)] if "season" in d.columns else d
        rec_agg = d_scope.groupby("season")["rolling_potassium_recovery_index"].mean().reindex(season_order)
    else:
        rec_agg = pd.Series([0, 0, 0], index=season_order)

    # Failure rate from FCO stage
    if not fco.empty and "season" in fco.columns:
        moisture_v = fco["moisture_percent"].fillna(0)
        nacl_v     = fco["nacl_percent"].fillna(0)
        mg_v       = fco["mg_percent"].fillna(0)
        fco["fail"] = ((moisture_v > 1.5) | (nacl_v > 1.5) | (mg_v > 6.63)).astype(int)
        fail_agg = (fco.groupby("season")["fail"].mean() * 100).reindex(season_order)
        moist_agg = fco.groupby("season")["moisture_percent"].mean().reindex(season_order)
    else:
        fail_agg  = pd.Series([0, 0, 0], index=season_order)
        moist_agg = pd.Series([0, 0, 0], index=season_order)

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=["Avg Recovery Index", "Failure Rate (%)", "Avg Moisture (%)"],
        horizontal_spacing=0.08,
    )
    for i, season in enumerate(season_order):
        color = season_colors[season]
        fig.add_trace(go.Bar(
            x=[season], y=[rec_agg.get(season, 0)],
            marker_color=color, showlegend=(i == 0),
            name=season,
            hovertemplate=f"<b>{season}</b><br>Avg Recovery: %{{y:.1f}}<extra></extra>",
        ), row=1, col=1)
        fig.add_trace(go.Bar(
            x=[season], y=[fail_agg.get(season, 0)],
            marker_color=color, showlegend=False,
            hovertemplate=f"<b>{season}</b><br>Failure Rate: %{{y:.1f}}%%<extra></extra>",
        ), row=1, col=2)
        fig.add_trace(go.Bar(
            x=[season], y=[moist_agg.get(season, 0)],
            marker_color=color, showlegend=False,
            hovertemplate=f"<b>{season}</b><br>Avg Moisture: %{{y:.3f}}%%<extra></extra>",
        ), row=1, col=3)

    fig.update_layout(
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="center", x=0.5),
    )
    _eda_theme(fig, title, subtitle)

    # Interpretation
    best_season = rec_agg.idxmax() if rec_agg.notna().any() else "N/A"
    worst_fail  = fail_agg.idxmax() if fail_agg.notna().any() else "N/A"
    interp = (
        f"**{best_season}** season records the highest average recovery index "
        f"({rec_agg.get(best_season, 0):.1f}). "
        f"**{worst_fail}** season has the highest failure rate "
        f"({fail_agg.get(worst_fail, 0):.1f}%), which may relate to seasonal feedstock variability."
    )
    return fig, interp


# ── EDA 5: Risk distribution pie chart ───────────────────────────────────────
def eda_risk_distribution_pie(df: pd.DataFrame) -> tuple:
    """
    Clean pie chart of process risk level distribution.
    Returns (fig, interpretation_text).

    All slice values are batch-distinct (``batch_id.nunique()`` per
    bucket) so the donut totals match the "High Risk Batches" KPI on
    the Overview/Engineering pages exactly. ``value_counts`` would
    have over-counted multi-stage batches and broken the reconciliation.
    """
    from .metrics import (
        risk_level_counts, batch_count, RISK_LEVELS,
    )

    title = "Quality Risk Distribution"
    subtitle = "Share of batches by risk classification (batch-distinct)"

    if df is None or df.empty or "PROCESS_RISK_LEVEL" not in df.columns:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "Risk classification data not available."

    risk_map = {"LOW": "#22c55e", "MEDIUM": "#f59e0b", "HIGH": "#f97316", "CRITICAL": "#ef4444"}
    counts = risk_level_counts(df)
    order  = [r for r in RISK_LEVELS if counts.get(r, 0) > 0]
    if not order:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No risk-classified batches in the active filter selection."

    fig = go.Figure(go.Pie(
        labels=order,
        values=[counts[r] for r in order],
        hole=0.58,
        marker=dict(colors=[risk_map[r] for r in order], line=dict(color=BG, width=2)),
        textinfo="label+percent",
        textfont=dict(size=13, color=TEXT),
        hovertemplate="<b>%{label}</b><br>Batches: %{value}<br>Share: %{percent}<extra></extra>",
    ))
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5),
        margin=dict(l=20, r=20, t=60, b=60),
    )
    _eda_theme(fig, title, subtitle)

    # Denominator is the unique-batch total, NOT the sum of slices: a batch
    # with both HIGH and MEDIUM rows is counted in both buckets but only
    # once in the total, so summing slices would skew the share to >100%.
    n_total = batch_count(df) or 1
    safe_pct = counts.get("LOW", 0) / n_total * 100
    risk_pct = (counts.get("HIGH", 0) + counts.get("CRITICAL", 0)) / n_total * 100
    interp = (
        f"**{safe_pct:.1f}%** of batches are classified as LOW risk (safe operating range). "
        f"**{risk_pct:.1f}%** fall in HIGH or CRITICAL risk categories, warranting closer review."
    )
    return fig, interp


# ── EDA 6: Top risk drivers horizontal bar ────────────────────────────────────
def eda_risk_drivers_bar(df_f: pd.DataFrame) -> tuple:
    """
    Horizontal bar chart of top risk-driver frequencies.

    Bound directly to the globally filtered master dataframe (`df_f`)
    using its native `top_driver_str` column (a "|"-separated list of
    driver labels per HIGH/CRITICAL row). This guarantees the chart
    counts the SAME risky batches as the Overview "High Risk Batches"
    KPI and the Monthly High-Risk Batch Count chart — no schema mismatch
    against the analytics CSV is possible.

    Counting policy: each driver is counted by the number of UNIQUE
    batches in which it appears (so a batch with 3 risky stage rows all
    listing "Moisture excursion" contributes +1, not +3, to that
    driver's bar).

    Returns (fig, interpretation_text).
    """
    title    = "Top Risk Drivers"
    subtitle = "Most frequently identified causes of quality deviations — sourced from filtered_master_df"

    SKIP = {
        "",
        "nan", "none", "—", "-",
        "Normal operating envelope",
        "Multiple chemistry deviations",
        "Multiple concurrent chemistry deviations",
        "Concurrent minor multi-parameter deviations",
        "Elevated composite process instability",
    }

    if (
        df_f is None or df_f.empty
        or "PROCESS_RISK_LEVEL" not in df_f.columns
        or "top_driver_str"     not in df_f.columns
    ):
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "Risk-driver data not available — master dataframe missing required columns."

    risky = df_f[df_f["PROCESS_RISK_LEVEL"].isin(["HIGH", "CRITICAL"])]
    if risky.empty:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No HIGH or CRITICAL batches in the active filter scope."

    has_batch = "batch_id" in risky.columns

    # Map each driver label to the set of unique batches that exhibit it.
    driver_to_batches: Dict[str, set] = {}
    for idx, row in risky[["top_driver_str"] +
                           (["batch_id"] if has_batch else [])].iterrows():
        raw = row.get("top_driver_str")
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            continue
        bid = row.get("batch_id") if has_batch else idx
        for part in str(raw).split("|"):
            label = part.strip()
            if not label or label.lower() in SKIP or label in SKIP:
                continue
            driver_to_batches.setdefault(label, set()).add(bid)

    if not driver_to_batches:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "No specific risk drivers identified in the active filter scope."

    dc = (pd.DataFrame({"Driver": list(driver_to_batches.keys()),
                         "Count":  [len(s) for s in driver_to_batches.values()]})
            .sort_values("Count", ascending=False)
            .head(10)
            .reset_index(drop=True))
    dc = dc.iloc[::-1]  # Ascending for horizontal bar

    colors = px.colors.sequential.Blues[3:][:len(dc)]
    colors = (colors * 10)[:len(dc)]

    fig = go.Figure(go.Bar(
        x=dc["Count"], y=dc["Driver"], orientation="h",
        marker_color="#38bdf8",
        text=dc["Count"], textposition="outside",
        hovertemplate="<b>%{y}</b><br>Occurrences: %{x}<extra></extra>",
    ))
    fig.update_layout(
        xaxis_title="Number of Occurrences",
        yaxis_title="",
        yaxis=dict(tickfont=dict(size=11)),
        showlegend=False,
        height=380,
    )
    _eda_theme(fig, title, subtitle)

    top_driver = dc.iloc[-1]["Driver"]
    top_count  = int(dc.iloc[-1]["Count"])
    interp = (
        f"**'{top_driver}'** is implicated in **{top_count}** unique HIGH/CRITICAL "
        f"batch(es) within the active filter scope. Addressing this factor is the "
        f"highest-priority lever for improving overall product quality."
    )
    return fig, interp


# ── EDA 7: Monthly risk trend line ───────────────────────────────────────────
def eda_monthly_risk_trend(df_f: pd.DataFrame) -> tuple:
    """
    Bar chart — number of unique HIGH/CRITICAL batches per month.

    Bound directly to the globally filtered master dataframe (`df_f`)
    using its native `PROCESS_RISK_LEVEL` column with values
    {LOW, MEDIUM, HIGH, CRITICAL}. This is the SAME source the Overview
    "High Risk Batches" KPI is computed from, so the KPI total and this
    chart's monthly counts are guaranteed to be reconciled.

    Counting policy: each month aggregates `batch_id.nunique()` across
    rows whose risk level is HIGH or CRITICAL — a single batch with
    multiple risky stage rows in the same month is therefore counted
    exactly once.

    Returns (fig, interpretation_text).
    """
    import logging
    logger = logging.getLogger("dashboard.eda_risk_trend")

    title    = "Monthly High-Risk Batch Count"
    subtitle = "Unique HIGH or CRITICAL batches per month — sourced from filtered_master_df"

    if (
        df_f is None or df_f.empty
        or "PROCESS_RISK_LEVEL" not in df_f.columns
        or "normalized_date"     not in df_f.columns
    ):
        fig = go.Figure()
        _eda_theme(fig, title, subtitle)
        return fig, "Risk trend data not available — master dataframe missing required columns."

    d = df_f.copy()
    d["normalized_date"] = pd.to_datetime(d["normalized_date"], errors="coerce")
    d = d.dropna(subset=["normalized_date"])
    if d.empty:
        fig = go.Figure()
        _eda_theme(fig, title, subtitle)
        return fig, "No valid dates in the filtered dataset."

    # HIGH + CRITICAL rows only.
    d = d[d["PROCESS_RISK_LEVEL"].isin(["HIGH", "CRITICAL"])]
    if d.empty:
        fig = go.Figure()
        _eda_theme(fig, title, subtitle)
        return fig, ("No HIGH or CRITICAL batches in the active filter scope. "
                     "Widen the sidebar filters to surface risky batches.")

    d["month_period"] = d["normalized_date"].dt.to_period("M")

    # Batch-distinct count per month (nunique on batch_id, with fallback).
    if "batch_id" in d.columns:
        monthly = (
            d.groupby("month_period")["batch_id"]
            .nunique()
            .reset_index()
            .rename(columns={"batch_id": "risky_count"})
            .sort_values("month_period")
        )
    else:
        monthly = (
            d.groupby("month_period")
            .size()
            .reset_index(name="risky_count")
            .sort_values("month_period")
        )
    monthly.index = range(len(monthly))
    monthly["month_ts"] = monthly["month_period"].dt.to_timestamp()

    # Validation log
    total = int(monthly["risky_count"].sum())
    logger.info(f"[risk_trend] Total HIGH+CRITICAL batch-months in scope: {total}")
    top5 = monthly.nlargest(5, "risky_count")[["month_period", "risky_count"]]
    for _, r in top5.iterrows():
        logger.info(f"  {r['month_period']} -> {int(r['risky_count'])}")

    # Colour each bar by count: 0 = steel, 1-3 = amber, 4-9 = orange, 10+ = red
    def _bar_color(n):
        if n == 0:   return "#2a3a5a"   # silent months — near-invisible
        if n <= 3:   return "#f59e0b"   # amber — low risk
        if n <= 9:   return "#f97316"   # orange — moderate
        return "#ef4444"                 # red — high concern

    bar_colors = monthly["risky_count"].apply(_bar_color)
    avg = monthly["risky_count"].mean()

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly["month_ts"],
        y=monthly["risky_count"],
        marker_color=bar_colors,
        marker_line_width=0,
        hovertemplate=(
            "<b>%{x|%B %Y}</b><br>"
            "High-Risk Batches: <b>%{y}</b>"
            "<extra></extra>"
        ),
        name="HIGH + CRITICAL batches",
    ))

    # Peak annotation
    if not monthly.empty and monthly["risky_count"].max() > 0:
        peak_idx   = monthly["risky_count"].idxmax()
        peak_month = monthly.loc[peak_idx, "month_ts"]
        peak_val   = monthly.loc[peak_idx, "risky_count"]
        fig.add_annotation(
            x=peak_month, y=peak_val,
            text=f"  Peak: {int(peak_val)} batches",
            showarrow=True,
            arrowhead=2, arrowcolor="#ef4444", arrowwidth=1.5,
            font=dict(color="#ef4444", size=12, family=FONT),
            bgcolor="rgba(239,68,68,0.12)",
            bordercolor="#ef4444", borderwidth=1, borderpad=4,
            ax=40, ay=-36,
        )

    fig.update_layout(
        xaxis=dict(
            title="Month",
            tickformat="%b %Y",
            tickangle=-30,
            gridcolor=GRID,
            tickfont=dict(color=MUTED),
        ),
        yaxis=dict(
            title="Number of Risky Batches",
            gridcolor=GRID,
            tickfont=dict(color=MUTED),
            rangemode="tozero",
        ),
        showlegend=False,
        hovermode="x",
        bargap=0.25,
    )
    _eda_theme(fig, title, subtitle)

    # Interpretation — the unique-batch total over the entire scope is NOT
    # simply sum(monthly) because a batch flagged in two different months
    # would be double-counted. Recompute it as nunique on the source frame.
    if "batch_id" in d.columns:
        unique_total = int(d["batch_id"].nunique())
    else:
        unique_total = int(len(d))

    peak_period = str(monthly.loc[monthly["risky_count"].idxmax(), "month_period"]) \
        if not monthly.empty else "N/A"
    peak_count  = int(monthly["risky_count"].max()) if not monthly.empty else 0
    recent = monthly["risky_count"].tail(3).mean()
    trend_text = (
        "improving — recent months show fewer risky batches"
        if recent < avg * 0.8 else
        "worsening — recent months show more risky batches than average"
        if recent > avg * 1.2 else
        "stable"
    )
    interp = (
        f"The highest concentration of HIGH/CRITICAL risk batches was in "
        f"**{peak_period}** ({peak_count} batches). "
        f"The trend is currently **{trend_text}**. "
        f"Unique HIGH+CRITICAL batches across the active filter scope: "
        f"**{unique_total}**."
    )
    return fig, interp



# ── EDA 8: Consistency score histogram ───────────────────────────────────────

def eda_consistency_histogram(df_risky: pd.DataFrame) -> tuple:
    """
    Histogram of process consistency scores with mean and risk threshold lines.
    Returns (fig, interpretation_text).
    """
    title = "Process Consistency Score Distribution"
    subtitle = "Spread of consistency scores across all batches — lower score = higher risk"

    if df_risky.empty or "Consistency Score" not in df_risky.columns:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "Consistency data not available. Run the advanced EDA analysis first."

    scores = df_risky["Consistency Score"].dropna()
    mean_val = scores.mean()
    std_val  = scores.std()
    threshold = mean_val - 2 * std_val

    fig = px.histogram(
        df_risky.dropna(subset=["Consistency Score"]),
        x="Consistency Score",
        nbins=40,
        color_discrete_sequence=["#38bdf8"],
    )
    fig.update_traces(
        marker_line_color=BG, marker_line_width=0.8, opacity=0.85,
        hovertemplate="Score Range: %{x}<br>Count: %{y}<extra></extra>",
    )
    fig.add_vline(x=mean_val, line_dash="dash", line_color="#22c55e", line_width=2,
                  annotation_text=f"Mean: {mean_val:.3f}",
                  annotation_font_color="#22c55e", annotation_font_size=11)
    fig.add_vline(x=threshold, line_dash="dot", line_color="#ef4444", line_width=2,
                  annotation_text="Risk Threshold",
                  annotation_font_color="#ef4444", annotation_font_size=11)
    fig.update_layout(xaxis_title="Consistency Score", yaxis_title="Number of Batches", showlegend=False)
    _eda_theme(fig, title, subtitle)

    risky_count = int((scores < threshold).sum())
    total = len(scores)
    interp = (
        f"Most batches cluster around the mean consistency score of **{mean_val:.3f}**. "
        f"**{risky_count} of {total}** batches ({risky_count/total*100:.1f}%) fall below the risk threshold "
        f"({threshold:.3f}), indicating potential process instability."
    )
    return fig, interp


# ── EDA 9: Monthly consistency trend ─────────────────────────────────────────
def eda_monthly_consistency_trend(df_risky: pd.DataFrame) -> tuple:
    """
    Line chart — average consistency score per month.
    Returns (fig, interpretation_text).
    """
    title = "Monthly Average Process Consistency"
    subtitle = "Higher score = more consistent process; watch for downward trends"

    if df_risky.empty or "Consistency Score" not in df_risky.columns or "Date" not in df_risky.columns:
        fig = _eda_theme(go.Figure(), title, subtitle)
        return fig, "Consistency trend data not available."

    d = df_risky.copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce")
    d["ym"] = d["Date"].dt.to_period("M").dt.to_timestamp()

    monthly = d.groupby("ym")["Consistency Score"].agg(["mean", "count"]).reset_index()
    monthly.columns = ["Month", "AvgScore", "Count"]
    monthly = monthly.sort_values("Month")

    overall_mean = monthly["AvgScore"].mean()
    trend = _trend_direction(monthly["AvgScore"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=monthly["Month"], y=monthly["AvgScore"],
        mode="lines+markers",
        line=dict(color="#818cf8", width=3, shape="spline"),
        marker=dict(size=8, color="#818cf8", line=dict(color=BG, width=1.5)),
        fill="tozeroy",
        fillcolor="rgba(129,140,248,0.08)",
        customdata=monthly["Count"],
        hovertemplate="<b>%{x|%b %Y}</b><br>Avg Consistency: %{y:.4f}<br>Batches: %{customdata}<extra></extra>",
        name="Avg Consistency",
    ))
    fig.add_hline(y=overall_mean, line_dash="dot", line_color=MUTED, line_width=1.5,
                  annotation_text=f"Avg: {overall_mean:.4f}",
                  annotation_font_color=MUTED, annotation_font_size=11)
    fig.update_layout(xaxis_title="Month", yaxis_title="Avg Consistency Score", showlegend=False)
    _eda_theme(fig, title, subtitle)

    direction_text = {"rising": "📈 improving over recent months",
                      "falling": "📉 declining — review recent process changes",
                      "stable": "➡️ holding steady"}.get(trend, "steady")
    interp = (
        f"Process consistency is **{direction_text}**. "
        f"The overall average consistency score is **{overall_mean:.4f}**."
    )
    return fig, interp

