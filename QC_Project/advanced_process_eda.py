"""
advanced_process_eda.py
=======================
Production-Grade Industrial Process Intelligence Engine

Transforms the refined process analytics dataset into a complete
industrial process understanding layer:
  - Long-term trend analysis (2019-2026)
  - Seasonal process intelligence
  - FCO compliance forensics
  - Process stability & drift characterization
  - Statistical root-cause discovery
  - Anomaly detection
  - Raw material quality intelligence
  - Executive insight generation

Source : D:/manthan new/QC_Project/output/refined_analytics/process_analytics_dataset_readable.csv
Outputs: D:/manthan new/QC_Project/output/advanced_eda/
"""

import os
import sys
import logging
import datetime
import warnings
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns

from scipy import stats
from scipy.stats import pearsonr, spearmanr, kruskal, mannwhitneyu
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
SOURCE_FILE = Path(
    r"D:\manthan new\QC_Project\output\refined_analytics"
    r"\process_analytics_dataset_readable.csv"
)
OUTPUT_DIR  = Path(r"D:\manthan new\QC_Project\output\advanced_eda")
PLOTS_DIR   = OUTPUT_DIR / "plots"
LOG_FILE    = OUTPUT_DIR / "advanced_eda_log.txt"

# ─────────────────────────────────────────────────────────────────────────────
# FCO COMPLIANCE STANDARDS (Indian FCO DRY SOPM / SOP-M Specification)
# ─────────────────────────────────────────────────────────────────────────────
FCO_K2O_MIN      = 23.0
FCO_NACL_MAX     = 1.5
FCO_MGO_MAX      = 11.0
FCO_MOISTURE_MAX = 1.5

# ─────────────────────────────────────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────────────────────────────────────
INDUSTRIAL_PALETTE = {
    "primary":   "#1F3864",
    "secondary": "#2E75B6",
    "accent":    "#ED7D31",
    "success":   "#70AD47",
    "danger":    "#FF0000",
    "warning":   "#FFC000",
    "neutral":   "#7F7F7F",
    "light":     "#D6DCE4",
}
SEASON_COLORS = {
    "Summer":  "#ED7D31",
    "Monsoon": "#2E75B6",
    "Winter":  "#70AD47",
}
STAGE_COLORS = {
    "Mix Salt":     "#1F3864",
    "Mother Liquor":"#2E75B6",
    "NaCl Stream":  "#70AD47",
    "FCO DRY SOPM": "#ED7D31",
    "Granules":     "#9E480E",
}

plt.rcParams.update({
    "figure.dpi":        150,
    "savefig.dpi":       200,
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "axes.spines.right": False,
    "axes.spines.top":   False,
    "figure.facecolor":  "white",
    "axes.facecolor":    "#F8F9FB",
    "axes.grid":         True,
    "grid.alpha":        0.4,
    "grid.linestyle":    "--",
})

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("AdvancedEDA")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

logger = setup_logging()

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STATE (populated progressively by each step)
# ─────────────────────────────────────────────────────────────────────────────
INSIGHTS       = []     # list of insight strings
PLOTS_SAVED    = []     # list of saved plot paths
REPORT_SHEETS  = {}     # {sheet_name: dataframe}
ANOMALY_COUNTS = {}     # populated in Step H
TREND_SUMMARIES= {}     # populated in Step C


def _save_plot(fig: plt.Figure, name: str) -> Path:
    """Save figure and register it."""
    path = PLOTS_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    PLOTS_SAVED.append(path)
    logger.info(f"    [plot] {name}.png")
    return path


def _xl_header(ws, headers: list, row: int = 1):
    """Write header row with industrial styling."""
    hdr_fill = PatternFill("solid", fgColor="1F3864")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    thin     = Side(style="thin", color="CCCCCC")
    border   = Border(left=thin, right=thin, top=thin, bottom=thin)
    center   = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for c_i, h in enumerate(headers, 1):
        cell = ws.cell(row=row, column=c_i, value=h)
        cell.fill, cell.font, cell.border, cell.alignment = hdr_fill, hdr_font, border, center


def _xl_rows(ws, df: pd.DataFrame, start_row: int = 2):
    """Write dataframe rows with alternating fill."""
    thin   = Side(style="thin", color="CCCCCC")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    center = Alignment(vertical="center", wrap_text=True)
    alt    = ["EEF2FF", "FFFFFF"]
    for r_i, row in enumerate(dataframe_to_rows(df, index=False, header=False), start_row):
        for c_i, val in enumerate(row, 1):
            cell = ws.cell(row=r_i, column=c_i, value=val)
            cell.fill   = PatternFill("solid", fgColor=alt[(r_i - start_row) % 2])
            cell.border = border
            cell.alignment = center


def _add_insight(tag: str, text: str):
    INSIGHTS.append(f"[{tag}] {text}")
    logger.info(f"  INSIGHT [{tag}]: {text}")


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """Return column if exists, else empty series."""
    return df[name] if name in df.columns else pd.Series(dtype=float)


def _valid(s: pd.Series) -> pd.Series:
    return s.dropna()


# ─────────────────────────────────────────────────────────────────────────────
# STEP A — LOAD & VALIDATE DATASET
# ─────────────────────────────────────────────────────────────────────────────
def load_and_validate_dataset() -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("STEP A  Load & Validate Dataset")
    logger.info("=" * 70)

    df = pd.read_csv(SOURCE_FILE, low_memory=False)
    logger.info(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # Parse date column
    date_col = "Date"
    if date_col in df.columns:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.sort_values(date_col).reset_index(drop=True)
        logger.info(f"Date range: {df[date_col].min().date()} to {df[date_col].max().date()}")

    # Standardise chain yield column names (arrow corruption fix)
    rename_map = {}
    for col in df.columns:
        if "???" in col:
            clean = col.replace("???", "->")
            rename_map[col] = clean
    if rename_map:
        df.rename(columns=rename_map, inplace=True)
        logger.info(f"Fixed {len(rename_map)} corrupted column names (arrow encoding)")

    logger.info(f"Process stages: {df['Process Stage'].value_counts().to_dict()}")
    logger.info(f"Years present : {sorted(df['Year'].dropna().unique().tolist())}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP B-PREP — BUILD ANALYSIS-READY DATASET
# ─────────────────────────────────────────────────────────────────────────────
def build_analysis_ready_dataset(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("STEP B-PREP  Build Analysis-Ready Dataset")
    logger.info("=" * 70)

    total = len(df)

    # Filter: exclude year 2027+ (future/invalid dates) as proxy for invalid_date_flag
    df = df[df["Year"] <= 2026].copy()
    excluded_future = total - len(df)
    logger.info(f"Excluded {excluded_future} rows with Year > 2026 (future/invalid dates)")

    # Drop rows with no date
    before = len(df)
    df = df.dropna(subset=["Date"]).copy()
    excluded_nodate = before - len(df)
    if excluded_nodate:
        logger.info(f"Excluded {excluded_nodate} rows with null Date")

    # Compute FCO Pass Flag from product chemistry
    fco_cols = ["Final K2O (%)", "Final NaCl (%)", "Final MgO (%)", "Final Moisture (%)"]
    available_fco = [c for c in fco_cols if c in df.columns]
    if len(available_fco) >= 2:
        df["FCO_PASS_FLAG"] = (
            (df.get("Final K2O (%)",     pd.Series([np.nan]*len(df), index=df.index)) >= FCO_K2O_MIN)
            & (df.get("Final NaCl (%)",  pd.Series([np.nan]*len(df), index=df.index)) <= FCO_NACL_MAX)
            & (df.get("Final MgO (%)",   pd.Series([np.nan]*len(df), index=df.index)) <= FCO_MGO_MAX)
            & (df.get("Final Moisture (%)", pd.Series([np.nan]*len(df), index=df.index)) <= FCO_MOISTURE_MAX)
        )
        # Only meaningful where Final K2O (%) exists
        mask_no_final = df["Final K2O (%)"].isna()
        df.loc[mask_no_final, "FCO_PASS_FLAG"] = np.nan
        n_pass = df["FCO_PASS_FLAG"].sum()
        n_fail = (df["FCO_PASS_FLAG"] == False).sum()
        logger.info(f"FCO Pass Flag computed: PASS={int(n_pass)}, FAIL={int(n_fail)}, no-data={mask_no_final.sum()}")
    else:
        df["FCO_PASS_FLAG"] = np.nan
        logger.warning("FCO chemistry columns not found — FCO_PASS_FLAG set to NaN")

    # Season label for rows where missing
    if "Season" not in df.columns:
        df["Season"] = np.where(df.get("Is Monsoon", False), "Monsoon",
                        np.where(df.get("Is Summer", False), "Summer", "Winter"))

    logger.info(f"Analysis-ready dataset: {len(df):,} rows")
    logger.info(f"Rows excluded total   : {total - len(df)}")
    logger.info(f"Seasons distribution  : {df['Season'].value_counts().to_dict()}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP B — DATASET HEALTH ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def analyze_dataset_health(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP B  Dataset Health Analysis")
    logger.info("=" * 70)

    wb = Workbook()

    # ── Sheet 1: Null Analysis ──────────────────────────────────────────────
    null_df = pd.DataFrame({
        "Column":        df.columns.tolist(),
        "Dtype":         [str(df[c].dtype) for c in df.columns],
        "Non-Null Count":[df[c].notna().sum() for c in df.columns],
        "Null Count":    [df[c].isna().sum()  for c in df.columns],
        "Null %":        [(df[c].isna().mean()*100).round(2) for c in df.columns],
        "Unique Values": [df[c].nunique(dropna=True) for c in df.columns],
        "Sparsity":      [("High (>50%)" if df[c].isna().mean()>0.5
                           else "Medium (20-50%)" if df[c].isna().mean()>0.2
                           else "Low (<20%)")
                          for c in df.columns],
    }).sort_values("Null %", ascending=False)

    ws1 = wb.active
    ws1.title = "Null Analysis"
    _xl_header(ws1, list(null_df.columns))
    _xl_rows(ws1, null_df)
    for i, w in enumerate([35,12,16,12,10,16,20], 1):
        ws1.column_dimensions[get_column_letter(i)].width = w

    # ── Sheet 2: Numerical Distribution ────────────────────────────────────
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    desc = df[num_cols].describe(percentiles=[.05,.25,.5,.75,.95]).T.round(4)
    desc.insert(0, "Column", desc.index)
    desc.reset_index(drop=True, inplace=True)

    ws2 = wb.create_sheet("Distributions")
    _xl_header(ws2, list(desc.columns))
    _xl_rows(ws2, desc)
    for i in range(1, len(desc.columns)+1):
        ws2.column_dimensions[get_column_letter(i)].width = 16
    ws2.column_dimensions["A"].width = 40

    # ── Sheet 3: Feature Quality ────────────────────────────────────────────
    quality_rows = []
    for col in num_cols:
        s = df[col].dropna()
        if len(s) < 5:
            quality_rows.append({
                "Column": col, "Count": len(s), "Coverage %": round(len(s)/len(df)*100,1),
                "Mean": np.nan, "Std": np.nan, "CV %": np.nan,
                "Skewness": np.nan, "Kurtosis": np.nan, "Quality": "Insufficient Data"
            })
            continue
        cv   = (s.std() / s.mean() * 100) if s.mean() != 0 else np.nan
        skew = s.skew()
        kurt = s.kurtosis()
        quality = ("Good" if abs(skew) < 1 and cv < 50 else
                   "Moderate" if abs(skew) < 2 else "Skewed/Sparse")
        quality_rows.append({
            "Column": col, "Count": len(s),
            "Coverage %": round(len(s)/len(df)*100, 1),
            "Mean": round(float(s.mean()), 4),
            "Std":  round(float(s.std()), 4),
            "CV %": round(float(cv), 2) if pd.notna(cv) else np.nan,
            "Skewness": round(float(skew), 3),
            "Kurtosis": round(float(kurt), 3),
            "Quality": quality,
        })
    fq_df = pd.DataFrame(quality_rows)

    ws3 = wb.create_sheet("Feature Quality")
    _xl_header(ws3, list(fq_df.columns))
    _xl_rows(ws3, fq_df)
    for i, w in enumerate([40,10,14,14,14,12,12,12,18], 1):
        ws3.column_dimensions[get_column_letter(i)].width = w

    wb.save(OUTPUT_DIR / "dataset_health_report.xlsx")
    logger.info("Saved: dataset_health_report.xlsx")

    # ── Compact feature quality summary ────────────────────────────────────
    wb2 = Workbook()
    ws = wb2.active
    ws.title = "Feature Quality Summary"
    summary = fq_df[fq_df["Coverage %"] > 5].copy()
    _xl_header(ws, list(summary.columns))
    _xl_rows(ws, summary)
    wb2.save(OUTPUT_DIR / "feature_quality_summary.xlsx")
    logger.info("Saved: feature_quality_summary.xlsx")

    # ── Sparsity plot ───────────────────────────────────────────────────────
    top_null = null_df[null_df["Null %"] > 0].head(30)
    if not top_null.empty:
        fig, ax = plt.subplots(figsize=(14, 7))
        colors = [INDUSTRIAL_PALETTE["danger"] if x > 90
                  else INDUSTRIAL_PALETTE["warning"] if x > 50
                  else INDUSTRIAL_PALETTE["secondary"]
                  for x in top_null["Null %"]]
        ax.barh(top_null["Column"], top_null["Null %"], color=colors, edgecolor="white")
        ax.axvline(90, color="red",    ls="--", lw=1.5, label="90% threshold")
        ax.axvline(50, color="orange", ls="--", lw=1.5, label="50% threshold")
        ax.set_xlabel("Null %", fontsize=12)
        ax.set_title("Feature Sparsity — Top 30 Columns with Missing Values", fontsize=14, pad=12)
        ax.legend(fontsize=9)
        fig.tight_layout()
        _save_plot(fig, "B_feature_sparsity")

    logger.info("Dataset health analysis complete")


# ─────────────────────────────────────────────────────────────────────────────
# STEP C — LONG-TERM PROCESS TREND ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def analyze_long_term_trends(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP C  Long-Term Process Trend Analysis (2019-2026)")
    logger.info("=" * 70)

    KPI_COLS = {
        "Rolling Potassium Recovery (%)": "Potassium Recovery Index",
        "NaCl Removal Efficiency (%)":    "NaCl Removal Efficiency (%)",
        "Batch Stability Score":          "Process Stability Score",
        "Process Drift Score":            "Process Drift Score",
        "Impurity Variability Index":     "Impurity Variability Index",
        "Final K2O (%)":                  "Final K2O (%)",
        "Final NaCl (%)":                 "Final NaCl (%)",
        "Mg (%)":                         "Upstream Mg (%)",
        "NaCl (%)":                       "Upstream NaCl (%)",
    }

    valid_kpis = {k: v for k, v in KPI_COLS.items() if k in df.columns}

    # Yearly aggregation
    yearly = df.groupby("Year")[list(valid_kpis.keys())].agg(["mean","std","count"]).round(4)
    yearly.columns = [f"{k[0]} ({k[1]})" for k in yearly.columns]
    yearly = yearly.reset_index()

    # ── Plot 1: Multi-KPI yearly trend ─────────────────────────────────────
    kpi_list = [k for k in valid_kpis if k in df.columns]
    n_plots  = len(kpi_list)
    n_cols   = 3
    n_rows   = int(np.ceil(n_plots / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 4 * n_rows))
    axes = axes.flatten()
    years_sorted = sorted(df["Year"].dropna().unique().astype(int))

    for i, kpi in enumerate(kpi_list):
        ax   = axes[i]
        s    = df.groupby("Year")[kpi].agg(["mean", "std"]).reindex(years_sorted)
        yrs  = s.index.astype(int)
        mn   = s["mean"]
        sd   = s["std"].fillna(0)

        ax.fill_between(yrs, mn - sd, mn + sd, alpha=0.15,
                        color=INDUSTRIAL_PALETTE["secondary"])
        ax.plot(yrs, mn, "o-", color=INDUSTRIAL_PALETTE["primary"],
                linewidth=2, markersize=6)

        # Trend line
        valid_mask = mn.notna()
        if valid_mask.sum() >= 3:
            xi = np.array(yrs)[valid_mask]
            yi = mn[valid_mask].values
            slope, intercept, r, p, _ = stats.linregress(xi, yi)
            ax.plot(yrs, slope * np.array(yrs) + intercept, "--",
                    color=INDUSTRIAL_PALETTE["accent"], linewidth=1.5,
                    label=f"Trend r={r:.2f}, p={p:.3f}")
            direction = "improving" if slope > 0 else "degrading"
            if abs(slope) > 0.001 * np.nanmean(yi):
                TREND_SUMMARIES[kpi] = {
                    "slope": round(slope, 6), "r": round(r, 3), "p": round(p, 4),
                    "direction": direction
                }
                _add_insight("TREND",
                    f"{kpi} shows {direction} trend "
                    f"(slope={slope:+.4f}/yr, r={r:.2f}, p={p:.3f})")

        ax.set_title(valid_kpis[kpi], fontsize=11, fontweight="bold")
        ax.set_xlabel("Year")
        ax.set_ylabel(valid_kpis[kpi])
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        ax.legend(fontsize=7)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Long-Term KPI Trends — 2019 to 2026", fontsize=16, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save_plot(fig, "C_long_term_kpi_trends")

    # ── Plot 2: Yearly KPI comparison bar chart (Final K2O and NaCl) ───────
    if "Final K2O (%)" in df.columns and "Final NaCl (%)" in df.columns:
        yr_fco = df.dropna(subset=["Final K2O (%)"]).groupby("Year")[
            ["Final K2O (%)", "Final NaCl (%)"]].mean().reindex(years_sorted).reset_index()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        x = np.arange(len(yr_fco))
        w = 0.6
        ax1.bar(x, yr_fco["Final K2O (%)"], width=w,
                color=INDUSTRIAL_PALETTE["secondary"], edgecolor="white")
        ax1.axhline(FCO_K2O_MIN, color="red", ls="--", lw=2, label=f"FCO Min {FCO_K2O_MIN}%")
        ax1.set_xticks(x); ax1.set_xticklabels(yr_fco["Year"].astype(int), rotation=45)
        ax1.set_title("Avg Final K2O (%) by Year", fontweight="bold")
        ax1.set_ylabel("Final K2O (%)")
        ax1.legend()

        ax2.bar(x, yr_fco["Final NaCl (%)"], width=w,
                color=INDUSTRIAL_PALETTE["accent"], edgecolor="white")
        ax2.axhline(FCO_NACL_MAX, color="red", ls="--", lw=2, label=f"FCO Max {FCO_NACL_MAX}%")
        ax2.set_xticks(x); ax2.set_xticklabels(yr_fco["Year"].astype(int), rotation=45)
        ax2.set_title("Avg Final NaCl (%) by Year", fontweight="bold")
        ax2.set_ylabel("Final NaCl (%)")
        ax2.legend()

        fig.suptitle("Yearly Product Quality vs FCO Standards", fontsize=14, fontweight="bold")
        fig.tight_layout()
        _save_plot(fig, "C_yearly_fco_product_quality")

    # ── Plot 3: Rolling 90-day trend for K recovery ─────────────────────────
    kpi_ts = "Rolling Potassium Recovery (%)"
    if kpi_ts in df.columns:
        ts = df.set_index("Date")[kpi_ts].dropna().sort_index()
        ts_monthly = ts.resample("ME").mean()

        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(ts_monthly.index, ts_monthly.values,
                color=INDUSTRIAL_PALETTE["secondary"], lw=1.5, label="Monthly Mean")
        roll = ts_monthly.rolling(6, min_periods=3).mean()
        ax.plot(roll.index, roll.values,
                color=INDUSTRIAL_PALETTE["accent"], lw=2.5, label="6-Month Rolling Mean")

        # Year boundaries
        for yr in range(2020, 2027):
            ax.axvline(pd.Timestamp(f"{yr}-01-01"),
                       color="gray", ls=":", lw=1, alpha=0.6)
            ax.text(pd.Timestamp(f"{yr}-01-01"), ax.get_ylim()[1]*0.98,
                    str(yr), fontsize=8, color="gray", ha="center")

        ax.set_title("Rolling Potassium Recovery Index — Monthly Trend 2019–2026",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Date")
        ax.set_ylabel("Potassium Recovery Index")
        ax.legend()
        fig.tight_layout()
        _save_plot(fig, "C_rolling_k_recovery_trend")

    # ── Save yearly summary table ───────────────────────────────────────────
    mean_cols = [c for c in yearly.columns if "(mean)" in c or c == "Year"]
    yr_summary = yearly[mean_cols].copy()
    yr_summary.columns = [c.replace(" (mean)", "") for c in yr_summary.columns]
    REPORT_SHEETS["Yearly KPI Trends"] = yr_summary
    logger.info("Long-term trend analysis complete")


# ─────────────────────────────────────────────────────────────────────────────
# STEP D — SEASONAL PROCESS INTELLIGENCE
# ─────────────────────────────────────────────────────────────────────────────
def analyze_seasonal_behavior(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP D  Seasonal Process Intelligence")
    logger.info("=" * 70)

    SEASON_KPIS = [
        "Rolling Potassium Recovery (%)",
        "NaCl Removal Efficiency (%)",
        "Batch Stability Score",
        "Process Drift Score",
        "Impurity Variability Index",
        "Mg (%)",
        "Final K2O (%)",
        "Final NaCl (%)",
    ]
    season_kpis = [k for k in SEASON_KPIS if k in df.columns]
    seasons     = ["Summer", "Monsoon", "Winter"]

    # ── Table: Seasonal KPI comparison ──────────────────────────────────────
    rows = []
    for kpi in season_kpis:
        row = {"KPI": kpi}
        groups = {}
        for s in seasons:
            vals = df[df["Season"] == s][kpi].dropna()
            groups[s] = vals
            row[f"{s} Mean"]   = round(float(vals.mean()), 3) if len(vals) > 0 else np.nan
            row[f"{s} Std"]    = round(float(vals.std()),  3) if len(vals) > 0 else np.nan
            row[f"{s} Median"] = round(float(vals.median()),3) if len(vals) > 0 else np.nan

        # Kruskal-Wallis test
        valid_groups = [g.values for g in groups.values() if len(g) >= 5]
        if len(valid_groups) >= 2:
            try:
                stat, p = kruskal(*valid_groups)
                row["Kruskal-Wallis p"] = round(float(p), 4)
                row["Significant?"]     = "Yes" if p < 0.05 else "No"
                if p < 0.05:
                    best_s = max(seasons, key=lambda s: groups[s].mean() if len(groups[s]) > 0 else -np.inf)
                    _add_insight("SEASON",
                        f"{kpi}: significant seasonal difference (p={p:.4f}). "
                        f"Best season = {best_s}")
            except Exception:
                row["Kruskal-Wallis p"] = np.nan
                row["Significant?"]     = "N/A"
        rows.append(row)

    seasonal_df = pd.DataFrame(rows)
    REPORT_SHEETS["Seasonal KPI Comparison"] = seasonal_df

    # ── Plot 1: Seasonal boxplots (4 key KPIs) ──────────────────────────────
    plot_kpis = [k for k in ["Rolling Potassium Recovery (%)",
                              "NaCl Removal Efficiency (%)",
                              "Batch Stability Score",
                              "Impurity Variability Index"] if k in df.columns]

    if plot_kpis:
        fig, axes = plt.subplots(1, len(plot_kpis), figsize=(5*len(plot_kpis), 6))
        if len(plot_kpis) == 1:
            axes = [axes]
        for ax, kpi in zip(axes, plot_kpis):
            data_by_season = [df[df["Season"]==s][kpi].dropna().values for s in seasons]
            bp = ax.boxplot(data_by_season, labels=seasons, patch_artist=True,
                            notch=False, widths=0.5,
                            medianprops=dict(color="black", linewidth=2))
            for patch, season in zip(bp["boxes"], seasons):
                patch.set_facecolor(SEASON_COLORS.get(season, "gray"))
                patch.set_alpha(0.8)
            ax.set_title(kpi, fontsize=10, fontweight="bold")
            ax.set_xlabel("Season")
        fig.suptitle("Seasonal Distribution of Key Process KPIs", fontsize=14, fontweight="bold")
        fig.tight_layout()
        _save_plot(fig, "D_seasonal_kpi_boxplots")

    # ── Plot 2: Seasonal recovery distributions (KDE) ─────────────────────
    kpi_kde = "Rolling Potassium Recovery (%)"
    if kpi_kde in df.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        for s in seasons:
            vals = df[df["Season"] == s][kpi_kde].dropna()
            if len(vals) > 10:
                vals.plot.kde(ax=ax, label=f"{s} (n={len(vals)})",
                              color=SEASON_COLORS[s], linewidth=2.5)
        ax.set_title("Potassium Recovery Index — Seasonal Distribution", fontsize=13, fontweight="bold")
        ax.set_xlabel("Recovery Index")
        ax.legend()
        fig.tight_layout()
        _save_plot(fig, "D_seasonal_recovery_kde")

    # ── Plot 3: Seasonal stability heatmap (Year x Season) ──────────────────
    stab_kpi = "Batch Stability Score"
    if stab_kpi in df.columns:
        pivot = df.pivot_table(index="Year", columns="Season",
                               values=stab_kpi, aggfunc="mean")
        pivot = pivot.reindex(columns=[s for s in seasons if s in pivot.columns])
        pivot = pivot.dropna(how="all")

        if not pivot.empty:
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn",
                        linewidths=0.5, ax=ax, cbar_kws={"label": "Stability Score"},
                        vmin=pivot.values.min(), vmax=pivot.values.max())
            ax.set_title("Process Stability Score — Year x Season Heatmap",
                         fontsize=13, fontweight="bold")
            ax.set_xlabel("Season"); ax.set_ylabel("Year")
            fig.tight_layout()
            _save_plot(fig, "D_stability_season_year_heatmap")

    # ── Plot 4: Monthly mean K recovery ─────────────────────────────────────
    if "Rolling Potassium Recovery (%)" in df.columns and "Month" in df.columns:
        monthly = df.groupby("Month")["Rolling Potassium Recovery (%)"].mean()
        month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                       7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
        monthly.index = [month_names.get(m, m) for m in monthly.index]

        MONSOON_MONTHS = {"Jun","Jul","Aug","Sep"}
        SUMMER_MONTHS  = {"Mar","Apr","May"}

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(range(len(monthly)), monthly.values, color=INDUSTRIAL_PALETTE["secondary"],
               edgecolor="white")
        ax.plot(range(len(monthly)), monthly.values, "o-",
                color=INDUSTRIAL_PALETTE["primary"], linewidth=2)
        ax.set_xticks(range(len(monthly)))
        ax.set_xticklabels(monthly.index, rotation=45)
        ax.set_title("Monthly Mean Potassium Recovery Index", fontsize=13, fontweight="bold")
        ax.set_ylabel("Recovery Index")
        # Shade monsoon months
        for j, m in enumerate(monthly.index):
            if m in MONSOON_MONTHS:
                ax.axvspan(j - 0.5, j + 0.5, alpha=0.1, color=SEASON_COLORS["Monsoon"])
        fig.tight_layout()
        _save_plot(fig, "D_monthly_recovery_trend")

    # Monsoon impact insight
    monsoon_vals = df[df["Season"] == "Monsoon"]["Rolling Potassium Recovery (%)"].dropna()
    nonmonsoon   = df[df["Season"] != "Monsoon"]["Rolling Potassium Recovery (%)"].dropna()
    if len(monsoon_vals) > 10 and len(nonmonsoon) > 10:
        diff = monsoon_vals.mean() - nonmonsoon.mean()
        stat, p = mannwhitneyu(monsoon_vals, nonmonsoon, alternative="two-sided")
        direction = "lower" if diff < 0 else "higher"
        _add_insight("SEASON",
            f"Monsoon recovery index {direction} than non-monsoon by "
            f"{abs(diff):.2f} units (p={p:.4f})")

    logger.info("Seasonal analysis complete")


# ─────────────────────────────────────────────────────────────────────────────
# STEP E — FCO COMPLIANCE INTELLIGENCE
# ─────────────────────────────────────────────────────────────────────────────
def analyze_fco_compliance(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP E  FCO Compliance Intelligence")
    logger.info("=" * 70)

    FCO_STANDARDS = {
        "Final K2O (%)":      (">=", FCO_K2O_MIN),
        "Final NaCl (%)":     ("<=", FCO_NACL_MAX),
        "Final MgO (%)":      ("<=", FCO_MGO_MAX),
        "Final Moisture (%)": ("<=", FCO_MOISTURE_MAX),
    }

    fco_df = df.dropna(subset=["Final K2O (%)"]).copy()
    if len(fco_df) < 10:
        logger.warning("Insufficient FCO data rows — skipping FCO analysis")
        return

    logger.info(f"FCO analysis dataset: {len(fco_df):,} rows")

    # ── Per-parameter compliance rates ──────────────────────────────────────
    compliance_rows = []
    for param, (op, threshold) in FCO_STANDARDS.items():
        if param not in fco_df.columns:
            continue
        s = fco_df[param].dropna()
        pass_count = (s >= threshold if op == ">=" else s <= threshold).sum()
        fail_count = len(s) - pass_count
        compliance_rows.append({
            "Parameter":         param,
            "Standard":          f"{op} {threshold}%",
            "Samples Tested":    len(s),
            "PASS Count":        int(pass_count),
            "FAIL Count":        int(fail_count),
            "PASS Rate (%)":     round(pass_count / len(s) * 100, 2),
            "Mean":              round(float(s.mean()), 3),
            "Std":               round(float(s.std()),  3),
            "Min":               round(float(s.min()),  3),
            "Max":               round(float(s.max()),  3),
        })
        fail_pct = (1 - pass_count / len(s)) * 100
        if fail_pct > 5:
            _add_insight("FCO",
                f"{param} fails FCO standard ({op}{threshold}%) "
                f"in {fail_pct:.1f}% of samples (mean={s.mean():.2f}%)")

    comp_df = pd.DataFrame(compliance_rows)
    REPORT_SHEETS["FCO Compliance Statistics"] = comp_df

    # ── Plot 1: Per-parameter compliance bar chart ───────────────────────────
    if not comp_df.empty:
        fig, ax = plt.subplots(figsize=(12, 5))
        x = np.arange(len(comp_df))
        w = 0.35
        ax.bar(x - w/2, comp_df["PASS Rate (%)"], width=w,
               color=INDUSTRIAL_PALETTE["success"], edgecolor="white", label="PASS %")
        ax.bar(x + w/2, 100 - comp_df["PASS Rate (%)"], width=w,
               color=INDUSTRIAL_PALETTE["danger"], edgecolor="white", label="FAIL %")
        ax.axhline(95, color="orange", ls="--", lw=1.5, label="95% target")
        ax.set_xticks(x)
        ax.set_xticklabels(comp_df["Parameter"], rotation=15, ha="right")
        ax.set_ylim(0, 110)
        ax.set_title("FCO Compliance Rate by Parameter", fontsize=13, fontweight="bold")
        ax.set_ylabel("Rate (%)")
        ax.legend()
        fig.tight_layout()
        _save_plot(fig, "E_fco_compliance_rates")

    # ── Plot 2: Final K2O distribution vs standard ───────────────────────────
    if "Final K2O (%)" in fco_df.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        vals = fco_df["Final K2O (%)"].dropna()
        ax.hist(vals, bins=40, color=INDUSTRIAL_PALETTE["secondary"],
                edgecolor="white", alpha=0.8)
        ax.axvline(FCO_K2O_MIN, color="red", lw=2.5, ls="--",
                   label=f"FCO Min = {FCO_K2O_MIN}%")
        ax.axvline(vals.mean(), color=INDUSTRIAL_PALETTE["primary"], lw=2,
                   label=f"Mean = {vals.mean():.2f}%")
        ax.set_title("Final K2O (%) Distribution vs FCO Standard", fontsize=13, fontweight="bold")
        ax.set_xlabel("Final K2O (%)")
        ax.set_ylabel("Frequency")
        ax.legend()
        fig.tight_layout()
        _save_plot(fig, "E_k2o_distribution_vs_fco")

    # ── Plot 3: FCO pass/fail by year ───────────────────────────────────────
    if "FCO_PASS_FLAG" in fco_df.columns:
        yr_fco = fco_df.groupby("Year")["FCO_PASS_FLAG"].agg(
            pass_rate=lambda x: x.mean() * 100,
            n="count"
        ).reset_index().dropna()

        if len(yr_fco) >= 2:
            fig, ax = plt.subplots(figsize=(12, 5))
            colors_yr = [INDUSTRIAL_PALETTE["success"] if v >= 90
                         else INDUSTRIAL_PALETTE["warning"] if v >= 70
                         else INDUSTRIAL_PALETTE["danger"]
                         for v in yr_fco["pass_rate"]]
            ax.bar(yr_fco["Year"].astype(int), yr_fco["pass_rate"],
                   color=colors_yr, edgecolor="white")
            for _, row in yr_fco.iterrows():
                ax.text(row["Year"], row["pass_rate"] + 0.5,
                        f'{row["pass_rate"]:.0f}%\n(n={int(row["n"])})',
                        ha="center", fontsize=9)
            ax.axhline(95, color="red", ls="--", lw=1.5, label="95% target")
            ax.set_ylim(0, 115)
            ax.set_title("FCO Full Compliance Rate by Year", fontsize=13, fontweight="bold")
            ax.set_xlabel("Year"); ax.set_ylabel("Pass Rate (%)")
            ax.legend()
            fig.tight_layout()
            _save_plot(fig, "E_fco_pass_rate_by_year")

    # ── Plot 4: FCO failure heatmap — season x year ─────────────────────────
    if "FCO_PASS_FLAG" in fco_df.columns and "Season" in fco_df.columns:
        pivot_fco = fco_df.pivot_table(index="Year", columns="Season",
                                        values="FCO_PASS_FLAG",
                                        aggfunc=lambda x: (x == False).sum())
        pivot_fco = pivot_fco.fillna(0)
        if not pivot_fco.empty:
            fig, ax = plt.subplots(figsize=(9, 6))
            sns.heatmap(pivot_fco, annot=True, fmt=".0f",
                        cmap="YlOrRd", linewidths=0.5, ax=ax,
                        cbar_kws={"label": "FCO Failure Count"})
            ax.set_title("FCO Failures by Year x Season", fontsize=13, fontweight="bold")
            fig.tight_layout()
            _save_plot(fig, "E_fco_failure_season_year_heatmap")

    # ── Plot 5: Pass vs Fail upstream chemistry comparison ───────────────────
    chem_cols = ["Mg (%)", "NaCl (%)", "K (%)", "Mg/K Ratio", "SO4/Cl Ratio"]
    chem_avail = [c for c in chem_cols if c in fco_df.columns]
    if "FCO_PASS_FLAG" in fco_df.columns and chem_avail:
        pass_df = fco_df[fco_df["FCO_PASS_FLAG"] == True]
        fail_df = fco_df[fco_df["FCO_PASS_FLAG"] == False]
        if len(pass_df) > 5 and len(fail_df) > 5:
            compare_rows = []
            for c in chem_avail:
                pv = pass_df[c].dropna()
                fv = fail_df[c].dropna()
                if len(pv) < 3 or len(fv) < 3:
                    continue
                _, p = mannwhitneyu(pv, fv, alternative="two-sided")
                compare_rows.append({
                    "Chemistry Parameter": c,
                    "PASS Mean": round(float(pv.mean()), 4),
                    "FAIL Mean": round(float(fv.mean()), 4),
                    "Difference": round(float(fv.mean() - pv.mean()), 4),
                    "Mann-Whitney p": round(float(p), 4),
                    "Significant?": "Yes" if p < 0.05 else "No",
                })
            if compare_rows:
                chem_df = pd.DataFrame(compare_rows)
                REPORT_SHEETS["FCO Failure Chemistry Diff"] = chem_df

                sig = chem_df[chem_df["Significant?"] == "Yes"]
                for _, row in sig.iterrows():
                    _add_insight("FCO",
                        f"FCO fails linked to {row['Chemistry Parameter']}: "
                        f"PASS mean={row['PASS Mean']}, FAIL mean={row['FAIL Mean']} "
                        f"(p={row['Mann-Whitney p']})")

    logger.info("FCO compliance analysis complete")


# ─────────────────────────────────────────────────────────────────────────────
# STEP F — PROCESS STABILITY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
def analyze_process_stability(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP F  Process Stability Analysis")
    logger.info("=" * 70)

    STABILITY_KPIS = [
        "Batch Stability Score",
        "Process Drift Score",
        "Rolling Potassium Recovery (%)",
        "Impurity Variability Index",
        "Moisture Stability Index",
    ]
    stab_kpis = [k for k in STABILITY_KPIS if k in df.columns]

    # ── Plot 1: Stability metrics over time ─────────────────────────────────
    fig, axes = plt.subplots(len(stab_kpis), 1, figsize=(16, 3.5 * len(stab_kpis)),
                              sharex=False)
    if len(stab_kpis) == 1:
        axes = [axes]

    for ax, kpi in zip(axes, stab_kpis):
        ts_data = df.set_index("Date")[kpi].dropna().sort_index()
        if ts_data.empty:
            continue
        monthly = ts_data.resample("ME").mean()
        roll6   = monthly.rolling(6, min_periods=2).mean()

        ax.plot(monthly.index, monthly.values, alpha=0.4,
                color=INDUSTRIAL_PALETTE["secondary"], lw=1, label="Monthly Mean")
        ax.plot(roll6.index, roll6.values,
                color=INDUSTRIAL_PALETTE["primary"], lw=2.5, label="6-Mo Rolling Avg")

        # Flag high-drift periods (Process Drift Score)
        if kpi == "Process Drift Score":
            threshold = ts_data.mean() + 2 * ts_data.std()
            high_drift = ts_data[ts_data > threshold]
            if len(high_drift) > 0:
                ax.scatter(high_drift.index, high_drift.values,
                           color=INDUSTRIAL_PALETTE["danger"], s=20, zorder=5,
                           label=f"High Drift Periods ({len(high_drift)})")

        ax.set_title(f"{kpi} — Time Series", fontsize=11, fontweight="bold")
        ax.set_ylabel(kpi)
        ax.legend(fontsize=8)

    axes[-1].set_xlabel("Date")
    fig.suptitle("Process Stability & Drift — Time Series Analysis",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save_plot(fig, "F_stability_time_series")

    # ── Plot 2: Instability period detection ────────────────────────────────
    drift_col = "Process Drift Score"
    if drift_col in df.columns:
        drift_s = df.set_index("Date")[drift_col].dropna().sort_index()
        threshold_hi = drift_s.mean() + 2 * drift_s.std()
        threshold_lo = drift_s.mean() - 2 * drift_s.std()
        instable_hi = drift_s[drift_s > threshold_hi]
        instable_lo = drift_s[drift_s < threshold_lo]
        n_instable = len(instable_hi) + len(instable_lo)

        instab_by_year = df[
            (df[drift_col].abs() > 2 * df[drift_col].std()) |
            (df[drift_col] > df[drift_col].mean() + 2 * df[drift_col].std())
        ].groupby("Year").size()

        if not instab_by_year.empty:
            instab_row = {"Metric": "High-Drift Events by Year"}
            instab_row.update(instab_by_year.to_dict())
            REPORT_SHEETS.setdefault("Stability Summary", pd.DataFrame())

        _add_insight("STABILITY",
            f"Process drift: {n_instable} high-drift observations detected "
            f"(>{threshold_hi:.4f} or <{threshold_lo:.4f})")

    # ── Plot 3: Variance analysis by stage ───────────────────────────────────
    if "Rolling Potassium Recovery (%)" in df.columns and "Process Stage" in df.columns:
        fig, ax = plt.subplots(figsize=(12, 5))
        stages = df["Process Stage"].dropna().unique()
        stage_data = []
        stage_labels = []
        for stage in stages:
            vals = df[df["Process Stage"] == stage]["Rolling Potassium Recovery (%)"].dropna()
            if len(vals) > 5:
                stage_data.append(vals.values)
                stage_labels.append(stage)

        if stage_data:
            bp = ax.boxplot(stage_data, labels=stage_labels, patch_artist=True,
                            medianprops=dict(color="black", linewidth=2))
            for patch, stage in zip(bp["boxes"], stage_labels):
                patch.set_facecolor(STAGE_COLORS.get(stage, "#888888"))
                patch.set_alpha(0.8)
            ax.set_title("Recovery Index Distribution by Process Stage", fontsize=13, fontweight="bold")
            ax.set_xlabel("Process Stage"); ax.set_ylabel("Recovery Index")
            plt.xticks(rotation=15)
            fig.tight_layout()
            _save_plot(fig, "F_recovery_by_stage_boxplot")

    # ── Plot 4: Drift heatmap — Year x Month ───────────────────────────────
    if drift_col in df.columns:
        pivot_drift = df.pivot_table(index="Year", columns="Month",
                                     values=drift_col, aggfunc="mean")
        pivot_drift = pivot_drift.dropna(how="all")
        if not pivot_drift.empty:
            month_names = {1:"Jan",2:"Feb",3:"Mar",4:"Apr",5:"May",6:"Jun",
                           7:"Jul",8:"Aug",9:"Sep",10:"Oct",11:"Nov",12:"Dec"}
            pivot_drift.columns = [month_names.get(c, c) for c in pivot_drift.columns]

            fig, ax = plt.subplots(figsize=(14, 7))
            sns.heatmap(pivot_drift, annot=True, fmt=".4f",
                        cmap="RdBu_r", center=0, linewidths=0.3, ax=ax,
                        cbar_kws={"label": "Avg Process Drift Score"})
            ax.set_title("Process Drift Score — Year x Month Heatmap",
                         fontsize=13, fontweight="bold")
            fig.tight_layout()
            _save_plot(fig, "F_drift_year_month_heatmap")

    # ── Stability summary table ──────────────────────────────────────────────
    stab_summary_rows = []
    for kpi in stab_kpis:
        s = df[kpi].dropna()
        if len(s) < 5:
            continue
        threshold = s.mean() + 2 * s.std()
        stab_summary_rows.append({
            "KPI":              kpi,
            "Count":            len(s),
            "Mean":             round(float(s.mean()), 4),
            "Std":              round(float(s.std()),  4),
            "CV (%)":           round(float(s.std()/s.mean()*100), 2) if s.mean() != 0 else np.nan,
            "Min":              round(float(s.min()),  4),
            "Max":              round(float(s.max()),  4),
            "High-Instability Events": int((s > threshold).sum()),
        })
    REPORT_SHEETS["Stability Summary"] = pd.DataFrame(stab_summary_rows)
    logger.info("Process stability analysis complete")


# ─────────────────────────────────────────────────────────────────────────────
# STEP G — ROOT-CAUSE PATTERN DISCOVERY
# ─────────────────────────────────────────────────────────────────────────────
def discover_root_cause_patterns(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP G  Root-Cause Pattern Discovery")
    logger.info("=" * 70)

    TARGET_COLS = [
        "Final K2O (%)",
        "Final NaCl (%)",
        "Rolling Potassium Recovery (%)",
        "Batch Stability Score",
    ]
    PREDICTOR_COLS = [
        "Mg/K Ratio", "SO4/Cl Ratio", "NaCl (%)", "Mg (%)",
        "K (%)", "Cl (%)", "SO4 (%)", "Moisture (%)", "Insolubles (%)",
        "ML NaCl (%)", "ML K (%)", "ML Mg (%)", "ML Specific Gravity",
        "Batch Stability Score", "Process Drift Score",
        "Impurity Variability Index", "Process Influence Confidence",
        "Avg Mix Salt K (7D)", "Avg Mix Salt Mg (7D)", "Avg Mix Salt NaCl (7D)",
        "Avg ML K (7D)", "Avg ML Mg (7D)", "NaCl Removal Efficiency (%)",
    ]

    targets    = [c for c in TARGET_COLS    if c in df.columns]
    predictors = [c for c in PREDICTOR_COLS if c in df.columns]

    num_df = df[targets + predictors].select_dtypes(include=np.number).copy()

    # ── Pearson & Spearman correlation matrices ──────────────────────────────
    pearson_results  = []
    spearman_results = []

    for target in targets:
        t_vals = num_df[target].dropna()
        for pred in predictors:
            if pred == target or pred not in num_df.columns:
                continue
            common = num_df[[target, pred]].dropna()
            if len(common) < 15:
                continue
            try:
                r_p, p_p = pearsonr(common[target],  common[pred])
                r_s, p_s = spearmanr(common[target], common[pred])
            except Exception:
                continue
            pearson_results.append({
                "Target": target, "Predictor": pred,
                "Pearson r": round(float(r_p), 4),
                "Pearson p": round(float(p_p), 4),
                "Significant (p<0.05)": "Yes" if p_p < 0.05 else "No",
            })
            spearman_results.append({
                "Target": target, "Predictor": pred,
                "Spearman rho": round(float(r_s), 4),
                "Spearman p":   round(float(p_s), 4),
                "Significant (p<0.05)": "Yes" if p_s < 0.05 else "No",
            })

    pearson_df  = pd.DataFrame(pearson_results)
    spearman_df = pd.DataFrame(spearman_results)

    if not pearson_df.empty:
        pearson_df  = pearson_df.sort_values(["Target", "Pearson r"], key=lambda x: x.abs() if x.name == "Pearson r" else x, ascending=[True, False])
        REPORT_SHEETS["Pearson Correlations"]  = pearson_df
        REPORT_SHEETS["Spearman Correlations"] = spearman_df

        # Top 5 predictors per target
        for target in targets:
            sub = pearson_df[pearson_df["Target"] == target]
            top5 = sub.nlargest(5, "Pearson r", keep="all").head(5)
            for _, row in top5.iterrows():
                if abs(row["Pearson r"]) > 0.3 and row["Significant (p<0.05)"] == "Yes":
                    _add_insight("ROOT-CAUSE",
                        f"{target} correlated with {row['Predictor']}: "
                        f"r={row['Pearson r']:.3f} (p={row['Pearson p']:.4f})")

    # ── Plot 1: Correlation heatmap (predictors vs targets) ──────────────────
    if len(predictors) > 3 and len(targets) > 0:
        common_cols = [c for c in predictors + targets
                       if c in num_df.columns and num_df[c].dropna().shape[0] > 30]
        corr_matrix = num_df[common_cols].corr(method="pearson")

        fig, ax = plt.subplots(figsize=(18, 14))
        mask = np.zeros_like(corr_matrix, dtype=bool)
        np.fill_diagonal(mask, True)
        sns.heatmap(corr_matrix, mask=mask, annot=False, fmt=".2f",
                    cmap="RdBu_r", center=0, linewidths=0.2, ax=ax,
                    cbar_kws={"label": "Pearson r", "shrink": 0.8},
                    vmin=-1, vmax=1)
        ax.set_title("Full Feature Correlation Heatmap — Predictors vs Targets",
                     fontsize=14, fontweight="bold")
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.yticks(fontsize=8)
        fig.tight_layout()
        _save_plot(fig, "G_full_correlation_heatmap")

    # ── Plot 2: Top predictor bars per target ────────────────────────────────
    if not pearson_df.empty:
        fig, axes = plt.subplots(1, len(targets), figsize=(7 * len(targets), 6))
        if len(targets) == 1:
            axes = [axes]

        for ax, target in zip(axes, targets):
            sub = pearson_df[pearson_df["Target"] == target].copy()
            sub["abs_r"] = sub["Pearson r"].abs()
            sub = sub.nlargest(10, "abs_r")
            colors = [INDUSTRIAL_PALETTE["success"] if r > 0
                      else INDUSTRIAL_PALETTE["danger"]
                      for r in sub["Pearson r"]]
            ax.barh(sub["Predictor"], sub["Pearson r"],
                    color=colors, edgecolor="white")
            ax.axvline(0, color="black", lw=0.8)
            ax.set_title(f"Top Predictors of\n{target}", fontsize=10, fontweight="bold")
            ax.set_xlabel("Pearson r")

        fig.suptitle("Root-Cause Variable Influence Rankings", fontsize=14, fontweight="bold")
        fig.tight_layout()
        _save_plot(fig, "G_predictor_influence_ranking")

    # ── Mutual information ───────────────────────────────────────────────────
    mi_results = []
    for target in targets:
        df_mi = num_df[predictors + [target]].dropna()
        if len(df_mi) < 30:
            continue
        X = df_mi[predictors]
        y = df_mi[target]
        try:
            mi = mutual_info_regression(X, y, random_state=42)
            for pred, score in zip(predictors, mi):
                mi_results.append({"Target": target, "Predictor": pred,
                                   "Mutual Info": round(float(score), 5)})
        except Exception:
            pass

    if mi_results:
        mi_df = pd.DataFrame(mi_results).sort_values(["Target","Mutual Info"], ascending=[True,False])
        REPORT_SHEETS["Mutual Information"] = mi_df

        # Plot MI for K2O target
        k2o_mi = mi_df[mi_df["Target"] == "Final K2O (%)"].head(12)
        if not k2o_mi.empty:
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.barh(k2o_mi["Predictor"], k2o_mi["Mutual Info"],
                    color=INDUSTRIAL_PALETTE["secondary"], edgecolor="white")
            ax.set_title("Mutual Information with Final K2O (%) — Variable Importance",
                         fontsize=13, fontweight="bold")
            ax.set_xlabel("Mutual Information Score")
            fig.tight_layout()
            _save_plot(fig, "G_mutual_information_k2o")

    logger.info("Root-cause pattern discovery complete")


# ─────────────────────────────────────────────────────────────────────────────
# STEP H — ANOMALY & OUTLIER DETECTION
# ─────────────────────────────────────────────────────────────────────────────
def detect_process_anomalies(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP H  Anomaly & Outlier Detection")
    logger.info("=" * 70)

    ANOMALY_KPIS = [
        "Final K2O (%)", "Final NaCl (%)", "Mg (%)", "NaCl (%)",
        "Rolling Potassium Recovery (%)", "Process Drift Score",
        "Impurity Variability Index", "Batch Stability Score",
        "Mg/K Ratio", "ML Specific Gravity",
    ]
    anom_kpis = [k for k in ANOMALY_KPIS if k in df.columns]

    anomaly_df = df[["Date","Year","Season","Process Stage"] + anom_kpis].copy()

    # ── Z-score anomalies ───────────────────────────────────────────────────
    anom_flags = pd.DataFrame(index=anomaly_df.index)
    for kpi in anom_kpis:
        s = anomaly_df[kpi]
        z = (s - s.mean()) / (s.std() + 1e-10)
        anom_flags[f"{kpi}_zscore"]    = z.round(3)
        anom_flags[f"{kpi}_z_anomaly"] = (z.abs() > 3).astype(int)

    anom_counts_zscore = anom_flags[[c for c in anom_flags.columns if "_z_anomaly" in c]].sum()
    total_z_anomalies  = int(anom_counts_zscore.sum())
    logger.info(f"Z-score anomalies detected (|z|>3): {total_z_anomalies}")

    # ── IQR anomalies ───────────────────────────────────────────────────────
    for kpi in anom_kpis:
        s = anomaly_df[kpi].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
        anom_flags[f"{kpi}_iqr_anomaly"] = (
            (anomaly_df[kpi] < lo) | (anomaly_df[kpi] > hi)
        ).fillna(False).astype(int)

    total_iqr_anomalies = int(anom_flags[[c for c in anom_flags if "_iqr_anomaly" in c]].sum().sum())
    logger.info(f"IQR anomalies detected: {total_iqr_anomalies}")

    # ── Isolation Forest ────────────────────────────────────────────────────
    iso_cols = [k for k in anom_kpis if anomaly_df[k].notna().sum() > 100]
    if len(iso_cols) >= 3:
        # Fill with column median so we don't lose all rows when KPIs are sparse
        iso_data = anomaly_df[iso_cols].copy()
        for c in iso_cols:
            iso_data[c] = iso_data[c].fillna(iso_data[c].median())
        iso_data = iso_data.dropna()
    else:
        iso_data = pd.DataFrame()

    if len(iso_data) >= 20:
        scaler   = StandardScaler()
        X_scaled = scaler.fit_transform(iso_data)
        iso = IsolationForest(contamination=0.05, random_state=42, n_estimators=100)
        iso_preds  = iso.fit_predict(X_scaled)
        iso_scores = iso.score_samples(X_scaled)
        anom_flags.loc[iso_data.index, "isolation_forest_anomaly"] = (iso_preds == -1).astype(int)
        anom_flags.loc[iso_data.index, "isolation_forest_score"]   = iso_scores
        n_iso = int((iso_preds == -1).sum())
        logger.info(f"Isolation Forest anomalies: {n_iso} ({n_iso/len(iso_data)*100:.1f}%)")
        ANOMALY_COUNTS["Isolation Forest"] = n_iso

    ANOMALY_COUNTS["Z-Score"]  = total_z_anomalies
    ANOMALY_COUNTS["IQR"]      = total_iqr_anomalies

    # ── Combine anomaly flags ────────────────────────────────────────────────
    z_cols   = [c for c in anom_flags.columns if "_z_anomaly" in c]
    iqr_cols = [c for c in anom_flags.columns if "_iqr_anomaly" in c]
    anom_flags["total_anomaly_flags"] = (
        anom_flags[z_cols].sum(axis=1) +
        anom_flags[iqr_cols].sum(axis=1)
    )

    full_anom = pd.concat([anomaly_df.reset_index(drop=True),
                            anom_flags.reset_index(drop=True)], axis=1)

    # ── Export anomaly reports ───────────────────────────────────────────────
    high_anom = full_anom[full_anom["total_anomaly_flags"] >= 2].sort_values(
        "total_anomaly_flags", ascending=False
    )

    # Anomaly report
    report_cols = ["Date","Year","Season","Process Stage","total_anomaly_flags"] + anom_kpis
    report_cols = [c for c in report_cols if c in high_anom.columns]
    anom_report = high_anom[report_cols].head(500)
    anom_report.to_excel(OUTPUT_DIR / "anomaly_report.xlsx", index=False)
    logger.info(f"Saved: anomaly_report.xlsx ({len(anom_report)} high-anomaly rows)")

    # Anomaly summary by year
    anom_by_year = full_anom.groupby("Year")["total_anomaly_flags"].agg(
        total_flags="sum", high_anom_rows=lambda x: (x >= 2).sum()
    ).reset_index()
    anom_by_year.to_excel(OUTPUT_DIR / "anomaly_summary.xlsx", index=False)

    # Anomaly frequency
    anom_freq = full_anom.groupby(["Year","Season"])["total_anomaly_flags"].agg(
        ["sum","mean","count"]
    ).round(3).reset_index()
    anom_freq.columns = ["Year","Season","Total Flags","Avg Flags/Row","Rows"]
    anom_freq.to_excel(OUTPUT_DIR / "anomaly_frequency_trends.xlsx", index=False)

    REPORT_SHEETS["Anomaly by Year"] = anom_by_year

    # ── Plot 1: Anomaly count over time ──────────────────────────────────────
    anom_ts = full_anom.set_index("Date")["total_anomaly_flags"].dropna()
    if not anom_ts.empty:
        anom_monthly = anom_ts.resample("ME").sum()
        fig, ax = plt.subplots(figsize=(16, 5))
        ax.bar(anom_monthly.index, anom_monthly.values,
               width=20, color=INDUSTRIAL_PALETTE["warning"],
               edgecolor="white", alpha=0.8)
        ax.plot(anom_monthly.index, anom_monthly.rolling(6).mean(),
                color=INDUSTRIAL_PALETTE["danger"], lw=2.5, label="6-Mo Rolling Mean")
        ax.set_title("Monthly Anomaly Flag Count — All KPIs", fontsize=13, fontweight="bold")
        ax.set_xlabel("Date"); ax.set_ylabel("Anomaly Flag Count")
        ax.legend()
        fig.tight_layout()
        _save_plot(fig, "H_anomaly_frequency_time")

    # ── Plot 2: Anomaly scatter — K recovery vs drift ────────────────────────
    kpi_x = "Process Drift Score"
    kpi_y = "Rolling Potassium Recovery (%)"
    if kpi_x in full_anom.columns and kpi_y in full_anom.columns:
        plot_data = full_anom[[kpi_x, kpi_y, "total_anomaly_flags"]].dropna()
        fig, ax = plt.subplots(figsize=(10, 6))
        normal  = plot_data[plot_data["total_anomaly_flags"] < 2]
        anomaly = plot_data[plot_data["total_anomaly_flags"] >= 2]
        ax.scatter(normal[kpi_x],  normal[kpi_y],  s=8, alpha=0.4,
                   color=INDUSTRIAL_PALETTE["secondary"], label="Normal")
        ax.scatter(anomaly[kpi_x], anomaly[kpi_y], s=40, alpha=0.8,
                   color=INDUSTRIAL_PALETTE["danger"], marker="x",
                   linewidths=1.5, label=f"Anomaly (n={len(anomaly)})")
        ax.set_xlabel(kpi_x); ax.set_ylabel(kpi_y)
        ax.set_title("Process Drift vs Recovery — Anomaly Scatter",
                     fontsize=13, fontweight="bold")
        ax.legend()
        fig.tight_layout()
        _save_plot(fig, "H_anomaly_drift_vs_recovery")

    _add_insight("ANOMALY",
        f"Total anomaly flags: Z-score={total_z_anomalies}, "
        f"IQR={total_iqr_anomalies}, "
        f"Isolation Forest={ANOMALY_COUNTS.get('Isolation Forest','N/A')}")

    logger.info("Anomaly detection complete")


# ─────────────────────────────────────────────────────────────────────────────
# STEP I — RAW MATERIAL QUALITY INTELLIGENCE
# ─────────────────────────────────────────────────────────────────────────────
def analyze_raw_material_quality(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP I  Raw Material Quality Intelligence")
    logger.info("=" * 70)

    CHEM_COLS   = ["K (%)", "Mg (%)", "NaCl (%)", "Cl (%)", "SO4 (%)",
                   "Moisture (%)", "Mg/K Ratio", "SO4/Cl Ratio"]
    TARGET      = "Rolling Potassium Recovery (%)"
    FCO_TARGET  = "Final K2O (%)"
    STAB_TARGET = "Batch Stability Score"

    chem_avail = [c for c in CHEM_COLS if c in df.columns]
    if not chem_avail or TARGET not in df.columns:
        logger.warning("Insufficient chemistry columns for raw material analysis")
        return

    work_df = df[chem_avail + [TARGET, FCO_TARGET, STAB_TARGET, "Year", "Season",
                                "Process Stage"]].copy()

    # ── Quartile chemistry windows ──────────────────────────────────────────
    work_df["Recovery_Quartile"] = pd.qcut(
        work_df[TARGET].rank(method="first"), q=4,
        labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"]
    )

    quartile_stats = work_df.groupby("Recovery_Quartile", observed=True)[chem_avail].mean().round(4)
    quartile_stats.index.name = "Recovery Quartile"
    quartile_stats = quartile_stats.reset_index()
    REPORT_SHEETS["Raw Material Chemistry by Recovery Quartile"] = quartile_stats

    # Best vs worst chemistry
    q4 = work_df[work_df["Recovery_Quartile"] == "Q4 (Highest)"]
    q1 = work_df[work_df["Recovery_Quartile"] == "Q1 (Lowest)"]

    best_worst_rows = []
    for chem in chem_avail:
        b_mean = q4[chem].mean()
        w_mean = q1[chem].mean()
        if pd.notna(b_mean) and pd.notna(w_mean):
            diff = b_mean - w_mean
            best_worst_rows.append({
                "Chemistry Parameter": chem,
                "Best Recovery Window Mean": round(float(b_mean), 4),
                "Worst Recovery Window Mean": round(float(w_mean), 4),
                "Difference (Best - Worst)": round(float(diff), 4),
                "Directional Effect": ("Higher in best" if diff > 0 else "Lower in best"),
            })
    if best_worst_rows:
        bw_df = pd.DataFrame(best_worst_rows)
        REPORT_SHEETS["Best vs Worst Chemistry Windows"] = bw_df
        for _, row in bw_df.iterrows():
            if abs(row["Difference (Best - Worst)"]) > 0.05:
                _add_insight("RAW-MATERIAL",
                    f"{row['Chemistry Parameter']}: {row['Directional Effect']} "
                    f"during high-recovery periods "
                    f"(best={row['Best Recovery Window Mean']}, "
                    f"worst={row['Worst Recovery Window Mean']})")

    # ── Plot 1: Chemistry radar comparison — best vs worst recovery ──────────
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, (quartile, label, color) in zip(axes, [
        ("Q4 (Highest)", "Best Recovery (Q4)", INDUSTRIAL_PALETTE["success"]),
        ("Q1 (Lowest)",  "Worst Recovery (Q1)", INDUSTRIAL_PALETTE["danger"]),
    ]):
        sub = work_df[work_df["Recovery_Quartile"] == quartile]
        means = sub[chem_avail].mean()
        x = np.arange(len(chem_avail))
        ax.barh(x, means.values, color=color, edgecolor="white", alpha=0.8)
        ax.set_yticks(x)
        ax.set_yticklabels(chem_avail)
        ax.set_title(label, fontsize=11, fontweight="bold", color=color)
        ax.set_xlabel("Mean Value")
    fig.suptitle("Upstream Chemistry — Best vs Worst Recovery Windows",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    _save_plot(fig, "I_chemistry_best_worst_recovery")

    # ── Plot 2: Mg/K ratio vs Final K2O scatter ──────────────────────────────
    if "Mg/K Ratio" in df.columns and FCO_TARGET in df.columns:
        plot_d = df[["Mg/K Ratio", FCO_TARGET, "Season"]].dropna()
        plot_d = plot_d[plot_d["Mg/K Ratio"] < plot_d["Mg/K Ratio"].quantile(0.99)]

        fig, ax = plt.subplots(figsize=(10, 6))
        for s in ["Summer","Monsoon","Winter"]:
            sub = plot_d[plot_d["Season"] == s]
            ax.scatter(sub["Mg/K Ratio"], sub[FCO_TARGET], s=15, alpha=0.4,
                       color=SEASON_COLORS.get(s,"gray"), label=s)
        ax.axhline(FCO_K2O_MIN, color="red", ls="--", lw=2,
                   label=f"FCO Min K2O = {FCO_K2O_MIN}%")
        ax.set_xlabel("Mg/K Ratio"); ax.set_ylabel("Final K2O (%)")
        ax.set_title("Mg/K Ratio vs Final K2O (%) by Season",
                     fontsize=13, fontweight="bold")
        ax.legend()
        fig.tight_layout()
        _save_plot(fig, "I_mgk_ratio_vs_k2o")

    # ── Plot 3: Chemistry distribution by process stage ──────────────────────
    if "Process Stage" in df.columns:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        plot_chems = chem_avail[:6]
        for ax, chem in zip(axes, plot_chems):
            for stage in df["Process Stage"].dropna().unique():
                vals = df[df["Process Stage"] == stage][chem].dropna()
                if len(vals) > 10:
                    vals.plot.kde(ax=ax, label=stage,
                                  color=STAGE_COLORS.get(stage, "#888888"),
                                  linewidth=1.8)
            ax.set_title(chem, fontsize=10, fontweight="bold")
            ax.set_xlabel("Value"); ax.legend(fontsize=7)
        for j in range(len(plot_chems), len(axes)):
            axes[j].set_visible(False)
        fig.suptitle("Chemistry Distributions by Process Stage", fontsize=14, fontweight="bold")
        fig.tight_layout()
        _save_plot(fig, "I_chemistry_by_stage_kde")

    logger.info("Raw material quality analysis complete")


# ─────────────────────────────────────────────────────────────────────────────
# STEP J — ADDITIONAL VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────
def generate_visualizations(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP J  Additional Visualization Generation")
    logger.info("=" * 70)

    # ── Plot 1: NaCl removal efficiency distribution ─────────────────────────
    nacl_col = "NaCl Removal Efficiency (%)"
    if nacl_col in df.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        df[nacl_col].dropna().hist(bins=50, ax=ax,
                                    color=INDUSTRIAL_PALETTE["secondary"],
                                    edgecolor="white", alpha=0.85)
        ax.set_title("NaCl Removal Efficiency — Frequency Distribution",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("NaCl Removal Efficiency (%)")
        ax.set_ylabel("Count")
        fig.tight_layout()
        _save_plot(fig, "J_nacl_removal_distribution")

    # ── Plot 2: Process stage composition by year ────────────────────────────
    if "Process Stage" in df.columns:
        stage_yr = df.groupby(["Year","Process Stage"]).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(14, 6))
        stage_yr.plot(kind="bar", stacked=True, ax=ax,
                      color=[STAGE_COLORS.get(s, "#999") for s in stage_yr.columns],
                      edgecolor="white")
        ax.set_title("Sample Count by Year & Process Stage", fontsize=13, fontweight="bold")
        ax.set_xlabel("Year"); ax.set_ylabel("Sample Count")
        ax.legend(loc="upper left", fontsize=9)
        plt.xticks(rotation=45)
        fig.tight_layout()
        _save_plot(fig, "J_stage_composition_by_year")

    # ── Plot 3: K2O vs NaCl compliance scatter (FCO boundary) ───────────────
    if "Final K2O (%)" in df.columns and "Final NaCl (%)" in df.columns:
        plot_d = df[["Final K2O (%)", "Final NaCl (%)", "FCO_PASS_FLAG", "Season"]].dropna(
            subset=["Final K2O (%)","Final NaCl (%)"])

        fig, ax = plt.subplots(figsize=(10, 7))
        pass_d = plot_d[plot_d["FCO_PASS_FLAG"] == True]
        fail_d = plot_d[plot_d["FCO_PASS_FLAG"] == False]
        noflag = plot_d[plot_d["FCO_PASS_FLAG"].isna()]

        ax.scatter(noflag["Final K2O (%)"], noflag["Final NaCl (%)"],
                   s=10, alpha=0.2, color="gray", label="Other Stages")
        ax.scatter(pass_d["Final K2O (%)"], pass_d["Final NaCl (%)"],
                   s=20, alpha=0.6, color=INDUSTRIAL_PALETTE["success"], label="FCO PASS")
        ax.scatter(fail_d["Final K2O (%)"], fail_d["Final NaCl (%)"],
                   s=40, alpha=0.9, color=INDUSTRIAL_PALETTE["danger"],
                   marker="x", linewidths=1.5, label="FCO FAIL")
        ax.axvline(FCO_K2O_MIN, color="red", ls="--", lw=2,
                   label=f"K2O Min = {FCO_K2O_MIN}%")
        ax.axhline(FCO_NACL_MAX, color="orange", ls="--", lw=2,
                   label=f"NaCl Max = {FCO_NACL_MAX}%")
        ax.set_xlabel("Final K2O (%)")
        ax.set_ylabel("Final NaCl (%)")
        ax.set_title("Final K2O vs NaCl — FCO Compliance Scatter",
                     fontsize=13, fontweight="bold")
        ax.legend()
        fig.tight_layout()
        _save_plot(fig, "J_k2o_vs_nacl_fco_scatter")

    # ── Plot 4: Upstream impurity trend (yearly mean) ────────────────────────
    imp_cols = ["Mg (%)", "NaCl (%)", "SO4 (%)", "Insolubles (%)"]
    imp_avail = [c for c in imp_cols if c in df.columns]
    if imp_avail:
        imp_yr = df.groupby("Year")[imp_avail].mean()
        fig, ax = plt.subplots(figsize=(14, 6))
        colors_imp = [INDUSTRIAL_PALETTE["primary"], INDUSTRIAL_PALETTE["accent"],
                      INDUSTRIAL_PALETTE["secondary"], INDUSTRIAL_PALETTE["warning"]]
        for col, clr in zip(imp_avail, colors_imp):
            ax.plot(imp_yr.index, imp_yr[col], "o-", color=clr,
                    linewidth=2, markersize=7, label=col)
        ax.set_title("Upstream Impurity Levels — Yearly Trend",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Year"); ax.set_ylabel("Mean Concentration (%)")
        ax.legend()
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
        fig.tight_layout()
        _save_plot(fig, "J_upstream_impurity_trend")

    # ── Plot 5: Mother Liquor SG trend ───────────────────────────────────────
    ml_col = "ML Specific Gravity"
    if ml_col in df.columns:
        ml_ts = df.set_index("Date")[ml_col].dropna().sort_index()
        ml_monthly = ml_ts.resample("ME").mean()
        fig, ax = plt.subplots(figsize=(16, 5))
        ax.plot(ml_monthly.index, ml_monthly.values,
                color=INDUSTRIAL_PALETTE["secondary"], lw=1.5, label="Monthly Mean")
        ax.plot(ml_monthly.index, ml_monthly.rolling(6).mean(),
                color=INDUSTRIAL_PALETTE["primary"], lw=2.5, label="6-Mo Rolling Mean")
        ax.set_title("Mother Liquor Specific Gravity — Monthly Trend",
                     fontsize=13, fontweight="bold")
        ax.set_xlabel("Date"); ax.set_ylabel("SG")
        ax.legend()
        fig.tight_layout()
        _save_plot(fig, "J_ml_sg_trend")

    # ── Plot 6: Process Consistency Score distribution ───────────────────────
    pcs_col = "Process Consistency Score"
    if pcs_col in df.columns and df[pcs_col].notna().sum() > 50:
        fig, ax = plt.subplots(figsize=(9, 5))
        df[pcs_col].dropna().hist(bins=40, ax=ax,
                                   color=INDUSTRIAL_PALETTE["secondary"],
                                   edgecolor="white", alpha=0.85)
        ax.axvline(df[pcs_col].mean(), color=INDUSTRIAL_PALETTE["primary"],
                   lw=2, label=f"Mean = {df[pcs_col].mean():.3f}")
        ax.set_title("Process Consistency Score Distribution",
                     fontsize=13, fontweight="bold")
        ax.legend()
        fig.tight_layout()
        _save_plot(fig, "J_process_consistency_distribution")

    logger.info(f"Additional visualizations generated: {len(PLOTS_SAVED)} total plots")


# ─────────────────────────────────────────────────────────────────────────────
# STEP K — EXECUTIVE INSIGHT GENERATION
# ─────────────────────────────────────────────────────────────────────────────
def generate_executive_insights(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP K  Executive Insight Generation")
    logger.info("=" * 70)

    lines = []
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines += [
        "=" * 80,
        "  INDUSTRIAL PROCESS INTELLIGENCE REPORT",
        "  Manthan KCl Manufacturing — Advanced EDA Findings",
        f"  Generated : {now}",
        f"  Dataset   : process_analytics_dataset_readable.csv",
        f"  Records   : {len(df):,} rows | Years: {int(df['Year'].min())}–{int(df['Year'].max())}",
        "=" * 80,
        "",
    ]

    # ── Section 1: Long-Term Trends ──────────────────────────────────────────
    lines += ["─" * 80, "1. LONG-TERM PROCESS TRENDS", "─" * 80]
    for kpi, info in TREND_SUMMARIES.items():
        lines.append(
            f"  {kpi}:\n"
            f"    Direction : {info['direction'].upper()}\n"
            f"    Slope     : {info['slope']:+.6f} per year\n"
            f"    Pearson r : {info['r']:.3f}  |  p-value: {info['p']:.4f}\n"
        )
    if not TREND_SUMMARIES:
        lines.append("  No statistically significant long-term trends detected.\n")

    # ── Section 2: Seasonal Effects ──────────────────────────────────────────
    lines += ["─" * 80, "2. SEASONAL PROCESS BEHAVIOR", "─" * 80]
    season_insights = [i for i in INSIGHTS if i.startswith("[SEASON]")]
    for si in season_insights:
        lines.append(f"  {si[9:]}")

    # Add computed season stats
    if "Season" in df.columns and "Rolling Potassium Recovery (%)" in df.columns:
        lines.append("\n  Recovery Index by Season:")
        for s in ["Summer","Monsoon","Winter"]:
            sv = df[df["Season"]==s]["Rolling Potassium Recovery (%)"].dropna()
            if len(sv) > 0:
                lines.append(f"    {s:<10}: mean={sv.mean():.2f}  std={sv.std():.2f}  n={len(sv)}")
    lines.append("")

    # ── Section 3: FCO Compliance ─────────────────────────────────────────────
    lines += ["─" * 80, "3. FCO COMPLIANCE INTELLIGENCE", "─" * 80]
    fco_insights = [i for i in INSIGHTS if i.startswith("[FCO]")]
    for fi in fco_insights:
        lines.append(f"  {fi[6:]}")

    if "FCO_PASS_FLAG" in df.columns:
        total_fco   = df["FCO_PASS_FLAG"].notna().sum()
        pass_fco    = df["FCO_PASS_FLAG"].sum()
        if total_fco > 0:
            lines.append(f"\n  Overall FCO Full Compliance Rate: "
                         f"{pass_fco/total_fco*100:.1f}% ({int(pass_fco)} PASS / "
                         f"{int(total_fco)} tested)")

    lines += [
        "",
        f"  FCO Standards Applied:",
        f"    K2O  >= {FCO_K2O_MIN}%",
        f"    NaCl <= {FCO_NACL_MAX}%",
        f"    MgO  <= {FCO_MGO_MAX}%",
        f"    Moisture <= {FCO_MOISTURE_MAX}%",
        "",
    ]

    # ── Section 4: Stability & Drift ─────────────────────────────────────────
    lines += ["─" * 80, "4. PROCESS STABILITY & DRIFT ANALYSIS", "─" * 80]
    stab_insights = [i for i in INSIGHTS if i.startswith("[STABILITY]")]
    for si in stab_insights:
        lines.append(f"  {si[12:]}")

    if "Batch Stability Score" in df.columns:
        bss = df["Batch Stability Score"].dropna()
        lines.append(f"\n  Batch Stability Score: mean={bss.mean():.4f}  std={bss.std():.4f}")
        lines.append(f"  Low stability (<0.5) events: {(bss < 0.5).sum()}")
    if "Process Drift Score" in df.columns:
        pds = df["Process Drift Score"].dropna()
        threshold = pds.mean() + 2*pds.std()
        lines.append(f"  Process Drift Score: mean={pds.mean():.5f}  std={pds.std():.5f}")
        lines.append(f"  High-drift events (>+2SD): {(pds > threshold).sum()}")
    lines.append("")

    # ── Section 5: Root-Cause Indicators ─────────────────────────────────────
    lines += ["─" * 80, "5. STATISTICAL ROOT-CAUSE INDICATORS", "─" * 80]
    rc_insights = [i for i in INSIGHTS if i.startswith("[ROOT-CAUSE]")]
    for ri in rc_insights:
        lines.append(f"  {ri[13:]}")
    lines.append("")

    # ── Section 6: Anomaly Findings ───────────────────────────────────────────
    lines += ["─" * 80, "6. ANOMALY DETECTION FINDINGS", "─" * 80]
    anom_insights = [i for i in INSIGHTS if i.startswith("[ANOMALY]")]
    for ai in anom_insights:
        lines.append(f"  {ai[9:]}")
    for method, count in ANOMALY_COUNTS.items():
        lines.append(f"  {method:<25}: {count} anomalies detected")
    lines.append("")

    # ── Section 7: Raw Material Intelligence ─────────────────────────────────
    lines += ["─" * 80, "7. RAW MATERIAL QUALITY INTELLIGENCE", "─" * 80]
    rm_insights = [i for i in INSIGHTS if i.startswith("[RAW-MATERIAL]")]
    for ri in rm_insights:
        lines.append(f"  {ri[15:]}")
    lines.append("")

    # ── Section 8: Operating Condition Summary ────────────────────────────────
    lines += ["─" * 80, "8. BEST vs WORST OPERATING CONDITIONS", "─" * 80]
    kpi = "Rolling Potassium Recovery (%)"
    if kpi in df.columns:
        q4 = df[df[kpi] >= df[kpi].quantile(0.75)]
        q1 = df[df[kpi] <= df[kpi].quantile(0.25)]
        lines.append(f"  High Recovery (Q4) Operating Profile:")
        lines.append(f"    Best seasons     : {q4['Season'].value_counts().idxmax() if 'Season' in q4.columns else 'N/A'}")
        if "Year" in q4.columns and len(q4) > 0:
            lines.append(f"    Most common year : {int(q4['Year'].mode().iloc[0]) if len(q4['Year'].mode()) > 0 else 'N/A'}")
        if "Mg/K Ratio" in q4.columns:
            lines.append(f"    Avg Mg/K Ratio   : {q4['Mg/K Ratio'].mean():.3f}")
        lines.append(f"\n  Low Recovery (Q1) Operating Profile:")
        lines.append(f"    Most affected season: {q1['Season'].value_counts().idxmax() if 'Season' in q1.columns else 'N/A'}")
        if "Mg/K Ratio" in q1.columns:
            lines.append(f"    Avg Mg/K Ratio      : {q1['Mg/K Ratio'].mean():.3f}")
    lines.append("")

    # ── Section 9: Data Coverage ──────────────────────────────────────────────
    lines += ["─" * 80, "9. DATA COVERAGE SUMMARY", "─" * 80]
    lines.append(f"  Total records analyzed     : {len(df):,}")
    lines.append(f"  Year range                 : {int(df['Year'].min())} – {int(df['Year'].max())}")
    lines.append(f"  Process stages             : {', '.join(df['Process Stage'].dropna().unique().tolist())}")
    lines.append(f"  Visualizations generated   : {len(PLOTS_SAVED)}")
    lines.append(f"  Output directory           : {OUTPUT_DIR}")
    lines += ["", "=" * 80, "END OF REPORT", "=" * 80]

    report_text = "\n".join(lines)
    with open(OUTPUT_DIR / "executive_process_insights.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    logger.info("Saved: executive_process_insights.txt")
    return report_text


# ─────────────────────────────────────────────────────────────────────────────
# STEP L — INDUSTRIAL REPORT (XLSX)
# ─────────────────────────────────────────────────────────────────────────────
def export_reports(df: pd.DataFrame):
    logger.info("=" * 70)
    logger.info("STEP L  Industrial Process Intelligence Report (XLSX)")
    logger.info("=" * 70)

    wb = Workbook()

    # ── Summary sheet ────────────────────────────────────────────────────────
    ws_cover = wb.active
    ws_cover.title = "Report Summary"
    hdr_fill = PatternFill("solid", fgColor="1F3864")
    hdr_font = Font(color="FFFFFF", bold=True, size=12)
    thin     = Side(style="thin", color="CCCCCC")
    border   = Border(left=thin, right=thin, top=thin, bottom=thin)
    center   = Alignment(horizontal="center", vertical="center", wrap_text=True)

    summary_info = [
        ("Report", "Manthan KCl Industrial Process Intelligence Report"),
        ("Generated On", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        ("Dataset", "process_analytics_dataset_readable.csv"),
        ("Total Records", f"{len(df):,}"),
        ("Year Range", f"{int(df['Year'].min())} – {int(df['Year'].max())}"),
        ("Process Stages", ", ".join(df["Process Stage"].dropna().unique().tolist())),
        ("Plots Generated", str(len(PLOTS_SAVED))),
        ("FCO Standard K2O", f">= {FCO_K2O_MIN}%"),
        ("FCO Standard NaCl", f"<= {FCO_NACL_MAX}%"),
        ("FCO Standard MgO", f"<= {FCO_MGO_MAX}%"),
        ("FCO Standard Moisture", f"<= {FCO_MOISTURE_MAX}%"),
    ]
    for r, (k, v) in enumerate(summary_info, 2):
        cell_k = ws_cover.cell(row=r, column=1, value=k)
        cell_v = ws_cover.cell(row=r, column=2, value=v)
        cell_k.fill, cell_k.font, cell_k.border = hdr_fill, hdr_font, border
        cell_k.alignment = center
        cell_v.border    = border
        cell_v.alignment = center
        cell_v.font      = Font(size=11)
    ws_cover.column_dimensions["A"].width = 30
    ws_cover.column_dimensions["B"].width = 65

    # ── Yearly KPI summary ──────────────────────────────────────────────────
    KPI_YEARLY = ["Rolling Potassium Recovery (%)", "NaCl Removal Efficiency (%)",
                  "Batch Stability Score", "Process Drift Score",
                  "Final K2O (%)", "Final NaCl (%)", "Final MgO (%)"]
    avail_kpis = [k for k in KPI_YEARLY if k in df.columns]
    if avail_kpis:
        yr_summ = df.groupby("Year")[avail_kpis].agg(["mean","std","count"]).round(4)
        yr_summ.columns = [f"{col[0]} ({col[1]})" for col in yr_summ.columns]
        yr_summ = yr_summ.reset_index()

        ws_yr = wb.create_sheet("Yearly KPI Summary")
        _xl_header(ws_yr, list(yr_summ.columns))
        _xl_rows(ws_yr, yr_summ)
        ws_yr.column_dimensions["A"].width = 10
        for i in range(2, len(yr_summ.columns)+1):
            ws_yr.column_dimensions[get_column_letter(i)].width = 28

    # ── Seasonal summary ─────────────────────────────────────────────────────
    if "Season" in df.columns:
        seas_summ = df.groupby("Season")[avail_kpis].agg(["mean","std"]).round(4)
        seas_summ.columns = [f"{col[0]} ({col[1]})" for col in seas_summ.columns]
        seas_summ = seas_summ.reset_index()

        ws_sea = wb.create_sheet("Seasonal Summary")
        _xl_header(ws_sea, list(seas_summ.columns))
        _xl_rows(ws_sea, seas_summ)
        for i in range(1, len(seas_summ.columns)+1):
            ws_sea.column_dimensions[get_column_letter(i)].width = 30

    # ── Stage summary ────────────────────────────────────────────────────────
    if "Process Stage" in df.columns:
        stage_summ = df.groupby("Process Stage")[avail_kpis].agg(["mean","count"]).round(4)
        stage_summ.columns = [f"{col[0]} ({col[1]})" for col in stage_summ.columns]
        stage_summ = stage_summ.reset_index()

        ws_stg = wb.create_sheet("Stage Summary")
        _xl_header(ws_stg, list(stage_summ.columns))
        _xl_rows(ws_stg, stage_summ)
        for i in range(1, len(stage_summ.columns)+1):
            ws_stg.column_dimensions[get_column_letter(i)].width = 32

    # ── All accumulated report sheets ────────────────────────────────────────
    for sheet_name, sheet_df in REPORT_SHEETS.items():
        if sheet_df is None or (isinstance(sheet_df, pd.DataFrame) and sheet_df.empty):
            continue
        safe_name = sheet_name[:31]
        ws = wb.create_sheet(safe_name)
        _xl_header(ws, list(sheet_df.columns))
        _xl_rows(ws, sheet_df)
        for i in range(1, len(sheet_df.columns)+1):
            ws.column_dimensions[get_column_letter(i)].width = 22

    # ── Anomaly counts ───────────────────────────────────────────────────────
    if ANOMALY_COUNTS:
        anom_ws = wb.create_sheet("Anomaly Summary")
        _xl_header(anom_ws, ["Method", "Anomaly Count"])
        for r, (method, count) in enumerate(ANOMALY_COUNTS.items(), 2):
            anom_ws.cell(row=r, column=1, value=method).border = border
            anom_ws.cell(row=r, column=2, value=count).border  = border
        anom_ws.column_dimensions["A"].width = 30
        anom_ws.column_dimensions["B"].width = 20

    # ── Plot index ───────────────────────────────────────────────────────────
    plot_ws = wb.create_sheet("Plot Index")
    _xl_header(plot_ws, ["#", "Plot File", "Description"])
    plot_descriptions = {
        "B_feature_sparsity":            "Feature null/sparsity analysis",
        "C_long_term_kpi_trends":        "Multi-KPI yearly trend with regression lines",
        "C_yearly_fco_product_quality":  "Final K2O and NaCl by year vs FCO standards",
        "C_rolling_k_recovery_trend":    "Monthly rolling K recovery with 6-mo rolling mean",
        "D_seasonal_kpi_boxplots":       "Seasonal boxplots for key process KPIs",
        "D_seasonal_recovery_kde":       "KDE density of recovery by season",
        "D_stability_season_year_heatmap":"Stability heatmap: Year x Season",
        "D_monthly_recovery_trend":      "Monthly mean K recovery index",
        "E_fco_compliance_rates":        "FCO pass/fail rate per parameter",
        "E_k2o_distribution_vs_fco":     "Final K2O histogram vs FCO minimum",
        "E_fco_pass_rate_by_year":       "FCO full compliance rate per year",
        "E_fco_failure_season_year_heatmap":"FCO failure count: Year x Season",
        "F_stability_time_series":       "Stability KPIs time series",
        "F_recovery_by_stage_boxplot":   "Recovery index by process stage",
        "F_drift_year_month_heatmap":    "Process drift: Year x Month heatmap",
        "G_full_correlation_heatmap":    "Full Pearson correlation matrix",
        "G_predictor_influence_ranking": "Top predictor variable rankings per target",
        "G_mutual_information_k2o":      "Mutual information scores for Final K2O",
        "H_anomaly_frequency_time":      "Monthly anomaly flag count over time",
        "H_anomaly_drift_vs_recovery":   "Anomaly scatter: drift vs recovery",
        "I_chemistry_best_worst_recovery":"Best vs worst chemistry windows",
        "I_mgk_ratio_vs_k2o":           "Mg/K ratio vs Final K2O by season",
        "I_chemistry_by_stage_kde":      "Chemistry KDE distributions by stage",
        "J_nacl_removal_distribution":   "NaCl removal efficiency distribution",
        "J_stage_composition_by_year":   "Stage row composition per year",
        "J_k2o_vs_nacl_fco_scatter":     "K2O vs NaCl FCO compliance scatter",
        "J_upstream_impurity_trend":     "Upstream impurity yearly trend",
        "J_ml_sg_trend":                 "Mother Liquor SG monthly trend",
        "J_process_consistency_distribution": "Process consistency score distribution",
    }
    for r, p in enumerate(PLOTS_SAVED, 2):
        desc = plot_descriptions.get(p.stem, "Industrial EDA visualization")
        plot_ws.cell(row=r, column=1, value=r-1).border = border
        plot_ws.cell(row=r, column=2, value=p.name).border = border
        plot_ws.cell(row=r, column=3, value=desc).border = border
    for i, w in enumerate([8, 55, 70], 1):
        plot_ws.column_dimensions[get_column_letter(i)].width = w

    report_path = OUTPUT_DIR / "industrial_process_intelligence_report.xlsx"
    wb.save(report_path)
    logger.info(f"Saved: industrial_process_intelligence_report.xlsx")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────
def main():
    start_time = datetime.datetime.now()
    logger.info("=" * 70)
    logger.info("  ADVANCED PROCESS EDA ENGINE — START")
    logger.info(f"  {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # A — Load & validate
    raw_df = load_and_validate_dataset()

    # B-prep — Build analysis-ready dataset
    df = build_analysis_ready_dataset(raw_df)

    # B — Dataset health
    analyze_dataset_health(df)

    # C — Long-term trends
    analyze_long_term_trends(df)

    # D — Seasonal intelligence
    analyze_seasonal_behavior(df)

    # E — FCO compliance
    analyze_fco_compliance(df)

    # F — Process stability
    analyze_process_stability(df)

    # G — Root-cause patterns
    discover_root_cause_patterns(df)

    # H — Anomaly detection
    detect_process_anomalies(df)

    # I — Raw material intelligence
    analyze_raw_material_quality(df)

    # J — Additional visualizations
    generate_visualizations(df)

    # K — Executive insights
    generate_executive_insights(df)

    # L — Full XLSX report
    export_reports(df)

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = (datetime.datetime.now() - start_time).total_seconds()
    all_outputs = (list(OUTPUT_DIR.glob("*.csv")) +
                   list(OUTPUT_DIR.glob("*.xlsx")) +
                   list(OUTPUT_DIR.glob("*.txt")) +
                   list(PLOTS_DIR.glob("*.png")))

    logger.info("=" * 70)
    logger.info("  ADVANCED EDA COMPLETE")
    logger.info(f"  Elapsed time     : {elapsed:.1f} seconds")
    logger.info(f"  Total outputs    : {len(all_outputs)}")
    logger.info(f"  Plots generated  : {len(PLOTS_SAVED)}")
    logger.info(f"  Insights captured: {len(INSIGHTS)}")
    logger.info(f"  Output directory : {OUTPUT_DIR}")
    logger.info("  Key outputs:")
    for f in sorted(all_outputs):
        sz = f.stat().st_size / 1024
        logger.info(f"    + {f.relative_to(OUTPUT_DIR)!s:<65} ({sz:>6.1f} KB)")
    logger.info("=" * 70)

    print(f"\n{'='*60}")
    print(f"  Advanced EDA Complete")
    print(f"  Elapsed          : {elapsed:.1f}s")
    print(f"  Plots generated  : {len(PLOTS_SAVED)}")
    print(f"  Insights found   : {len(INSIGHTS)}")
    print(f"  Output directory : {OUTPUT_DIR}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
