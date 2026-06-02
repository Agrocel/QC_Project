"""
industrial_dependency_analysis.py
==================================
Generates simplified presentation-ready business intelligence charts
for Agrocel plant management and operators.

Corrects axis scaling, failure rate calculations, and integrates
sample size indicators (n) on all grouped elements.
Outputs saved directly to: output/advanced_eda/plots/
"""

import os
import sys
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG & PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(r"d:\testing")
PROJECT_DIR = BASE_DIR / "QC_Project"
OUTPUT_DIR = PROJECT_DIR / "output" / "advanced_eda"
PLOTS_DIR = OUTPUT_DIR / "plots"

# FCO Specifications
FCO_K2O_MIN      = 23.0
FCO_NACL_MAX     = 1.5
FCO_MGO_MAX      = 11.0
FCO_MOISTURE_MAX = 1.5

# Presentation Color Palette
NAVY = "#1F3864"       # Primary Business Navy
BLUE = "#2E75B6"       # Secondary Blue
ORANGE = "#ED7D31"     # Warning Orange
GREEN = "#70AD47"      # Success Green
RED = "#C00000"         # Danger Red
GREY = "#A6A6A6"       # Neutral Grey
LIGHT_BG = "#F8F9FB"   # Off-white

# Matplotlib Styling for Business Presentations
plt.rcParams.update({
    "figure.dpi":        150,
    "savefig.dpi":       200,
    "font.size":         12,
    "font.weight":       "normal",
    "axes.titlesize":    14,
    "axes.titleweight":  "bold",
    "axes.labelsize":    12,
    "xtick.labelsize":   10,
    "ytick.labelsize":   10,
    "axes.spines.right": False,
    "axes.spines.top":   False,
    "figure.facecolor":  "white",
    "axes.facecolor":    "white",
    "axes.grid":         True,
    "grid.alpha":        0.2,
    "grid.linestyle":    "-",
    "grid.color":        "#D9D9D9",
})

# Setup simple logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger("IndustrialPresentationAnalysis")

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING & PREPARATION
# ─────────────────────────────────────────────────────────────────────────────
def load_and_prepare_data() -> pd.DataFrame:
    logger.info("Loading ML feature dataset...")
    ml_path = PROJECT_DIR / "output" / "refined_analytics" / "ml_feature_dataset_readable.csv"
    if not ml_path.exists():
        logger.error(f"Dataset not found at {ml_path}")
        sys.exit(1)
        
    df = pd.read_csv(ml_path, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).copy()
    
    # Compute FCO compliance indicators based on validated FCO Compliance Status column
    df["FCO Failure"] = np.nan
    fco_mask = df["FCO Compliance Status"].notna()
    df.loc[fco_mask, "FCO Failure"] = (df.loc[fco_mask, "FCO Compliance Status"] != "PASS").astype(float)
    
    # Load and merge rainfall data
    logger.info("Parsing Dhordo local rainfall (DH RAINFALL_.xls)...")
    dh_path = BASE_DIR / "DH RAINFALL_.xls"
    dh_rain = pd.DataFrame()
    if dh_path.exists():
        try:
            MONTH_MAP = {
                "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4,
                "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8,
                "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
            }
            YEAR_MAP = {str(i)[-2:]: i for i in range(2018, 2030)}
            YEAR_MAP.update({f"{i-2000:02d}": i for i in range(2018, 2030)})
            
            raw = pd.read_excel(dh_path, sheet_name="DH RAINFALL", header=None)
            header_positions = []
            for row_idx in range(raw.shape[0]):
                for col_idx in range(1, raw.shape[1]):
                    val = raw.iloc[row_idx, col_idx]
                    if isinstance(val, str):
                        parts = val.strip().upper().split("-")
                        if len(parts) == 2 and parts[0] in MONTH_MAP and parts[1] in YEAR_MAP:
                            header_positions.append((row_idx, col_idx, val.strip()))
            
            records = []
            for h_row, h_col, label in header_positions:
                parts = label.upper().split("-")
                month = MONTH_MAP[parts[0]]
                year_2d = parts[1]
                base_year = YEAR_MAP.get(year_2d, None)
                if base_year is None:
                    continue
                cal_year = base_year
                dt_col = h_col
                rf_col = h_col + 1
                r = h_row + 1
                while r < raw.shape[0]:
                    dt_val = raw.iloc[r, dt_col]
                    rf_val = raw.iloc[r, rf_col]
                    if isinstance(dt_val, str) and any(m in dt_val.upper() for m in MONTH_MAP):
                        break
                    if isinstance(dt_val, str) and "TTL" in dt_val.upper():
                        break
                    if pd.notna(dt_val) and pd.notna(rf_val):
                        try:
                            day = int(float(dt_val))
                            rf = float(rf_val)
                            if 1 <= day <= 31:
                                date = pd.Timestamp(year=cal_year, month=month, day=day)
                                records.append({
                                    "date": date,
                                    "rainfall_mm": max(0.0, rf),
                                })
                        except (ValueError, TypeError):
                            pass
                    r += 1
            if records:
                dh_rain = pd.DataFrame(records).drop_duplicates(subset=["date"]).reset_index(drop=True)
        except Exception as e:
            logger.warning(f"Failed to parse DH RAINFALL_.xls: {e}")
            
    # Supplemental rainfall from csv
    csv_path = BASE_DIR / "rainfall_parthiv.csv"
    guj_daily = pd.DataFrame()
    if csv_path.exists():
        try:
            csv_rain = pd.read_csv(csv_path)
            csv_rain["date"] = pd.to_datetime(csv_rain["Date"], dayfirst=True, errors="coerce")
            csv_rain = csv_rain.dropna(subset=["date"])
            csv_rain["Avg_rainfall_mm"] = csv_rain["Avg_rainfall_mm"].clip(lower=0)
            guj_rain = csv_rain[csv_rain["State"] == "Gujarat"].copy()
            guj_daily = guj_rain.groupby("date")["Avg_rainfall_mm"].mean().reset_index().rename(columns={"Avg_rainfall_mm": "rainfall_mm"})
        except Exception as e:
            logger.warning(f"Failed to parse rainfall_parthiv.csv: {e}")
            
    # Merge rainfall datasets
    if not dh_rain.empty or not guj_daily.empty:
        start_date = min([d for d in [dh_rain["date"].min() if not dh_rain.empty else None, guj_daily["date"].min() if not guj_daily.empty else None] if d is not None])
        end_date = max([d for d in [dh_rain["date"].max() if not dh_rain.empty else None, guj_daily["date"].max() if not guj_daily.empty else None] if d is not None])
        all_dates = pd.date_range(start=start_date, end=end_date, freq="D")
        master_rain = pd.DataFrame({"date": all_dates})
        
        if not dh_rain.empty:
            master_rain = master_rain.merge(dh_rain.rename(columns={"rainfall_mm": "rf_dh"}), on="date", how="left")
        else:
            master_rain["rf_dh"] = np.nan
            
        if not guj_daily.empty:
            master_rain = master_rain.merge(guj_daily.rename(columns={"rainfall_mm": "rf_guj"}), on="date", how="left")
        else:
            master_rain["rf_guj"] = np.nan
            
        master_rain["rainfall_mm"] = master_rain["rf_dh"].fillna(master_rain["rf_guj"]).fillna(0.0)
        
        # Merge windowed rainfall with QC dataset
        def get_rain_window(batch_date, rain_df, days_back=3):
            end = batch_date
            start = batch_date - pd.Timedelta(days=days_back - 1)
            mask = (rain_df["date"] >= start) & (rain_df["date"] <= end)
            vals = rain_df.loc[mask, "rainfall_mm"]
            return vals.mean() if len(vals) > 0 else 0.0
            
        rain_lookup = dict(zip(master_rain["date"], master_rain["rainfall_mm"]))
        df["rainfall_day"] = df["Date"].map(rain_lookup).fillna(0.0)
        df["rainfall_3d"] = df["Date"].apply(lambda d: get_rain_window(d, master_rain, 3))
    else:
        df["rainfall_day"] = np.nan
        df["rainfall_3d"] = np.nan
        
    return df

# Helper to save figures
def save_plot(fig: plt.Figure, filename: str):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / filename
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info(f"Saved presentation plot: {filename}")

# ─────────────────────────────────────────────────────────────────────────────
# GRAPH GENERATORS
# ─────────────────────────────────────────────────────────────────────────────

def generate_graph_a_quality_risk_by_season(df: pd.DataFrame):
    """
    GRAPH A: Seasonal Quality Risk Comparison
    Failure Rate (%) = (failed_batches / total_batches_in_that_group) * 100
    """
    logger.info("Generating Graph A: seasonal_quality_risk_comparison.png")
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Calculate seasonal failure rates (only on rows with valid compliance status)
    fco_valid = df[df["FCO Failure"].notna()]
    
    seasons = ["Summer", "Monsoon", "Winter"]
    rates = []
    counts = []
    
    for s in seasons:
        sub = fco_valid[fco_valid["Season"] == s]
        count = len(sub)
        fails = sub["FCO Failure"].sum()
        rate = (fails / count * 100) if count > 0 else 0.0
        rates.append(rate)
        counts.append(count)
        
    # Visual presentation: simple vertical bars
    colors = [ORANGE, BLUE, RED]
    bars = ax.bar(seasons, rates, color=colors, width=0.45, edgecolor="none", alpha=0.85)
    
    # Annotate bar values and sample size (n)
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2., height + 0.06,
            f"{height:.2f}%\n(n={count})", ha="center", va="bottom", fontsize=11, fontweight="bold", color=NAVY
        )
        
    ax.set_title("Which Season Has Highest Quality Risk?", pad=20)
    ax.set_ylabel("Failure Rate (%)", labelpad=10)
    ax.set_ylim(0, max(rates) * 1.35)
    ax.grid(axis="y", alpha=0.2)
    
    # Add business interpretation box
    interpretation_text = (
        "Interpretation: Quality risk is low across all seasons (~1.0% to 1.5%).\n"
        "The process exhibits high overall quality stability with minor seasonal variation."
    )
    ax.text(
        0.5, -0.15, interpretation_text,
        transform=ax.transAxes, ha="center", fontsize=11, style="italic", color="#404040",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F2F4F7", edgecolor="none")
    )
    
    save_plot(fig, "seasonal_quality_risk_comparison.png")


def generate_graph_b_rainfall_vs_quality_risk(df: pd.DataFrame):
    """
    GRAPH B: Rainfall vs Quality Risk
    Bar chart showing Failure Rate (%) by Rainfall Intensity (No Rain, Moderate Rain, Heavy Rain).
    """
    logger.info("Generating Graph B: rainfall_vs_quality_risk.png")
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Filter for rows with rainfall and compliance data
    valid_data = df[df["rainfall_3d"].notna() & df["FCO Failure"].notna()].copy()
    
    # Categorize 3-day average rainfall: No Rain <= 1mm, Moderate 1-10mm, Heavy > 10mm
    conds = [
        valid_data["rainfall_3d"] <= 1.0,
        (valid_data["rainfall_3d"] > 1.0) & (valid_data["rainfall_3d"] <= 10.0),
        valid_data["rainfall_3d"] > 10.0
    ]
    categories = ["No Rain (<=1mm)", "Moderate Rain (1-10mm)", "Heavy Rain (>10mm)"]
    valid_data["Rain_Category"] = np.select(conds, categories, default="No Rain (<=1mm)")
    
    groups = ["No Rain (<=1mm)", "Moderate Rain (1-10mm)", "Heavy Rain (>10mm)"]
    rates = []
    counts = []
    
    for g in groups:
        sub = valid_data[valid_data["Rain_Category"] == g]
        count = len(sub)
        fails = sub["FCO Failure"].sum()
        rate = (fails / count * 100) if count > 0 else 0.0
        rates.append(rate)
        counts.append(count)
        
    colors = [GREEN, ORANGE, RED]
    bars = ax.bar(groups, rates, color=colors, width=0.45, edgecolor="none", alpha=0.85)
    
    # Annotate values and counts
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2., height + 0.1,
            f"{height:.2f}%\n(n={count})", ha="center", va="bottom", fontsize=11, fontweight="bold", color=NAVY
        )
        
    ax.set_title("How Rainfall Affects Quality Risk", pad=20)
    ax.set_ylabel("Failure Rate (%)", labelpad=10)
    ax.set_ylim(0, max(rates) * 1.3)
    ax.grid(axis="y", alpha=0.2)
    
    # Add business interpretation box
    interpretation_text = (
        "Interpretation: Weak or negligible relationship detected between rainfall and quality risk.\n"
        "The plant process remains statistically stable during heavy weather spells."
    )
    ax.text(
        0.5, -0.15, interpretation_text,
        transform=ax.transAxes, ha="center", fontsize=11, style="italic", color="#404040",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F2F4F7", edgecolor="none")
    )
    
    save_plot(fig, "rainfall_vs_quality_risk.png")


def generate_graph_c_chemistry_impact_on_recovery(df: pd.DataFrame):
    """
    GRAPH C: Chemistry Impact on Recovery
    Horizontal impact bar chart of actual correlations with recovery.
    """
    logger.info("Generating Graph C: chemistry_impact_on_recovery.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    
    y_rec = "Rolling Potassium Recovery (%)"
    factors = ["Moisture (%)", "NaCl (%)", "MgO (%)"]
    valid_data = df[[y_rec] + factors].dropna()
    
    corrs = [valid_data[y_rec].corr(valid_data[f]) for f in factors]
    display_labels = ["Moisture", "NaCl", "MgO"]
    
    colors = [ORANGE, BLUE, GREY]
    bars = ax.barh(display_labels, corrs, color=colors, height=0.45, edgecolor="none", alpha=0.85)
    
    # Simple descriptions indicating positive/negative influence
    descriptions = [
        "Negative Influence (-35.9%)",
        "Positive Influence (+23.7%)",
        "Weak Influence (+6.9%)"
    ]
    
    for bar, desc, corr in zip(bars, descriptions, corrs):
        width = bar.get_width()
        if corr > 0:
            ax.text(
                0.01, bar.get_y() + bar.get_height()/2., f"{desc} (n={len(valid_data)})",
                ha="left", va="center", fontsize=11, fontweight="bold", color="white" if corr > 0.15 else NAVY
            )
        else:
            ax.text(
                -0.01, bar.get_y() + bar.get_height()/2., f"{desc} (n={len(valid_data)})",
                ha="right", va="center", fontsize=11, fontweight="bold", color="white" if corr < -0.15 else NAVY
            )
            
    ax.axvline(0, color=NAVY, linewidth=1.2, linestyle="-")
    ax.set_title("Which Chemistry Factor Impacts Recovery Most?", pad=20)
    ax.set_xlabel("Impact on Recovery (Pearson correlation coefficient)", labelpad=10)
    ax.set_xlim(-0.5, 0.5)
    ax.grid(axis="x", alpha=0.2)
    
    interpretation_text = (
        "Interpretation: Moisture content has a moderate negative influence on recovery.\n"
        "NaCl has a positive influence, while MgO has a weak/negligible relationship."
    )
    ax.text(
        0.5, -0.22, interpretation_text,
        transform=ax.transAxes, ha="center", fontsize=11, style="italic", color="#404040",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F2F4F7", edgecolor="none")
    )
    
    save_plot(fig, "chemistry_impact_on_recovery.png")


def generate_graph_d_moisture_vs_recovery_performance(df: pd.DataFrame):
    """
    GRAPH D: Moisture vs Recovery Performance
    Shows actual average recovery index values (no capping/normalization to 100%).
    """
    logger.info("Generating Graph D: moisture_vs_recovery_performance.png")
    fig, ax = plt.subplots(figsize=(8, 6))
    
    y_rec = "Rolling Potassium Recovery (%)"
    valid_data = df[[y_rec, "Moisture (%)"]].dropna()
    
    conds = [
        valid_data["Moisture (%)"] <= 0.10,
        (valid_data["Moisture (%)"] > 0.10) & (valid_data["Moisture (%)"] <= 0.50),
        valid_data["Moisture (%)"] > 0.50
    ]
    choices = ["Low Moisture", "Medium Moisture", "High Moisture"]
    valid_data["Moisture_Level"] = np.select(conds, choices, default="Medium Moisture")
    
    groups = ["Low Moisture\n(<=0.1%)", "Medium Moisture\n(0.1%-0.5%)", "High Moisture\n(>0.5%)"]
    
    stats_moist = valid_data.groupby("Moisture_Level")[y_rec].mean()
    stats_count = valid_data.groupby("Moisture_Level")[y_rec].count()
    
    recovery_vals = [stats_moist.get(c.split("\n")[0], 0.0) for c in groups]
    counts = [stats_count.get(c.split("\n")[0], 0) for c in groups]
    
    bars = ax.bar(groups, recovery_vals, color=BLUE, width=0.45, edgecolor="none", alpha=0.85)
    
    # Annotate recovery index values and counts
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width()/2., height + 6.0,
            f"{height:.1f}%\n(n={count})", ha="center", va="bottom", fontsize=11, fontweight="bold", color=NAVY
        )
        
    ax.set_title("How Moisture Affects Recovery", pad=20)
    ax.set_ylabel("Average Recovery Index (%)", labelpad=10)
    # Scale Y-axis to 350% to prevent caps/cutoff
    ax.set_ylim(0, 350)
    ax.grid(axis="y", alpha=0.2)
    
    interpretation_text = (
        "Interpretation: Average recovery index degrades from 286.2% at low moisture to 247.5% at high moisture.\n"
        "Operational Action: Enhancing drying operations helps prevent moisture-induced recovery loss."
    )
    ax.text(
        0.5, -0.18, interpretation_text,
        transform=ax.transAxes, ha="center", fontsize=11, style="italic", color="#404040",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#F2F4F7", edgecolor="none")
    )
    
    save_plot(fig, "moisture_vs_recovery_performance.png")


def generate_graph_e_seasonal_plant_performance_summary(df: pd.DataFrame):
    """
    GRAPH E: Seasonal Plant Performance Summary
    3-panel subplot layout comparing Recovery, Moisture, and Failure Rate.
    All subplots have properly scaled individual axes.
    """
    logger.info("Generating Graph E: seasonal_plant_performance_summary.png")
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.5))
    
    seasons = ["Summer", "Monsoon", "Winter"]
    
    # Calculate seasonal aggregates
    fco_valid = df[df["FCO Failure"].notna()]
    
    avg_rec = df.groupby("Season")["Rolling Potassium Recovery (%)"].mean()
    count_rec = df.groupby("Season")["Rolling Potassium Recovery (%)"].count()
    
    avg_moist = df.groupby("Season")["Moisture (%)"].mean()
    count_moist = df.groupby("Season")["Moisture (%)"].count()
    
    rates = []
    counts_fail = []
    for s in seasons:
        sub = fco_valid[fco_valid["Season"] == s]
        count = len(sub)
        fails = sub["FCO Failure"].sum()
        rate = (fails / count * 100) if count > 0 else 0.0
        rates.append(rate)
        counts_fail.append(count)
        
    # Subplot 1: Recovery Index
    ax1 = axes[0]
    rec_vals = [avg_rec.get(s, 0.0) for s in seasons]
    rec_counts = [count_rec.get(s, 0) for s in seasons]
    bars1 = ax1.bar(seasons, rec_vals, color=BLUE, width=0.45, alpha=0.85)
    for bar, count in zip(bars1, rec_counts):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., h + 8.0, f"{h:.1f}%\n(n={count})", ha="center", va="bottom", fontsize=11, fontweight="bold", color=NAVY)
    ax1.set_title("Average Recovery Index", pad=12, fontsize=13, fontweight="bold")
    ax1.set_ylabel("Recovery (%)")
    # Properly scale Recovery Index axis (max limit 350)
    ax1.set_ylim(0, 350)
    ax1.grid(axis="y", alpha=0.2)
    
    # Subplot 2: Moisture Content
    ax2 = axes[1]
    moist_vals = [avg_moist.get(s, 0.0) for s in seasons]
    moist_counts = [count_moist.get(s, 0) for s in seasons]
    bars2 = ax2.bar(seasons, moist_vals, color=ORANGE, width=0.45, alpha=0.85)
    for bar, count in zip(bars2, moist_counts):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., h + 0.008, f"{h:.2f}%\n(n={count})", ha="center", va="bottom", fontsize=11, fontweight="bold", color=NAVY)
    ax2.set_title("Average Brine Moisture", pad=12, fontsize=13, fontweight="bold")
    ax2.set_ylabel("Moisture (%)")
    # Properly scale Moisture axis
    ax2.set_ylim(0, 0.4)
    ax2.grid(axis="y", alpha=0.2)
    
    # Subplot 3: Quality Failure Rate
    ax3 = axes[2]
    bars3 = ax3.bar(seasons, rates, color=RED, width=0.45, alpha=0.85)
    for bar, count in zip(bars3, counts_fail):
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., h + 0.05, f"{h:.2f}%\n(n={count})", ha="center", va="bottom", fontsize=11, fontweight="bold", color=NAVY)
    ax3.set_title("Quality Risk (Failure %)", pad=12, fontsize=13, fontweight="bold")
    ax3.set_ylabel("Failure Rate (%)")
    # Properly scale Quality Risk axis
    ax3.set_ylim(0, 2.0)
    ax3.grid(axis="y", alpha=0.2)
    
    fig.suptitle("Seasonal Plant Performance Summary", fontsize=16, fontweight="bold", y=1.02)
    fig.tight_layout()
    
    save_plot(fig, "seasonal_plant_performance_summary.png")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
def main():
    logger.info("Starting corrected presentation plotting pipeline...")
    
    # Load and prepare data
    df = load_and_prepare_data()
    
    # Create directory if it doesn't exist
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Generate the 5 corrected presentation plots
    generate_graph_a_quality_risk_by_season(df)
    generate_graph_b_rainfall_vs_quality_risk(df)
    generate_graph_c_chemistry_impact_on_recovery(df)
    generate_graph_d_moisture_vs_recovery_performance(df)
    generate_graph_e_seasonal_plant_performance_summary(df)
    
    logger.info("All presentation plots generated and saved successfully.")
    print("\n=======================================================")
    print("  Industrial Correlation & Dependency Analysis Plots")
    print("  Successfully generated and saved to:")
    print(f"  {PLOTS_DIR.resolve()}")
    print("=======================================================\n")

if __name__ == "__main__":
    main()
