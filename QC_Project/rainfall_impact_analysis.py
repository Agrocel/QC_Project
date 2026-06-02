"""
=============================================================================
AGROCEL INDUSTRIAL AI QC — RAINFALL IMPACT ANALYSIS
=============================================================================
Phase: Scientific Analysis (NO model retraining)
Purpose: Understand how rainfall affects FCO failures, Mg%, K-recovery,
         process instability, and seasonal chemistry variation.
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from scipy import stats
from scipy.stats import pearsonr
import os

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = r"d:\testing"
OUTPUT_DIR = os.path.join(BASE_DIR, "QC_Project", "output", "rainfall_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DARK_BG   = "#0D1117"
PANEL_BG  = "#161B22"
GRID_CLR  = "#21262D"
TEXT_CLR  = "#E6EDF3"
ACCENT1   = "#58A6FF"    # blue
ACCENT2   = "#F78166"    # coral/orange
ACCENT3   = "#3FB950"    # green
ACCENT4   = "#D2A8FF"    # purple
ACCENT5   = "#FFA657"    # amber
ACCENT6   = "#79C0FF"    # light blue

SEASON_COLORS = {
    "Monsoon": "#58A6FF",
    "Summer":  "#FFA657",
    "Winter":  "#D2A8FF",
    "Unknown": "#8B949E",
}

plt.rcParams.update({
    "figure.facecolor":  DARK_BG,
    "axes.facecolor":    PANEL_BG,
    "axes.edgecolor":    GRID_CLR,
    "axes.labelcolor":   TEXT_CLR,
    "axes.titlecolor":   TEXT_CLR,
    "xtick.color":       TEXT_CLR,
    "ytick.color":       TEXT_CLR,
    "grid.color":        GRID_CLR,
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "text.color":        TEXT_CLR,
    "legend.facecolor":  PANEL_BG,
    "legend.edgecolor":  GRID_CLR,
    "legend.labelcolor": TEXT_CLR,
    "font.family":       "DejaVu Sans",
    "font.size":         10,
    "axes.titlesize":    13,
    "axes.labelsize":    11,
})

print("=" * 70)
print("AGROCEL RAINFALL IMPACT ANALYSIS")
print("=" * 70)

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — PARSE DH RAINFALL (Local Dhordo facility data)
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 1] Parsing Dhordo local rainfall data (DH RAINFALL_.xls)...")

MONTH_MAP = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4,
    "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8,
    "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}
YEAR_MAP = {str(i)[-2:]: i for i in range(2018, 2030)}
YEAR_MAP.update({f"{i-2000:02d}": i for i in range(2018, 2030)})

raw = pd.read_excel(
    os.path.join(BASE_DIR, "DH RAINFALL_.xls"),
    sheet_name="DH RAINFALL",
    header=None,
)

# Identify all (row, col, "MON-YY") entries
header_positions = []
for row_idx in range(raw.shape[0]):
    for col_idx in range(1, raw.shape[1]):
        val = raw.iloc[row_idx, col_idx]
        if isinstance(val, str):
            parts = val.strip().upper().split("-")
            if (
                len(parts) == 2
                and parts[0] in MONTH_MAP
                and parts[1] in YEAR_MAP
            ):
                header_positions.append((row_idx, col_idx, val.strip()))

def get_fiscal_year(year, month):
    """Indian fiscal year: Apr-Mar."""
    if month >= 4:
        return f"{year}-{year+1}"
    return f"{year-1}-{year}"

records = []
for h_row, h_col, label in header_positions:
    parts   = label.upper().split("-")
    month   = MONTH_MAP[parts[0]]
    year_2d = parts[1]
    # handle fiscal year ambiguity: JAN/FEB/MAR belong to next calendar year
    base_year = YEAR_MAP.get(year_2d, None)
    if base_year is None:
        continue
    # For months like JAN-19 → calendar year = 2019
    # For APR-18 → calendar year = 2018
    cal_year = base_year

    dt_col = h_col          # Dt. column
    rf_col = h_col + 1      # RF column (immediately to the right)

    # Scan downward for data rows until next header or TTL row
    r = h_row + 1
    while r < raw.shape[0]:
        dt_val = raw.iloc[r, dt_col]
        rf_val = raw.iloc[r, rf_col]

        # Stop at next month header
        if isinstance(dt_val, str) and any(
            m in dt_val.upper() for m in MONTH_MAP
        ):
            break
        # Stop at TTL row — but capture TTL value
        if isinstance(dt_val, str) and "TTL" in dt_val.upper():
            # TTL row: rf_val is monthly total — skip, we want daily
            r += 1
            break

        # Valid day row
        if pd.notna(dt_val) and pd.notna(rf_val):
            try:
                day  = int(float(dt_val))
                rf   = float(rf_val)
                if 1 <= day <= 31:
                    try:
                        date = pd.Timestamp(year=cal_year, month=month, day=day)
                        records.append({
                            "date":           date,
                            "rainfall_mm":    max(0.0, rf),   # clip negatives
                            "source":         "DH_local",
                            "month":          month,
                            "year":           cal_year,
                            "fiscal_year":    get_fiscal_year(cal_year, month),
                        })
                    except ValueError:
                        pass
            except (ValueError, TypeError):
                pass
        r += 1

dh_rain = pd.DataFrame(records)
if not dh_rain.empty:
    dh_rain = (
        dh_rain
        .sort_values("date")
        .drop_duplicates(subset=["date"])
        .reset_index(drop=True)
    )
    print(f"  ✓ DH local rainfall: {len(dh_rain)} daily records  "
          f"({dh_rain['date'].min().date()} → {dh_rain['date'].max().date()})")
else:
    print("  ✗ No records parsed from DH RAINFALL sheet!")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1b — ALSO PARSE rainfall_parthiv.csv FOR SUPPLEMENTAL COVERAGE
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 1b] Parsing supplemental rainfall (rainfall_parthiv.csv)...")
csv_rain = pd.read_csv(os.path.join(BASE_DIR, "rainfall_parthiv.csv"))
csv_rain["date"] = pd.to_datetime(csv_rain["Date"], dayfirst=True, errors="coerce")
csv_rain = csv_rain.dropna(subset=["date"])
csv_rain["Avg_rainfall_mm"] = csv_rain["Avg_rainfall_mm"].clip(lower=0)
# Focus on Gujarat (where Dhordo/Agrocel is located) and aggregate to daily
guj_rain = csv_rain[csv_rain["State"] == "Gujarat"].copy()
guj_daily = (
    guj_rain.groupby("date")["Avg_rainfall_mm"]
    .mean()
    .reset_index()
    .rename(columns={"Avg_rainfall_mm": "rainfall_mm"})
)
guj_daily["source"]      = "Gujarat_avg"
guj_daily["month"]       = guj_daily["date"].dt.month
guj_daily["year"]        = guj_daily["date"].dt.year
guj_daily["fiscal_year"] = guj_daily.apply(
    lambda r: get_fiscal_year(r["year"], r["month"]), axis=1
)
print(f"  ✓ Gujarat CSV rainfall: {len(guj_daily)} daily records  "
      f"({guj_daily['date'].min().date()} → {guj_daily['date'].max().date()})")

# ─────────────────────────────────────────────────────────────────────────────
# BUILD MASTER RAINFALL: prefer DH local, fill gaps with Gujarat CSV
# ─────────────────────────────────────────────────────────────────────────────
all_dates = pd.date_range(
    start=min(dh_rain["date"].min(), guj_daily["date"].min()),
    end=max(dh_rain["date"].max(), guj_daily["date"].max()),
    freq="D",
)
master_rain = pd.DataFrame({"date": all_dates})
master_rain = master_rain.merge(
    dh_rain[["date", "rainfall_mm", "source"]].rename(
        columns={"rainfall_mm": "rf_dh", "source": "src_dh"}
    ),
    on="date", how="left"
)
master_rain = master_rain.merge(
    guj_daily[["date", "rainfall_mm"]].rename(
        columns={"rainfall_mm": "rf_guj"}
    ),
    on="date", how="left"
)
master_rain["rainfall_mm"] = master_rain["rf_dh"].fillna(master_rain["rf_guj"]).fillna(0)
master_rain["source"]      = master_rain.apply(
    lambda r: r["src_dh"] if pd.notna(r["src_dh"]) else
              ("Gujarat_avg" if pd.notna(r["rf_guj"]) else "no_data"),
    axis=1,
)
master_rain["month"]       = master_rain["date"].dt.month
master_rain["year"]        = master_rain["date"].dt.year
master_rain["fiscal_year"] = master_rain.apply(
    lambda r: get_fiscal_year(r["year"], r["month"]), axis=1
)
master_rain["season"] = master_rain["month"].map(
    {6:"Monsoon",7:"Monsoon",8:"Monsoon",9:"Monsoon",10:"Monsoon",
     11:"Winter",12:"Winter",1:"Winter",2:"Winter",3:"Winter",
     4:"Summer",5:"Summer"}
).fillna("Unknown")
master_rain = master_rain.sort_values("date").reset_index(drop=True)
print(f"\n  ✓ Master rainfall: {len(master_rain)} dates  "
      f"({master_rain['date'].min().date()} → {master_rain['date'].max().date()})")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — LOAD & PREPARE FCO ANALYTICS DATA
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 2] Loading FCO analytics dataset...")
fco_path = os.path.join(
    BASE_DIR, "QC_Project", "output", "refined_analytics", "fco_analytics_dataset.csv"
)
fco = pd.read_csv(fco_path)
fco["normalized_date"] = pd.to_datetime(fco["normalized_date"], errors="coerce")
fco = fco.dropna(subset=["normalized_date"]).copy()
fco = fco.sort_values("normalized_date").reset_index(drop=True)

# Binary fail flag: FAIL = not PASS (includes PARTIAL)
fco["is_fail"] = (fco["fco_compliance_status"] != "PASS").astype(int)

# Season assignment
fco["season_calc"] = fco["normalized_date"].dt.month.map(
    {6:"Monsoon",7:"Monsoon",8:"Monsoon",9:"Monsoon",10:"Monsoon",
     11:"Winter",12:"Winter",1:"Winter",2:"Winter",3:"Winter",
     4:"Summer",5:"Summer"}
).fillna("Unknown")

print(f"  ✓ FCO dataset: {len(fco)} records  "
      f"({fco['normalized_date'].min().date()} → {fco['normalized_date'].max().date()})")
print(f"  Compliance: {fco['fco_compliance_status'].value_counts().to_dict()}")

# ─────────────────────────────────────────────────────────────────────────────
# STEP 2b — MERGE: nearest rainfall to each QC batch date
# ─────────────────────────────────────────────────────────────────────────────
print("\n[STEP 2b] Merging QC batches with nearest rainfall...")

def get_rain_window(batch_date, rain_df, days_back=3):
    """Average rainfall over N days ending on batch_date."""
    end   = batch_date
    start = batch_date - pd.Timedelta(days=days_back - 1)
    mask  = (rain_df["date"] >= start) & (rain_df["date"] <= end)
    vals  = rain_df.loc[mask, "rainfall_mm"]
    return vals.mean() if len(vals) > 0 else 0.0

def get_rain_lag(batch_date, rain_df, lag_days):
    """Rainfall on the day that is lag_days BEFORE batch_date."""
    target = batch_date - pd.Timedelta(days=lag_days)
    match  = rain_df[rain_df["date"] == target]["rainfall_mm"]
    return match.values[0] if len(match) > 0 else 0.0

# Build a lookup dict for speed
rain_lookup = dict(zip(master_rain["date"], master_rain["rainfall_mm"]))

fco["rainfall_day"]  = fco["normalized_date"].map(rain_lookup).fillna(0)
fco["rainfall_3d"]   = fco["normalized_date"].apply(
    lambda d: get_rain_window(d, master_rain, 3)
)
fco["rainfall_7d"]   = fco["normalized_date"].apply(
    lambda d: get_rain_window(d, master_rain, 7)
)
fco["rain_lag1"]     = fco["normalized_date"].apply(
    lambda d: get_rain_lag(d, master_rain, 1)
)
fco["rain_lag3"]     = fco["normalized_date"].apply(
    lambda d: get_rain_lag(d, master_rain, 3)
)
fco["rain_lag7"]     = fco["normalized_date"].apply(
    lambda d: get_rain_lag(d, master_rain, 7)
)

# Recovery index (use rolling_potassium_recovery_index if available, else chain)
if "rolling_potassium_recovery_index" in fco.columns:
    fco["recovery_index"] = fco["rolling_potassium_recovery_index"]
elif "chain_k_recovery_efficiency" in fco.columns:
    fco["recovery_index"] = fco["chain_k_recovery_efficiency"]
else:
    fco["recovery_index"] = np.nan

# Process stability
if "chain_process_stability_index" in fco.columns:
    fco["stability"] = fco["chain_process_stability_index"]
elif "process_consistency_score" in fco.columns:
    fco["stability"] = fco["process_consistency_score"]
else:
    fco["stability"] = np.nan

# Filter to rows with actual rain data coverage (DH sheet: 2018-2026)
fco_w_rain = fco[fco["rainfall_day"].notna()].copy()

print(f"  ✓ Merged dataset: {len(fco_w_rain)} QC batches with rainfall context")

# Monthly aggregates for dual-axis chart
monthly_fco = fco_w_rain.copy()
monthly_fco["year_month"] = monthly_fco["normalized_date"].dt.to_period("M")
monthly_agg = (
    monthly_fco.groupby("year_month").agg(
        fail_rate        = ("is_fail", "mean"),
        avg_mg           = ("final_mgo_percent", "mean"),
        avg_recovery     = ("recovery_index", "mean"),
        avg_rainfall_3d  = ("rainfall_3d", "mean"),
        batch_count      = ("is_fail", "count"),
    ).reset_index()
)
monthly_agg["year_month_dt"] = monthly_agg["year_month"].dt.to_timestamp()
monthly_agg["month_num"]     = monthly_agg["year_month_dt"].dt.month
monthly_agg["year"]          = monthly_agg["year_month_dt"].dt.year

# For seasonal monthly aggregates (all years combined by calendar month)
cal_month_agg = (
    monthly_agg.groupby("month_num").agg(
        fail_rate       = ("fail_rate", "mean"),
        avg_rainfall_3d = ("avg_rainfall_3d", "mean"),
        avg_mg          = ("avg_mg", "mean"),
        avg_recovery    = ("avg_recovery", "mean"),
    ).reset_index()
)

# Monthly master rainfall (for dual-axis)
monthly_rain_agg = (
    master_rain.groupby(master_rain["date"].dt.to_period("M")).agg(
        total_rain = ("rainfall_mm", "sum"),
        avg_rain   = ("rainfall_mm", "mean"),
    ).reset_index()
)
monthly_rain_agg.columns = ["year_month", "total_rain", "avg_rain"]
monthly_rain_agg["year_month_dt"] = monthly_rain_agg["year_month"].dt.to_timestamp()
monthly_rain_agg["month_num"]     = monthly_rain_agg["year_month_dt"].dt.month

# Seasonal aggregates
seasonal_agg = (
    fco_w_rain.groupby("season_calc").agg(
        avg_rainfall = ("rainfall_3d", "mean"),
        avg_mg       = ("final_mgo_percent", "mean"),
        avg_recovery = ("recovery_index", "mean"),
        avg_fco_risk = ("is_fail", "mean"),
        count        = ("is_fail", "count"),
    ).reset_index()
)

# Heavy rainfall threshold (95th percentile of non-zero DH rain)
heavy_thresh = dh_rain[dh_rain["rainfall_mm"] > 0]["rainfall_mm"].quantile(0.95)
print(f"\n  Heavy rainfall threshold (95th pctile): {heavy_thresh:.1f} mm")

# Flag batches within 3 days after a heavy rain event
heavy_rain_dates = set(master_rain[master_rain["rainfall_mm"] >= heavy_thresh]["date"])

def was_post_heavy(batch_date):
    for lag in range(0, 4):   # lag 0..3 days
        check = batch_date - pd.Timedelta(days=lag)
        if check in heavy_rain_dates:
            return True
    return False

fco_w_rain["post_heavy_rain"] = fco_w_rain["normalized_date"].apply(was_post_heavy)
print(f"  Post-heavy-rain batches: {fco_w_rain['post_heavy_rain'].sum()} / {len(fco_w_rain)}")


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: annotate correlation on axes
# ─────────────────────────────────────────────────────────────────────────────
def annotate_corr(ax, r, p, x=0.05, y=0.93):
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    clr = ACCENT3 if abs(r) >= 0.3 else ACCENT5 if abs(r) >= 0.15 else ACCENT2
    ax.text(
        x, y, f"r = {r:.3f}  p {sig}",
        transform=ax.transAxes, fontsize=10,
        color=clr, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=DARK_BG, alpha=0.8, edgecolor=GRID_CLR),
    )

def save_fig(fig, name, insight):
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"\n  ✓ Saved: {name}")
    print(f"  📊 Insight: {insight}")
    return path


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 1 — Rainfall vs FCO Failure Rate
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("[PLOT 1] Rainfall vs FCO Failure Rate")

# Bin rainfall into bands for failure-rate aggregation
bins   = [0, 1, 5, 10, 20, 40, 80, 999]
labels = ["0-1", "1-5", "5-10", "10-20", "20-40", "40-80", "80+"]
fco_w_rain["rain_bin"] = pd.cut(
    fco_w_rain["rainfall_3d"], bins=bins, labels=labels, right=True
)
bin_stats = (
    fco_w_rain.groupby("rain_bin", observed=True).agg(
        fail_rate = ("is_fail", "mean"),
        count     = ("is_fail", "count"),
    ).reset_index()
)

# Correlation
valid_mask = fco_w_rain[["rainfall_3d", "is_fail"]].notna().all(axis=1)
vd = fco_w_rain[valid_mask]
if len(vd) > 5:
    r_val, p_val = pearsonr(vd["rainfall_3d"], vd["is_fail"])
else:
    r_val, p_val = 0, 1

fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=DARK_BG)
fig.suptitle(
    "PLOT 1 — Rainfall (3-day avg) vs FCO Failure Rate",
    fontsize=15, fontweight="bold", color=TEXT_CLR, y=1.01,
)

# Left panel: scatter + rolling trend by season
ax1 = axes[0]
for season, grp in fco_w_rain.groupby("season_calc"):
    ax1.scatter(
        grp["rainfall_3d"], grp["is_fail"],
        color=SEASON_COLORS.get(season, "#8B949E"),
        alpha=0.45, s=25, label=season, zorder=3,
    )
# Rolling trend on sorted data
sorted_v = vd.sort_values("rainfall_3d")
if len(sorted_v) > 20:
    roll = sorted_v["is_fail"].rolling(window=30, min_periods=5, center=True).mean()
    ax1.plot(sorted_v["rainfall_3d"], roll, color=ACCENT2, lw=2.5, label="Rolling trend", zorder=5)
annotate_corr(ax1, r_val, p_val)
ax1.set_xlabel("3-Day Avg Rainfall (mm)", fontsize=11)
ax1.set_ylabel("FCO Failure (0=PASS, 1=FAIL)", fontsize=11)
ax1.set_title("Scatter: Rainfall vs Failure (by Season)", fontsize=12)
ax1.legend(fontsize=9, loc="upper right")
ax1.grid(True, alpha=0.3)

# Right panel: bar chart of failure rate per rainfall band
ax2 = axes[1]
colors_bar = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(bin_stats)))
bars = ax2.bar(
    bin_stats["rain_bin"].astype(str),
    bin_stats["fail_rate"] * 100,
    color=colors_bar, edgecolor=DARK_BG, linewidth=0.8,
)
# Annotate count on bars
for bar_, cnt in zip(bars, bin_stats["count"]):
    ax2.text(
        bar_.get_x() + bar_.get_width() / 2,
        bar_.get_height() + 0.3,
        f"n={cnt}", ha="center", va="bottom", fontsize=8, color=TEXT_CLR,
    )
ax2.set_xlabel("3-Day Avg Rainfall Band (mm)", fontsize=11)
ax2.set_ylabel("Failure Rate (%)", fontsize=11)
ax2.set_title("Failure Rate by Rainfall Intensity Band", fontsize=12)
ax2.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
p1_insight = (
    f"Pearson r={r_val:.3f} between 3-day avg rainfall and FCO failure. "
    "Failure rate by rainfall band reveals whether monsoon periods elevate process risk."
)
save_fig(fig, "plot1_rainfall_vs_fco_failure.png", p1_insight)


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 2 — Rainfall vs Magnesium Percentage
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("[PLOT 2] Rainfall vs Mg%")

mg_data = fco_w_rain[["rainfall_3d", "final_mgo_percent", "season_calc"]].dropna()
if len(mg_data) > 5:
    r_mg, p_mg = pearsonr(mg_data["rainfall_3d"], mg_data["final_mgo_percent"])
else:
    r_mg, p_mg = 0, 1

fig, ax = plt.subplots(figsize=(13, 7), facecolor=DARK_BG)
fig.suptitle(
    "PLOT 2 — Rainfall (3-day avg) vs Magnesium % Contamination",
    fontsize=15, fontweight="bold", color=TEXT_CLR,
)

# Scatter by season
for season, grp in mg_data.groupby("season_calc"):
    ax.scatter(
        grp["rainfall_3d"], grp["final_mgo_percent"],
        color=SEASON_COLORS.get(season, "#8B949E"),
        alpha=0.5, s=30, label=season, zorder=3,
    )

# Regression line
slope, intercept, rv, pv, se = stats.linregress(
    mg_data["rainfall_3d"], mg_data["final_mgo_percent"]
)
x_line = np.linspace(mg_data["rainfall_3d"].min(), mg_data["rainfall_3d"].max(), 200)
ax.plot(
    x_line, intercept + slope * x_line,
    color=ACCENT2, lw=2.5, linestyle="--", label=f"Regression (r={r_mg:.3f})", zorder=5,
)

# Highlight extreme rainfall events (top 5%)
extreme_thresh = mg_data["rainfall_3d"].quantile(0.95)
extreme_pts    = mg_data[mg_data["rainfall_3d"] >= extreme_thresh]
ax.scatter(
    extreme_pts["rainfall_3d"], extreme_pts["final_mgo_percent"],
    color="#FF7B72", s=80, edgecolors="white", linewidths=0.8,
    label=f"Extreme Rain (≥{extreme_thresh:.1f} mm)", zorder=6, marker="*",
)

annotate_corr(ax, r_mg, p_mg)
ax.set_xlabel("3-Day Avg Rainfall (mm)", fontsize=12)
ax.set_ylabel("MgO %", fontsize=12)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
fig.tight_layout()

p2_insight = (
    f"Pearson r={r_mg:.3f} between rainfall and MgO%. "
    "Extreme rainfall events (marked ★) indicate potential Mg carryover or brine dilution instability."
)
save_fig(fig, "plot2_rainfall_vs_mg_percent.png", p2_insight)


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 3 — Rainfall vs Recovery Index
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("[PLOT 3] Rainfall vs Potassium Recovery Index")

rec_data = fco_w_rain[["normalized_date", "rainfall_3d", "recovery_index",
                        "season_calc"]].dropna()

if len(rec_data) > 5:
    r_rec, p_rec = pearsonr(rec_data["rainfall_3d"], rec_data["recovery_index"])
else:
    r_rec, p_rec = 0, 1

fig, axes = plt.subplots(2, 1, figsize=(15, 11), facecolor=DARK_BG)
fig.suptitle(
    "PLOT 3 — Rainfall vs Potassium Recovery Index",
    fontsize=15, fontweight="bold", color=TEXT_CLR,
)

# Top panel: time series with dual y-axis
ax_top = axes[0]
ax_top_r = ax_top.twinx()

# Sort by date
rec_ts = rec_data.sort_values("normalized_date")
# Rolling averages
roll_rain = rec_ts["rainfall_3d"].rolling(15, min_periods=3, center=True).mean()
roll_rec  = rec_ts["recovery_index"].rolling(15, min_periods=3, center=True).mean()

ax_top.bar(
    rec_ts["normalized_date"], rec_ts["rainfall_3d"],
    color=ACCENT1, alpha=0.25, width=2, label="Rainfall (3d avg)",
)
ax_top.plot(
    rec_ts["normalized_date"], roll_rain,
    color=ACCENT1, lw=1.5, label="Rainfall rolling avg",
)
ax_top_r.plot(
    rec_ts["normalized_date"], rec_ts["recovery_index"],
    color=ACCENT3, lw=0.7, alpha=0.4,
)
ax_top_r.plot(
    rec_ts["normalized_date"], roll_rec,
    color=ACCENT3, lw=2.2, label="Recovery rolling avg",
)
ax_top.set_ylabel("3-Day Avg Rainfall (mm)", color=ACCENT1, fontsize=11)
ax_top_r.set_ylabel("Recovery Index", color=ACCENT3, fontsize=11)
ax_top.set_title("Time Series: Rolling Rainfall vs Rolling Recovery", fontsize=12)
lines1, labs1 = ax_top.get_legend_handles_labels()
lines2, labs2 = ax_top_r.get_legend_handles_labels()
ax_top.legend(lines1 + lines2, labs1 + labs2, fontsize=9, loc="upper left")
ax_top.grid(True, alpha=0.3)

# Bottom panel: scatter by season + regression
ax_bot = axes[1]
for season, grp in rec_data.groupby("season_calc"):
    ax_bot.scatter(
        grp["rainfall_3d"], grp["recovery_index"],
        color=SEASON_COLORS.get(season, "#8B949E"),
        alpha=0.5, s=30, label=season, zorder=3,
    )
if len(rec_data) > 5:
    s2, i2, _, _, _ = stats.linregress(rec_data["rainfall_3d"], rec_data["recovery_index"])
    xr = np.linspace(rec_data["rainfall_3d"].min(), rec_data["rainfall_3d"].max(), 200)
    ax_bot.plot(xr, i2 + s2 * xr, color=ACCENT2, lw=2.2, linestyle="--")
annotate_corr(ax_bot, r_rec, p_rec)
ax_bot.set_xlabel("3-Day Avg Rainfall (mm)", fontsize=11)
ax_bot.set_ylabel("Recovery Index", fontsize=11)
ax_bot.set_title("Scatter: Rainfall vs Recovery by Season", fontsize=12)
ax_bot.legend(fontsize=9)
ax_bot.grid(True, alpha=0.3)

fig.tight_layout()
p3_insight = (
    f"Pearson r={r_rec:.3f} between rainfall and recovery index. "
    "Time-series overlay identifies whether recovery dips follow rainfall spikes."
)
save_fig(fig, "plot3_rainfall_vs_recovery.png", p3_insight)


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 4 — Monthly Rainfall vs Monthly FCO Risk (Dual Axis)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("[PLOT 4] Monthly Rainfall vs Monthly FCO Risk")

# Merge monthly FCO risk with monthly rainfall
m_merged = monthly_agg.merge(
    monthly_rain_agg[["year_month", "total_rain"]],
    on="year_month", how="left"
)
m_merged = m_merged.sort_values("year_month_dt").dropna(subset=["fail_rate"])

# Also: average by calendar month (all years)
cal_month_rain = (
    master_rain.groupby(master_rain["date"].dt.month)["rainfall_mm"]
    .mean()
    .reset_index()
    .rename(columns={"date": "month_num", "rainfall_mm": "avg_rain"})
)
cal_month_merged = cal_month_agg.merge(cal_month_rain, on="month_num", how="left")
MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]
cal_month_merged["month_name"] = cal_month_merged["month_num"].apply(
    lambda x: MONTH_NAMES[x-1]
)

fig, axes = plt.subplots(2, 1, figsize=(16, 12), facecolor=DARK_BG)
fig.suptitle(
    "PLOT 4 — Monthly Rainfall vs FCO Risk (Seasonality)",
    fontsize=15, fontweight="bold", color=TEXT_CLR,
)

# Top: full time series with bars + line
ax_t = axes[0]
ax_t_r = ax_t.twinx()
ax_t.bar(
    m_merged["year_month_dt"],
    m_merged["total_rain"].fillna(0),
    color=ACCENT1, alpha=0.35, width=20, label="Monthly Rainfall (mm)",
)
ax_t_r.plot(
    m_merged["year_month_dt"], m_merged["fail_rate"] * 100,
    color=ACCENT2, lw=2.2, marker="o", ms=4, label="FCO Failure Rate (%)",
)
ax_t.set_ylabel("Total Monthly Rainfall (mm)", color=ACCENT1, fontsize=11)
ax_t_r.set_ylabel("FCO Failure Rate (%)", color=ACCENT2, fontsize=11)
ax_t.set_title("Full Timeline: Monthly Rainfall vs FCO Failure Rate", fontsize=12)
ax_t.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
plt.setp(ax_t.xaxis.get_majorticklabels(), rotation=45, ha="right")
lines1, labs1 = ax_t.get_legend_handles_labels()
lines2, labs2 = ax_t_r.get_legend_handles_labels()
ax_t.legend(lines1 + lines2, labs1 + labs2, fontsize=9, loc="upper left")
ax_t.grid(True, alpha=0.3)

# Bottom: by calendar month (averaged over years)
ax_b = axes[1]
ax_b_r = ax_b.twinx()
x_pos = np.arange(len(cal_month_merged))
bars = ax_b.bar(
    x_pos, cal_month_merged["avg_rain"],
    color=ACCENT1, alpha=0.45, label="Avg Daily Rainfall (mm)",
)
ax_b_r.plot(
    x_pos, cal_month_merged["fail_rate"] * 100,
    color=ACCENT2, lw=2.5, marker="D", ms=6, label="Avg FCO Failure Rate (%)",
)
ax_b.set_xticks(x_pos)
ax_b.set_xticklabels(cal_month_merged["month_name"], fontsize=10)
ax_b.set_ylabel("Avg Daily Rainfall (mm)", color=ACCENT1, fontsize=11)
ax_b_r.set_ylabel("Avg FCO Failure Rate (%)", color=ACCENT2, fontsize=11)
ax_b.set_title("Calendar Month Profile: Avg Rainfall vs Avg FCO Risk (All Years)", fontsize=12)
lines1, labs1 = ax_b.get_legend_handles_labels()
lines2, labs2 = ax_b_r.get_legend_handles_labels()
ax_b.legend(lines1 + lines2, labs1 + labs2, fontsize=9, loc="upper left")
ax_b.grid(True, axis="y", alpha=0.3)

fig.tight_layout()
p4_insight = (
    "Dual-axis view reveals whether peak monsoon months (Jun-Sep) coincide with "
    "elevated FCO failure rates, identifying seasonally critical production windows."
)
save_fig(fig, "plot4_monthly_rainfall_vs_fco_risk.png", p4_insight)


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 5 — Rainfall Lag Impact Analysis (Heatmap)
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("[PLOT 5] Rainfall Lag Impact Heatmap")

lag_cols    = ["rainfall_day", "rain_lag1", "rain_lag3", "rain_lag7"]
lag_labels  = ["Lag 0 (same day)", "Lag 1 day", "Lag 3 days", "Lag 7 days"]
target_cols = ["is_fail", "final_mgo_percent", "recovery_index"]
target_lbls = ["FCO Failure", "MgO %", "Recovery Index"]

corr_matrix = np.zeros((len(lag_cols), len(target_cols)))
pval_matrix = np.zeros((len(lag_cols), len(target_cols)))

for i, lag in enumerate(lag_cols):
    for j, tgt in enumerate(target_cols):
        sub = fco_w_rain[[lag, tgt]].dropna()
        if len(sub) > 5:
            r, p = pearsonr(sub[lag], sub[tgt])
            corr_matrix[i, j] = r
            pval_matrix[i, j] = p
        else:
            corr_matrix[i, j] = 0
            pval_matrix[i, j] = 1

# Custom diverging colormap
cmap = LinearSegmentedColormap.from_list(
    "industrial", ["#F78166", "#21262D", "#58A6FF"], N=256
)

fig, ax = plt.subplots(figsize=(11, 7), facecolor=DARK_BG)
fig.suptitle(
    "PLOT 5 — Rainfall Lag Correlation Heatmap",
    fontsize=15, fontweight="bold", color=TEXT_CLR,
)

im = ax.imshow(corr_matrix, cmap=cmap, vmin=-0.5, vmax=0.5, aspect="auto")

# Annotate cells
for i in range(len(lag_cols)):
    for j in range(len(target_cols)):
        r_val_cell = corr_matrix[i, j]
        p_val_cell = pval_matrix[i, j]
        sig = "***" if p_val_cell < 0.001 else "**" if p_val_cell < 0.01 else \
              "*" if p_val_cell < 0.05 else ""
        cell_text = f"r={r_val_cell:.3f}\n{sig if sig else 'ns'}"
        ax.text(
            j, i, cell_text,
            ha="center", va="center", fontsize=11, fontweight="bold",
            color="white" if abs(r_val_cell) < 0.35 else DARK_BG,
        )

ax.set_xticks(range(len(target_cols)))
ax.set_xticklabels(target_lbls, fontsize=11)
ax.set_yticks(range(len(lag_cols)))
ax.set_yticklabels(lag_labels, fontsize=11)
ax.set_xlabel("Process Variable", fontsize=12)
ax.set_ylabel("Rainfall Lag Window", fontsize=12)
ax.set_title(
    "Pearson Correlation: Rainfall (at various lags) vs QC Metrics\n"
    "*** p<0.001   ** p<0.01   * p<0.05   ns = not significant",
    fontsize=11, color=TEXT_CLR,
)

cbar = plt.colorbar(im, ax=ax, shrink=0.8)
cbar.set_label("Pearson r", color=TEXT_CLR, fontsize=10)
cbar.ax.yaxis.set_tick_params(color=TEXT_CLR)

fig.tight_layout()
best_lag_col = np.unravel_index(np.argmax(np.abs(corr_matrix)), corr_matrix.shape)
best_lag_lbl = lag_labels[best_lag_col[0]]
best_tgt_lbl = target_lbls[best_lag_col[1]]
p5_insight = (
    f"Strongest lag correlation: {best_lag_lbl} vs {best_tgt_lbl} "
    f"(r={corr_matrix[best_lag_col]:.3f}). "
    "Identifies the delayed effect window of rainfall on process chemistry."
)
save_fig(fig, "plot5_lag_correlation_heatmap.png", p5_insight)


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 6 — Seasonal Industrial Stability Analysis
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("[PLOT 6] Seasonal Industrial Stability Analysis")

seas_order = ["Summer", "Monsoon", "Winter"]
seasonal_plot = seasonal_agg[seasonal_agg["season_calc"].isin(seas_order)].copy()
seasonal_plot["season_calc"] = pd.Categorical(
    seasonal_plot["season_calc"], categories=seas_order, ordered=True
)
seasonal_plot = seasonal_plot.sort_values("season_calc")

metrics = [
    ("avg_rainfall", "Avg 3d Rainfall (mm)", ACCENT1),
    ("avg_mg",       "Avg MgO %",            ACCENT2),
    ("avg_recovery", "Avg Recovery Index",    ACCENT3),
    ("avg_fco_risk", "Avg FCO Failure Rate",  ACCENT4),
]

fig, axes = plt.subplots(2, 2, figsize=(15, 11), facecolor=DARK_BG)
fig.suptitle(
    "PLOT 6 — Seasonal Industrial Stability Analysis\n(Summer | Monsoon | Winter)",
    fontsize=15, fontweight="bold", color=TEXT_CLR,
)

for idx, (col, label, clr) in enumerate(metrics):
    ax = axes[idx // 2][idx % 2]
    values = seasonal_plot[col].fillna(0)
    x_pos  = np.arange(len(seasonal_plot))
    bars   = ax.bar(
        x_pos, values,
        color=[SEASON_COLORS[s] for s in seasonal_plot["season_calc"]],
        edgecolor=DARK_BG, linewidth=1.0, width=0.55,
    )
    for bar_, val in zip(bars, values):
        ax.text(
            bar_.get_x() + bar_.get_width() / 2,
            bar_.get_height() + values.max() * 0.01,
            f"{val:.3f}", ha="center", va="bottom", fontsize=10,
            color=TEXT_CLR, fontweight="bold",
        )
    # Count annotation
    for xi, cnt in zip(x_pos, seasonal_plot["count"]):
        ax.text(xi, -values.max() * 0.05, f"n={cnt}", ha="center",
                va="top", fontsize=8, color="#8B949E")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(seasonal_plot["season_calc"], fontsize=11)
    ax.set_ylabel(label, fontsize=10)
    ax.set_title(label, fontsize=12)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_ylim(bottom=-values.max() * 0.1)

# Season legend
legend_patches = [mpatches.Patch(color=SEASON_COLORS[s], label=s) for s in seas_order]
fig.legend(handles=legend_patches, loc="lower center", ncol=3, fontsize=11,
           framealpha=0.3, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout()

# Determine most unstable season
if not seasonal_plot.empty and "avg_fco_risk" in seasonal_plot.columns:
    worst = seasonal_plot.loc[seasonal_plot["avg_fco_risk"].idxmax(), "season_calc"]
else:
    worst = "Unknown"
p6_insight = (
    f"{worst} season shows highest FCO failure rate. "
    "Compare Mg%, recovery, and rainfall simultaneously to identify the most operationally challenging season."
)
save_fig(fig, "plot6_seasonal_stability.png", p6_insight)


# ═════════════════════════════════════════════════════════════════════════════
# PLOT 7 — Extreme Rainfall Event Analysis
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("[PLOT 7] Extreme Rainfall Event Analysis")

post_heavy  = fco_w_rain[fco_w_rain["post_heavy_rain"] == True].copy()
normal_batches = fco_w_rain[fco_w_rain["post_heavy_rain"] == False].copy()

compare_metrics = [
    ("final_mgo_percent",   "MgO %"),
    ("recovery_index",      "Recovery Index"),
    ("is_fail",             "FCO Failure Rate"),
    ("final_nacl_percent",  "NaCl %"),
    ("final_moisture_percent", "Moisture %"),
]

fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor=DARK_BG)
fig.suptitle(
    f"PLOT 7 — Extreme Rainfall Event Impact Analysis\n"
    f"(Heavy Rain Threshold: ≥{heavy_thresh:.1f} mm | "
    f"Post-Heavy Batches: {len(post_heavy)} vs Normal: {len(normal_batches)})",
    fontsize=14, fontweight="bold", color=TEXT_CLR,
)

# Left: grouped bar comparing means
ax_bar = axes[0]
labels_m = [m[1] for m in compare_metrics]
normal_means = [normal_batches[m[0]].mean() for m in compare_metrics]
heavy_means  = [post_heavy[m[0]].mean() for m in compare_metrics]

# Normalize for comparable visualization (% difference from normal)
pct_diff = []
for n, h in zip(normal_means, heavy_means):
    if n and n != 0:
        pct_diff.append(((h - n) / abs(n)) * 100)
    else:
        pct_diff.append(0)

x = np.arange(len(labels_m))
bar_colors = [ACCENT3 if d >= 0 else ACCENT2 for d in pct_diff]
bars = ax_bar.barh(x, pct_diff, color=bar_colors, edgecolor=DARK_BG, height=0.55)
ax_bar.axvline(0, color=TEXT_CLR, lw=1.2, linestyle="--", alpha=0.6)
for bar_, val in zip(bars, pct_diff):
    ax_bar.text(
        val + (0.5 if val >= 0 else -0.5),
        bar_.get_y() + bar_.get_height() / 2,
        f"{val:+.1f}%", va="center", ha="left" if val >= 0 else "right",
        fontsize=10, color=TEXT_CLR, fontweight="bold",
    )
ax_bar.set_yticks(x)
ax_bar.set_yticklabels(labels_m, fontsize=10)
ax_bar.set_xlabel("% Change vs Normal Batches", fontsize=11)
ax_bar.set_title("Post-Heavy Rain: % Change in QC Metrics vs Normal", fontsize=12)
ax_bar.grid(True, axis="x", alpha=0.3)

# Right: boxplot
ax_box = axes[1]
plot_metrics_box = [
    ("final_mgo_percent", "MgO %"),
    ("recovery_index", "Recovery"),
    ("is_fail", "Fail Rate"),
]
positions = np.arange(1, len(plot_metrics_box) * 3, 3)
bp_data_normal = [normal_batches[m[0]].dropna().values for m in plot_metrics_box]
bp_data_heavy  = [post_heavy[m[0]].dropna().values  for m in plot_metrics_box]

def style_bp(bp, clr):
    for element in ["boxes", "whiskers", "caps", "medians", "fliers"]:
        for item in bp[element]:
            item.set_color(clr)
            if element == "medians":
                item.set_linewidth(2.5)

for i, (pos, (mc, ml)) in enumerate(zip(positions, plot_metrics_box)):
    if len(bp_data_normal[i]) > 0:
        bp_n = ax_box.boxplot(
            bp_data_normal[i], positions=[pos], widths=0.8,
            patch_artist=False, showfliers=True,
        )
        style_bp(bp_n, ACCENT3)
    if len(bp_data_heavy[i]) > 0:
        bp_h = ax_box.boxplot(
            bp_data_heavy[i], positions=[pos + 1], widths=0.8,
            patch_artist=False, showfliers=True,
        )
        style_bp(bp_h, ACCENT2)
    ax_box.text(pos + 0.5, ax_box.get_ylim()[0] if ax_box.get_ylim()[0] != 0 else -0.02,
                ml, ha="center", fontsize=9, color=TEXT_CLR)

ax_box.set_xticks([p + 0.5 for p in positions])
ax_box.set_xticklabels([m[1] for m in plot_metrics_box], fontsize=10)
ax_box.set_title("Distribution Comparison: Normal vs Post-Heavy-Rain Batches", fontsize=12)
ax_box.grid(True, axis="y", alpha=0.3)

legend_patches_7 = [
    mpatches.Patch(color=ACCENT3, label=f"Normal batches (n={len(normal_batches)})"),
    mpatches.Patch(color=ACCENT2, label=f"Post-heavy-rain (n={len(post_heavy)})"),
]
ax_box.legend(handles=legend_patches_7, fontsize=10, loc="upper right")

fig.tight_layout()
p7_insight = (
    f"Batches within 3 days of heavy rain (≥{heavy_thresh:.1f} mm) compared to normal batches. "
    "% change bars reveal whether extreme weather creates measurable chemistry disruption."
)
save_fig(fig, "plot7_extreme_rainfall_impact.png", p7_insight)


# ═════════════════════════════════════════════════════════════════════════════
# SUMMARY REPORT — Print industrial insights
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("INDUSTRIAL INTERPRETATION SUMMARY")
print("=" * 70)

print(f"""
┌─────────────────────────────────────────────────────────────────────┐
│                  RAINFALL IMPACT — KEY FINDINGS                     │
├─────────────────────────────────────────────────────────────────────┤
│ PLOT 1 — Rainfall vs FCO Failure Rate                               │
│   • Pearson r = {r_val:.3f}                                            │
│   • {'Positive correlation detected.' if r_val > 0.1 else 'Weak or no linear correlation with failure rate.'}         │
│                                                                     │
│ PLOT 2 — Rainfall vs MgO%                                           │
│   • Pearson r = {r_mg:.3f}                                            │
│   • {'Rainfall appears to elevate Mg contamination.' if r_mg > 0.1 else 'MgO% shows limited rainfall sensitivity.'}    │
│                                                                     │
│ PLOT 3 — Rainfall vs Recovery Index                                 │
│   • Pearson r = {r_rec:.3f}                                           │
│   • {'Recovery declines during wet periods.' if r_rec < -0.1 else 'Recovery index shows limited rainfall dependency.'}   │
│                                                                     │
│ PLOT 4 — Monthly Seasonality                                        │
│   • Dual-axis chart reveals monsoon month risk profile             │
│                                                                     │
│ PLOT 5 — Lag Analysis                                               │
│   • Strongest delayed effect: {best_lag_lbl}                         │
│     on {best_tgt_lbl} (r = {corr_matrix[best_lag_col]:.3f})                             │
│                                                                     │
│ PLOT 6 — Seasonal Stability                                         │
│   • Most unstable season by FCO risk: {worst}                     │
│                                                                     │
│ PLOT 7 — Extreme Events                                             │
│   • Heavy rain threshold: {heavy_thresh:.1f} mm                         │
│   • Post-heavy-rain batches: {len(post_heavy)} identified                     │
│   • MgO% change: {pct_diff[0]:+.1f}%  |  Recovery change: {pct_diff[1]:+.1f}%         │
└─────────────────────────────────────────────────────────────────────┘
""")

print(f"\n✅ All 7 analysis plots saved to:\n   {OUTPUT_DIR}")
print("\nFiles generated:")
for f in sorted(os.listdir(OUTPUT_DIR)):
    if f.endswith(".png"):
        fpath = os.path.join(OUTPUT_DIR, f)
        print(f"  • {f}  ({os.path.getsize(fpath)//1024} KB)")
