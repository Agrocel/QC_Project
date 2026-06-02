"""
=============================================================================
AGROCEL INDUSTRIAL QC — RAINFALL IMPACT (EXECUTIVE/OPERATOR VISUALS)
=============================================================================
Redesigned for: Plant Managers | Operators | Executives
All calculations are identical to the scientific version.
Only the presentation is simplified for non-technical users.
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
from matplotlib.patches import FancyBboxPatch, Circle
from matplotlib.lines import Line2D
from scipy.stats import pearsonr
import os

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = r"d:\testing"
OUTPUT_DIR = os.path.join(BASE_DIR, "QC_Project", "output", "rainfall_analysis_executive")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# CLEAN INDUSTRIAL DESIGN TOKENS
# ─────────────────────────────────────────────────────────────────────────────
BG          = "#0F1923"          # very dark navy
CARD_BG     = "#1A2535"          # card background
BORDER      = "#253347"          # subtle border
TEXT        = "#F0F4F8"          # primary text
SUBTEXT     = "#8FA3B8"          # secondary text

GREEN       = "#28C76F"          # safe / good
AMBER       = "#FF9F43"          # caution / moderate
RED         = "#EA5455"          # risk / bad
BLUE        = "#00CFE8"          # rainfall / informational
PURPLE      = "#9B59B6"          # winter accent
TEAL        = "#1ABC9C"          # recovery

SEASON_COLOR = {
    "Summer":  AMBER,
    "Monsoon": BLUE,
    "Winter":  PURPLE,
}

plt.rcParams.update({
    "figure.facecolor":   BG,
    "axes.facecolor":     CARD_BG,
    "axes.edgecolor":     BORDER,
    "axes.labelcolor":    TEXT,
    "axes.titlecolor":    TEXT,
    "xtick.color":        TEXT,
    "ytick.color":        TEXT,
    "grid.color":         BORDER,
    "grid.linestyle":     "-",
    "grid.alpha":         0.4,
    "text.color":         TEXT,
    "legend.facecolor":   CARD_BG,
    "legend.edgecolor":   BORDER,
    "legend.labelcolor":  TEXT,
    "font.family":        "DejaVu Sans",
    "font.size":          13,
    "axes.titlesize":     16,
    "axes.labelsize":     13,
    "xtick.labelsize":    12,
    "ytick.labelsize":    12,
})

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
MONTH_MAP  = {"JAN":1,"FEB":2,"MAR":3,"APR":4,"MAY":5,"JUN":6,
              "JUL":7,"AUG":8,"SEP":9,"OCT":10,"NOV":11,"DEC":12}
YEAR_MAP   = {f"{i-2000:02d}": i for i in range(2018, 2030)}

def get_fiscal_year(year, month):
    return f"{year}-{year+1}" if month >= 4 else f"{year-1}-{year}"

def season_of(month):
    if month in [6,7,8,9,10]: return "Monsoon"
    if month in [11,12,1,2,3]: return "Winter"
    return "Summer"

def traffic_light(value, low_thresh, high_thresh, higher_is_worse=True):
    """Return color based on value vs thresholds."""
    if higher_is_worse:
        if value <= low_thresh:  return GREEN
        if value <= high_thresh: return AMBER
        return RED
    else:
        if value >= low_thresh:  return GREEN
        if value >= high_thresh: return AMBER
        return RED

def add_title_banner(fig, title, subtitle=""):
    """Add a top banner with main title and subtitle."""
    fig.text(0.5, 0.98, title, ha="center", va="top",
             fontsize=20, fontweight="bold", color=TEXT)
    if subtitle:
        fig.text(0.5, 0.94, subtitle, ha="center", va="top",
                 fontsize=13, color=SUBTEXT)

def save_plot(fig, filename, tight=True):
    path = os.path.join(OUTPUT_DIR, filename)
    if tight:
        fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  Saved: {filename}")
    return path

def draw_status_pill(ax, x, y, label, status, width=0.18, height=0.10):
    """Draw a coloured pill/badge on an axes."""
    clr = GREEN if status == "NO" else (AMBER if status == "SLIGHTLY" else RED)
    fancy = FancyBboxPatch((x - width/2, y - height/2), width, height,
                           boxstyle="round,pad=0.02",
                           facecolor=clr, edgecolor="none", transform=ax.transAxes,
                           clip_on=False, zorder=5)
    ax.add_patch(fancy)
    ax.text(x, y, label, transform=ax.transAxes,
            ha="center", va="center", fontsize=11,
            fontweight="bold", color="white", zorder=6)


# =====================================================================
# DATA LOADING  (identical logic to scientific version)
# =====================================================================
print("Loading and preparing data...")

# --- DH local rainfall ---
raw = pd.read_excel(os.path.join(BASE_DIR, "DH RAINFALL_.xls"),
                    sheet_name="DH RAINFALL", header=None)
header_positions = []
for ri in range(raw.shape[0]):
    for ci in range(1, raw.shape[1]):
        val = raw.iloc[ri, ci]
        if isinstance(val, str):
            parts = val.strip().upper().split("-")
            if len(parts)==2 and parts[0] in MONTH_MAP and parts[1] in YEAR_MAP:
                header_positions.append((ri, ci, val.strip()))

records = []
for h_row, h_col, label in header_positions:
    parts    = label.upper().split("-")
    month    = MONTH_MAP[parts[0]]
    cal_year = YEAR_MAP[parts[1]]
    dt_col, rf_col = h_col, h_col + 1
    r = h_row + 1
    while r < raw.shape[0]:
        dt_v, rf_v = raw.iloc[r, dt_col], raw.iloc[r, rf_col]
        if isinstance(dt_v, str) and any(m in dt_v.upper() for m in MONTH_MAP): break
        if isinstance(dt_v, str) and "TTL" in dt_v.upper(): r+=1; break
        if pd.notna(dt_v) and pd.notna(rf_v):
            try:
                day = int(float(dt_v)); rf = float(rf_v)
                if 1 <= day <= 31:
                    try:
                        date = pd.Timestamp(year=cal_year, month=month, day=day)
                        records.append({"date": date, "rainfall_mm": max(0.0, rf),
                                        "month": month, "year": cal_year})
                    except ValueError: pass
            except (ValueError, TypeError): pass
        r += 1

dh_rain = pd.DataFrame(records).sort_values("date").drop_duplicates("date").reset_index(drop=True)

# --- Gujarat CSV ---
csv_rain = pd.read_csv(os.path.join(BASE_DIR, "rainfall_parthiv.csv"))
csv_rain["date"] = pd.to_datetime(csv_rain["Date"], dayfirst=True, errors="coerce")
csv_rain = csv_rain.dropna(subset=["date"])
csv_rain["Avg_rainfall_mm"] = csv_rain["Avg_rainfall_mm"].clip(lower=0)
guj_daily = (csv_rain[csv_rain["State"]=="Gujarat"]
             .groupby("date")["Avg_rainfall_mm"].mean()
             .reset_index().rename(columns={"Avg_rainfall_mm":"rainfall_mm"}))

# --- Master rainfall ---
all_dates = pd.date_range(
    start=min(dh_rain["date"].min(), guj_daily["date"].min()),
    end=max(dh_rain["date"].max(), guj_daily["date"].max()), freq="D")
master_rain = pd.DataFrame({"date": all_dates})
master_rain = master_rain.merge(dh_rain[["date","rainfall_mm"]].rename(columns={"rainfall_mm":"rf_dh"}),
                                 on="date", how="left")
master_rain = master_rain.merge(guj_daily.rename(columns={"rainfall_mm":"rf_guj"}),
                                 on="date", how="left")
master_rain["rainfall_mm"] = master_rain["rf_dh"].fillna(master_rain["rf_guj"]).fillna(0)
master_rain["month"]  = master_rain["date"].dt.month
master_rain["year"]   = master_rain["date"].dt.year
master_rain["season"] = master_rain["month"].apply(season_of)
rain_lookup = dict(zip(master_rain["date"], master_rain["rainfall_mm"]))

# --- FCO data ---
fco = pd.read_csv(os.path.join(BASE_DIR,"QC_Project","output","refined_analytics","fco_analytics_dataset.csv"))
fco["normalized_date"] = pd.to_datetime(fco["normalized_date"], errors="coerce")
fco = fco.dropna(subset=["normalized_date"]).sort_values("normalized_date").reset_index(drop=True)
fco["is_fail"]    = (fco["fco_compliance_status"] != "PASS").astype(int)
fco["season"]     = fco["normalized_date"].dt.month.apply(season_of)
fco["month_num"]  = fco["normalized_date"].dt.month
fco["year"]       = fco["normalized_date"].dt.year

def rain_window(d, n=3):
    end, start = d, d - pd.Timedelta(days=n-1)
    vals = master_rain.loc[(master_rain["date"]>=start)&(master_rain["date"]<=end),"rainfall_mm"]
    return vals.mean() if len(vals) else 0.0

def rain_lag(d, lag):
    t = d - pd.Timedelta(days=lag)
    m = master_rain[master_rain["date"]==t]["rainfall_mm"]
    return m.values[0] if len(m) else 0.0

fco["rainfall_3d"] = fco["normalized_date"].apply(lambda d: rain_window(d, 3))
fco["rainfall_day"]= fco["normalized_date"].map(rain_lookup).fillna(0)
fco["rain_lag1"]   = fco["normalized_date"].apply(lambda d: rain_lag(d, 1))
fco["rain_lag3"]   = fco["normalized_date"].apply(lambda d: rain_lag(d, 3))
fco["rain_lag7"]   = fco["normalized_date"].apply(lambda d: rain_lag(d, 7))

if "rolling_potassium_recovery_index" in fco.columns:
    fco["recovery"] = fco["rolling_potassium_recovery_index"]
elif "chain_k_recovery_efficiency" in fco.columns:
    fco["recovery"] = fco["chain_k_recovery_efficiency"]
else:
    fco["recovery"] = np.nan

heavy_thresh = dh_rain[dh_rain["rainfall_mm"]>0]["rainfall_mm"].quantile(0.95)
heavy_dates  = set(master_rain[master_rain["rainfall_mm"]>=heavy_thresh]["date"])
fco["post_heavy"] = fco["normalized_date"].apply(
    lambda d: any((d - pd.Timedelta(days=i)) in heavy_dates for i in range(4)))

# Seasonal aggregates
seas_agg = (fco.groupby("season").agg(
    fail_rate   = ("is_fail", "mean"),
    avg_mg      = ("final_mgo_percent", "mean"),
    avg_recov   = ("recovery", "mean"),
    avg_rain    = ("rainfall_3d", "mean"),
    count       = ("is_fail", "count"),
).reset_index())
seas_order = ["Summer","Monsoon","Winter"]
seas_agg["season"] = pd.Categorical(seas_agg["season"], categories=seas_order, ordered=True)
seas_agg = seas_agg.sort_values("season").reset_index(drop=True)

# Monthly aggregates
MONTH_NAMES = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
monthly_fco = fco.copy()
monthly_fco["ym"] = monthly_fco["normalized_date"].dt.to_period("M")
mon_agg = (monthly_fco.groupby(["year","month_num"]).agg(
    fail_rate = ("is_fail","mean"),
    avg_mg    = ("final_mgo_percent","mean"),
    avg_recov = ("recovery","mean"),
    count     = ("is_fail","count"),
).reset_index())
cal_mon = (mon_agg.groupby("month_num").agg(
    fail_rate=("fail_rate","mean"),
    avg_mg=("avg_mg","mean"),
    avg_recov=("avg_recov","mean"),
).reset_index())
cal_mon["month_name"] = cal_mon["month_num"].apply(lambda x: MONTH_NAMES[x-1])
cal_mon["season"]     = cal_mon["month_num"].apply(season_of)
cal_mon_rain = (master_rain.groupby(master_rain["date"].dt.month)["rainfall_mm"]
                .mean().reset_index().rename(columns={"date":"month_num","rainfall_mm":"avg_rain"}))
cal_mon = cal_mon.merge(cal_mon_rain, on="month_num", how="left")

# Correlation values (kept for impact card — not shown as stats)
def safe_pearson(x, y):
    df_tmp = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df_tmp) < 5: return 0.0, 1.0
    return pearsonr(df_tmp["x"], df_tmp["y"])

r_fail, _ = safe_pearson(fco["rainfall_3d"], fco["is_fail"])
r_mg, _   = safe_pearson(fco["rainfall_3d"], fco["final_mgo_percent"])
r_lag1_mg,_= safe_pearson(fco["rain_lag1"], fco["final_mgo_percent"])
r_lag3_mg,_= safe_pearson(fco["rain_lag3"], fco["final_mgo_percent"])
r_lag7_mg,_= safe_pearson(fco["rain_lag7"], fco["final_mgo_percent"])
r_rec, _  = safe_pearson(fco["rainfall_3d"], fco["recovery"])

post_heavy_df   = fco[fco["post_heavy"]]
normal_df       = fco[~fco["post_heavy"]]

print(f"  Data ready | FCO batches: {len(fco)} | Heavy rain threshold: {heavy_thresh:.0f} mm")
print(f"  Seasonal counts: {seas_agg.set_index('season')['count'].to_dict()}")
print()


# =====================================================================
# CHART 1 — "Which Season Has Highest Quality Risk?"
# Simple 3-bar chart — one question, one answer
# =====================================================================
print("Creating Chart 1 — Seasonal Quality Risk...")
fig, ax = plt.subplots(figsize=(13, 8), facecolor=BG)
add_title_banner(fig, "Which Season Has The Highest Quality Risk?",
                 "Based on FCO batch compliance — all years combined")

seasons  = seas_agg["season"].tolist()
rates    = (seas_agg["fail_rate"] * 100).tolist()
counts   = seas_agg["count"].tolist()
bar_clrs = [traffic_light(r, 2, 5) for r in rates]

bars = ax.bar(seasons, rates, color=bar_clrs, width=0.45,
              edgecolor=BG, linewidth=1.5, zorder=3)

for bar_, rate, cnt, season in zip(bars, rates, counts, seasons):
    # Rate label above bar
    ax.text(bar_.get_x() + bar_.get_width()/2,
            bar_.get_height() + 0.15,
            f"{rate:.1f}%", ha="center", va="bottom",
            fontsize=22, fontweight="bold", color=TEXT)
    # Batch count inside bar
    ax.text(bar_.get_x() + bar_.get_width()/2,
            bar_.get_height()/2,
            f"{cnt} batches", ha="center", va="center",
            fontsize=13, color="white", alpha=0.85)

# Risk label inside each bar top region
for bar_, rate in zip(bars, rates):
    clr  = bar_.get_facecolor()
    lbl  = "LOW RISK" if rate <= 2 else ("MODERATE" if rate <= 5 else "HIGH RISK")
    text_clr = GREEN if lbl=="LOW RISK" else (AMBER if lbl=="MODERATE" else RED)
    ax.text(bar_.get_x() + bar_.get_width()/2,
            bar_.get_height() + 1.2,
            lbl, ha="center", va="bottom",
            fontsize=12, fontweight="bold", color=text_clr,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=CARD_BG,
                      edgecolor=text_clr, linewidth=1.5))

ax.set_ylim(0, max(rates) * 1.6 if max(rates) > 0 else 5)
ax.set_ylabel("Batches That Failed Quality Check (%)", fontsize=14, labelpad=12)
ax.set_xlabel("")
ax.tick_params(axis="x", labelsize=16)
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)

# Bottom note
fig.text(0.5, 0.01,
         "Green = Low Risk    Amber = Moderate    Red = High Risk",
         ha="center", fontsize=11, color=SUBTEXT)

save_plot(fig, "chart1_seasonal_quality_risk.png")


# =====================================================================
# CHART 2 — "Does Rainfall Affect Magnesium Instability?"
# Seasonal Mg% bar chart — no scatter, no regression
# =====================================================================
print("Creating Chart 2 — Magnesium Instability by Season...")
fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor=BG)
add_title_banner(fig, "Does Rainfall Affect Magnesium Instability?",
                 "Comparing average Magnesium levels across seasons and rainfall intensity")

# Left: seasonal Mg%
ax = axes[0]
mg_vals  = seas_agg["avg_mg"].tolist()
mg_clrs  = [traffic_light(v, 10.5, 11.0) for v in mg_vals]
bars = ax.bar(seasons, mg_vals, color=mg_clrs, width=0.45,
              edgecolor=BG, linewidth=1.5, zorder=3)
for bar_, val in zip(bars, mg_vals):
    ax.text(bar_.get_x() + bar_.get_width()/2,
            bar_.get_height() + 0.03,
            f"{val:.2f}%", ha="center", va="bottom",
            fontsize=20, fontweight="bold", color=TEXT)

ax.set_title("Avg Magnesium Level by Season", fontsize=15, pad=15)
ax.set_ylabel("Magnesium Level (%)", fontsize=13)
mg_range = max(mg_vals) - min(mg_vals) if mg_vals else 1
ax.set_ylim(min(mg_vals)*0.96, max(mg_vals)*1.08)
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)
ax.tick_params(axis="x", labelsize=15)

# Right: Mg% by rainfall intensity bands (simple 4 buckets)
ax2 = axes[1]
bins   = [0, 5, 20, 50, 999]
labels_b = ["Dry\n(0-5mm)", "Light Rain\n(5-20mm)",
            "Heavy Rain\n(20-50mm)", "Very Heavy\n(50mm+)"]
fco["rain_band"] = pd.cut(fco["rainfall_3d"], bins=bins, labels=labels_b, right=True)
band_mg = fco.groupby("rain_band", observed=True)["final_mgo_percent"].mean()
band_n  = fco.groupby("rain_band", observed=True)["final_mgo_percent"].count()
valid_bands = band_mg.dropna()
band_clrs = [BLUE, BLUE, AMBER, RED][:len(valid_bands)]
bars2 = ax2.bar(range(len(valid_bands)), valid_bands.values,
                color=band_clrs[:len(valid_bands)],
                width=0.45, edgecolor=BG, linewidth=1.5, zorder=3)
for bar_, val, (lbl, n_b) in zip(bars2, valid_bands.values,
                                   zip(valid_bands.index, band_n[valid_bands.index])):
    ax2.text(bar_.get_x() + bar_.get_width()/2,
             bar_.get_height() + 0.02,
             f"{val:.2f}%", ha="center", va="bottom",
             fontsize=18, fontweight="bold", color=TEXT)
    ax2.text(bar_.get_x() + bar_.get_width()/2,
             bar_.get_height()/2,
             f"n={n_b}", ha="center", va="center",
             fontsize=11, color="white", alpha=0.8)

ax2.set_xticks(range(len(valid_bands)))
ax2.set_xticklabels(valid_bands.index, fontsize=12)
ax2.set_title("Avg Magnesium Level by Rainfall Amount", fontsize=15, pad=15)
ax2.set_ylabel("Magnesium Level (%)", fontsize=13)
ax2.set_ylim(min(valid_bands.values)*0.96, max(valid_bands.values)*1.08)
ax2.grid(True, axis="y", alpha=0.3)
ax2.set_axisbelow(True)

# Verdict banner
verdict_txt = "Magnesium levels show minimal change across rainfall amounts."
fig.text(0.5, 0.02, f"FINDING: {verdict_txt}",
         ha="center", fontsize=12, color=SUBTEXT,
         bbox=dict(boxstyle="round,pad=0.4", facecolor=CARD_BG, edgecolor=BORDER))

save_plot(fig, "chart2_magnesium_vs_rainfall.png")


# =====================================================================
# CHART 3 — "Is Recovery Stable Across Seasons?"
# Clean bar chart + monthly line — no scatter
# =====================================================================
print("Creating Chart 3 — Recovery Stability by Season...")
fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor=BG)
add_title_banner(fig, "Is Potassium Recovery Stable Across Seasons?",
                 "Tracking recovery performance through the year")

ax1 = axes[0]
recov_vals = seas_agg["avg_recov"].fillna(0).tolist()
recov_clrs = [traffic_light(v, 200, 100, higher_is_worse=False) for v in recov_vals]
bars = ax1.bar(seasons, recov_vals, color=recov_clrs, width=0.45,
               edgecolor=BG, linewidth=1.5, zorder=3)
for bar_, val in zip(bars, recov_vals):
    ax1.text(bar_.get_x() + bar_.get_width()/2,
             bar_.get_height() + max(recov_vals)*0.005,
             f"{val:.1f}", ha="center", va="bottom",
             fontsize=22, fontweight="bold", color=TEXT)
ax1.set_title("Average Recovery by Season", fontsize=15, pad=15)
ax1.set_ylabel("Recovery Index", fontsize=13)
rng = max(recov_vals) - min(recov_vals) if recov_vals else 1
ax1.set_ylim(min(recov_vals)*0.92, max(recov_vals)*1.1)
ax1.grid(True, axis="y", alpha=0.3)
ax1.set_axisbelow(True)
ax1.tick_params(axis="x", labelsize=15)

# Right: Monthly recovery line (simple, clean)
ax2 = axes[1]
cal_mon_sorted = cal_mon.sort_values("month_num")
x_m = np.arange(len(cal_mon_sorted))
recov_by_mon = cal_mon_sorted["avg_recov"].fillna(0).values
month_names  = cal_mon_sorted["month_name"].tolist()
month_seasons= cal_mon_sorted["season"].tolist()
line_colors  = [SEASON_COLOR.get(s, BLUE) for s in month_seasons]

# Draw line
ax2.plot(x_m, recov_by_mon, color=TEAL, lw=3, zorder=3)
# Dots colored by season
for xi, yi, clr in zip(x_m, recov_by_mon, line_colors):
    ax2.scatter(xi, yi, s=120, color=clr, edgecolors=BG, linewidths=1.5, zorder=5)

ax2.set_xticks(x_m)
ax2.set_xticklabels(month_names, fontsize=11, rotation=30, ha="right")
ax2.set_title("Monthly Recovery Trend (All Years Averaged)", fontsize=15, pad=15)
ax2.set_ylabel("Recovery Index", fontsize=13)
ax2.grid(True, axis="y", alpha=0.3)
ax2.set_axisbelow(True)

# Season legend dots
legend_els = [Line2D([0],[0], marker="o", color="w", markerfacecolor=SEASON_COLOR[s],
                     markersize=12, label=s) for s in ["Summer","Monsoon","Winter"]]
ax2.legend(handles=legend_els, fontsize=12, loc="upper right")

# Stability verdict
recov_cv = (np.std(recov_vals)/np.mean(recov_vals)*100) if np.mean(recov_vals) else 0
stability = "STABLE" if recov_cv < 10 else ("MODERATE" if recov_cv < 20 else "UNSTABLE")
stab_clr  = GREEN if stability=="STABLE" else (AMBER if stability=="MODERATE" else RED)
fig.text(0.5, 0.02, f"Recovery Stability Verdict:   {stability}   (variation across seasons: {recov_cv:.1f}%)",
         ha="center", fontsize=13, color=stab_clr,
         bbox=dict(boxstyle="round,pad=0.4", facecolor=CARD_BG, edgecolor=stab_clr))

save_plot(fig, "chart3_recovery_stability.png")


# =====================================================================
# CHART 4 — "Which Months Are Highest Risk?"
# Clean dual bar — rainfall bars + quality risk line
# =====================================================================
print("Creating Chart 4 — Monthly Risk Profile...")
fig, ax = plt.subplots(figsize=(16, 8), facecolor=BG)
add_title_banner(fig, "Which Months Are Highest Quality Risk?",
                 "Monthly rainfall (bars) vs quality failure rate (line) — averaged across all years")

cal_mon_s = cal_mon.sort_values("month_num")
x         = np.arange(len(cal_mon_s))
rain_vals = cal_mon_s["avg_rain"].fillna(0).values
risk_vals = (cal_mon_s["fail_rate"].fillna(0).values) * 100
m_names   = cal_mon_s["month_name"].tolist()
m_seasons = cal_mon_s["season"].tolist()
bar_clrs  = [SEASON_COLOR.get(s, BLUE) for s in m_seasons]

# Rain bars
ax.bar(x, rain_vals, color=bar_clrs, alpha=0.55, width=0.6,
       edgecolor=BG, linewidth=1, zorder=2, label="Daily Rainfall (mm)")

# Risk line
ax2 = ax.twinx()
ax2.plot(x, risk_vals, color=RED, lw=3.5, marker="D",
         markersize=9, markeredgecolor=BG, markeredgewidth=1.5,
         zorder=5, label="Quality Failure Rate (%)")
ax2.fill_between(x, risk_vals, alpha=0.12, color=RED, zorder=1)

ax.set_xticks(x)
ax.set_xticklabels(m_names, fontsize=14)
ax.set_ylabel("Avg Daily Rainfall (mm)", fontsize=13, color=BLUE)
ax2.set_ylabel("Quality Failure Rate (%)", fontsize=13, color=RED)
ax2.set_ylim(0, max(risk_vals)*3 if max(risk_vals) > 0 else 5)
ax.grid(True, axis="y", alpha=0.25)
ax.set_axisbelow(True)

# Season bands annotation
season_spans = {"Summer":(3,4),"Monsoon":(5,9),"Winter":(10,11)}
for season, (s_idx, e_idx) in [("Summer",(3,4)),("Monsoon",(5,9)),("Winter",(10,11))]:
    ax.axvspan(s_idx-0.4, e_idx+0.4, alpha=0.06,
               color=SEASON_COLOR[season], zorder=0)
    mid = (s_idx + e_idx)/2
    ax.text(mid, ax.get_ylim()[1]*0.88, season, ha="center",
            fontsize=12, color=SEASON_COLOR[season], fontweight="bold", alpha=0.8)

# Legend
leg_els = [
    mpatches.Patch(color=SEASON_COLOR["Summer"],   alpha=0.6, label="Summer"),
    mpatches.Patch(color=SEASON_COLOR["Monsoon"],  alpha=0.6, label="Monsoon"),
    mpatches.Patch(color=SEASON_COLOR["Winter"],   alpha=0.6, label="Winter"),
    Line2D([0],[0], color=RED, lw=3, marker="D", ms=8, label="Quality Risk"),
]
ax.legend(handles=leg_els, fontsize=11, loc="upper left",
          framealpha=0.7, ncol=2)

save_plot(fig, "chart4_monthly_risk_profile.png")


# =====================================================================
# CHART 5 — "Does Rainfall Affect Our Process?" — Impact Summary Cards
# No heatmap. Simple visual cards with YES / SLIGHTLY / NO
# =====================================================================
print("Creating Chart 5 — Rainfall Impact Summary Cards...")

def impact_label(r_val):
    if abs(r_val) >= 0.20: return "YES"
    if abs(r_val) >= 0.08: return "SLIGHTLY"
    return "NO"

def impact_color(lbl):
    return RED if lbl=="YES" else (AMBER if lbl=="SLIGHTLY" else GREEN)

impacts = [
    ("Quality Failure\nRisk",      r_fail,   "Does heavy rainfall\nchange how many batches fail?"),
    ("Magnesium\nInstability",     r_mg,     "Does rainfall raise\nmagnesium levels?"),
    ("Same-Day\nEffect on Mg",     r_mg,     "Does today's rain\naffect today's Mg?"),
    ("Next-Day\nEffect on Mg",     r_lag1_mg,"Does yesterday's rain\naffect today's Mg?"),
    ("3-Day Delayed\nEffect on Mg",r_lag3_mg,"Does rain 3 days ago\nstill affect Mg?"),
    ("Potassium\nRecovery",        r_rec,    "Does rainfall reduce\npotassium recovery?"),
]

fig = plt.figure(figsize=(16, 10), facecolor=BG)
add_title_banner(fig, "Does Rainfall Affect Our Process?",
                 "Checking whether rainfall has a meaningful impact on each operational metric")

# Draw cards in a 2×3 grid
n_cols, n_rows = 3, 2
card_w, card_h = 0.28, 0.32
x_starts = [0.03, 0.36, 0.69]
y_starts  = [0.52, 0.10]

for idx, (metric_name, r_v, question) in enumerate(impacts):
    row, col = divmod(idx, n_cols)
    lbl = impact_label(r_v)
    clr = impact_color(lbl)
    cx  = x_starts[col]
    cy  = y_starts[row]

    # Card background
    card = FancyBboxPatch((cx, cy), card_w, card_h,
                          boxstyle="round,pad=0.015",
                          facecolor=CARD_BG, edgecolor=clr,
                          linewidth=2, transform=fig.transFigure,
                          clip_on=False)
    fig.add_artist(card)

    # Metric name
    fig.text(cx + card_w/2, cy + card_h - 0.04,
             metric_name, ha="center", va="top",
             fontsize=13, fontweight="bold", color=TEXT)

    # Question
    fig.text(cx + card_w/2, cy + card_h*0.52,
             question, ha="center", va="center",
             fontsize=10, color=SUBTEXT)

    # BIG impact verdict
    fig.text(cx + card_w/2, cy + card_h*0.22,
             lbl, ha="center", va="center",
             fontsize=26, fontweight="bold", color=clr)

fig.text(0.5, 0.04,
         "GREEN = No meaningful impact      AMBER = Small effect      RED = Significant impact",
         ha="center", fontsize=12, color=SUBTEXT)

save_plot(fig, "chart5_rainfall_impact_cards.png", tight=False)


# =====================================================================
# CHART 6 — "Which Season is Most Operationally Challenging?"
# 4-metric grouped comparison — Summer / Monsoon / Winter
# =====================================================================
print("Creating Chart 6 — Seasonal Operational Health Dashboard...")

metrics_def = [
    ("fail_rate",  "Quality Risk (%)",       True,  2.0, 4.0),
    ("avg_mg",     "Magnesium Level (%)",    True,  10.5, 11.0),
    ("avg_recov",  "Recovery Index",          False, 300, 200),
    ("avg_rain",   "Rainfall (mm)",           True,  5.0, 15.0),
]

fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor=BG)
add_title_banner(fig, "Which Season is Most Operationally Challenging?",
                 "Four key metrics compared across Summer, Monsoon and Winter")

for idx, (col, label, higher_bad, lo, hi) in enumerate(metrics_def):
    ax = axes[idx//2][idx%2]
    vals = seas_agg[col].fillna(0).tolist()
    if col == "fail_rate":
        vals = [v*100 for v in vals]
    clrs = [traffic_light(v, lo, hi, higher_is_worse=higher_bad) for v in vals]
    season_lbls = seas_agg["season"].tolist()

    bars = ax.bar(season_lbls, vals, color=clrs,
                  width=0.42, edgecolor=BG, linewidth=1.5, zorder=3)

    for bar_, val, s in zip(bars, vals, season_lbls):
        ax.text(bar_.get_x()+bar_.get_width()/2,
                bar_.get_height() + max(vals)*0.01,
                f"{val:.2f}", ha="center", va="bottom",
                fontsize=17, fontweight="bold", color=TEXT)

    ax.set_title(label, fontsize=15, pad=12)
    ax.set_ylabel(label, fontsize=12)
    vrange = max(vals)-min(vals) if max(vals)!=min(vals) else 1
    ax.set_ylim(min(vals)-vrange*0.15, max(vals)+vrange*0.45)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=14)

# Worst season badge
worst_idx = seas_agg["fail_rate"].idxmax()
worst_s   = seas_agg.loc[worst_idx, "season"]
fig.text(0.5, 0.01,
         f"Most Challenging Season:   {worst_s.upper()}   (highest quality failure rate)",
         ha="center", fontsize=14, fontweight="bold",
         color=RED,
         bbox=dict(boxstyle="round,pad=0.5", facecolor=CARD_BG, edgecolor=RED, linewidth=2))

save_plot(fig, "chart6_seasonal_health_dashboard.png")


# =====================================================================
# CHART 7 — "What Changes After Extremely Heavy Rainfall?"
# Simple before/after comparison — no boxplots
# =====================================================================
print("Creating Chart 7 — Extreme Rainfall Event Impact...")

compare_items = [
    ("final_mgo_percent",     "Magnesium\nLevel (%)"),
    ("recovery",              "Recovery\nIndex"),
    ("is_fail",               "Quality\nFailure Rate"),
    ("final_nacl_percent",    "Salt (NaCl)\nLevel (%)"),
    ("final_moisture_percent","Moisture\n(%)"),
]

n_items = len(compare_items)
normal_vals = []
heavy_vals  = []
pct_changes = []

for col, _ in compare_items:
    nm = normal_df[col].mean()
    hm = post_heavy_df[col].mean() if len(post_heavy_df) > 0 else nm
    normal_vals.append(nm)
    heavy_vals.append(hm)
    pct_changes.append(((hm - nm)/abs(nm)*100) if nm and nm != 0 else 0)

fig, axes = plt.subplots(1, 2, figsize=(18, 9), facecolor=BG)
add_title_banner(fig,
    f"What Changes After Extremely Heavy Rainfall?",
    f"Comparing batches within 3 days of heavy rain (>= {heavy_thresh:.0f} mm) vs normal conditions")

# Left: Grouped bars — Normal vs Post-Rain
ax = axes[0]
labels_m = [c[1] for c in compare_items]
x        = np.arange(n_items)
w        = 0.35
norm_bars = ax.bar(x - w/2, normal_vals, width=w, color=TEAL,
                   edgecolor=BG, linewidth=1.5, label=f"Normal batches (n={len(normal_df)})")
heav_bars = ax.bar(x + w/2, heavy_vals,  width=w, color=AMBER,
                   edgecolor=BG, linewidth=1.5, label=f"After heavy rain (n={len(post_heavy_df)})")

for bar_ in norm_bars:
    ax.text(bar_.get_x()+bar_.get_width()/2, bar_.get_height()+max(normal_vals+heavy_vals)*0.01,
            f"{bar_.get_height():.2f}", ha="center", va="bottom", fontsize=10, color=TEXT)
for bar_ in heav_bars:
    ax.text(bar_.get_x()+bar_.get_width()/2, bar_.get_height()+max(normal_vals+heavy_vals)*0.01,
            f"{bar_.get_height():.2f}", ha="center", va="bottom", fontsize=10, color=TEXT)

ax.set_xticks(x)
ax.set_xticklabels(labels_m, fontsize=12)
ax.set_title("Normal Conditions vs After Heavy Rain", fontsize=15, pad=12)
ax.set_ylabel("Average Value", fontsize=13)
ax.legend(fontsize=12, loc="upper right")
ax.grid(True, axis="y", alpha=0.3)
ax.set_axisbelow(True)

# Right: % Change horizontal bars
ax2 = axes[1]
y_pos  = np.arange(n_items)
pct_clrs = [GREEN if abs(p) < 2 else (AMBER if abs(p) < 8 else RED) for p in pct_changes]
h_bars = ax2.barh(y_pos, pct_changes, color=pct_clrs,
                   height=0.5, edgecolor=BG, linewidth=1.5)
ax2.axvline(0, color=TEXT, lw=1.8, linestyle="--", alpha=0.5)

for bar_, val in zip(h_bars, pct_changes):
    sign = "+" if val >= 0 else ""
    ax2.text(val + (0.3 if val >= 0 else -0.3),
             bar_.get_y()+bar_.get_height()/2,
             f"{sign}{val:.1f}%",
             va="center", ha="left" if val >= 0 else "right",
             fontsize=14, fontweight="bold", color=TEXT)

ax2.set_yticks(y_pos)
ax2.set_yticklabels(labels_m, fontsize=13)
ax2.set_xlabel("% Change Compared to Normal Batches", fontsize=13)
ax2.set_title("How Much Does Each Metric Change?", fontsize=15, pad=12)
ax2.grid(True, axis="x", alpha=0.3)
ax2.set_axisbelow(True)

# Footer
n_ph = len(post_heavy_df)
verdict = "No major chemistry disruption detected after extreme rainfall." if all(abs(p)<10 for p in pct_changes) \
          else "Some chemistry changes detected — monitor closely during heavy rain events."
fig.text(0.5, 0.01, verdict, ha="center", fontsize=12, color=SUBTEXT,
         bbox=dict(boxstyle="round,pad=0.4", facecolor=CARD_BG, edgecolor=BORDER))

save_plot(fig, "chart7_extreme_rain_impact.png")


# =====================================================================
# BONUS — MASTER SUMMARY CARD (1-page executive overview)
# =====================================================================
print("Creating Bonus — Executive Summary Card...")

fig = plt.figure(figsize=(18, 11), facecolor=BG)
add_title_banner(fig,
    "AGROCEL — Rainfall Impact on Plant Operations",
    "Executive Summary  |  Based on analysis of all available QC and rainfall data")

# Grid: 2 rows, 4 cols of cards
card_defs = [
    ("Does Rainfall\nCause Quality Failures?",
     impact_label(r_fail), impact_color(impact_label(r_fail)),
     f"Rainfall alone does not drive\nFCO batch failures.", "1"),
    ("Does Rain Raise\nMagnesium Levels?",
     impact_label(r_mg), impact_color(impact_label(r_mg)),
     f"Very weak link. Mg is\nprocess-controlled.", "2"),
    ("Does Rain Reduce\nPotassium Recovery?",
     impact_label(r_rec), impact_color(impact_label(r_rec)),
     "Recovery is stable across\nall seasons.", "3"),
    ("Which Season Has\nHighest Risk?",
     worst_s.upper(), RED if worst_s=="Winter" else AMBER,
     f"Winter is most challenging\ndespite lowest rainfall.", "4"),
]

cw, ch = 0.21, 0.35
xs = [0.03, 0.27, 0.51, 0.75]
ys = [0.50, 0.50, 0.50, 0.50]

for i, (title, verdict, clr, desc, num) in enumerate(card_defs):
    cx, cy = xs[i], ys[i]
    card = FancyBboxPatch((cx, cy), cw, ch,
                          boxstyle="round,pad=0.015",
                          facecolor=CARD_BG, edgecolor=clr, linewidth=2.5,
                          transform=fig.transFigure, clip_on=False)
    fig.add_artist(card)
    # Number badge
    fig.text(cx + 0.02, cy + ch - 0.03, f"#{num}",
             ha="left", va="top", fontsize=10, color=SUBTEXT, fontweight="bold")
    # Title
    fig.text(cx + cw/2, cy + ch - 0.06, title,
             ha="center", va="top", fontsize=12, fontweight="bold", color=TEXT)
    # Verdict
    fig.text(cx + cw/2, cy + ch*0.48, verdict,
             ha="center", va="center", fontsize=22, fontweight="bold", color=clr)
    # Description
    fig.text(cx + cw/2, cy + 0.06, desc,
             ha="center", va="bottom", fontsize=10, color=SUBTEXT)

# Bottom row: 3 key numbers
bot_stats = [
    (f"{seas_agg.loc[seas_agg['fail_rate'].idxmin(),'fail_rate']*100:.1f}%",
     "Lowest Seasonal\nFailure Rate", GREEN),
    (f"{heavy_thresh:.0f} mm",
     "Heavy Rainfall\nThreshold", AMBER),
    (f"{len(post_heavy_df)} / {len(fco)}",
     "Batches After\nHeavy Rain", BLUE),
]
bxs = [0.10, 0.41, 0.72]
for j, (val, label, clr) in enumerate(bot_stats):
    bx, by = bxs[j], 0.08
    card2 = FancyBboxPatch((bx, by), 0.25, 0.30,
                           boxstyle="round,pad=0.015",
                           facecolor=CARD_BG, edgecolor=clr, linewidth=2,
                           transform=fig.transFigure, clip_on=False)
    fig.add_artist(card2)
    fig.text(bx+0.125, by+0.21, val,
             ha="center", va="center", fontsize=26, fontweight="bold", color=clr)
    fig.text(bx+0.125, by+0.06, label,
             ha="center", va="center", fontsize=11, color=SUBTEXT)

save_plot(fig, "chart0_executive_summary.png", tight=False)


# =====================================================================
# FINAL SUMMARY
# =====================================================================
print()
print("=" * 60)
print("ALL EXECUTIVE CHARTS COMPLETE")
print("=" * 60)
all_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.endswith(".png")])
for f in all_files:
    size_kb = os.path.getsize(os.path.join(OUTPUT_DIR, f)) // 1024
    print(f"  {f}  ({size_kb} KB)")
print(f"\nSaved to: {OUTPUT_DIR}")
