# Dashboard Data Lineage

**QC Copilot · Industrial AI Dashboard**  
**Last updated:** 2026-05-29  
**Single source of truth:** `utils/state.py` → `get_filtered_df()` / `get_filtered_temporal_df()`  
**Canonical KPI engine:** `utils/metrics.py` → `compute_dashboard_metrics()`

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│  DISK (written by inference pipeline)                                   │
│    output/inference/dashboard_inference_dataset.csv  ← MASTER           │
│    output/analytics/temporal_process_dataset.csv     ← TEMPORAL         │
│    output/inference/master_rainfall_daily.csv        ← ENVIRONMENTAL    │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ load_dashboard_data() / load_temporal_dataset()
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  utils/state.py  —  init_global_state()                                  │
│    SS_MASTER_DF          (unfiltered master)                             │
│    SS_TEMPORAL_DF        (unfiltered temporal)                           │
│    Sidebar filters → filter_dataframe() → SS_FILTERED_DF /               │
│                      SS_FILTERED_MASTER (public mirror)                  │
│                      SS_FILTERED_TEMP_DF (year/season only)              │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
          ┌─────────────────────┼─────────────────────┐
          ▼                     ▼                     ▼
   get_filtered_df()   get_filtered_temporal_df()   get_filters()
          │                     │
          └──────────┬──────────┘
                     ▼
          utils/metrics.py :: compute_dashboard_metrics()
                     │
     ┌───────────────┼───────────────┬───────────────┐
     ▼               ▼               ▼               ▼
  app.py      2_Risk_Monitor   3_Recommendation   4_Engineering
  (Overview)                     Center            Advanced
```

**Pages that intentionally bypass global filters:**

| Page | Reason |
|------|--------|
| `5_Early_Warning.py` | Section A = historical training baseline; Section B = live upload session state. Documented in-page. |

**Removed from dashboard analytics path:**

| Former source | Status |
|---------------|--------|
| `output/advanced_eda/risky_batches_analysis_v2.csv` | **Removed** — consistency & risk tabs now derive from filtered master |
| `output/advanced_eda/risky_batches_analysis.csv` | **Removed** (fallback) |
| Direct `pd.read_csv` for rainfall in pages | **Replaced** by `load_rainfall_daily()` cache |

---

## 2. Filter Path (applies to every KPI except Early Warning)

| Step | Function | Effect |
|------|----------|--------|
| 1 | `init_global_state()` | Loads master + temporal, seeds default filter selections |
| 2 | `render_global_filter_sidebar()` | Year / Season / Risk Level multiselects |
| 3 | `filter_dataframe(master, years, seasons, risk_levels)` | Master frame filter (`utils/risk_utils.py`) |
| 4 | `_apply_filters_to_temporal(temp, years, seasons)` | Temporal frame filter (no risk column) |
| 5 | `get_filtered_df()` / `get_filtered_temporal_df()` | Read-only accessors for pages |

**Risk filter:** applies only to master (`PROCESS_RISK_LEVEL`).  
**Temporal filter:** Year + Season only (temporal dataset has no risk classification).

---

## 3. Counting Policy (mandatory)

| Metric type | Policy | Rationale |
|-------------|--------|-----------|
| Batch totals, risk buckets, FCO pass/fail | `batch_id.nunique()` (masked per bucket) | Master frame is multi-stage (one row per process stage) |
| Mean failure probability | Row-level `mean()` | Each stage row is an independent model prediction |
| Recovery index | Row-level `mean()` on temporal frame, scoped to `CANONICAL_SEASONS` | Aligns KPI with seasonal bar chart bounds |
| Operator queues / tables | `one_row_per_batch()` — highest `failure_probability` row kept | One card/row per batch |

---

## 4. KPI Lineage by Page

### 4.1 Overview (`app.py`)

| KPI / Widget | Source DataFrame | Column(s) | Aggregation | Filter path |
|--------------|------------------|-----------|-------------|-------------|
| Batches Analyzed | `get_filtered_df()` | `batch_id` | `nunique()` | Year / Season / Risk |
| Critical Batches | same | `PROCESS_RISK_LEVEL` | `nunique()` where CRITICAL | same |
| High-Risk Batches | same | `PROCESS_RISK_LEVEL` | `nunique()` where HIGH | same |
| Plant Health Score | same | derived | `(total − at_risk) / total × 100` | same |
| AI Summary headline | same | `PROCESS_RISK_LEVEL`, `top_driver_str` | batch-distinct at-risk % | same |
| Monthly Failure Trend | same | FCO stage + moisture/nacl/mg limits | monthly `groupby` on FCO rows | same |
| Top 5 Risk Cards | same | HIGH/CRITICAL + drivers | `one_row_per_batch`, top 5 by date | same |

**Engine:** `compute_dashboard_metrics(df, df_temp)` + `summarize_alerts(df)`

---

### 4.2 Risk Monitor (`pages/2_Risk_Monitor.py`)

| KPI / Widget | Source DataFrame | Column(s) | Aggregation | Filter path |
|--------------|------------------|-----------|-------------|-------------|
| Batches In Scope | `ensure_filtered_master_df()` | `batch_id` | `nunique()` | Year / Season / Risk |
| CRITICAL / HIGH / MEDIUM / LOW | same (+ optional search) | `PROCESS_RISK_LEVEL` | masked `nunique()` | same |
| Avg At-Risk Probability | same | `failure_probability` | row `mean()` | same |
| Alert cards | `one_row_per_batch(df_f)` | per-row fields | 1 card / batch | same |
| Pagination total | deduped queue | — | `len(queue) == total_batches` | same |

**Engine:** `compute_dashboard_metrics(hr_full, df_temp)` where `hr_full` is search-filtered master.

---

### 4.3 Recommendation Center (`pages/3_Recommendation_Center.py`)

| KPI / Widget | Source DataFrame | Column(s) | Aggregation | Filter path |
|--------------|------------------|-----------|-------------|-------------|
| At-Risk Batches | `get_filtered_df()` | `PROCESS_RISK_LEVEL`, `top_driver_str` | `nunique()` HIGH/CRITICAL with valid driver | Year / Season / Risk |
| Distinct Issues | same | `top_driver_str` → category | unique categories with ≥1 batch | same |
| High-Urgency Items | playbook mapping | — | count of high-urgency categories | same |
| Evidence counts per category | same | drivers | unique `batch_id` per category | same |

**Engine:** `batch_count(at_risk_validated)` + category sets keyed by `batch_id`

---

### 4.4 Engineering Advanced (`pages/4_Engineering_Advanced.py`)

| KPI / Widget | Source DataFrame | Column(s) | Aggregation | Filter path |
|--------------|------------------|-----------|-------------|-------------|
| Total Batches | `ensure_filtered_master_df()` | `batch_id` | `nunique()` | Year / Season / Risk |
| Pass Rate | same → FCO subset | moisture/nacl/mg vs limits | batch pass/fail partition | same |
| Avg Recovery | `get_filtered_temporal_df()` | `rolling_potassium_recovery_index` | mean over canonical seasons | Year / Season |
| Avg Moisture / NaCl | FCO subset | chemistry cols | row mean on FCO | master filters |
| Risky Batches | master | `PROCESS_RISK_LEVEL` | `nunique()` HIGH+CRITICAL | same |
| Monthly trends (recovery, moisture, etc.) | master or temporal | per chart | monthly mean | per chart |
| Stage bar charts | temporal (fallback master) | stage chemistry | mean per `process_stage` | temporal filters |
| Risk pie / drivers / monthly risk | master only | risk + drivers | batch-distinct / unique-batch drivers | same |
| Risk timeline | master | date + probability | `one_row_per_batch` scatter | same |
| Top Risky Batch List | master | all display cols | `one_row_per_batch`, sorted | same |
| Consistency histogram | master | stability col or `1−failure_probability` | histogram | same |
| Consistency monthly trend | master | Date + Consistency Score | monthly mean | same |
| Top Outlier table | master | failure_probability | top 10 unique batches | same |

**Engine:** `compute_dashboard_metrics(df_f, df_temp)` for all headline KPIs.

**Rainfall charts:** merge FCO rows from filtered master with `load_rainfall_daily()` on `date_only`.

---

### 4.5 Upload & Analyze (`pages/1_Upload_and_Analyze.py`)

| KPI | Source | Notes |
|-----|--------|-------|
| Post-upload pipeline stats | `pipeline_result` dict | Live run only — not filtered master |
| Sidebar batch caption | `get_filtered_df()` via global state | batch-distinct after upload invalidates cache |

---

### 4.6 Early Warning (`pages/5_Early_Warning.py`)

| Section | Source | Filter |
|---------|--------|--------|
| A — Historical | `early_warning_dashboard_dataset.csv` | **None** (fixed training baseline) |
| B — Live | `st.session_state["live_predictions"]` or `early_warning_predictions.csv` | Upload-driven |

Historical KPIs use `batch_id.nunique()` where available.

---

## 5. Chart Function Lineage (`utils/chart_builder.py`)

| Function | Primary DF | Temporal DF | Notes |
|----------|------------|-------------|-------|
| `eda_monthly_trend_line` | filtered master | — | optional `stage_filter` |
| `eda_stage_bar_comparison` | filtered temporal (fallback master) | — | NULL-safe means |
| `eda_rainfall_correlation` | filtered master FCO | `load_rainfall_daily()` | merge on date |
| `eda_seasonal_recovery_comparison` | filtered master | filtered temporal | recovery from temporal |
| `eda_risk_distribution_pie` | filtered master | — | **batch-distinct** slices |
| `eda_risk_drivers_bar` | filtered master | — | unique-batch driver counts |
| `eda_monthly_risk_trend` | filtered master | — | `batch_id.nunique()` per month |
| `eda_consistency_histogram` | derived consistency frame | — | from master stability cols |
| `eda_monthly_consistency_trend` | derived consistency frame | — | monthly mean |
| `monthly_failure_trend` | filtered master FCO | — | strict FCO limits |

---

## 6. Validation

Run after any data-architecture change:

```bash
cd testing/QC_Project/dashboard
python tools/validate_dashboard_consistency.py
```

Checks performed (per filter scenario):

1. `compute_dashboard_metrics` ↔ `batch_count` / `risk_level_counts` / `fco_pass_fail`
2. `ValidationEngine.kpis_from_source` ↔ metrics module (Overview parity)
3. FCO pass + fail = total (partition)
4. Recovery KPI within seasonal min/max
5. Health score arithmetic
6. Risk Monitor queue length = total batches
7. Unique HIGH+CRITICAL = `at_risk_batches`
8. Multi-stage row inflation detected when applicable

---

## 7. Module Reference

| Module | Responsibility |
|--------|----------------|
| `utils/state.py` | Session state, filter sidebar, filtered DF accessors |
| `utils/data_loader.py` | Cached CSV loaders (master, temporal, rainfall) |
| `utils/metrics.py` | **Canonical KPI calculations** |
| `utils/risk_utils.py` | `filter_dataframe`, palettes |
| `utils/validation_engine.py` | Runtime health checks + `kpis_from_source` |
| `utils/chart_builder.py` | Plotly factories (must receive filtered DFs from pages) |
| `utils/human_language.py` | Operator-facing text (uses metrics for counts) |

---

## 8. Change Log (this refactor)

- Introduced `utils/metrics.py` as the single KPI engine.
- Removed `risky_batches_analysis_v2.csv` reads from Engineering Advanced.
- Consistency tab now derives scores from master stability columns or `1 − failure_probability`.
- All batch-display KPIs use `batch_id.nunique()`.
- Sidebar captions use batch-distinct counts.
- Rainfall loaded via `load_rainfall_daily()` (cached).
- Added `tools/validate_dashboard_consistency.py` for automated reconciliation.
