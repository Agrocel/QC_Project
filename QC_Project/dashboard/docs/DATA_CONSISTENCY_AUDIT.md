# Industrial Data Consistency Audit

**Generated:** refactor pass — single source of truth architecture.

## Architecture

```text
Raw Upload / inference CSV
        ↓
load_dashboard_data() + normalize_master_dataframe()
        ↓
init_global_state() → master_df + validation report
        ↓
filter_dataframe() (Year / Season / Risk / Stage)
        ↓
filtered_master_df  →  compute_dashboard_metrics()  →  ALL pages
```

## Phase 1 — Data sources

| File | Dataset | Used by |
|------|---------|---------|
| `utils/data_loader.py` | `dashboard_inference_dataset.csv` | All pages via `init_global_state` |
| `utils/data_loader.py` | `dashboard_dataset.csv` (fallback) | Same |
| `utils/data_loader.py` | `temporal_process_dataset.csv` | Engineering, recovery KPIs |
| `utils/data_loader.py` | `master_rainfall_daily.csv` | Weather charts |
| `utils/data_loader.py` | `early_warning_*.csv/xlsx` | Early Warning page only |
| `pages/1_Upload` | User upload (write then pipeline) | Upload flow |

**Removed from UI:** direct `advanced_eda/risky_batches_analysis*.csv` reads.

## Phase 5 — KPI table

| KPI | Formula | Dataset | Verified |
|-----|---------|---------|----------|
| Batches Analyzed | `batch_id.nunique()` | `filtered_master_df` | Yes — `metrics.batch_count` |
| Critical / High / Med / Low | masked `nunique(batch_id)` | same | Yes — `metrics.risk_level_counts` |
| At-risk batches | HIGH∪CRITICAL `nunique` | same | Yes — `metrics.at_risk_count` |
| Plant health score | `(total - at_risk)/total×100` | same | Yes |
| FCO pass rate | FCO subset pass/fail partition | same | Yes — `metrics.fco_pass_fail` |
| Avg recovery | mean on canonical seasons | `filtered_temporal_df` | Yes |
| Avg failure prob | row mean `failure_probability` | filtered master | Yes |

## Phase 6 — Graph table (selected)

| Graph | Dataset | Aggregation | Verified |
|-------|---------|-------------|----------|
| Monthly failure trend | `filtered_master_df` | FCO monthly fail rate | Bound to filtered df |
| Risk distribution pie | `filtered_master_df` | batch-distinct per level | Same as KPI buckets |
| Monthly risk trend | `filtered_master_df` | monthly `nunique` HIGH/CRITICAL | Reconciled in `validate_dashboard` |
| Consistency histogram | derived from master | stability or 1−prob | No external CSV |

## Phase 7 — Risk labels

**Process risk (master):** `LOW | MEDIUM | HIGH | CRITICAL` only — normalized in `master_schema.py`.

**Early warning (upstream):** `SAFE | MODERATE | HIGH | CRITICAL` — labeled separately on EW page.

## Phase 9 — validation_report.json

Written to `output/inference/validation_report.json` on each `init_global_state()` / filter change.

## Phase 10 — Self-check

`validate_dashboard()` runs automatically; failures show the red banner via `render_dashboard_validation_banner()`.

## Offline test

```bash
cd dashboard
python tools/validate_dashboard_consistency.py
```
