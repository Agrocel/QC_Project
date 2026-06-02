# Archive Report

Generated: 2026-05-29
Archive root: `QC_Project/archive_unused/`
Files moved: **204**
Files deleted: **0** (everything was moved, nothing was permanently removed)

> Files were physically moved with `mv` (not copied). If anything is
> required, it can be restored with a single `mv` back to its original
> location. The original directory layout is mirrored under
> `archive_unused/` so the reverse path is unambiguous.

---

## 1. obsolete_python/ — Python files with no callers

| File moved | Original location | Reason | Replacement / equivalent |
|---|---|---|---|
| `industrial_dependency_analysis.py` | `QC_Project/` | Standalone script. No `import` from anywhere. Outputs (`output/advanced_eda/plots/<rainfall>` partial + log) are not consumed by the dashboard or live inference. | None — orthogonal exploratory analysis. Unarchive only if running ad-hoc. |
| `test_early_warning.py` | `QC_Project/` | Smoke-test script. Not imported anywhere. The automated equivalent is `dashboard/tools/validate_dashboard_consistency.py` (which already passes 9/9 scopes). | `dashboard/tools/validate_dashboard_consistency.py` |

---

## 2. test_artefacts/ — Transient test data

| Group | Count | Reason | Replacement |
|---|---:|---|---|
| `cleaned_qc_2025_2026_test.xlsx` | 1 | Explicitly `_test` variant of the production `cleaned_qc_2025_2026.xlsx`. | `output/cleaned_qc_2025_2026.xlsx` (kept) |
| `uploads/upload_*.xlsx`, `uploads/ew_upload_*.xlsx` | 24 | Operator upload artefacts. The Streamlit pages re-create them on every upload. None are read by any Python source; most are byte-identical re-uploads of the source LAB workbooks (verified by MD5). | Re-uploadable via dashboard at any time. |
| `rainfall_executive_screenshots/Screenshot *.png` + `desktop.ini` | 46 | Developer screenshots committed during earlier UI exploration. No Python/Markdown consumer. | None needed. |

---

## 3. duplicate_datasets/ — Multiple-format / redundant copies

### 3.1 `analytics_xlsx_of_csv/`

The CSV form is the canonical operating dataset (consumed across the
analytics + inference + dashboard pipelines). The XLSX duplicates were
emitted as a courtesy by `analytics_master_dataset.py`,
`process_linker.py`, and `temporal_process_attribution.py` but no Python
file reads them.

| File moved | Bytes | Replacement (kept) |
|---|---:|---|
| `output/analytics/master_analytics_dataset.xlsx` | 2,374,019 | `output/analytics/master_analytics_dataset.csv` |
| `output/analytics/linked_process_dataset.xlsx` | 3,580,753 | `output/analytics/linked_process_dataset.csv` |
| `output/analytics/temporal_process_dataset.xlsx` | 1,803,476 | `output/analytics/temporal_process_dataset.csv` |

### 3.2 `refined_readable_pairs/`

`analytics_dataset_refiner.py` writes every refined dataset twice — once
with snake_case column names (the raw form) and once with Title-Cased
column names (`*_readable.csv`). Verified by `diff` that the two only
differ on the **header row** — payload rows are byte-identical.

`process_analytics_dataset_readable.csv` and `fco_analytics_dataset.csv`
were retained because they have live consumers (see kept files below);
the other variant in each pair was archived. Datasets with no consumer
in either form had their **raw** variant archived here (`process_analytics_dataset.csv`,
`ml_feature_dataset.csv`).

| File moved | Replacement (kept) | Consumer of replacement |
|---|---|---|
| `executive_summary_dataset_readable.csv` | (raw archived in §4 — entire dataset has no consumer) | (none) |
| `fco_analytics_dataset_readable.csv` | `output/refined_analytics/fco_analytics_dataset.csv` | `rainfall_impact_analysis.py:255`, `rainfall_impact_executive.py:201` |
| `granules_analytics_dataset_readable.csv` | (raw archived in §4) | (none) |
| `mixsalt_analytics_dataset_readable.csv` | (raw archived in §4) | (none) |
| `motherliquor_analytics_dataset_readable.csv` | (raw archived in §4) | (none) |
| `naclstream_analytics_dataset_readable.csv` | (raw archived in §4) | (none) |
| `rootcause_analysis_dataset_readable.csv` | (raw archived in §4) | (none) |
| `process_analytics_dataset.csv` *(raw)* | `output/refined_analytics/process_analytics_dataset_readable.csv` | `advanced_process_eda.py:17,57,1565,1719` |
| `ml_feature_dataset.csv` *(raw)* | (readable also archived in §4 because its only consumer `industrial_dependency_analysis.py` is also archived) | (none — both forms are now archived) |

### 3.3 `eda_identical/`

| File moved | Bytes | Reason | Replacement |
|---|---:|---|---|
| `risky_batches_analysis_v2.csv` | 147,577 | **Byte-identical** to `risky_batches_analysis.csv` (MD5 `b05ed5f9f16453082e63f3d85fac0a88`). Both were unused after the May-29 single-source-of-truth refactor; v1 is archived under `legacy_outputs/advanced_eda/` and v2 here. | The dashboard now derives risky-batch information directly from the filtered master DataFrame in `dashboard/utils/state.py` + `metrics.py`. |

---

## 4. legacy_outputs/ — Files produced by pipelines that nothing else reads

### 4.1 `etl/`

| File moved | Reason | Replacement |
|---|---|---|
| `final_cleaned_qc_data.xlsx` | Produced by `main.py:26`. **No downstream consumer** — the production pipeline uses the per-year `final_<year>.xlsx` files emitted by `finalize.py`, which are read by `analytics_master_dataset.py:83-87`. | Per-year files in `output/final_<year>.xlsx` (kept). |

### 4.2 `advanced_eda/` — Output of `advanced_process_eda.py`

| File moved | Reason | Replacement |
|---|---|---|
| `risky_batches_analysis.csv` | Pre-refactor consumer in `dashboard/pages/4_Engineering_Advanced.py` was removed in the May-29 single-source-of-truth refactor. | Dashboard now uses `metrics.py` + filtered master DF. |
| `risky_batches_summary.xlsx` | Same as above. | Same. |
| `risky_batches_summary_old.xlsx` | Explicit `_old` legacy file. | Same. |
| `advanced_eda_log.txt` | Audit log from `advanced_process_eda.py`. No consumer. | Re-runnable. |
| `anomaly_frequency_trends.xlsx`, `anomaly_report.xlsx`, `anomaly_summary.xlsx` | EDA reports written by `advanced_process_eda.py:1246-1260`. No consumer. | Re-runnable. |
| `dataset_health_report.xlsx`, `feature_quality_summary.xlsx`, `industrial_process_intelligence_report.xlsx` | EDA reports. No consumer. | Re-runnable. |
| `executive_process_insights.txt` | Narrative summary. No consumer. | Re-runnable. |
| `plots/` (44 PNG) | Exploratory plots. The dashboard renders its own charts via `chart_builder.py`. | Re-runnable. |
| `presentation_plots/` (5 PNG) | Standalone presentation exports. No producer or consumer in code. | None. |

### 4.3 `analytics_reports/` — `output/analytics/*.xlsx` reports never consumed

| File moved | Producer | Consumer |
|---|---|---|
| `analytical_feature_report.xlsx` | `analytics_master_dataset.py:1305` | (none) |
| `attribution_window_report.xlsx` | `temporal_process_attribution.py:1165,1246` | (none) |
| `batch_relationship_map.xlsx` | `process_linker.py:833,1289,1222` | (none) |
| `dataset_statistics_report.xlsx` | `analytics_master_dataset.py:1325` | (none) |
| `process_influence_summary.xlsx` | `temporal_process_attribution.py:1074,1237` | (none) |
| `process_linkage_report.xlsx` | `process_linker.py:1281` | (none) |
| `process_stage_summary.xlsx` | `analytics_master_dataset.py:1315` | (none) |

The three audit logs (`analytics_pipeline_log.txt`, `process_linkage_log.txt`,
`temporal_process_log.txt`) were retained inside `output/analytics/` for traceability.

### 4.4 `refined_analytics/` — Refined datasets with no consumer

| File moved | Reason |
|---|---|
| `executive_summary_dataset.csv` | No reader. |
| `granules_analytics_dataset.csv` | No reader. |
| `mixsalt_analytics_dataset.csv` | No reader. |
| `motherliquor_analytics_dataset.csv` | No reader. |
| `naclstream_analytics_dataset.csv` | No reader. |
| `rootcause_analysis_dataset.csv` | No reader. |
| `column_priority_mapping.xlsx`, `initial_dataset_profile.xlsx`, `refined_dataset_summary.xlsx` | Profiling artefacts; no readers. |
| `ml_feature_dataset_readable.csv` | The only reader was `industrial_dependency_analysis.py` (archived in §1). |

Kept inside `output/refined_analytics/`:
- `process_analytics_dataset_readable.csv` → consumed by `advanced_process_eda.py`
- `fco_analytics_dataset.csv` → consumed by `rainfall_impact_*.py`
- `analytics_refinement_log.txt` (audit) and `human_readable_dataset_guide.txt` (operator doc).

### 4.5 `ml/` — Output of `predictive_process_intelligence.py`

| File moved | Reason | Replacement |
|---|---|---|
| `dashboard_dataset.csv` | Was a *legacy fallback* in `dashboard/utils/data_loader.py:45`. The primary `output/inference/dashboard_inference_dataset.csv` is always present after running `live_inference_pipeline.py`. | `output/inference/dashboard_inference_dataset.csv` |
| `model_dataset.csv` | Intermediate; no consumer. | Re-runnable. |
| `recovery_model.pkl` | Legacy ML pipeline output, **superseded** by `output/ml/early_warning/recovery_prediction_model.pkl`. | Active model: `output/ml/early_warning/recovery_prediction_model.pkl` (consumed by `live_inference_pipeline.py:72`) |
| `fco_classifier.pkl` | Legacy, **superseded** by `output/ml/fco_optimized/fco_classifier_v2.pkl`. | Active: `output/ml/fco_optimized/fco_classifier_v2.pkl` (consumed by `live_inference_pipeline.py:60`) |
| `process_risk_report.xlsx`, `early_warning_flags.xlsx` | Reports written but no consumer. | Risk reporting now done by `inference_system/reporting_engine.py`. |
| `regression_metrics.xlsx`, `classification_metrics.xlsx`, `feature_importance.xlsx` | Metrics; no consumer. | Active metrics: `output/ml/fco_optimized/fco_classification_metrics.xlsx` etc. (kept) |
| `recovery_predictions.csv`, `fco_predictions.csv` | Legacy prediction snapshots; no consumer. | Live equivalents in `output/inference/early_warning_predictions.csv` etc. |
| `executive_ml_insights.txt`, `industrial_recommendations.txt` | Narrative outputs; no consumer. | Live equivalent: `output/inference/executive_summary.txt`, `early_warning_recommendations.txt`. |
| `predictive_pipeline_log.txt` | Audit log for an offline pipeline run; no consumer. | Re-runnable. |
| `plots/` (13 PNG) | Exploratory plots. | Dashboard renders its own. |

### 4.6 `inference/` — Reporting-engine **legacy methods** (not in `write_all`)

These four files were emitted by methods inside
`inference_system/reporting_engine.py` (lines 128-546) that **are not
called** by the current `write_all()` orchestrator. They remain as
classmethods on the engine for backward compatibility but no live code
path produces or consumes them.

| File moved | Reason | Replacement |
|---|---|---|
| `batch_risk_report.xlsx` | Legacy reporting method; not in `write_all`. | `dashboard_inference_dataset.csv` provides per-batch risk to the dashboard. |
| `high_risk_batch_report.xlsx` | Same. | Same. |
| `process_stability_summary.xlsx` | Same. | Same. |
| `recommendations_summary.txt` | Same. The dashboard's `load_recommendations` loader exists but is never called from any page. | Live: `early_warning_recommendations.txt` + on-the-fly recommendation rendering in `dashboard/utils/recommendation_utils.py`. |

### 4.7 `rainfall_analysis/` — Output of `rainfall_impact_analysis.py`

7 PNG plots. The dashboard renders rainfall context internally via
`chart_builder.py` using `output/inference/master_rainfall_daily.csv`.

### 4.8 `rainfall_analysis_executive/` — Output of `rainfall_impact_executive.py`

8 PNG plots + `desktop.ini`. Same reason. The 45 dev-only screenshots
that were under `Screenshots/` were moved to `test_artefacts/` (§2).

---

## 5. Files retained in their original locations (active production set)

### Source data (parent `testing/`)

`LAB ANALYSIS DATA *.xlsx`, `*.ods`, `DH RAINFALL_.xls`,
`rainfall_parthiv.csv` — all required ETL inputs.

### `QC_Project/` Python modules (all 23 remaining .py files)

ETL: `extraction.py`, `classification.py`, `schema_mapper.py`,
`consolidation.py`, `cleaning.py`, `validation.py`, `exporter.py`,
`postprocess.py`, `finalize.py`, `main.py`.

Analytics: `analytics_master_dataset.py`, `process_linker.py`,
`temporal_process_attribution.py`, `analytics_dataset_refiner.py`.

ML training: `predictive_process_intelligence.py`,
`fco_classifier_optimized.py`, `retrain_fco_safe.py`,
`train_early_warning.py`.

Standalone analyses (kept for re-runnability):
`advanced_process_eda.py`, `rainfall_impact_analysis.py`,
`rainfall_impact_executive.py`.

Live inference: `live_inference_pipeline.py`.

### `inference_system/` package

All 9 `.py` files retained — every one is required by `live_inference_pipeline.py`.

### `dashboard/` package

All 26 files retained — active Streamlit application, plus the lineage
docs and the offline validation harness.

### `output/` (active artefacts)

```text
output/
├── cleaned_qc_<year>.xlsx               (5 files; per-year ETL output)
├── final_<year>.xlsx                    (5 files; consumed by analytics_master_dataset)
├── analytics/
│   ├── master_analytics_dataset.csv     (consumed by process_linker)
│   ├── linked_process_dataset.csv       (consumed by temporal_process_attribution)
│   ├── temporal_process_dataset.csv     (consumed by dashboard + live inference + training)
│   └── *_log.txt                        (3 audit logs)
├── refined_analytics/
│   ├── fco_analytics_dataset.csv        (consumed by rainfall scripts)
│   ├── process_analytics_dataset_readable.csv  (consumed by advanced_process_eda)
│   ├── analytics_refinement_log.txt     (audit)
│   └── human_readable_dataset_guide.txt (doc)
├── ml/
│   ├── early_warning/                   (9 files; all consumed by inference + dashboard)
│   └── fco_optimized/                   (8 files; v2 consumed by inference, others active metrics/logs)
└── inference/                           (12 files; all consumed by dashboard or current write_all)
```

---

## 6. Verification (post-archive)

### 6.1 Dashboard offline parity test

```text
$ dashboard/.venv/bin/python dashboard/tools/validate_dashboard_consistency.py
PASS [ALL]   batches=1309 at_risk=5 overall=PASS
PASS [2019]  batches=39   at_risk=0 overall=PASS
PASS [2020]  batches=31   at_risk=0 overall=PASS
PASS [2021]  batches=189  at_risk=0 overall=PASS
PASS [2022]  batches=334  at_risk=0 overall=PASS
PASS [2023]  batches=329  at_risk=5 overall=PASS
PASS [2024]  batches=81   at_risk=0 overall=PASS
PASS [2025]  batches=225  at_risk=0 overall=PASS
PASS [2026]  batches=79   at_risk=0 overall=PASS
9/9 scopes passed.
```

### 6.2 Dashboard data-loader smoke-test (12 / 12)

| Loader | Returns |
|---|---|
| `load_dashboard_data` | 2,671 rows |
| `load_temporal_dataset` | 7,825 rows |
| `load_runtime_stats` | populated dict |
| `load_rootcause_data` | 3 driver-frequency rows |
| `load_rainfall_daily` | 2,817 rows |
| `load_executive_summary` | 2,191 chars |
| `load_validation_summary` | populated dict |
| `load_early_warning_history` | 1,758 rows |
| `load_early_warning_predictions` | 222 rows |
| `load_early_warning_feature_importance` | 50 rows |
| `load_early_warning_metrics` | 2 rows |
| `data_freshness` | populated dict |

### 6.3 Page import smoke-test (5 / 5)

```text
OK pages/1_Upload_and_Analyze.py
OK pages/2_Risk_Monitor.py
OK pages/3_Recommendation_Center.py
OK pages/4_Engineering_Advanced.py
OK pages/5_Early_Warning.py
```

### 6.4 Inference module imports (10 / 10)

```text
OK live_inference_pipeline
OK inference_system
OK inference_system.{data_loader, early_warning_engine, feature_engineering,
                     prediction_engine, recommendation_engine, reporting_engine,
                     risk_engine, rootcause_engine}
```

### 6.5 ETL / training scripts

A subset of ETL scripts (`extraction.py`, `schema_mapper.py`, etc.)
fail to import inside the dashboard's Python 3.9 `.venv` because they
use Python 3.10+ `X | None` type-hint syntax and depend on `rapidfuzz`,
`sklearn`, `scipy`, `matplotlib`. **These failures are pre-existing
and unrelated to the archive** — the dashboard `.venv` is intentionally
minimal (only Streamlit + pandas + plotly) and these scripts are run
with the operator's system Python that has the full ML stack
installed. No archived file is referenced by any of these scripts.

---

## 7. Disk space recovered (still on disk, but quarantined)

| Section | Files | Approx. size |
|---|---:|---:|
| obsolete_python | 2 | 35 KB |
| test_artefacts | 71 | 10.7 MB |
| duplicate_datasets | 13 | 31.5 MB |
| legacy_outputs/etl | 1 | 0.6 MB |
| legacy_outputs/advanced_eda | 11 + 49 PNG | 9.0 MB |
| legacy_outputs/analytics_reports | 7 | 1.0 MB |
| legacy_outputs/refined_analytics | 10 | 9.5 MB |
| legacy_outputs/ml | 14 + 13 PNG | 4.6 MB |
| legacy_outputs/inference | 4 | 0.2 MB |
| legacy_outputs/rainfall_analysis | 7 | 1.3 MB |
| legacy_outputs/rainfall_analysis_executive | 9 | 1.4 MB |
| **TOTAL** | **204** | **~70 MB** |

---

## 8. How to restore

If anything turns out to be needed after this archive, restore by
moving the file back:

```bash
cd "/Users/manthanvarma/Downloads/testing 2/testing/QC_Project"
# Examples:
mv archive_unused/obsolete_python/test_early_warning.py .
mv archive_unused/legacy_outputs/ml/recovery_model.pkl output/ml/
mv archive_unused/legacy_outputs/advanced_eda/risky_batches_analysis.csv output/advanced_eda/
```

The archive layout intentionally mirrors the source layout so the
reverse path is unambiguous.
