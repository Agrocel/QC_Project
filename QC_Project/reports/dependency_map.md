# Dependency Map

Generated: 2026-05-29
Scope: every `.py` source file in the project (excluding `dashboard/.venv/`,
`__pycache__/`, `.git`).

This document has three parts:

1. **Operational pipeline** — the canonical production data flow.
2. **Data file → consumers** — for every persisted artefact, which Python
   sources read it.
3. **Python module → importers** — for every Python source, which other
   Python sources import or invoke it.

---

## 1. Operational pipeline (canonical data flow)

```text
testing/LAB ANALYSIS DATA <year>.xlsx, *.ods         (raw inputs — operators)
            │
            │  finalize.py  (per-year ETL: extract → classify → schema_map →
            │   consolidate → clean → validate → export)
            ▼
output/cleaned_qc_<year>.xlsx + output/final_<year>.xlsx
            │
            │  analytics_master_dataset.py
            ▼
output/analytics/master_analytics_dataset.csv
            │
            │  process_linker.py
            ▼
output/analytics/linked_process_dataset.csv
            │
            │  temporal_process_attribution.py
            ▼
output/analytics/temporal_process_dataset.csv  ──┐
            │                                    │
            │ analytics_dataset_refiner.py       │ predictive_process_intelligence.py
            ▼                                    │ fco_classifier_optimized.py + retrain_fco_safe.py
output/refined_analytics/*                       │ train_early_warning.py
            │                                    ▼
            │                                 output/ml/* + output/ml/early_warning/*
            │                                    │
            │                       (operator uploads file in dashboard)
            │                                    │
            ▼                                    ▼
       advanced_process_eda.py        live_inference_pipeline.py
       (offline EDA — orthogonal)              │
                                                ▼
                                  output/inference/* (dashboard data sources)
                                                │
                                                ▼
                                  dashboard/* (Streamlit reads inference + analytics)
```

**Orthogonal scripts** (do not feed the dashboard):
`rainfall_impact_analysis.py`, `rainfall_impact_executive.py`,
`industrial_dependency_analysis.py`, `advanced_process_eda.py`. They are
exploratory analyses with their own PNG/XLSX outputs.

`main.py` is an alternate end-to-end ETL that produces a single
`final_cleaned_qc_data.xlsx`; nothing downstream reads that file —
production uses `finalize.py`'s per-year files.

---

## 2. Data file → consumers

### 2.1 Source spreadsheets

```text
testing/LAB ANALYSIS DATA  2025-2026.xlsx
├── main.py:30
├── postprocess.py:41
└── finalize.py:19 (doc)

testing/LAB ANALYSIS DATA 2022-23.xlsx
├── main.py:33
└── postprocess.py:44

testing/LAB ANALYSIS DATA 2023-24.xlsx
├── main.py:34
├── postprocess.py:45
└── finalize.py:20 (doc)

testing/Lab Analysis Data 2019-20.ods
├── main.py:31
├── postprocess.py:42
└── finalize.py:59 (doc)

testing/Lab Analysis Data 2021-2022.ods
├── main.py:32
├── postprocess.py:43
└── finalize.py:19 (doc)

testing/DH RAINFALL_.xls
├── rainfall_impact_analysis.py:91-92
├── rainfall_impact_executive.py:140-141
└── industrial_dependency_analysis.py:97,109

testing/rainfall_parthiv.csv
├── rainfall_impact_analysis.py:188
├── rainfall_impact_executive.py:177
└── industrial_dependency_analysis.py:157
```

### 2.2 ETL outputs

```text
output/final_cleaned_qc_data.xlsx          (PRODUCED by main.py:26)
└── (no consumers)

output/cleaned_qc_<year>.xlsx              (PRODUCED by finalize.py:14,376,384)
└── (no Python consumers — operator-facing exports)

output/final_<year>.xlsx                   (PRODUCED by finalize.py:15)
└── analytics_master_dataset.py:83-87

output/inference/cleaned_qc_dataset.xlsx
├── live_inference_pipeline.py:420 (writer)
└── dashboard/pages/1_Upload_and_Analyze.py:601,606 (reader)
```

### 2.3 Analytics pipeline (`output/analytics/`)

```text
master_analytics_dataset.csv
├── analytics_master_dataset.py:1290 (writer)
└── process_linker.py:78 (reader)

master_analytics_dataset.xlsx
└── (no consumers — duplicate of CSV)

linked_process_dataset.csv
├── process_linker.py:1266 (writer)
└── temporal_process_attribution.py:63 (reader)

linked_process_dataset.xlsx
└── (no consumers — duplicate of CSV)

temporal_process_dataset.csv               ★ HIGH-FAN-OUT ★
├── temporal_process_attribution.py:1214,1221 (writer)
├── dashboard/utils/data_loader.py:199 (reader)
├── live_inference_pipeline.py:28,59,67
├── train_early_warning.py:77
├── predictive_process_intelligence.py:84,1594
├── fco_classifier_optimized.py:18,83
├── retrain_fco_safe.py:55
└── analytics_dataset_refiner.py:6,10,35,1179,1286,1292,1472

temporal_process_dataset.xlsx
└── (no consumers — duplicate of CSV)

process_linkage_report.xlsx
└── (no consumers; produced by process_linker.py:1281)

batch_relationship_map.xlsx
└── (no consumers; produced by process_linker.py:833,1289,1222)

attribution_window_report.xlsx
└── (no consumers; produced by temporal_process_attribution.py:1165,1246)

process_influence_summary.xlsx
└── (no consumers; produced by temporal_process_attribution.py:1074,1237)

dataset_statistics_report.xlsx
└── (no consumers; produced by analytics_master_dataset.py:1325)

analytical_feature_report.xlsx
└── (no consumers; produced by analytics_master_dataset.py:1305)

process_stage_summary.xlsx
└── (no consumers; produced by analytics_master_dataset.py:1315)

analytics_pipeline_log.txt    (audit log; analytics_master_dataset.py:1347)
process_linkage_log.txt       (audit log; process_linker.py:1311)
temporal_process_log.txt      (audit log; temporal_process_attribution.py:1267)
```

### 2.4 Refined analytics (`output/refined_analytics/`)

```text
process_analytics_dataset_readable.csv     (writer: analytics_dataset_refiner.py)
└── advanced_process_eda.py:17,57,1565,1719 (reader)

fco_analytics_dataset.csv                  (writer: analytics_dataset_refiner.py)
├── rainfall_impact_executive.py:201
└── rainfall_impact_analysis.py:255

ml_feature_dataset_readable.csv            (writer: analytics_dataset_refiner.py)
└── industrial_dependency_analysis.py:81

(no consumer — produced by analytics_dataset_refiner.py)
├── executive_summary_dataset.csv
├── executive_summary_dataset_readable.csv
├── fco_analytics_dataset_readable.csv
├── granules_analytics_dataset.csv
├── granules_analytics_dataset_readable.csv
├── mixsalt_analytics_dataset.csv
├── mixsalt_analytics_dataset_readable.csv
├── motherliquor_analytics_dataset.csv
├── motherliquor_analytics_dataset_readable.csv
├── naclstream_analytics_dataset.csv
├── naclstream_analytics_dataset_readable.csv
├── process_analytics_dataset.csv
├── rootcause_analysis_dataset.csv
├── rootcause_analysis_dataset_readable.csv
├── ml_feature_dataset.csv
├── column_priority_mapping.xlsx
├── initial_dataset_profile.xlsx
├── refined_dataset_summary.xlsx
├── analytics_refinement_log.txt           (audit log)
└── human_readable_dataset_guide.txt
```

### 2.5 Advanced EDA (`output/advanced_eda/`)

```text
risky_batches_analysis.csv                  (legacy artefact; pre-refactor)
risky_batches_analysis_v2.csv               (byte-identical duplicate of v1)
risky_batches_summary.xlsx                  (legacy)
risky_batches_summary_old.xlsx              (legacy `_old`)
└── (no Python consumers — only a comment in dashboard/pages/4_Engineering_Advanced.py:792
   referring to the file that was removed during the May-29 single-source-of-truth refactor)

dataset_health_report.xlsx                  ┐
feature_quality_summary.xlsx                │  written by
anomaly_report.xlsx                         │  advanced_process_eda.py
anomaly_summary.xlsx                        │  (no consumers)
anomaly_frequency_trends.xlsx               │
executive_process_insights.txt              │
industrial_process_intelligence_report.xlsx │
plots/* (44 PNG)                            │
presentation_plots/* (5 PNG)                ┘

advanced_eda_log.txt                        (audit log)
```

### 2.6 ML training (`output/ml/`)

```text
dashboard_dataset.csv                       (writer: predictive_process_intelligence.py:1364)
└── dashboard/utils/data_loader.py:45 (legacy fallback only)

(no consumers — written by predictive_process_intelligence.py)
├── model_dataset.csv
├── recovery_model.pkl                      ⚠ legacy; replaced by early_warning/recovery_prediction_model.pkl
├── fco_classifier.pkl                      ⚠ legacy; replaced by fco_optimized/fco_classifier_v2.pkl
├── regression_metrics.xlsx
├── classification_metrics.xlsx
├── feature_importance.xlsx
├── process_risk_report.xlsx
├── early_warning_flags.xlsx
├── recovery_predictions.csv
├── fco_predictions.csv
├── industrial_recommendations.txt
├── executive_ml_insights.txt
├── predictive_pipeline_log.txt             (audit log)
└── plots/* (13 PNG)
```

### 2.7 FCO optimised (`output/ml/fco_optimized/`)

```text
fco_classifier_v2.pkl                       (writer: retrain_fco_safe.py)
└── live_inference_pipeline.py:60 (preferred)

fco_classifier_optimized.pkl                (writer: fco_classifier_optimized.py)
└── live_inference_pipeline.py:61 (fallback)

(no consumers; written by fco_classifier_optimized.py / retrain_fco_safe.py)
├── threshold_config.json                   (record only — no Python reader)
├── fco_classification_metrics.xlsx
├── fco_feature_importance.xlsx
├── fco_test_predictions.csv
├── fco_classifier_log.txt                  (audit log)
└── retrain_v2_log.txt                      (audit log)
```

### 2.8 Early-warning training (`output/ml/early_warning/`)

```text
early_warning_model.pkl
├── live_inference_pipeline.py:71
├── inference_system/early_warning_engine.py:48
└── test_early_warning.py:44,92

recovery_prediction_model.pkl
├── live_inference_pipeline.py:72
├── inference_system/early_warning_engine.py:49
└── test_early_warning.py:45

early_warning_dashboard_dataset.csv
├── dashboard/utils/data_loader.py:229
├── live_inference_pipeline.py:73,201
├── inference_system/early_warning_engine.py:50
└── test_early_warning.py:51

early_warning_predictions.csv               (writer: train_early_warning.py)
├── dashboard/utils/data_loader.py:243
└── test_early_warning.py:46,106,252

recovery_forecasts.csv
├── live_inference_pipeline.py:75
└── test_early_warning.py:47

upstream_feature_importance.xlsx
├── dashboard/utils/data_loader.py:256
└── test_early_warning.py:48

upstream_model_metrics.xlsx
├── dashboard/utils/data_loader.py:267
├── dashboard/pages/5_Early_Warning.py:52,125
└── test_early_warning.py:49

operational_recommendations.txt
└── test_early_warning.py:50

early_warning_training_log.txt              (audit log)
```

### 2.9 Live inference outputs (`output/inference/`)

```text
dashboard_inference_dataset.csv             ★ DASHBOARD PRIMARY ★
├── inference_system/reporting_engine.py:10,365,396,493,628 (writer)
├── dashboard/utils/data_loader.py:32,282 (primary reader)
└── reporting_engine.py:84 (self-validation)

rootcause_summary.xlsx
├── inference_system/reporting_engine.py:11,226-308,629 (writer)
└── dashboard/utils/data_loader.py:99 (reader)

executive_summary.txt
├── inference_system/reporting_engine.py:12,554,631,636 (writer)
└── dashboard/utils/data_loader.py:157,284 (reader)

validation_summary.json
├── inference_system/reporting_engine.py:13,119,630 (writer)
├── dashboard/utils/data_loader.py:145
├── dashboard/utils/validation_engine.py:60
└── dashboard/pages/1_Upload_and_Analyze.py:60,553

validation_report.json
├── dashboard/utils/dashboard_validation.py:271-272 (writer via state.py:174)
└── dashboard/utils/ui.py:216 (reader / display)

runtime_stats.json
├── live_inference_pipeline.py:281,476 (writer)
├── dashboard/utils/data_loader.py:89
├── dashboard/app.py:224
└── dashboard/pages/1_Upload_and_Analyze.py:639

cleaned_qc_dataset.xlsx
├── live_inference_pipeline.py:420 (writer)
└── dashboard/pages/1_Upload_and_Analyze.py:601 (reader)

early_warning_predictions.csv               (writer: live_inference_pipeline.py:74,144)
├── dashboard/utils/data_loader.py:243
└── dashboard/pages/5_Early_Warning.py:14,133-134

recovery_forecasts.csv                      (writer: live_inference_pipeline.py:75,153)
└── (no readers — write-only)

early_warning_recommendations.txt           (writer: live_inference_pipeline.py:76,195)
└── test_early_warning.py:254-255

master_rainfall_daily.csv                   ⚠ NO PYTHON PRODUCER FOUND
├── dashboard/utils/data_loader.py:176 (reader)
└── dashboard/utils/chart_builder.py:1430 (reader; missing-handler msg)

system_runtime_log.txt                      (audit log)

(no consumers — legacy methods in reporting_engine.py:128-546, NOT called by current write_all):
├── batch_risk_report.xlsx
├── high_risk_batch_report.xlsx
├── process_stability_summary.xlsx
└── recommendations_summary.txt
```

### 2.10 Plot directories (orthogonal exports)

```text
output/advanced_eda/plots/                  (writer: advanced_process_eda.py:60,152)
output/advanced_eda/presentation_plots/     (no Python references at all)
output/ml/plots/                            (writer: predictive_process_intelligence.py:86,148)
output/rainfall_analysis/                   (writer: rainfall_impact_analysis.py:31,416,1031)
output/rainfall_analysis_executive/         (writer: rainfall_impact_executive.py:30)
output/rainfall_analysis_executive/Screenshots/  (no Python references at all)
```

All PNG outputs are write-only — the dashboard renders charts itself via
`dashboard/utils/chart_builder.py` rather than embedding these PNGs.

### 2.11 Upload artefacts

```text
output/uploads/upload_*.xlsx, ew_upload_*.xlsx
└── (no Python readers)
```

24 files written by `dashboard/pages/1_Upload_and_Analyze.py` and
`pages/5_Early_Warning.py` when an operator uploads a workbook. They are
saved for traceability but never read back. MD5 grouping confirms most
are byte-identical re-uploads of the same source LAB workbooks:

| MD5 | Files | Bytes ea. | Identical to |
|---|---|---:|---|
| `eaca10ff…` | `ew_upload_1779790882`, `upload_1779704155`, `upload_1779704759`, `upload_1779704783`, `upload_1779706540`, `upload_1779706949` (6 files) | 198,700 | `LAB ANALYSIS DATA  2025-2026.xlsx` |
| `44b6a2c3…` | `ew_upload_1779790923`, `ew_upload_1779791196`, `upload_1779705639`, `upload_1779705663`, `upload_1779706003`, `upload_1779706042`, `upload_1779706298`, `upload_1779706356`, `upload_1779710075`, `upload_1779862332` (10 files) | 465,328 | `LAB ANALYSIS DATA 2023-24.xlsx` |
| `079ba976…` | `upload_1779791290` (1 file) | 712,315 | `LAB ANALYSIS DATA 2022-23.xlsx` |
| `cf69bf87…` | `ew_upload_1779862850`, `ew_upload_1779946248` (2 files) | 28,491 | (custom small upload) |
| `e0e32f48…` | `upload_1779862481`, `upload_1779862981`, `upload_1779863730` (3 files) | 81,818 | (custom small upload) |
| singletons | `ew_upload_1779793735` (1.0 MB), `ew_upload_1779862748` (23 KB) | — | — |

---

## 3. Python module → importers

### 3.1 Root ETL (`QC_Project/`)

| Module | Imported by | `__main__` |
|---|---|---|
| `extraction.py` | `main.py:87`, `inference_system/data_loader.py:142` | — |
| `classification.py` | `main.py:116`, `consolidation.py:7`, `exporter.py:16`, `finalize.py:35`, `inference_system/data_loader.py:143` | — |
| `schema_mapper.py` | `main.py:128`, `consolidation.py:8`, `inference_system/data_loader.py:144` | — |
| `consolidation.py` | `main.py:154`, `inference_system/data_loader.py:145` | — |
| `cleaning.py` | `main.py:162`, `inference_system/data_loader.py:146` | — |
| `validation.py` | `main.py:189`, `live_inference_pipeline.py:423` | — |
| `exporter.py` | `main.py:197`, `live_inference_pipeline.py:424` | — |
| `postprocess.py` | `finalize.py:36-39` | yes (`postprocess.py:527`) |
| `finalize.py` | — (entry script) | yes (`finalize.py:391`) |
| `main.py` | — (alternate entry) | yes (`main.py:217`) |

### 3.2 Analytics & ML (`QC_Project/`)

| Module | Imported by | `__main__` |
|---|---|---|
| `analytics_master_dataset.py` | none | yes (`:1448`) |
| `process_linker.py` | none | yes (`:1405`) |
| `temporal_process_attribution.py` | none | yes (`:1354`) |
| `analytics_dataset_refiner.py` | none | yes (`:1607`) |
| `advanced_process_eda.py` | none | yes (`:1930`) |
| `predictive_process_intelligence.py` | none | yes (`:1824`) |
| `fco_classifier_optimized.py` | none (referenced in comment `feature_engineering.py:5`) | yes (`:871`) |
| `retrain_fco_safe.py` | none | yes (`:415`) |
| `train_early_warning.py` | `test_early_warning.py:73` | yes (`:843`) |
| `test_early_warning.py` | none | yes (`:278`) |
| `industrial_dependency_analysis.py` | none | yes (`:549`) |
| `rainfall_impact_analysis.py` | none | top-level script |
| `rainfall_impact_executive.py` | none | top-level script |
| `live_inference_pipeline.py` | `dashboard/pages/1_Upload_and_Analyze.py:347`, `dashboard/pages/5_Early_Warning.py:399`, `test_early_warning.py:202` | yes (`:528`) |

### 3.3 `inference_system/` package

| Module | Imported by |
|---|---|
| `inference_system/__init__.py` | `live_inference_pipeline.py:47-51` |
| `inference_system/data_loader.py` | `__init__.py:23`; `dashboard/pages/1_Upload_and_Analyze.py:288` (`DataLoader` only) |
| `inference_system/feature_engineering.py` | `__init__.py:24` |
| `inference_system/prediction_engine.py` | `__init__.py:25` |
| `inference_system/risk_engine.py` | `__init__.py:26` |
| `inference_system/rootcause_engine.py` | `__init__.py:27` |
| `inference_system/recommendation_engine.py` | `__init__.py:28` |
| `inference_system/reporting_engine.py` | `__init__.py:29`; lazy-imports `dashboard/utils/validation_engine.py` at runtime |
| `inference_system/early_warning_engine.py` | `__init__.py:30`; `test_early_warning.py:158` |

### 3.4 `dashboard/utils/` package

| Module | Imported by |
|---|---|
| `master_schema.py` | `data_loader.py:82` (`normalize_master_dataframe`) |
| `data_loader.py` | `app.py`, every page, `state.py`, `ui.py`, `chart_builder.py`, `tools/validate_dashboard_consistency.py`, `utils/__init__.py` |
| `metrics.py` | `app.py`, pages 2-4, `state.py`, `chart_builder.py`, `human_language.py`, `dashboard_validation.py`, `master_schema.py`, `tools/validate_dashboard_consistency.py`, `utils/__init__.py` |
| `risk_utils.py` | `state.py`, `ui.py`, `chart_builder.py`, `dashboard_validation.py`, `utils/__init__.py` |
| `chart_builder.py` | `app.py`, all 5 pages, `utils/__init__.py` |
| `human_language.py` | `app.py`, pages 2-3, `utils/__init__.py` |
| `validation_engine.py` | `ui.py`, pages 1-3, `inference_system/reporting_engine.py`, `utils/__init__.py` |
| `dashboard_validation.py` | `state.py`, `pages/5_Early_Warning.py:54`, `tools/validate_dashboard_consistency.py` |
| `state.py` | `app.py`, all 5 pages, `ui.py`, `utils/__init__.py` |
| `ui.py` | `app.py`, all 5 pages, `state.py`, `utils/__init__.py` |
| `recommendation_utils.py` | `utils/__init__.py` only — **NO PAGE IMPORTS** |
| `__init__.py` | aggregator |

### 3.5 `dashboard/pages/`

| Page | Key utils used | External pipelines |
|---|---|---|
| `app.py` | data_loader, chart_builder, human_language, ui, state, metrics | — |
| `1_Upload_and_Analyze.py` | + validation_engine | calls `live_inference_pipeline.run`, `inference_system.data_loader.DataLoader` |
| `2_Risk_Monitor.py` | ui, state, chart_builder, human_language, metrics, validation_engine | — |
| `3_Recommendation_Center.py` | ui, state, chart_builder, human_language, metrics, validation_engine | — |
| `4_Engineering_Advanced.py` | ui, state, metrics, data_loader.load_runtime_stats, chart_builder | — |
| `5_Early_Warning.py` | ui, state, data_loader (EW loaders), dashboard_validation, chart_builder | optionally `live_inference_pipeline.run` |

### 3.6 `dashboard/tools/validate_dashboard_consistency.py`

Imports:

- `utils.data_loader.load_dashboard_data`, `load_temporal_dataset`
- `utils.dashboard_validation.get_filtered_master_df`, `validate_dashboard`
- `utils.metrics.compute_dashboard_metrics`, `batch_count`

Entry: `if __name__ == "__main__"` → `main()`.

---

## 4. Specific verification answers

| Question | Answer |
|---|---|
| Is `industrial_dependency_analysis.py` imported anywhere? | No. `__main__` only. |
| Is `test_early_warning.py` referenced from anywhere? | No imports — only run directly. |
| Is `train_early_warning.py` invoked from `main.py`? | No. Standalone + invoked from `test_early_warning.py:73`. UI mentions it in `pages/5_Early_Warning.py:176,460,760` (display strings). |
| Is `retrain_fco_safe.py` invoked from anywhere? | No. `__main__` only. |
| Are `rainfall_impact_*.py` invoked from `live_inference_pipeline.py` or `main.py`? | No. Standalone scripts. |
| Is `finalize.py` invoked from `main.py`? | No. Separate CLI entry (`finalize.py:391`). |
| Is `postprocess.py` invoked from `main.py`? | No. Used by `finalize.py` and its own `__main__`. |
| Where is `predictive_process_intelligence.py` invoked from? | Nowhere — `__main__` only (`:1824`). |
| Does `dashboard/utils/recommendation_utils.py` have any callers? | No. Only re-exported in `utils/__init__.py`. |
| Are any `data_loader` loaders unused? | `load_rootcause_data` is used; `load_recommendations`, `load_stability_data`, `load_executive_summary` are exported but not called from any page. |

---

## 5. Active vs latent pipeline summary

**Files actually required for the dashboard to function** (live read path):

```
output/inference/dashboard_inference_dataset.csv
output/inference/rootcause_summary.xlsx
output/inference/executive_summary.txt
output/inference/validation_summary.json
output/inference/validation_report.json
output/inference/runtime_stats.json
output/inference/master_rainfall_daily.csv
output/inference/early_warning_predictions.csv
output/analytics/temporal_process_dataset.csv
output/ml/early_warning/early_warning_dashboard_dataset.csv
output/ml/early_warning/early_warning_model.pkl
output/ml/early_warning/recovery_prediction_model.pkl
output/ml/early_warning/early_warning_predictions.csv
output/ml/early_warning/upstream_feature_importance.xlsx
output/ml/early_warning/upstream_model_metrics.xlsx
output/ml/fco_optimized/fco_classifier_v2.pkl  (or fco_classifier_optimized.pkl as fallback)
```

**Files required for the upload+inference flow** (`live_inference_pipeline.py`):

- All ETL modules (extraction/classification/schema_mapper/consolidation/cleaning/validation/exporter)
- `inference_system/*` package
- The four model artefacts above
- `output/analytics/temporal_process_dataset.csv`

Everything else is exploratory (analytics_master/process_linker/temporal_process_attribution
generate the temporal dataset; refined_analytics/advanced_process_eda/rainfall_impact_*
are orthogonal one-shot analyses).
