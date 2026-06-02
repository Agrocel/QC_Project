# Project Inventory

Generated: 2026-05-29
Scope: `QC_Project/` recursively + raw lab spreadsheets in parent `testing/`.
Excluded from inventory: `dashboard/.venv/`, `__pycache__/`, `__MACOSX/`, `.git`.

Sizes are reported in bytes. Modified column is the macOS `stat` mtime
(`yyyy-mm-dd`). The **Used By** column lists the Python source(s) that
reference the file as a literal path or basename — see
`reports/dependency_map.md` for line-precise citations.

> **Total inventoried**: 314 files (308 inside `QC_Project/` + 6 raw lab
> sources directly under `testing/`). The 8,500+ files inside
> `dashboard/.venv/` are intentionally excluded (third-party, regenerable
> via `pip install -r dashboard/requirements.txt`).

---

## 1. testing/ — Raw lab source files (parent directory)

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| testing/LAB ANALYSIS DATA  2025-2026.xlsx | xlsx | 198,700 | 2026-05-27 | `main.py`, `postprocess.py`, `finalize.py` |
| testing/LAB ANALYSIS DATA 2022-23.xlsx | xlsx | 712,315 | 2026-05-27 | `main.py`, `postprocess.py` |
| testing/LAB ANALYSIS DATA 2023-24.xlsx | xlsx | 465,328 | 2026-05-27 | `main.py`, `postprocess.py`, `finalize.py` |
| testing/Lab Analysis Data 2019-20.ods | ods | 103,613 | 2026-05-27 | `main.py`, `postprocess.py`, `finalize.py` |
| testing/Lab Analysis Data 2021-2022.ods | ods | 89,753 | 2026-05-27 | `main.py`, `postprocess.py`, `finalize.py` |
| testing/DH RAINFALL_.xls | xls | 122,368 | 2026-05-27 | `rainfall_impact_analysis.py`, `rainfall_impact_executive.py`, `industrial_dependency_analysis.py` |
| testing/rainfall_parthiv.csv | csv | 4,603,374 | 2026-05-27 | `rainfall_impact_analysis.py`, `rainfall_impact_executive.py`, `industrial_dependency_analysis.py` |

---

## 2. QC_Project/ — Top-level scripts

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| advanced_process_eda.py | py | 100,472 | 2026-05-27 | __main__ only — produces `output/advanced_eda/*` |
| analytics_dataset_refiner.py | py | 80,717 | 2026-05-27 | __main__ only — produces `output/refined_analytics/*` |
| analytics_master_dataset.py | py | 62,506 | 2026-05-27 | __main__ only — produces `output/analytics/master_analytics_dataset.*` |
| classification.py | py | 5,184 | 2026-05-27 | imported by `main.py`, `consolidation.py`, `exporter.py`, `finalize.py`, `inference_system/data_loader.py` |
| cleaning.py | py | 19,527 | 2026-05-27 | imported by `main.py`, `inference_system/data_loader.py` |
| consolidation.py | py | 4,040 | 2026-05-27 | imported by `main.py`, `inference_system/data_loader.py` |
| exporter.py | py | 6,331 | 2026-05-27 | imported by `main.py`, `live_inference_pipeline.py` |
| extraction.py | py | 25,511 | 2026-05-27 | imported by `main.py`, `inference_system/data_loader.py` |
| fco_classifier_optimized.py | py | 45,144 | 2026-05-27 | __main__ only — produces FCO classifier bundle |
| finalize.py | py | 16,384 | 2026-05-27 | __main__ only — per-year ETL → `cleaned_qc_*.xlsx`, `final_*.xlsx` |
| industrial_dependency_analysis.py | py | 24,104 | 2026-05-27 | __main__ only — orthogonal exploratory analysis |
| live_inference_pipeline.py | py | 26,598 | 2026-05-27 | imported by `dashboard/pages/1_Upload_and_Analyze.py`, `pages/5_Early_Warning.py`, `test_early_warning.py` |
| main.py | py | 8,104 | 2026-05-27 | __main__ only — alternate end-to-end ETL → `final_cleaned_qc_data.xlsx` |
| postprocess.py | py | 20,212 | 2026-05-27 | imported by `finalize.py` |
| predictive_process_intelligence.py | py | 92,308 | 2026-05-27 | __main__ only — produces `output/ml/*` |
| process_linker.py | py | 61,896 | 2026-05-27 | __main__ only — produces `output/analytics/linked_process_dataset.*` |
| rainfall_impact_analysis.py | py | 46,221 | 2026-05-27 | __main__ only — produces `output/rainfall_analysis/*.png` |
| rainfall_impact_executive.py | py | 36,998 | 2026-05-27 | __main__ only — produces `output/rainfall_analysis_executive/*.png` |
| retrain_fco_safe.py | py | 19,561 | 2026-05-27 | __main__ only — produces `fco_classifier_v2.pkl` |
| schema_mapper.py | py | 11,728 | 2026-05-27 | imported by `main.py`, `inference_system/data_loader.py` |
| temporal_process_attribution.py | py | 59,215 | 2026-05-27 | __main__ only — produces `output/analytics/temporal_process_dataset.*` |
| test_early_warning.py | py | 11,211 | 2026-05-27 | __main__ only — smoke test |
| train_early_warning.py | py | 39,154 | 2026-05-27 | __main__ + imported by `test_early_warning.py` |
| validation.py | py | 3,961 | 2026-05-27 | imported by `main.py`, `live_inference_pipeline.py` |
| .DS_Store | macOS metadata | 10,244 | 2026-05-27 | (system) |

---

## 3. QC_Project/inference_system/ — Live inference package

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| inference_system/__init__.py | py | 1,440 | 2026-05-27 | imported by `live_inference_pipeline.py` |
| inference_system/data_loader.py | py | 17,654 | 2026-05-27 | imported by package + `dashboard/pages/1_Upload_and_Analyze.py` |
| inference_system/early_warning_engine.py | py | 24,353 | 2026-05-27 | imported by package + `test_early_warning.py` |
| inference_system/feature_engineering.py | py | 10,227 | 2026-05-27 | imported by package |
| inference_system/prediction_engine.py | py | 6,835 | 2026-05-27 | imported by package |
| inference_system/recommendation_engine.py | py | 8,892 | 2026-05-27 | imported by package |
| inference_system/reporting_engine.py | py | 35,714 | 2026-05-29 | imported by package |
| inference_system/risk_engine.py | py | 10,875 | 2026-05-29 | imported by package |
| inference_system/rootcause_engine.py | py | 9,774 | 2026-05-27 | imported by package |

---

## 4. QC_Project/dashboard/ — Streamlit application (`.venv/` excluded)

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| dashboard/.streamlit/config.toml | toml | 309 | 2026-05-27 | Streamlit runtime |
| dashboard/README.md | md | 2,722 | 2026-05-27 | Documentation |
| dashboard/app.py | py | 9,840 | 2026-05-29 | Streamlit entry — Overview page |
| dashboard/assets/style.css | css | 25,215 | 2026-05-28 | Loaded by `dashboard/utils/ui.py` |
| dashboard/dashboard_data_lineage.md | md | 12,891 | 2026-05-29 | Documentation |
| dashboard/docs/DATA_CONSISTENCY_AUDIT.md | md | 3,017 | 2026-05-29 | Documentation |
| dashboard/pages/1_Upload_and_Analyze.py | py | 34,391 | 2026-05-29 | Streamlit page |
| dashboard/pages/2_Risk_Monitor.py | py | 12,157 | 2026-05-29 | Streamlit page |
| dashboard/pages/3_Recommendation_Center.py | py | 10,185 | 2026-05-29 | Streamlit page |
| dashboard/pages/4_Engineering_Advanced.py | py | 47,381 | 2026-05-29 | Streamlit page |
| dashboard/pages/5_Early_Warning.py | py | 46,940 | 2026-05-29 | Streamlit page |
| dashboard/requirements.txt | txt | 82 | 2026-05-27 | `pip install` |
| dashboard/run_dashboard.bat | bat | 139 | 2026-05-27 | Windows launcher |
| dashboard/tools/validate_dashboard_consistency.py | py | 2,243 | 2026-05-29 | Offline validation harness |
| dashboard/utils/__init__.py | py | 2,315 | 2026-05-29 | package |
| dashboard/utils/chart_builder.py | py | 89,871 | 2026-05-29 | imported by `app.py`, all pages |
| dashboard/utils/dashboard_validation.py | py | 12,741 | 2026-05-29 | imported by `state.py`, `pages/5_Early_Warning.py`, `tools/validate_dashboard_consistency.py` |
| dashboard/utils/data_loader.py | py | 11,206 | 2026-05-29 | imported by `app.py`, all pages, `chart_builder.py`, `state.py`, `ui.py`, `tools/validate_dashboard_consistency.py` |
| dashboard/utils/human_language.py | py | 18,552 | 2026-05-29 | imported by `app.py`, pages 2–3 |
| dashboard/utils/master_schema.py | py | 4,900 | 2026-05-29 | imported by `data_loader.py` |
| dashboard/utils/metrics.py | py | 17,375 | 2026-05-29 | imported by `app.py`, pages 2–4, `state.py`, `chart_builder.py`, `human_language.py`, `dashboard_validation.py`, `master_schema.py`, `tools/validate_dashboard_consistency.py` |
| dashboard/utils/recommendation_utils.py | py | 2,637 | 2026-05-27 | re-export only (no callers) |
| dashboard/utils/risk_utils.py | py | 5,047 | 2026-05-29 | imported by `state.py`, `ui.py`, `chart_builder.py`, `dashboard_validation.py` |
| dashboard/utils/state.py | py | 17,496 | 2026-05-29 | imported by `app.py`, all pages, `ui.py` |
| dashboard/utils/ui.py | py | 9,800 | 2026-05-29 | imported by `app.py`, all pages |
| dashboard/utils/validation_engine.py | py | 26,752 | 2026-05-29 | imported by `ui.py`, pages 1–3, `inference_system/reporting_engine.py` |

---

## 5. QC_Project/output/ — ETL & ML artefacts

### 5.1 output/ (root)

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| output/cleaned_qc_2019_2020.xlsx | xlsx | 46,117 | 2026-05-27 | (no Python references — `finalize.py` writes via tag pattern) |
| output/cleaned_qc_2021_2022.xlsx | xlsx | 29,738 | 2026-05-27 | (no Python references) |
| output/cleaned_qc_2022_2023.xlsx | xlsx | 186,309 | 2026-05-27 | (no Python references) |
| output/cleaned_qc_2023_2024.xlsx | xlsx | 156,422 | 2026-05-27 | (no Python references) |
| output/cleaned_qc_2025_2026.xlsx | xlsx | 194,986 | 2026-05-27 | (no Python references) |
| output/cleaned_qc_2025_2026_test.xlsx | xlsx | 182,710 | 2026-05-27 | (no Python references — test artefact) |
| output/final_2019_2020.xlsx | xlsx | 45,397 | 2026-05-27 | `analytics_master_dataset.py:83` |
| output/final_2021_2022.xlsx | xlsx | 29,471 | 2026-05-27 | `analytics_master_dataset.py:84` |
| output/final_2022_2023.xlsx | xlsx | 186,902 | 2026-05-27 | `analytics_master_dataset.py:85` |
| output/final_2023_2024.xlsx | xlsx | 156,601 | 2026-05-27 | `analytics_master_dataset.py:86` |
| output/final_2025_2026.xlsx | xlsx | 185,105 | 2026-05-27 | `analytics_master_dataset.py:87` |
| output/final_cleaned_qc_data.xlsx | xlsx | 633,954 | 2026-05-27 | (no consumer — produced by `main.py:26`) |

### 5.2 output/analytics/

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| output/analytics/analytical_feature_report.xlsx | xlsx | 18,507 | 2026-05-27 | (no consumer) |
| output/analytics/analytics_pipeline_log.txt | txt | 10,302 | 2026-05-27 | (audit log) |
| output/analytics/attribution_window_report.xlsx | xlsx | 15,238 | 2026-05-27 | (no consumer) |
| output/analytics/batch_relationship_map.xlsx | xlsx | 874,876 | 2026-05-27 | (no consumer) |
| output/analytics/dataset_statistics_report.xlsx | xlsx | 11,478 | 2026-05-27 | (no consumer) |
| output/analytics/linked_process_dataset.csv | csv | 4,982,950 | 2026-05-27 | `temporal_process_attribution.py:63` |
| output/analytics/linked_process_dataset.xlsx | xlsx | 3,580,753 | 2026-05-27 | (duplicate of CSV; no consumer) |
| output/analytics/master_analytics_dataset.csv | csv | 2,979,042 | 2026-05-27 | `process_linker.py:78` |
| output/analytics/master_analytics_dataset.xlsx | xlsx | 2,374,019 | 2026-05-27 | (duplicate of CSV; no consumer) |
| output/analytics/process_influence_summary.xlsx | xlsx | 7,752 | 2026-05-27 | (no consumer) |
| output/analytics/process_linkage_log.txt | txt | 6,012 | 2026-05-27 | (audit log) |
| output/analytics/process_linkage_report.xlsx | xlsx | 18,659 | 2026-05-27 | (no consumer) |
| output/analytics/process_stage_summary.xlsx | xlsx | 6,912 | 2026-05-27 | (no consumer) |
| output/analytics/temporal_process_dataset.csv | csv | 8,322,196 | 2026-05-27 | dashboard `data_loader.py:199`, `live_inference_pipeline.py`, `train_early_warning.py`, `predictive_process_intelligence.py`, `fco_classifier_optimized.py`, `retrain_fco_safe.py`, `analytics_dataset_refiner.py` |
| output/analytics/temporal_process_dataset.xlsx | xlsx | 1,803,476 | 2026-05-27 | (duplicate of CSV; no consumer) |
| output/analytics/temporal_process_log.txt | txt | 4,707 | 2026-05-27 | (audit log) |

### 5.3 output/refined_analytics/

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| analytics_refinement_log.txt | txt | 16,093 | 2026-05-27 | (audit log) |
| column_priority_mapping.xlsx | xlsx | 17,710 | 2026-05-27 | (no consumer) |
| executive_summary_dataset.csv | csv | 1,532,210 | 2026-05-27 | (no consumer) |
| executive_summary_dataset_readable.csv | csv | 1,532,169 | 2026-05-27 | (no consumer; readable header rename of raw) |
| fco_analytics_dataset.csv | csv | 394,687 | 2026-05-27 | `rainfall_impact_executive.py:201`, `rainfall_impact_analysis.py:255` |
| fco_analytics_dataset_readable.csv | csv | 394,674 | 2026-05-27 | (no consumer; readable header rename of raw) |
| granules_analytics_dataset.csv | csv | 91,254 | 2026-05-27 | (no consumer) |
| granules_analytics_dataset_readable.csv | csv | 91,230 | 2026-05-27 | (no consumer) |
| human_readable_dataset_guide.txt | txt | 11,982 | 2026-05-27 | (documentation only) |
| initial_dataset_profile.xlsx | xlsx | 17,215 | 2026-05-27 | (no consumer) |
| mixsalt_analytics_dataset.csv | csv | 561,959 | 2026-05-27 | (no consumer) |
| mixsalt_analytics_dataset_readable.csv | csv | 561,965 | 2026-05-27 | (no consumer) |
| ml_feature_dataset.csv | csv | 6,208,018 | 2026-05-27 | (no consumer) |
| ml_feature_dataset_readable.csv | csv | 6,207,948 | 2026-05-27 | `industrial_dependency_analysis.py:81` |
| motherliquor_analytics_dataset.csv | csv | 254,274 | 2026-05-27 | (no consumer) |
| motherliquor_analytics_dataset_readable.csv | csv | 254,227 | 2026-05-27 | (no consumer) |
| naclstream_analytics_dataset.csv | csv | 503,295 | 2026-05-27 | (no consumer) |
| naclstream_analytics_dataset_readable.csv | csv | 503,298 | 2026-05-27 | (no consumer) |
| process_analytics_dataset.csv | csv | 3,773,251 | 2026-05-27 | (no consumer) |
| process_analytics_dataset_readable.csv | csv | 3,773,159 | 2026-05-27 | `advanced_process_eda.py:17,57,1565,1719` |
| refined_dataset_summary.xlsx | xlsx | 5,996 | 2026-05-27 | (no consumer) |
| rootcause_analysis_dataset.csv | csv | 2,489,216 | 2026-05-27 | (no consumer) |
| rootcause_analysis_dataset_readable.csv | csv | 2,489,180 | 2026-05-27 | (no consumer) |

### 5.4 output/advanced_eda/

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| advanced_eda_log.txt | txt | 16,908 | 2026-05-27 | (audit log) |
| anomaly_frequency_trends.xlsx | xlsx | 5,630 | 2026-05-27 | (no consumer) |
| anomaly_report.xlsx | xlsx | 26,227 | 2026-05-27 | (no consumer) |
| anomaly_summary.xlsx | xlsx | 5,110 | 2026-05-27 | (no consumer) |
| dataset_health_report.xlsx | xlsx | 20,578 | 2026-05-27 | (no consumer) |
| executive_process_insights.txt | txt | 9,212 | 2026-05-27 | (no consumer) |
| feature_quality_summary.xlsx | xlsx | 9,875 | 2026-05-27 | (no consumer) |
| industrial_process_intelligence_report.xlsx | xlsx | 25,172 | 2026-05-27 | (no consumer) |
| risky_batches_analysis.csv | csv | 147,577 | 2026-05-28 | **none** (was used pre-refactor) |
| risky_batches_analysis_v2.csv | csv | 147,577 | 2026-05-28 | **none** (byte-identical duplicate of `_analysis.csv`) |
| risky_batches_summary.xlsx | xlsx | 58,487 | 2026-05-28 | **none** (was used pre-refactor) |
| risky_batches_summary_old.xlsx | xlsx | 56,694 | 2026-05-28 | **none** (explicit `_old`) |
| plots/ (44 PNG) | png | 6.1 MB total | 2026-05-27/28 | (no consumer — exploratory exports) |
| presentation_plots/ (5 PNG) | png | 600 KB total | 2026-05-27 | (no consumer — exploratory exports) |

### 5.5 output/ml/

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| classification_metrics.xlsx | xlsx | 5,908 | 2026-05-27 | (no consumer) |
| dashboard_dataset.csv | csv | 2,575,957 | 2026-05-27 | dashboard `data_loader.py:45` *(legacy fallback only)* |
| early_warning_flags.xlsx | xlsx | 102,416 | 2026-05-27 | (no consumer) |
| executive_ml_insights.txt | txt | 8,722 | 2026-05-27 | (no consumer) |
| fco_classifier.pkl | pkl | 1,094,422 | 2026-05-27 | (no consumer — superseded by `fco_optimized/`) |
| fco_predictions.csv | csv | 11,704 | 2026-05-27 | (no consumer) |
| feature_importance.xlsx | xlsx | 6,964 | 2026-05-27 | (no consumer) |
| industrial_recommendations.txt | txt | 4,636 | 2026-05-27 | (no consumer) |
| model_dataset.csv | csv | 523,618 | 2026-05-27 | (no consumer — intermediate) |
| predictive_pipeline_log.txt | txt | 12,463 | 2026-05-27 | (audit log) |
| process_risk_report.xlsx | xlsx | 150,758 | 2026-05-27 | (no consumer) |
| recovery_model.pkl | pkl | 5,675 | 2026-05-27 | (no consumer — legacy; `early_warning/recovery_prediction_model.pkl` is the active model) |
| recovery_predictions.csv | csv | 17,606 | 2026-05-27 | (no consumer) |
| regression_metrics.xlsx | xlsx | 5,381 | 2026-05-27 | (no consumer) |
| plots/ (13 PNG) | png | 2.0 MB total | 2026-05-27 | (no consumer — exploratory exports) |

### 5.6 output/ml/fco_optimized/

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| fco_classification_metrics.xlsx | xlsx | 8,250 | 2026-05-27 | (no consumer — metrics only) |
| fco_classifier_log.txt | txt | 10,099 | 2026-05-27 | (audit log) |
| fco_classifier_optimized.pkl | pkl | 474,873 | 2026-05-27 | `live_inference_pipeline.py:61` *(fallback)* |
| fco_classifier_v2.pkl | pkl | 303,980 | 2026-05-27 | `live_inference_pipeline.py:60` *(preferred — active)* |
| fco_feature_importance.xlsx | xlsx | 11,699 | 2026-05-27 | (no consumer) |
| fco_test_predictions.csv | csv | 8,951 | 2026-05-27 | (no consumer) |
| retrain_v2_log.txt | txt | 3,446 | 2026-05-27 | (audit log) |
| threshold_config.json | json | 4,090 | 2026-05-27 | (no Python reader — config record) |

### 5.7 output/ml/early_warning/

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| early_warning_dashboard_dataset.csv | csv | 996,709 | 2026-05-27 | dashboard `data_loader.py:229`, `live_inference_pipeline.py:73,201`, `early_warning_engine.py:50`, `test_early_warning.py:51` |
| early_warning_model.pkl | pkl | 34,524 | 2026-05-27 | `live_inference_pipeline.py:71`, `early_warning_engine.py:48`, `test_early_warning.py:44,92` |
| early_warning_predictions.csv | csv | 569,092 | 2026-05-27 | dashboard `data_loader.py:243`, `test_early_warning.py:46,106,252` |
| early_warning_training_log.txt | txt | 2,910 | 2026-05-27 | (audit log) |
| operational_recommendations.txt | txt | 3,367 | 2026-05-27 | `test_early_warning.py:50` |
| recovery_forecasts.csv | csv | 127,014 | 2026-05-27 | `live_inference_pipeline.py:75`, `test_early_warning.py:47` |
| recovery_prediction_model.pkl | pkl | 233,173 | 2026-05-27 | `live_inference_pipeline.py:72`, `early_warning_engine.py:49`, `test_early_warning.py:45` |
| upstream_feature_importance.xlsx | xlsx | 7,516 | 2026-05-27 | dashboard `data_loader.py:256`, `test_early_warning.py:48` |
| upstream_model_metrics.xlsx | xlsx | 5,280 | 2026-05-27 | dashboard `data_loader.py:267`, `pages/5_Early_Warning.py:52,125`, `test_early_warning.py:49` |

### 5.8 output/inference/

| File | Type | Size | Last Modified | Used By |
|---|---|---:|---|---|
| batch_risk_report.xlsx | xlsx | 124,459 | 2026-05-27 | (no consumer — legacy method, not in current `write_all`) |
| cleaned_qc_dataset.xlsx | xlsx | 194,985 | 2026-05-27 | dashboard `pages/1_Upload_and_Analyze.py:601,606` |
| dashboard_inference_dataset.csv | csv | 815,864 | 2026-05-27 | dashboard `data_loader.py:32,282`, `reporting_engine.py:84` |
| early_warning_predictions.csv | csv | 97,232 | 2026-05-28 | dashboard `pages/5_Early_Warning.py:14,133-134` |
| early_warning_recommendations.txt | txt | 68,639 | 2026-05-28 | `test_early_warning.py:254-255` |
| executive_summary.txt | txt | 3,524 | 2026-05-27 | dashboard `data_loader.py:157,284` |
| high_risk_batch_report.xlsx | xlsx | 15,833 | 2026-05-27 | (no consumer — legacy method) |
| master_rainfall_daily.csv | csv | 97,555 | 2026-05-27 | dashboard `data_loader.py:176`, `chart_builder.py:1430` (no Python producer in current tree — pre-existing on disk) |
| process_stability_summary.xlsx | xlsx | 6,625 | 2026-05-27 | (no consumer — legacy method) |
| recommendations_summary.txt | txt | 48,930 | 2026-05-27 | (no consumer — legacy method) |
| recovery_forecasts.csv | csv | 9,525 | 2026-05-28 | (write-only by `live_inference_pipeline.py:75,153`) |
| rootcause_summary.xlsx | xlsx | 7,331 | 2026-05-27 | dashboard `data_loader.py:99` |
| runtime_stats.json | json | 4,778 | 2026-05-28 | dashboard `data_loader.py:89`, `app.py:224`, `pages/1_Upload_and_Analyze.py:639` |
| system_runtime_log.txt | txt | 6,998 | 2026-05-28 | (audit log) |
| validation_report.json | json | 2,620 | 2026-05-29 | dashboard `state.py:174` (write), `ui.py:216` |
| validation_summary.json | json | 1,303 | 2026-05-27 | dashboard `data_loader.py:145`, `validation_engine.py:60`, `pages/1_Upload_and_Analyze.py:60,553` |

### 5.9 output/uploads/ — Streamlit upload artefacts

24 transient `*.xlsx` files (`upload_*.xlsx` and `ew_upload_*.xlsx`) totalling
~7.1 MB. Created by `dashboard/pages/1_Upload_and_Analyze.py` and
`pages/5_Early_Warning.py` when an operator uploads a workbook. Most are
byte-identical re-uploads of the source lab files (verified via MD5; see
`reports/dependency_map.md` §Duplicates). **None are read back by any
Python source.**

### 5.10 output/rainfall_analysis/ — Rainfall analytical PNGs

7 PNG plots (~1.3 MB total). Producer: `rainfall_impact_analysis.py`
(standalone). **No Python consumer.**

### 5.11 output/rainfall_analysis_executive/ — Rainfall executive PNGs

8 PNG plots (~1.4 MB) at the directory root produced by
`rainfall_impact_executive.py` and 45 dev `Screenshots/*.png` (+
`desktop.ini`) totalling ~3.6 MB. **No Python consumer.**

---

## 6. Roll-up by directory

| Directory | Files | Total Size | Note |
|---|---:|---:|---|
| testing/ (raw lab sources) | 6 | 6.3 MB | Required ETL inputs |
| QC_Project/ root | 25 | 0.86 MB | 24 `.py` + `.DS_Store` |
| QC_Project/inference_system/ | 9 | 125 KB | Live inference package |
| QC_Project/dashboard/ (no `.venv`) | 26 | 488 KB | Streamlit app |
| QC_Project/output/ root | 12 | 2.0 MB | ETL outputs (per-year + legacy `final_cleaned_qc_data.xlsx`) |
| QC_Project/output/analytics/ | 16 | 24.6 MB | Analytics pipeline outputs |
| QC_Project/output/refined_analytics/ | 23 | 33.6 MB | Refined per-stage datasets |
| QC_Project/output/advanced_eda/ | 53 | 9.0 MB | EDA reports + plots |
| QC_Project/output/ml/ | 14 + plots | 4.7 MB | ML training artefacts |
| QC_Project/output/ml/fco_optimized/ | 8 | 0.83 MB | FCO classifier bundles |
| QC_Project/output/ml/early_warning/ | 9 | 2.0 MB | Early-warning training artefacts |
| QC_Project/output/inference/ | 16 | 1.4 MB | Live inference outputs |
| QC_Project/output/uploads/ | 24 | 7.1 MB | Transient upload artefacts |
| QC_Project/output/rainfall_analysis/ | 7 | 1.3 MB | Standalone rainfall plots |
| QC_Project/output/rainfall_analysis_executive/ | 53 | 5.0 MB | Executive rainfall plots + screenshots |
| **TOTAL (excluding `.venv`)** | **314** | **~99 MB** | — |

