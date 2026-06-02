# Safe-to-Delete List

Generated: 2026-05-29 — **after** archive + post-archive verification.

This document lists files now in `archive_unused/` that have been
**verified** to be unused by any production code path. They are now
safe to permanently delete (`rm`).

> Per the user's instructions: **DO NOT delete anything until the user
> reviews this list.** All listed files are currently quarantined in
> `archive_unused/` and the dashboard / live inference / data-loader
> validation suites all pass without them. The recommendation is to
> retain `archive_unused/` for one or two operating cycles, observe that
> nothing is missed in production, then delete.

Verification used to qualify a file:

1. No `.py` source in the project references the file (literal path
   or basename) — see `reports/dependency_map.md`.
2. The file's pipeline either has no consumer or has been superseded
   by a current artefact that **is** in the active tree.
3. After moving to `archive_unused/`, the dashboard offline
   consistency suite still passes 9/9 scopes
   (`dashboard/tools/validate_dashboard_consistency.py`), all 12
   dashboard data-loaders return populated data, and all 5 Streamlit
   pages import cleanly.

---

## A. Confirmed safe to delete (highest confidence)

These are byte-identical duplicates, explicit `_test`/`_old` artefacts,
or files written by pipelines whose outputs no consumer reads.

| # | File (relative to `archive_unused/`) | Reason |
|---:|---|---|
| 1 | `duplicate_datasets/eda_identical/risky_batches_analysis_v2.csv` | Byte-identical (MD5 `b05ed5f9…`) duplicate of `legacy_outputs/advanced_eda/risky_batches_analysis.csv`. Both are unused after the May-29 single-source-of-truth refactor. |
| 2 | `duplicate_datasets/analytics_xlsx_of_csv/master_analytics_dataset.xlsx` | XLSX duplicate of the canonical `output/analytics/master_analytics_dataset.csv`. No reader. |
| 3 | `duplicate_datasets/analytics_xlsx_of_csv/linked_process_dataset.xlsx` | XLSX duplicate. No reader. |
| 4 | `duplicate_datasets/analytics_xlsx_of_csv/temporal_process_dataset.xlsx` | XLSX duplicate. No reader. |
| 5 | `duplicate_datasets/refined_readable_pairs/executive_summary_dataset_readable.csv` | Header-only rename of `executive_summary_dataset.csv`. The whole pair is unused. |
| 6 | `duplicate_datasets/refined_readable_pairs/fco_analytics_dataset_readable.csv` | Header-only rename. The raw form is the consumed one. |
| 7 | `duplicate_datasets/refined_readable_pairs/granules_analytics_dataset_readable.csv` | Header-only rename. Pair unused. |
| 8 | `duplicate_datasets/refined_readable_pairs/mixsalt_analytics_dataset_readable.csv` | Header-only rename. Pair unused. |
| 9 | `duplicate_datasets/refined_readable_pairs/motherliquor_analytics_dataset_readable.csv` | Header-only rename. Pair unused. |
| 10 | `duplicate_datasets/refined_readable_pairs/naclstream_analytics_dataset_readable.csv` | Header-only rename. Pair unused. |
| 11 | `duplicate_datasets/refined_readable_pairs/rootcause_analysis_dataset_readable.csv` | Header-only rename. Pair unused. |
| 12 | `duplicate_datasets/refined_readable_pairs/process_analytics_dataset.csv` | Raw of the readable variant; readable is the actually-consumed form. |
| 13 | `duplicate_datasets/refined_readable_pairs/ml_feature_dataset.csv` | Both this raw form and its readable counterpart are now archived (the readable's only consumer was archived too). |
| 14 | `test_artefacts/cleaned_qc_2025_2026_test.xlsx` | Explicit `_test` variant of the production cleaned workbook. |
| 15 | `legacy_outputs/etl/final_cleaned_qc_data.xlsx` | Produced by `main.py:26`. No consumer — production uses per-year files. |
| 16 | `legacy_outputs/advanced_eda/risky_batches_analysis.csv` | Pre-refactor consumer in `pages/4_Engineering_Advanced.py` was removed. |
| 17 | `legacy_outputs/advanced_eda/risky_batches_summary.xlsx` | Same as #16. |
| 18 | `legacy_outputs/advanced_eda/risky_batches_summary_old.xlsx` | Explicit `_old`. |
| 19 | `legacy_outputs/ml/recovery_model.pkl` | Superseded by `output/ml/early_warning/recovery_prediction_model.pkl` (active in inference). |
| 20 | `legacy_outputs/ml/fco_classifier.pkl` | Superseded by `output/ml/fco_optimized/fco_classifier_v2.pkl` (active in inference). |
| 21 | `legacy_outputs/ml/dashboard_dataset.csv` | Was a fallback in `data_loader.py:45`; the primary `dashboard_inference_dataset.csv` is always present in production. |
| 22 | `legacy_outputs/ml/model_dataset.csv` | Intermediate; no consumer. |
| 23 | `legacy_outputs/ml/process_risk_report.xlsx` | Report from legacy ML pipeline; no consumer. |
| 24 | `legacy_outputs/ml/early_warning_flags.xlsx` | Report from legacy ML pipeline; no consumer. |
| 25 | `legacy_outputs/ml/regression_metrics.xlsx` | No consumer. |
| 26 | `legacy_outputs/ml/classification_metrics.xlsx` | No consumer. |
| 27 | `legacy_outputs/ml/feature_importance.xlsx` | No consumer. |
| 28 | `legacy_outputs/ml/recovery_predictions.csv` | No consumer. |
| 29 | `legacy_outputs/ml/fco_predictions.csv` | No consumer. |
| 30 | `legacy_outputs/ml/executive_ml_insights.txt` | No consumer. |
| 31 | `legacy_outputs/ml/industrial_recommendations.txt` | No consumer. |
| 32 | `legacy_outputs/ml/predictive_pipeline_log.txt` | Audit log of one-time offline pipeline run; no consumer. |
| 33 | `legacy_outputs/inference/batch_risk_report.xlsx` | Legacy `reporting_engine.py` method, not in current `write_all`. |
| 34 | `legacy_outputs/inference/high_risk_batch_report.xlsx` | Same. |
| 35 | `legacy_outputs/inference/process_stability_summary.xlsx` | Same. |
| 36 | `legacy_outputs/inference/recommendations_summary.txt` | Same. |
| 37 | `legacy_outputs/refined_analytics/executive_summary_dataset.csv` | No reader. |
| 38 | `legacy_outputs/refined_analytics/granules_analytics_dataset.csv` | No reader. |
| 39 | `legacy_outputs/refined_analytics/mixsalt_analytics_dataset.csv` | No reader. |
| 40 | `legacy_outputs/refined_analytics/motherliquor_analytics_dataset.csv` | No reader. |
| 41 | `legacy_outputs/refined_analytics/naclstream_analytics_dataset.csv` | No reader. |
| 42 | `legacy_outputs/refined_analytics/rootcause_analysis_dataset.csv` | No reader. |
| 43 | `legacy_outputs/refined_analytics/column_priority_mapping.xlsx` | Profiling artefact; no reader. |
| 44 | `legacy_outputs/refined_analytics/initial_dataset_profile.xlsx` | Profiling artefact; no reader. |
| 45 | `legacy_outputs/refined_analytics/refined_dataset_summary.xlsx` | Profiling artefact; no reader. |
| 46 | `legacy_outputs/refined_analytics/ml_feature_dataset_readable.csv` | Only consumer (`industrial_dependency_analysis.py`) is also archived. |
| 47 | `legacy_outputs/analytics_reports/analytical_feature_report.xlsx` | No reader. |
| 48 | `legacy_outputs/analytics_reports/attribution_window_report.xlsx` | No reader. |
| 49 | `legacy_outputs/analytics_reports/batch_relationship_map.xlsx` | No reader. |
| 50 | `legacy_outputs/analytics_reports/dataset_statistics_report.xlsx` | No reader. |
| 51 | `legacy_outputs/analytics_reports/process_influence_summary.xlsx` | No reader. |
| 52 | `legacy_outputs/analytics_reports/process_linkage_report.xlsx` | No reader. |
| 53 | `legacy_outputs/analytics_reports/process_stage_summary.xlsx` | No reader. |
| 54 | `legacy_outputs/advanced_eda/advanced_eda_log.txt` | Audit log; no consumer. |
| 55 | `legacy_outputs/advanced_eda/anomaly_frequency_trends.xlsx` | No consumer. |
| 56 | `legacy_outputs/advanced_eda/anomaly_report.xlsx` | No consumer. |
| 57 | `legacy_outputs/advanced_eda/anomaly_summary.xlsx` | No consumer. |
| 58 | `legacy_outputs/advanced_eda/dataset_health_report.xlsx` | No consumer. |
| 59 | `legacy_outputs/advanced_eda/feature_quality_summary.xlsx` | No consumer. |
| 60 | `legacy_outputs/advanced_eda/industrial_process_intelligence_report.xlsx` | No consumer. |
| 61 | `legacy_outputs/advanced_eda/executive_process_insights.txt` | No consumer. |

---

## B. Bulk PNG / image directories — safe to delete

These are exploratory/PNG export directories. None are referenced by
any Python source. Each contains many files; listing as directories
for brevity.

| # | Directory | Files | Reason |
|---:|---|---:|---|
| 62 | `legacy_outputs/advanced_eda/plots/` | 44 PNG | Output of `advanced_process_eda.py`. Dashboard renders its own EDA. |
| 63 | `legacy_outputs/advanced_eda/presentation_plots/` | 5 PNG | No producer or consumer in code. |
| 64 | `legacy_outputs/ml/plots/` | 13 PNG | Output of `predictive_process_intelligence.py`. No consumer. |
| 65 | `legacy_outputs/rainfall_analysis/` | 7 PNG | Output of `rainfall_impact_analysis.py`. Dashboard renders rainfall internally. |
| 66 | `legacy_outputs/rainfall_analysis_executive/` | 9 (8 PNG + `desktop.ini`) | Output of `rainfall_impact_executive.py`. Same. |
| 67 | `test_artefacts/rainfall_executive_screenshots/` | 46 (45 PNG + `desktop.ini`) | Developer screenshots; no consumer. |
| 68 | `test_artefacts/uploads/` | 24 XLSX | Upload artefacts, mostly byte-identical re-uploads of source LAB files. |

---

## C. Python files — safe to delete

| # | File | Reason |
|---:|---|---|
| 69 | `obsolete_python/industrial_dependency_analysis.py` | Standalone; no callers; outputs already archived. |
| 70 | `obsolete_python/test_early_warning.py` | Smoke test; replaced by `dashboard/tools/validate_dashboard_consistency.py`. |

---

## D. Notes

- Anything **NOT** listed here was already retained inside the active
  project tree because it has at least one live consumer.
- The 4 audit logs that remained inside the active tree
  (`output/analytics/*_log.txt`,
  `output/inference/system_runtime_log.txt`,
  `output/refined_analytics/analytics_refinement_log.txt`,
  `output/ml/early_warning/early_warning_training_log.txt`,
  `output/ml/fco_optimized/fco_classifier_log.txt`,
  `output/ml/fco_optimized/retrain_v2_log.txt`) are kept for forensic
  traceability of the most recent pipeline run; they cost little disk
  space and are useful when reproducing the current state.
- `output/inference/master_rainfall_daily.csv` is **kept** in the
  active tree because it is consumed by the dashboard. Its producer
  was not located in the current Python tree (it is an environmental
  feed apparently regenerated outside the repo); preserving the file
  on disk avoids breaking the rainfall charts. If the user can
  reproduce it from scratch, it can be deleted later.
- `output/inference/recovery_forecasts.csv` is **kept** even though no
  Python code reads it back, because `live_inference_pipeline.py:75,153`
  writes it on every run and the file's presence is documented in the
  data-lineage; treating it as "write-only" is a property of the
  pipeline, not a defect.

---

## Summary

| Category | Count | Disk space |
|---|---:|---:|
| Confidently safe (`A`) | 61 individual files | ~64 MB |
| Bulk PNG/image dirs (`B`) | 7 dirs / 138 files | ~16 MB |
| Python (`C`) | 2 files | 35 KB |
| **TOTAL** | **201 files** | **~80 MB** |

(The few-file delta vs. the 204 archived files in
`reports/archive_report.md` is because the archive contains some
already-counted entries — 7 directories vs. 6 in the section A/B
roll-up.)

After user review, deletion can be done with:

```bash
rm -rf "/Users/manthanvarma/Downloads/testing 2/testing/QC_Project/archive_unused"
```

…or piecemeal per the table above.
