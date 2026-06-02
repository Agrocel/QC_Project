# Unused Python Files

Generated: 2026-05-29

A Python file is "unused" if **(a)** no other Python file imports it
**and** **(b)** none of its persistent outputs are read by any
production-required script (dashboard, live inference, training).

Files that are still callable as a CLI entry point but whose outputs
nothing else consumes are listed under **Standalone-only outputs** —
they are not strictly dead, but they are not part of the dashboard's
data path.

---

## A. Truly unused — no importers, no live consumers

| Path | Reason |
|---|---|
| `industrial_dependency_analysis.py` | Standalone script. Nothing imports it. Outputs (`output/advanced_eda/plots/*` partial) are not consumed by the dashboard, live inference, or any other script. Reads `ml_feature_dataset_readable.csv` (also unused except by this file) → orphan analysis. |
| `test_early_warning.py` | Smoke test for the early-warning model. Not imported anywhere; not part of any test runner. The dashboard does not depend on it. Operator-runnable, but `dashboard/tools/validate_dashboard_consistency.py` already supplies an automated check. |

These two are safe to move into `archive_unused/` — they will be
quarantined in step 6 and only deleted in step 8 after the dashboard,
live inference, and ETL paths have been re-verified.

---

## B. Standalone-only outputs — pipelines whose products no script reads

These scripts are technically callable from the command line and produce
real artefacts, but **nothing downstream reads those artefacts**, so the
dashboard does not depend on them. They are kept in place for now (the
user may want to re-run them manually for offline analysis), but they
are flagged for review.

| Path | Pipeline output | Live consumer? |
|---|---|---|
| `advanced_process_eda.py` | `output/advanced_eda/*.xlsx`, `*.txt`, `plots/*.png`, `presentation_plots/*.png` | No — dashboard renders its own EDA via `chart_builder.py`. The legacy `risky_batches_analysis.csv` consumer in `pages/4_Engineering_Advanced.py` was removed during the May-29 single-source-of-truth refactor. |
| `rainfall_impact_analysis.py` | `output/rainfall_analysis/plot1…7.png` | No — dashboard reads `master_rainfall_daily.csv` directly and renders rainfall charts via `chart_builder.py`. |
| `rainfall_impact_executive.py` | `output/rainfall_analysis_executive/chart0…7.png` | No — same reason. |
| `predictive_process_intelligence.py` | `output/ml/*.pkl`, `*.xlsx`, `*.csv`, `*.txt`, `plots/*.png` | Only `dashboard_dataset.csv` is referenced as a *legacy fallback* (`dashboard/utils/data_loader.py:45`), and only when the primary `output/inference/dashboard_inference_dataset.csv` is missing. The legacy `recovery_model.pkl` and `fco_classifier.pkl` have been superseded by the early-warning + fco_optimized bundles. |

**Recommendation**: keep the four scripts in place but move their
unconsumed outputs (see `archive_report.md`). If the user later confirms
they are no longer needed, they can be archived as a follow-up.

---

## C. Modules that are imported but whose public surface is unused

These files **are** imported (so they cannot be archived without breaking
imports), but parts of their public API are dead.

| File | Dead surface | Notes |
|---|---|---|
| `dashboard/utils/recommendation_utils.py` | The whole module is re-exported from `utils/__init__.py` but no page or other util calls it. | Candidate for inlining or deletion in a follow-up. Keeping it does not harm runtime. |
| `dashboard/utils/data_loader.py` | `load_recommendations`, `load_stability_data`, `load_executive_summary` are exported but never called. | These wrap legacy `output/inference/*` artefacts (`recommendations_summary.txt`, `process_stability_summary.xlsx`, `executive_summary.txt` is used by `app.py` indirectly so keep that one). |
| `inference_system/reporting_engine.py` | Methods producing `batch_risk_report.xlsx`, `high_risk_batch_report.xlsx`, `process_stability_summary.xlsx`, `recommendations_summary.txt` (lines 128-546) are not called by current `write_all`. | Keep — the methods are still defined in case the operator needs them, but their outputs are flagged as legacy in `archive_report.md`. |

---

## D. Alternate-entry-point files (kept active, do **not** archive)

| File | Reason kept |
|---|---|
| `main.py` | Alternate end-to-end ETL. Produces `final_cleaned_qc_data.xlsx` (no consumer), but operators may still invoke it. The per-year ETL entry point used by the documented pipeline is `finalize.py`. |
| `finalize.py` | Production per-year ETL. Imports `extraction/classification/schema_mapper/consolidation/cleaning/postprocess` → produces `cleaned_qc_<year>.xlsx` and `final_<year>.xlsx` consumed by `analytics_master_dataset.py`. |
| `postprocess.py` | Imported by `finalize.py`. |
| `analytics_master_dataset.py` | Produces `master_analytics_dataset.csv` (consumed by `process_linker.py`). |
| `process_linker.py` | Produces `linked_process_dataset.csv` (consumed by `temporal_process_attribution.py`). |
| `temporal_process_attribution.py` | Produces `temporal_process_dataset.csv` — the high-fan-out master analytics frame consumed by the dashboard, live inference, training, and refinement scripts. |
| `analytics_dataset_refiner.py` | Produces refined per-stage datasets; `process_analytics_dataset_readable.csv` is read by `advanced_process_eda.py`. Even if EDA is archived later, `analytics_dataset_refiner.py` is the canonical refiner of `temporal_process_dataset.csv`. |
| `fco_classifier_optimized.py`, `retrain_fco_safe.py` | Produce the FCO classifier bundles consumed by `live_inference_pipeline.py`. |
| `train_early_warning.py` | Produces all early-warning model + dataset artefacts under `output/ml/early_warning/` — every one of those is consumed by either inference or the dashboard. |
| `live_inference_pipeline.py` | Invoked from the Upload page and Early Warning page. |
| All `inference_system/*.py` | Imported transitively from `live_inference_pipeline.py`. |
| All `dashboard/**/*.py` | Active Streamlit application. |

---

## E. Summary

- Move to `archive_unused/`: **2 files**
  - `industrial_dependency_analysis.py`
  - `test_early_warning.py`
- Flag for review (kept in place): **4 files**
  - `advanced_process_eda.py`, `rainfall_impact_analysis.py`,
    `rainfall_impact_executive.py`, `predictive_process_intelligence.py`
- All remaining `.py` files in the project (root scripts, `inference_system/`,
  `dashboard/`) are required by either the live data path, the upload
  pipeline, or the offline training pipelines that produce the model
  artefacts the dashboard reads.
