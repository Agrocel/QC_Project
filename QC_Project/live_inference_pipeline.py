"""
live_inference_pipeline.py
==========================
Industrial AI Co-Pilot — End-to-End Live Inference Orchestrator
for Mahalaabh (FCO DRY SOPM) Manufacturing Quality Monitoring.

Flow:
    RAW QC FILE
        ↓
    DataLoader        (validate + clean)
        ↓
    FeatureEngineer   (replicate training features)
        ↓
    PredictionEngine  (CatBoost FAIL probability + label)
        ↓
    RiskEngine        (composite risk score, level, early warning)
        ↓
    RootCauseEngine   (SHAP + z-score deviation explanation)
        ↓
    RecommendationEngine (operator-actionable advice)
        ↓
    ReportingEngine   (all Excel/CSV/text outputs)

Usage:
    python live_inference_pipeline.py [INPUT_FILE]

If no INPUT_FILE is given, the pipeline runs against the historical
temporal_process_dataset.csv as a self-test / smoke test.
"""

# PEP 563 — defer annotation evaluation so PEP 604 unions work on Python 3.9.
from __future__ import annotations

import sys, logging, datetime, argparse, json
from pathlib import Path

# Force UTF-8 on Windows console
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd

# Make `inference_system` package importable
sys.path.insert(0, str(Path(__file__).parent))

from inference_system import (
    DataLoader, FeatureEngineer, PredictionEngine,
    RiskEngine, RootCauseEngine,
    RecommendationEngine, ReportingEngine,
    EarlyWarningEngine,
)


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG — paths anchored to the QC_Project directory (portable)
# ─────────────────────────────────────────────────────────────────────────────
_PROJECT_DIR  = Path(__file__).resolve().parent
DEFAULT_INPUT = _PROJECT_DIR / "output" / "analytics" / "temporal_process_dataset.csv"
_V2_BUNDLE    = _PROJECT_DIR / "output" / "ml" / "fco_optimized" / "fco_classifier_v2.pkl"
_V1_BUNDLE    = _PROJECT_DIR / "output" / "ml" / "fco_optimized" / "fco_classifier_optimized.pkl"
MODEL_BUNDLE  = _V2_BUNDLE if _V2_BUNDLE.exists() else _V1_BUNDLE
OUTPUT_DIR    = _PROJECT_DIR / "output" / "inference"
LOG_FILE      = OUTPUT_DIR / "system_runtime_log.txt"

# Use historical dataset as baseline reference for root-cause z-scores
BASELINE_FILE = _PROJECT_DIR / "output" / "analytics" / "temporal_process_dataset.csv"

# Early-Warning (upstream-only) module configuration
EW_OUTPUT_DIR     = _PROJECT_DIR / "output" / "ml" / "early_warning"
EW_CLF_BUNDLE     = EW_OUTPUT_DIR / "early_warning_model.pkl"
EW_REG_BUNDLE     = EW_OUTPUT_DIR / "recovery_prediction_model.pkl"
EW_HISTORY_CSV    = EW_OUTPUT_DIR / "early_warning_dashboard_dataset.csv"
EW_PRED_CSV       = OUTPUT_DIR / "early_warning_predictions.csv"
EW_RECOVERY_CSV   = OUTPUT_DIR / "recovery_forecasts.csv"
EW_RECS_TXT       = OUTPUT_DIR / "early_warning_recommendations.txt"


# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)

    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)-32s | %(message)s",
                             datefmt="%H:%M:%S")
    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)

    root.addHandler(fh)
    root.addHandler(ch)
    # Quiet noisy libraries
    for name in ("matplotlib", "PIL", "shap"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return logging.getLogger("inference.main")


# ─────────────────────────────────────────────────────────────────────────────
# EARLY-WARNING HELPER
# ─────────────────────────────────────────────────────────────────────────────
def _run_early_warning(df_mix_salt: pd.DataFrame,
                        output_dir: Path,
                        log: logging.Logger) -> dict:
    """
    Score uploaded Mix Salt rows with the upstream-only Early-Warning engine
    and persist predictions, recovery forecasts, recommendations, and a
    lightweight SHAP-driver snapshot.

    Returns a dict that includes the raw per_batch DataFrame and SHAP values
    so the Streamlit upload page can store them directly in session state for
    immediate use by the Early Warning prediction page (avoiding stale-CSV
    cache issues).
    """
    log.info("\n[EARLY WARNING] Upstream Mix-Salt Prediction")
    log.info("-" * 80)

    if not EW_CLF_BUNDLE.exists():
        log.warning(f"  Early-warning model bundle missing: {EW_CLF_BUNDLE}. "
                    f"Run `python train_early_warning.py` first.")
        return {"early_warning_status": "model_missing",
                "per_batch_df": pd.DataFrame(),
                "shap_vals": None,
                "feature_cols": []}

    engine = EarlyWarningEngine(
        clf_bundle_path = EW_CLF_BUNDLE,
        reg_bundle_path = EW_REG_BUNDLE,
        history_path    = EW_HISTORY_CSV,
    )
    engine.load()
    result = engine.predict(df_mix_salt)

    per_batch  = result["per_batch"]
    summary    = result["summary"]
    shap_vals  = result.get("shap")
    feat_cols  = result.get("feature_cols", [])

    # ── Persist per-batch predictions ────────────────────────────────────
    per_batch.to_csv(EW_PRED_CSV, index=False)
    log.info(f"  Saved {len(per_batch)} predictions → {EW_PRED_CSV.name}")

    # ── Recovery forecast CSV (only meaningful columns) ─────────────────
    rec_cols = [c for c in
                 ("batch_id", "normalized_date", "EXPECTED_RECOVERY_INDEX",
                  "FAILURE_PROBABILITY", "EARLY_WARNING_LABEL")
                 if c in per_batch.columns]
    if rec_cols:
        per_batch[rec_cols].to_csv(EW_RECOVERY_CSV, index=False)
        log.info(f"  Saved recovery forecast → {EW_RECOVERY_CSV.name}")

    # ── Top-driver SHAP snapshot (averaged absolute contribution) ────────
    shap_top_drivers: list[dict] = []
    if shap_vals is not None and len(feat_cols) > 0:
        try:
            mean_abs = np.abs(np.asarray(shap_vals)).mean(axis=0)
            order = np.argsort(mean_abs)[::-1][:10]
            shap_top_drivers = [
                {"feature": feat_cols[i], "mean_abs_shap": float(mean_abs[i])}
                for i in order
            ]
        except Exception as e:
            log.warning(f"  SHAP aggregation failed: {e}")

    # ── Recommendations digest ───────────────────────────────────────────
    try:
        digest_lines = [
            "EARLY-WARNING OPERATIONAL DIGEST",
            f"Generated: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70, "",
            f"Batches scored : {summary['n_batches']:,}",
            f"AT_RISK        : {summary['n_at_risk']:,}  "
                f"({summary['at_risk_rate_pct']}%)",
            f"Critical       : {summary['n_critical']}",
            f"High           : {summary['n_high']}",
            f"Mean failure prob : {summary['mean_failure_probability']:.3f}",
        ]
        if summary.get("mean_expected_recovery") is not None:
            digest_lines.append(
                f"Mean expected recovery : "
                f"{summary['mean_expected_recovery']:.2f}"
            )
        digest_lines += ["", "RECOMMENDATIONS PER BATCH", "-" * 70]
        for _, row in per_batch.iterrows():
            digest_lines.append(
                f"[{row.get('batch_id', '?')}] "
                f"{row['EARLY_WARNING_LABEL']} "
                f"(p={row['FAILURE_PROBABILITY']:.2f})  "
                f"{row['RECOMMENDATIONS']}"
            )
        EW_RECS_TXT.write_text("\n".join(digest_lines), encoding="utf-8")
        log.info(f"  Saved operator digest    → {EW_RECS_TXT.name}")
    except Exception as e:
        log.warning(f"  Could not write recommendations digest: {e}")

    # CRITICAL: Do NOT append uploaded predictions into the historical
    # early_warning_dashboard_dataset.csv. That file is the model training
    # baseline managed exclusively by train_early_warning.py. Appending live
    # uploads into it inflates historical KPIs and corrupts analytics.
    log.info("  Historical baseline preserved — upload NOT appended to history.")

    return {
        "early_warning_status":      "success",
        "early_warning_summary":     summary,
        "early_warning_top_drivers": shap_top_drivers,
        "n_predictions":             summary["n_batches"],
        "n_at_risk":                 summary["n_at_risk"],
        # Rich data for direct session-state caching — avoids stale CSV reads
        "per_batch_df":              per_batch,
        "shap_vals":                 shap_vals,
        "feature_cols":              feat_cols,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def run(input_file: Path, model_bundle: Path = MODEL_BUNDLE,
        output_dir: Path = OUTPUT_DIR) -> dict:
    """
    End-to-end inference. Returns a dict of output paths and counters.
    """
    log = setup_logging()
    start = datetime.datetime.now()

    log.info("=" * 80)
    log.info("  INDUSTRIAL AI CO-PILOT — LIVE INFERENCE PIPELINE")
    log.info(f"  Started: {start.strftime('%Y-%m-%d %H:%M:%S')}")
    log.info(f"  Input  : {input_file}")
    log.info(f"  Model  : {model_bundle.name}")
    log.info(f"  Output : {output_dir}")
    log.info("=" * 80)

    runtime_stats = {
        "started_at":   start.isoformat(),
        "input_file":   str(input_file),
        "model_bundle": str(model_bundle),
    }

    # ── PHASE 1: DATA LOADING ───────────────────────────────────────────────
    log.info("\n[PHASE 1] Data Loading & Validation")
    log.info("-" * 80)
    loader = DataLoader(input_file)
    loader.load()
    loader.validate()
    loader.clean()
    df_inference = loader.get_inference_rows()
    runtime_stats["data_loader"] = loader.summary()
    runtime_stats["n_inference_rows"] = len(df_inference)

    if df_inference.empty:
        log.error("No FCO/Granules/Mix Salt rows to score — aborting")
        return {"status": "aborted", "reason": "no inference rows"}

    # ── BRANCH: Mix Salt-only upload → Early-Warning prediction path ────────
    # If the upload contains *no* downstream FCO/Granules rows but does contain
    # Mix Salt rows, we run the upstream Early-Warning engine instead of the
    # downstream FCO classifier.
    stages_present = set(df_inference["process_stage"].dropna().unique().tolist()) \
        if "process_stage" in df_inference.columns else set()
    has_downstream = bool(stages_present & {"FCO DRY SOPM", "Granules"})
    has_mix_salt   = "Mix Salt" in stages_present
    if (not has_downstream) and has_mix_salt:
        log.info("=" * 80)
        log.info("  DETECTED MIX SALT-ONLY UPLOAD → routing to EarlyWarningEngine")
        log.info("=" * 80)
        ew_result = _run_early_warning(
            df_mix_salt = df_inference[df_inference["process_stage"] == "Mix Salt"],
            output_dir  = output_dir,
            log         = log,
        )
        runtime_stats["mode"] = "EARLY_WARNING_ONLY"
        runtime_stats.update(ew_result)
        runtime_stats["status"] = "success"
        runtime_stats["elapsed_sec"] = round(
            (datetime.datetime.now() - start).total_seconds(), 2)
        with open(output_dir / "runtime_stats.json", "w", encoding="utf-8") as f:
            json.dump(runtime_stats, f, indent=2, default=str)
        log.info("=" * 80)
        log.info("  EARLY-WARNING PIPELINE COMPLETE")
        log.info(f"  Elapsed       : {runtime_stats['elapsed_sec']}s")
        log.info(f"  Batches scored: {runtime_stats.get('n_predictions', 0)}")
        log.info(f"  AT_RISK       : {runtime_stats.get('n_at_risk', 0)}")
        log.info("=" * 80)
        return runtime_stats

    # If the upload contained both Mix Salt rows AND downstream rows, we keep
    # the FCO classifier as the primary path but still run Early-Warning on
    # the Mix Salt subset in addition (best of both worlds). The remaining
    # phases below operate only on FCO/Granules rows.
    if has_mix_salt and has_downstream:
        try:
            ew_aux = _run_early_warning(
                df_mix_salt = df_inference[df_inference["process_stage"] == "Mix Salt"],
                output_dir  = output_dir,
                log         = log,
            )
            runtime_stats["mode"] = "FCO + EARLY_WARNING"
            runtime_stats["early_warning_status"]  = ew_aux.get("early_warning_status")
            runtime_stats["early_warning_summary"] = ew_aux.get("early_warning_summary")
            # Propagate rich live-prediction data so session state can be
            # populated by the Streamlit upload page regardless of upload type.
            runtime_stats["per_batch_df"]  = ew_aux.get("per_batch_df")
            runtime_stats["shap_vals"]     = ew_aux.get("shap_vals")
            runtime_stats["feature_cols"]  = ew_aux.get("feature_cols", [])
        except Exception as e:
            log.warning(f"  Auxiliary Early-Warning run failed: {e}")
    else:
        runtime_stats["mode"] = "FCO_DOWNSTREAM"
    df_inference = df_inference[
        df_inference["process_stage"].isin(["FCO DRY SOPM", "Granules"])
    ].copy()
    runtime_stats["n_inference_rows"] = len(df_inference)
    if df_inference.empty:
        log.error("No FCO/Granules rows after filtering — aborting downstream")
        return {"status": "aborted", "reason": "no downstream rows"}

    # ── PHASE 2: MODEL LOADING ──────────────────────────────────────────────
    log.info("\n[PHASE 2] Model Loading")
    log.info("-" * 80)
    predictor = PredictionEngine(model_bundle)
    predictor.load()
    runtime_stats["model_id"]   = predictor.model_id
    runtime_stats["threshold"]  = predictor.threshold

    # ── PHASE 3: FEATURE ENGINEERING ────────────────────────────────────────
    log.info("\n[PHASE 3] Feature Engineering")
    log.info("-" * 80)
    fe = FeatureEngineer(expected_feature_cols=predictor.get_feature_cols())
    df_engineered = fe.transform(df_inference)
    X_aligned     = fe.align_to_model(df_engineered)

    # ── PHASE 4: PREDICTION ─────────────────────────────────────────────────
    log.info("\n[PHASE 4] FCO Risk Prediction")
    log.info("-" * 80)
    df_pred, X_sc = predictor.predict(X_aligned)
    # Keep df_pred index aligned with df_engineered
    df_pred.index = df_engineered.index
    runtime_stats["n_predictions"] = len(df_pred)
    runtime_stats["n_at_risk"] = int((df_pred["fco_pass_flag"] == 0).sum())

    # ── PHASE 5: RISK ENGINE ────────────────────────────────────────────────
    log.info("\n[PHASE 5] Industrial Risk Scoring")
    log.info("-" * 80)
    risk_engine = RiskEngine(
        model_threshold=predictor.threshold,
        probability_cap=predictor.probability_cap,
    )
    df_risk = risk_engine.compute(df_pred, df_engineered)

    risk_dist = df_risk["PROCESS_RISK_LEVEL"].value_counts().to_dict()
    runtime_stats["risk_distribution"] = risk_dist
    runtime_stats["n_high_critical"] = int(
        df_risk["PROCESS_RISK_LEVEL"].isin(["HIGH", "CRITICAL"]).sum()
    )
    runtime_stats["n_early_warnings"] = int(df_risk["EARLY_WARNING_FLAG"].sum())

    # ── PHASE 6: ROOT CAUSE ENGINE ──────────────────────────────────────────
    log.info("\n[PHASE 6] Root Cause Explanation")
    log.info("-" * 80)
    baseline_X = None
    try:
        if BASELINE_FILE.exists():
            log.info("  Loading historical baseline for deviation scoring")
            base_loader = DataLoader(BASELINE_FILE)
            base_loader.clean()
            base_df = base_loader.get_inference_rows()
            base_eng = fe.transform(base_df)
            baseline_X = fe.align_to_model(base_eng)
            # Use imputer to ensure no NaN (baseline serves as reference)
            baseline_X = pd.DataFrame(
                predictor.imputer.transform(baseline_X),
                columns=predictor.feature_cols,
                index=baseline_X.index,
            )
            baseline_X = pd.DataFrame(
                predictor.scaler.transform(baseline_X),
                columns=predictor.feature_cols,
                index=baseline_X.index,
            )
            log.info(f"  Baseline reference: {len(baseline_X):,} historical rows")
    except Exception as e:
        log.warning(f"  Baseline loading failed: {e}")
        baseline_X = None

    rc_engine = RootCauseEngine(
        model=predictor.model,
        feature_cols=predictor.feature_cols,
        historical_baseline=baseline_X,
        max_shap_samples=300,
    )
    # df_risk index aligns with X_sc rows
    X_sc.index = df_risk.index
    df_rootcause = rc_engine.explain(X_sc, df_risk,
                                       only_levels=("HIGH", "CRITICAL"))
    runtime_stats["n_rootcause_explained"] = len(df_rootcause)

    # ── PHASE 7: RECOMMENDATION ENGINE ──────────────────────────────────────
    log.info("\n[PHASE 7] Recommendation Generation")
    log.info("-" * 80)
    driver_cache = {idx: row["top_drivers"]
                     for idx, row in df_rootcause.iterrows()} \
                    if not df_rootcause.empty else {}
    rec_engine = RecommendationEngine(
        fco_standards=predictor.fco_standards,
        driver_cache=driver_cache,
    )
    df_full = rec_engine.generate(df_risk, df_engineered)
    runtime_stats["n_recommendations_total"] = int(df_full["N_RECOMMENDATIONS"].sum())

    # ── PHASE 8/9: REPORT GENERATION ────────────────────────────────────────
    log.info("\n[PHASE 8/9] Report Generation")
    log.info("-" * 80)

    # Save the cleaned standardized dataset (pre-feature engineering)
    cleaned_xlsx_path = output_dir / "cleaned_qc_dataset.xlsx"
    try:
        if hasattr(loader, "process_data") and loader.process_data:
            from validation import validate_all
            from exporter import export_to_excel
            log.info("  Generating multi-sheet cleaned industrial workbook (pre-flattening)")
            proc_data, anomaly_data = validate_all(loader.process_data)
            export_to_excel(
                proc_data,
                str(cleaned_xlsx_path),
                anomaly_data=anomaly_data,
                input_sheets=getattr(loader, "input_sheets", None),
            )
            log.info(f"    + cleaned_qc_dataset.xlsx   (multi-sheet workbook saved)")
        else:
            # Fallback to single-sheet flat format for structured templates
            exclude_cols = {"row_uid", "global_batch_id", "fco_predicted_label", "failure_probability", "fco_pass_flag"}
            cols_to_export = [c for c in df_inference.columns if c not in exclude_cols]
            df_export = df_inference[cols_to_export].copy()
            
            rename_dict = {}
            if "normalized_date" in df_export.columns:
                rename_dict["normalized_date"] = "batch_date"
            if "batch_id" in df_export.columns:
                rename_dict["batch_id"] = "batch_number"
                
            df_export = df_export.rename(columns=rename_dict)
            if "batch_date" in df_export.columns:
                df_export["batch_date"] = pd.to_datetime(df_export["batch_date"]).dt.date
                if "date" in df_export.columns:
                    df_export = df_export.drop(columns=["date"], errors="ignore")
                    
            df_export.to_excel(cleaned_xlsx_path, index=False)
            log.info(f"    + cleaned_qc_dataset.xlsx   ({len(df_export)} rows)")
            
        runtime_stats["cleaned_qc_dataset_path"] = str(cleaned_xlsx_path)
    except Exception as e:
        log.warning(f"  Could not save cleaned standardized dataset: {e}")

    reporter = ReportingEngine(output_dir=output_dir)
    output_paths = reporter.write_all(
        df_full=df_full,
        df_rootcause=df_rootcause,
        metadata={
            "source_file": input_file.name,
            "model_id":    predictor.model_id,
            "threshold":   predictor.threshold,
        },
    )
    runtime_stats["output_files"] = {k: str(v) for k, v in output_paths.items()}

    # ── FINAL: RUNTIME LOG ──────────────────────────────────────────────────
    elapsed = (datetime.datetime.now() - start).total_seconds()
    runtime_stats["elapsed_sec"] = round(elapsed, 2)
    runtime_stats["status"]      = "success"

    with open(output_dir / "runtime_stats.json", "w", encoding="utf-8") as f:
        json.dump(runtime_stats, f, indent=2, default=str)

    log.info("=" * 80)
    log.info("  INFERENCE PIPELINE COMPLETE")
    log.info("=" * 80)
    log.info(f"  Elapsed                 : {elapsed:.1f}s")
    log.info(f"  Rows scored             : {runtime_stats['n_predictions']:,}")
    log.info(f"  AT_RISK predictions     : {runtime_stats['n_at_risk']:,}")
    log.info(f"  HIGH/CRITICAL batches   : {runtime_stats['n_high_critical']}")
    log.info(f"  Early warnings raised   : {runtime_stats['n_early_warnings']}")
    log.info(f"  Root-cause explanations : {runtime_stats['n_rootcause_explained']}")
    log.info(f"  Recommendations total   : {runtime_stats['n_recommendations_total']}")
    log.info(f"  Reports generated       : {len(output_paths)}")
    for name, path in output_paths.items():
        log.info(f"     + {name:<22} -> {Path(path).name}")
    log.info("=" * 80)

    # Console "wow" summary
    sep = "=" * 70
    print(f"\n{sep}")
    print("  INDUSTRIAL AI CO-PILOT — RUN RESULTS")
    print(sep)
    print(f"  Source file        : {input_file.name}")
    print(f"  Model              : {predictor.model_id}")
    print(f"  Rows scored        : {runtime_stats['n_predictions']:,}")
    print(f"  AT_RISK            : {runtime_stats['n_at_risk']}")
    print(f"  Risk distribution  : {risk_dist}")
    print(f"  Early warnings     : {runtime_stats['n_early_warnings']}")
    print(f"  HIGH/CRITICAL      : {runtime_stats['n_high_critical']}")
    print(f"  Recommendations    : {runtime_stats['n_recommendations_total']}")
    print(f"  Elapsed            : {elapsed:.1f}s")
    print(f"  Output directory   : {output_dir}")
    print(sep + "\n")

    return runtime_stats


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(description="Industrial AI Co-Pilot Live Inference")
    p.add_argument("input", nargs="?", default=str(DEFAULT_INPUT),
                   help="Input QC file (.csv / .xlsx). Defaults to historical dataset for self-test.")
    p.add_argument("--model", default=str(MODEL_BUNDLE),
                   help="Path to model bundle .pkl")
    p.add_argument("--output", default=str(OUTPUT_DIR),
                   help="Output directory for reports")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        stats = run(
            input_file=Path(args.input),
            model_bundle=Path(args.model),
            output_dir=Path(args.output),
        )
        sys.exit(0 if stats.get("status") == "success" else 1)
    except Exception as e:
        logging.getLogger("inference.main").exception(f"Pipeline failed: {e}")
        sys.exit(2)
