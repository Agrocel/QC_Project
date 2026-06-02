"""
test_early_warning.py
=====================
End-to-end smoke tests for the Industrial Early-Warning prediction platform.

Tests:
    1. `train_early_warning.py` — runs the training pipeline and verifies that
       every documented artefact (pickles, CSVs, XLSX, TXT) is created.
    2. `EarlyWarningEngine` — runs live inference against a mocked Mix Salt
       workbook (built in-memory) and verifies the engine returns the
       expected schema and label values.
    3. Optional: invokes `live_inference_pipeline.run()` on a generated
       Mix Salt Excel file to verify dashboard outputs are written.

Run with:
    python test_early_warning.py
"""

from __future__ import annotations

import sys
import json
import shutil
import tempfile
import traceback
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

EW_DIR        = PROJECT_DIR / "output" / "ml" / "early_warning"
INFER_DIR     = PROJECT_DIR / "output" / "inference"

EXPECTED_TRAIN_OUTPUTS = [
    EW_DIR / "early_warning_model.pkl",
    EW_DIR / "recovery_prediction_model.pkl",
    EW_DIR / "early_warning_predictions.csv",
    EW_DIR / "recovery_forecasts.csv",
    EW_DIR / "upstream_feature_importance.xlsx",
    EW_DIR / "upstream_model_metrics.xlsx",
    EW_DIR / "operational_recommendations.txt",
    EW_DIR / "early_warning_dashboard_dataset.csv",
]


# ─────────────────────────── Helpers ─────────────────────────────────────────
def _print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(f"  {title}")
    print("=" * 78)


def _check(condition, label: str) -> bool:
    cond = bool(condition)
    flag = "PASS" if cond else "FAIL"
    print(f"  [{flag}] {label}")
    return cond


# ─────────────────────────── Tests ───────────────────────────────────────────
def test_training_pipeline() -> bool:
    _print_header("TEST 1 — train_early_warning.py")
    try:
        from train_early_warning import main as train_main
        result = train_main()
    except Exception as e:
        print(f"  Training failed: {e}")
        traceback.print_exc()
        return False

    ok = True
    ok &= _check(result.get("status") == "success",
                  "training pipeline returned status=success")
    ok &= _check("classifier_metrics" in result and result["classifier_metrics"],
                  "classifier metrics produced")

    for p in EXPECTED_TRAIN_OUTPUTS:
        ok &= _check(p.exists(), f"output exists: {p.name}")

    # Spot-check pickle contents
    try:
        import pickle
        with open(EW_DIR / "early_warning_model.pkl", "rb") as f:
            clf_bundle = pickle.load(f)
        ok &= _check("model" in clf_bundle and "feature_cols" in clf_bundle
                      and "threshold" in clf_bundle,
                      "classifier bundle has model, feature_cols, threshold")
        ok &= _check(0.05 <= float(clf_bundle["threshold"]) <= 0.95,
                      f"threshold in plausible range "
                      f"({clf_bundle['threshold']:.4f})")
    except Exception as e:
        print(f"  Could not inspect classifier bundle: {e}")
        ok = False

    # Spot-check predictions CSV
    try:
        pred = pd.read_csv(EW_DIR / "early_warning_predictions.csv")
        ok &= _check("FAILURE_PROBABILITY" in pred.columns
                      and "EARLY_WARNING_LABEL" in pred.columns,
                      "predictions CSV has expected columns")
        ok &= _check(set(pred["EARLY_WARNING_LABEL"].dropna().unique())
                      <= {"AT_RISK", "PASS"},
                      "EARLY_WARNING_LABEL only contains AT_RISK / PASS")
    except Exception as e:
        print(f"  Could not inspect predictions CSV: {e}")
        ok = False

    return ok


def _make_mock_mix_salt_frame() -> pd.DataFrame:
    """Generate a small synthetic Mix Salt frame in the canonical schema."""
    rng = np.random.default_rng(42)
    n   = 8
    dates = pd.date_range("2026-03-01", periods=n, freq="D")
    # Industrial batch numbers follow the NNN/YY/MM pattern, so we mimic it
    # to satisfy the cleaning module's batch-validity check.
    batch_ids = [f"{i+1:03d}/26/03" for i in range(n)]
    df = pd.DataFrame({
        "process_stage":   "Mix Salt",
        "normalized_date": dates,
        "date":            dates,
        "batch_id":        batch_ids,
        "sample_id":       [f"S{i:03d}" for i in range(n)],
        "mg_percent":      rng.uniform(2.0, 5.5, n),
        "nacl_percent":    rng.uniform(15.0, 35.0, n),
        "moisture_percent": np.full(n, np.nan),
        "insoluble_percent": rng.uniform(0.3, 3.5, n),
        "sulphate_percent": rng.uniform(30.0, 50.0, n),
        "so4_percent":     rng.uniform(30.0, 50.0, n),
        "k_percent":       rng.uniform(2.5, 7.0, n),
        "ca_percent":      rng.uniform(0.4, 1.8, n),
        "cl_percent":      rng.uniform(15.0, 30.0, n),
        "mgcl2_percent":   rng.uniform(0.5, 4.5, n),
        "kcl_percent":     rng.uniform(2.0, 7.0, n),
        "caso4_percent":   rng.uniform(0.5, 3.0, n),
        "mgso4_percent":   rng.uniform(0.5, 3.0, n),
        "k2so4_percent":   rng.uniform(3.0, 8.0, n),
        "year":            dates.year,
        "month":           dates.month,
        "season":          ["Summer"] * n,
    })
    return df


def test_engine_predict() -> bool:
    _print_header("TEST 2 — EarlyWarningEngine.predict() on mock Mix Salt")
    try:
        from inference_system.early_warning_engine import EarlyWarningEngine
        engine = EarlyWarningEngine()
        engine.load()
    except FileNotFoundError as e:
        print(f"  Engine could not load — has training been run? {e}")
        return False
    except Exception as e:
        print(f"  Engine load failed: {e}")
        traceback.print_exc()
        return False

    df_mock = _make_mock_mix_salt_frame()
    try:
        result = engine.predict(df_mock)
    except Exception as e:
        print(f"  predict() raised: {e}")
        traceback.print_exc()
        return False

    ok = True
    ok &= _check(isinstance(result, dict) and "per_batch" in result,
                  "predict() returned dict with per_batch")
    per_batch = result["per_batch"]
    ok &= _check(len(per_batch) == len(df_mock),
                  f"per_batch row count matches input ({len(per_batch)})")
    ok &= _check({"FAILURE_PROBABILITY", "EARLY_WARNING_LABEL", "RISK_LEVEL"}
                  <= set(per_batch.columns),
                  "per_batch has required columns")
    ok &= _check(set(per_batch["EARLY_WARNING_LABEL"]) <= {"AT_RISK", "PASS"},
                  "labels are only AT_RISK / PASS")
    ok &= _check(per_batch["FAILURE_PROBABILITY"].between(0, 0.97).all(),
                  "probabilities clipped to [0, 0.97]")
    ok &= _check(len(result.get("recommendations_per_batch", [])) == len(df_mock),
                  "recommendations produced for every batch")
    ok &= _check("summary" in result and "n_batches" in result["summary"],
                  "summary dict present")

    print(f"  Engine summary: {result['summary']}")
    return ok


def test_live_inference_with_mock_file() -> bool:
    _print_header("TEST 3 — live_inference_pipeline.run() on mock Mix Salt xlsx")
    try:
        from live_inference_pipeline import run as run_pipeline, OUTPUT_DIR
    except Exception as e:
        print(f"  Could not import live_inference_pipeline: {e}")
        return False

    df_mock = _make_mock_mix_salt_frame()
    df_xlsx = pd.DataFrame({
        "Date":               df_mock["normalized_date"],
        "Batch Number":       df_mock["batch_id"],
        "Sample ID":          df_mock["sample_id"],
        "Calcium (%)":        df_mock["ca_percent"],
        "Magnesium (%)":      df_mock["mg_percent"],
        "Potassium (%)":      df_mock["k_percent"],
        "Chloride (%)":       df_mock["cl_percent"],
        "Sulphate (%)":       df_mock["sulphate_percent"],
        "Sodium Chloride (%)": df_mock["nacl_percent"],
        "Insoluble Matter (%)": df_mock["insoluble_percent"],
        "Magnesium Chloride (%)": df_mock["mgcl2_percent"],
        "Potassium Chloride (%)": df_mock["kcl_percent"],
        "Calcium Sulphate (%)":   df_mock["caso4_percent"],
        "Magnesium Sulphate (%)": df_mock["mgso4_percent"],
    })

    tmp_dir = Path(tempfile.mkdtemp(prefix="ew_test_"))
    xlsx_path = tmp_dir / "MIX_SALT_TEST.xlsx"
    try:
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            df_xlsx.to_excel(xw, sheet_name="MIXED SALT", index=False)
    except Exception as e:
        print(f"  Could not write mock xlsx: {e}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return False

    try:
        stats = run_pipeline(input_file=xlsx_path, output_dir=OUTPUT_DIR)
    except Exception as e:
        print(f"  run_pipeline failed: {e}")
        traceback.print_exc()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return False
    finally:
        # Best-effort cleanup; ignore Windows handle warnings
        shutil.rmtree(tmp_dir, ignore_errors=True)

    ok = True
    ok &= _check(stats.get("status") == "success",
                  f"pipeline status=success (got {stats.get('status')})")
    ok &= _check(stats.get("mode") == "EARLY_WARNING_ONLY",
                  f"pipeline detected Mix Salt-only mode "
                  f"(got {stats.get('mode')})")
    ok &= _check((INFER_DIR / "early_warning_predictions.csv").exists(),
                  "early_warning_predictions.csv written")
    ok &= _check((INFER_DIR / "early_warning_recommendations.txt").exists(),
                  "early_warning_recommendations.txt written")
    return ok


# ─────────────────────────── Runner ──────────────────────────────────────────
def main() -> int:
    print("INDUSTRIAL EARLY-WARNING — TEST SUITE")
    print(f"Project: {PROJECT_DIR}")

    results = {
        "training_pipeline":   test_training_pipeline(),
        "engine_predict":      test_engine_predict(),
        "live_inference_mock": test_live_inference_with_mock_file(),
    }

    _print_header("SUMMARY")
    n_pass = sum(1 for v in results.values() if v)
    for k, v in results.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"\nTotal: {n_pass}/{len(results)} passed")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
