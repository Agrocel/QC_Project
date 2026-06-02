"""
retrain_fco_safe.py
====================
Re-train the FCO classifier WITHOUT target-leakage features and ADD
isotonic probability calibration.

Removed leakage features (FCO-stage product chemistry — same row as target):
    k2o_percent, mgo_percent, k2so4_percent, mgso4_percent,
    caso4_percent, mgcl2_percent, nacl_percent, moisture_percent,
    insoluble_percent, kcl_percent, sulphate_percent, specific_gravity

Kept (upstream/aggregated — NOT same-row product chemistry):
    Rolling/lag features (*_roll7_mean, *_lag1, etc.) of these columns
    are upstream aggregates — they're safe.
    Mix Salt / Mother Liquor / NaCl Stream chemistry aggregates.
    Chain continuity, batch stability, process drift.
    Engineered ratios (Mg_to_K_ratio, K_to_NaCl_ratio) computed from
    same-row chemistry — REMOVED for cleanliness.

Output: QC_Project/output/ml/fco_optimized/fco_classifier_v2.pkl
        (overrides original on next inference run)
"""

import sys, logging, warnings, datetime, pickle
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    precision_recall_curve, fbeta_score,
)

try:
    from catboost import CatBoostClassifier
    CAT_OK = True
except ImportError:
    CAT_OK = False

warnings.filterwarnings("ignore")

# ─── CONFIG ─────────────────────────────────────────────────────────────────
SRC      = Path(r"D:\manthan new\QC_Project\output\analytics\temporal_process_dataset.csv")
OUT_DIR  = Path(r"D:\manthan new\QC_Project\output\ml\fco_optimized")
OUT_PKL  = OUT_DIR / "fco_classifier_v2.pkl"
LOG_FILE = OUT_DIR / "retrain_v2_log.txt"

FCO_K2O_MIN, FCO_NACL_MAX  = 23.0, 1.5
FCO_MGO_MAX, FCO_MOISTURE_MAX = 11.0, 1.5

# Same-row product chemistry — these leak the target (FCO stage)
LEAK_COLS = {
    "k2o_percent", "mgo_percent", "k2so4_percent", "mgso4_percent",
    "caso4_percent", "mgcl2_percent", "nacl_percent", "moisture_percent",
    "insoluble_percent", "kcl_percent", "sulphate_percent",
    "specific_gravity", "k_percent",
    "ml_specific_gravity", "ml_k_percent", "ml_mg_percent", "ml_nacl_percent",
    "nacl_stream_k_percent", "nacl_stream_mg_percent", "nacl_stream_sulphate_percent",
    "bulk_density", "granule_moisture", "physical_stability_index", "granule_quality_flag",
}

# Engineered ratios using same-row chemistry — also leak
LEAK_ENGINEERED = {
    "Mg_to_K_ratio", "K_to_NaCl_ratio", "SO4_to_Cl_ratio", "Ca_to_K_ratio",
    "mg_k_ratio", "so4_cl_ratio", "Impurity_Load", "Impurity_Composite",
    "nacl_removal_efficiency", "k_recovery_efficiency",
    "moisture_rolling_std_5", "moisture_stability_index",
}

# Final target chemistry & status (obvious leakage)
LEAK_FINAL = {
    "final_k2o_percent", "final_nacl_percent", "final_mgo_percent",
    "final_moisture_percent", "final_sulphate_percent",
    "fco_compliance_status",
}

ALL_LEAK = LEAK_COLS | LEAK_ENGINEERED | LEAK_FINAL

# ─── LOGGING ────────────────────────────────────────────────────────────────
def setup_logger():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("retrain_v2")
    log.handlers.clear()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"); fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.addHandler(fh); log.addHandler(ch)
    return log

logger = setup_logger()


# ─── TARGET CONSTRUCTION ────────────────────────────────────────────────────
def build_target(df: pd.DataFrame) -> pd.DataFrame:
    """Recreate the operational FCO_FAIL target (strict + partial + near-limit)."""
    fco = df[df["process_stage"].isin(["FCO DRY SOPM", "Granules"])].copy()
    final_cols = ["final_k2o_percent","final_nacl_percent",
                  "final_mgo_percent","final_moisture_percent"]
    fco = fco.dropna(subset=final_cols)

    strict = (
        (fco["final_k2o_percent"]      < FCO_K2O_MIN) |
        (fco["final_nacl_percent"]     > FCO_NACL_MAX) |
        (fco["final_mgo_percent"]      > FCO_MGO_MAX) |
        (fco["final_moisture_percent"] > FCO_MOISTURE_MAX)
    )

    near_limit = (
        (fco["final_k2o_percent"]      < FCO_K2O_MIN * 1.04).astype(int) +
        (fco["final_nacl_percent"]     > FCO_NACL_MAX * 0.85).astype(int) +
        (fco["final_mgo_percent"]      > FCO_MGO_MAX * 0.97).astype(int) +
        (fco["final_moisture_percent"] > FCO_MOISTURE_MAX * 0.65).astype(int)
    ) >= 2

    partial = (fco.get("fco_compliance_status", pd.Series("", index=fco.index))
                  .astype(str).str.upper() == "PARTIAL")

    fco["FCO_FAIL"] = (strict | partial | near_limit).astype(int)
    return fco


# ─── FEATURE BUILDING (NO LEAKAGE) ──────────────────────────────────────────
ROLL_COLS = ["k_percent","mg_percent","nacl_percent","sulphate_percent",
              "moisture_percent","insoluble_percent"]


def engineer_safe_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build feature set using ONLY:
      - chain continuity, stability, drift indicators
      - temporal aggregates (rolling/lag of upstream chemistry)
      - seasonal encoding
      - upstream-stage chemistry aggregates (avg_mixsalt_*, avg_ml_*, etc.)
    """
    df = df.sort_values("normalized_date").reset_index(drop=True).copy()

    # Cyclical month
    if "month" in df.columns:
        m = pd.to_numeric(df["month"], errors="coerce").fillna(0).astype(int)
        df["month_sin"] = np.sin(2*np.pi*m/12)
        df["month_cos"] = np.cos(2*np.pi*m/12)

    # Season binary
    if "season" in df.columns:
        df["is_monsoon"] = (df["season"] == "Monsoon").astype(int)
        df["is_summer"]  = (df["season"] == "Summer").astype(int)
        df["is_winter"]  = (df["season"] == "Winter").astype(int)

    # Stability composite (chain stability is NOT product chemistry)
    stab_cols = [c for c in ["batch_stability_score","rolling_process_stability"]
                  if c in df.columns]
    if stab_cols:
        df["Stability_Composite"] = df[stab_cols].mean(axis=1)

    # Chain continuity composite
    chain_cols = [c for c in ["chain_completeness","chain_overall_confidence",
                                "linkage_confidence_score"] if c in df.columns]
    if chain_cols:
        df["Chain_Continuity_Score"] = df[chain_cols].mean(axis=1)

    # Rolling / lag of upstream chemistry (computed from prior batches only)
    df = df.set_index("normalized_date").sort_index()
    for c in ROLL_COLS:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            df[f"{c}_roll7_mean"]  = s.rolling("7D",  min_periods=1).mean().shift(1)
            df[f"{c}_roll14_mean"] = s.rolling("14D", min_periods=1).mean().shift(1)
            df[f"{c}_roll7_std"]   = s.rolling("7D",  min_periods=2).std().shift(1)
            df[f"{c}_lag1"]        = s.shift(1)
    df = df.reset_index()

    # Trend features (NOT product chemistry)
    if "rolling_potassium_recovery_index" in df.columns:
        s = pd.to_numeric(df["rolling_potassium_recovery_index"], errors="coerce")
        df["recovery_slope_5"] = s.diff().rolling(5, min_periods=1).mean()
    if "process_drift_score" in df.columns:
        s = pd.to_numeric(df["process_drift_score"], errors="coerce").abs()
        df["drift_abs_roll7"] = s.rolling(7, min_periods=1).mean()

    return df


def select_features(df: pd.DataFrame, target_col: str = "FCO_FAIL"):
    """Return X (features), y (target), feat_cols."""
    drop_ids = {
        "row_uid","source_file","source_sheet","source_year_tag","batch_id",
        "global_batch_id","sample_id","process_chain_id","upstream_row_uid",
        "upstream_batch_id","downstream_row_uid","downstream_batch_id",
        "dominant_upstream_batch_1","dominant_upstream_batch_2","dominant_upstream_batch_3",
        "dominant_upstream_row_uid_1","dominant_upstream_row_uid_2","dominant_upstream_row_uid_3",
        "date","upstream_date","downstream_date",
        "dominant_upstream_date_1","dominant_upstream_date_2","dominant_upstream_date_3",
        "date_normalization_method","recomputed_season","month_name","process_type",
        "upstream_stage","downstream_stage","upstream_linkage_method","downstream_linkage_method",
        "dominant_upstream_stage_1","dominant_upstream_stage_2","dominant_upstream_stage_3",
        "impossible_transition_reason","season","process_stage","normalized_date",
        "season_mean_rolling_potassium_recovery_index",
        "season_mean_rolling_potassium_recovery_k_equivalent_pct",
        "season_mean_rolling_potassium_recovery_index_cleaned",
        "season_mean_rolling_nacl_removal","season_mean_process_influence_confidence_score",
    }
    drop_all = ALL_LEAK | drop_ids | {target_col}

    feat_cols = []
    for c in df.columns:
        if c in drop_all:
            continue
        if df[c].dtype == object:
            continue
        if df[c].isna().mean() > 0.70:
            continue
        if df[c].dropna().std() < 1e-8:
            continue
        feat_cols.append(c)

    # Drop highly correlated columns
    if len(feat_cols) > 5:
        corr = df[feat_cols].corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        to_drop = [c for c in upper.columns if any(upper[c] > 0.95)]
        feat_cols = [c for c in feat_cols if c not in to_drop]

    X = df[feat_cols].copy()
    y = df[target_col].astype(int)
    return X, y, feat_cols


# ─── MAIN ───────────────────────────────────────────────────────────────────
def main():
    start = datetime.datetime.now()
    logger.info("=" * 70)
    logger.info("FCO CLASSIFIER v2 — Leakage-Safe Retrain + Calibration")
    logger.info("=" * 70)

    if not CAT_OK:
        logger.error("CatBoost not available — aborting")
        return

    logger.info(f"Loading source: {SRC}")
    df = pd.read_csv(SRC, low_memory=False)
    df["normalized_date"] = pd.to_datetime(df["normalized_date"], errors="coerce")
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df[df["year"].between(2019, 2026) & df["normalized_date"].notna()].copy()
    logger.info(f"Filtered rows: {len(df):,}")

    fco_df = build_target(df)
    fco_df = fco_df.sort_values("normalized_date").reset_index(drop=True)
    logger.info(f"FCO labeled rows: {len(fco_df):,}, "
                f"FAIL rate: {fco_df['FCO_FAIL'].mean()*100:.2f}%")

    fco_eng = engineer_safe_features(fco_df)
    X, y, feat_cols = select_features(fco_eng)
    logger.info(f"Safe feature set: {len(feat_cols)} features (NO product chemistry)")
    logger.info("Removed leakage columns:")
    for c in sorted(ALL_LEAK):
        logger.info(f"  - {c}")

    # ── Time-aware split: 65% train, 15% val (for calibration + threshold), 20% test ─
    n = len(X)
    i1 = int(n * 0.65)
    i2 = int(n * 0.80)

    X_tr, y_tr = X.iloc[:i1], y.iloc[:i1]
    X_va, y_va = X.iloc[i1:i2], y.iloc[i1:i2]
    X_te, y_te = X.iloc[i2:], y.iloc[i2:]

    logger.info(f"Train: {len(X_tr)} (FAIL={int(y_tr.sum())})")
    logger.info(f"Val  : {len(X_va)} (FAIL={int(y_va.sum())})")
    logger.info(f"Test : {len(X_te)} (FAIL={int(y_te.sum())})")

    imp = SimpleImputer(strategy="median")
    X_tr_i = pd.DataFrame(imp.fit_transform(X_tr), columns=feat_cols)
    X_va_i = pd.DataFrame(imp.transform(X_va),     columns=feat_cols)
    X_te_i = pd.DataFrame(imp.transform(X_te),     columns=feat_cols)

    scaler = StandardScaler()
    X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr_i), columns=feat_cols)
    X_va_s = pd.DataFrame(scaler.transform(X_va_i),     columns=feat_cols)
    X_te_s = pd.DataFrame(scaler.transform(X_te_i),     columns=feat_cols)

    scale_pos = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    logger.info(f"scale_pos_weight = {scale_pos:.2f}")

    # ── Train CatBoost ───────────────────────────────────────────────────────
    logger.info("Training CatBoost (leakage-safe)...")
    model = CatBoostClassifier(
        iterations=500, depth=6, learning_rate=0.05,
        class_weights=[1, scale_pos],
        random_seed=42, verbose=False, allow_writing_files=False,
        early_stopping_rounds=40,
    )
    model.fit(X_tr_s, y_tr, eval_set=(X_va_s, y_va), use_best_model=True)

    # ── Raw probabilities on val + test ──────────────────────────────────────
    prob_va_raw = model.predict_proba(X_va_s)[:, 1]
    prob_te_raw = model.predict_proba(X_te_s)[:, 1]

    # ── Platt (sigmoid) calibration on val set ──────────────────────────────
    # Sigmoid calibration produces smooth probabilities that don't saturate
    # at the extremes (1.0) the way isotonic regression does on small val
    # sets. This is the industrial-realism choice: no batch is ever 100%
    # certain to fail.
    logger.info("Fitting Platt (sigmoid) calibrator on validation set...")
    if y_va.sum() >= 5:
        calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
        # Fit on raw probabilities reshaped as feature column
        calibrator.fit(prob_va_raw.reshape(-1, 1), y_va.values)
        prob_va_cal = calibrator.predict_proba(prob_va_raw.reshape(-1, 1))[:, 1]
        prob_te_cal = calibrator.predict_proba(prob_te_raw.reshape(-1, 1))[:, 1]
        logger.info(
            f"  Calibrator fitted (slope={calibrator.coef_[0,0]:.3f}, "
            f"intercept={calibrator.intercept_[0]:.3f})"
        )
    else:
        calibrator = None
        prob_va_cal = prob_va_raw
        prob_te_cal = prob_te_raw
        logger.warning("  Too few val FAIL samples — skipping calibration")

    # Industrial humility cap: max displayed probability = 0.97
    # No QC model is ever 100% certain in production. This prevents
    # operators from seeing fake-looking "100.0%" alerts.
    PROB_CAP = 0.97
    prob_va_cal = np.clip(prob_va_cal, 0.0, PROB_CAP)
    prob_te_cal = np.clip(prob_te_cal, 0.0, PROB_CAP)
    logger.info(f"  Applied confidence cap: max probability = {PROB_CAP}")

    # ── Threshold tuning on val (F-beta=2, prioritize recall) ────────────────
    prec, rec, thr = precision_recall_curve(y_va, prob_va_cal)
    thr = np.append(thr, 1.0)
    f2 = (1 + 4) * prec * rec / (4 * prec + rec + 1e-12)
    best_idx = int(np.nanargmax(f2))
    best_thr = float(thr[best_idx])
    logger.info(f"Optimal threshold (F2): {best_thr:.4f}")

    # ── Evaluation on test ───────────────────────────────────────────────────
    pred_te = (prob_te_cal >= best_thr).astype(int)
    cm = confusion_matrix(y_te, pred_te, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0,0],0,0,0)

    metrics = {
        "FAIL_Precision": round(precision_score(y_te, pred_te, pos_label=1, zero_division=0), 4),
        "FAIL_Recall":    round(recall_score   (y_te, pred_te, pos_label=1, zero_division=0), 4),
        "FAIL_F1":        round(f1_score       (y_te, pred_te, pos_label=1, zero_division=0), 4),
        "FAIL_F2":        round(fbeta_score    (y_te, pred_te, beta=2, pos_label=1, zero_division=0), 4),
        "ROC_AUC":        round(roc_auc_score(y_te, prob_te_cal), 4) if len(np.unique(y_te))==2 else None,
        "PR_AUC":         round(average_precision_score(y_te, prob_te_cal), 4),
        "MCC":            round(matthews_corrcoef(y_te, pred_te), 4),
        "Confusion":      {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }
    logger.info("TEST PERFORMANCE (leakage-safe + calibrated):")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v}")

    # Probability distribution sanity check
    logger.info(f"Prob range (calibrated): "
                f"min={prob_te_cal.min():.4f}, max={prob_te_cal.max():.4f}, "
                f"mean={prob_te_cal.mean():.4f}")
    logger.info(f"  {(prob_te_cal > 0.95).sum()} predictions above 0.95 "
                f"(vs {(prob_te_raw > 0.95).sum()} raw)")

    # ── Save bundle ──────────────────────────────────────────────────────────
    bundle = {
        "model":          model,
        "scaler":         scaler,
        "imputer":        imp,
        "calibrator":     calibrator,
        "calibration_method": "platt_sigmoid",
        "probability_cap":    PROB_CAP,
        "feature_cols":   feat_cols,
        "threshold":      best_thr,
        "best_model_id":  "CatBoost_v2_safe_platt_capped",
        "trained_on":     str(datetime.datetime.now()),
        "fco_standards":  {"K2O_min": FCO_K2O_MIN, "NaCl_max": FCO_NACL_MAX,
                            "MgO_max": FCO_MGO_MAX, "Moisture_max": FCO_MOISTURE_MAX},
        "test_metrics":   metrics,
        "leakage_removed": sorted(ALL_LEAK),
    }
    with open(OUT_PKL, "wb") as f:
        pickle.dump(bundle, f)
    logger.info(f"Saved v2 bundle: {OUT_PKL}")

    elapsed = (datetime.datetime.now() - start).total_seconds()
    logger.info(f"Total time: {elapsed:.1f}s")

    print("\n" + "=" * 62)
    print("  LEAKAGE-SAFE FCO MODEL — RETRAIN COMPLETE")
    print("=" * 62)
    print(f"  Features          : {len(feat_cols)} (leakage-safe)")
    print(f"  Threshold         : {best_thr:.4f}")
    print(f"  FAIL Recall (test): {metrics['FAIL_Recall']}")
    print(f"  FAIL Precision    : {metrics['FAIL_Precision']}")
    print(f"  PR-AUC            : {metrics['PR_AUC']}")
    print(f"  ROC-AUC           : {metrics['ROC_AUC']}")
    print(f"  Confusion         : {metrics['Confusion']}")
    print(f"  Max calibrated prob: {prob_te_cal.max():.3f} "
          f"(was {prob_te_raw.max():.3f} raw)")
    print(f"  Output            : {OUT_PKL.name}")
    print("=" * 62 + "\n")


if __name__ == "__main__":
    main()
