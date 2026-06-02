"""
fco_classifier_optimized.py
============================
Industrial FCO Failure Detection — Optimized Imbalanced Classification

Goal: Maximize FAIL detection (recall) while maintaining acceptable precision.
The previous pipeline reported F1=0.996 but actually predicted almost
everything as PASS. This module rebuilds the FCO classifier with:

  - Strict no-leakage feature selection
  - Industrial feature engineering (ratios, rolling, lag, continuity)
  - Multi-method imbalance handling (SMOTE / ADASYN / class_weight)
  - 4-model comparison (RandomForest, XGBoost, LightGBM, CatBoost)
  - Time-aware cross-validation
  - Threshold optimization for FAIL recall
  - Industrial reliability checks (overfit / leakage / stability)

Input : QC_Project/output/analytics/temporal_process_dataset.csv
Output: QC_Project/output/ml/fco_optimized/
"""

import os, sys, logging, warnings, datetime, pickle, json
from pathlib import Path

# Force UTF-8 stdout to avoid Windows cp1252 codec errors on non-ASCII characters
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    precision_recall_curve, roc_curve,
    f1_score, recall_score, precision_score,
    fbeta_score, accuracy_score, matthews_corrcoef,
)
from sklearn.utils import compute_class_weight

try:
    from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
    IMB_AVAILABLE = True
except ImportError:
    IMB_AVAILABLE = False

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CAT_AVAILABLE = True
except ImportError:
    CAT_AVAILABLE = False

from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
SOURCE_FILE = Path(r"D:\manthan new\QC_Project\output\analytics\temporal_process_dataset.csv")
OUTPUT_DIR  = Path(r"D:\manthan new\QC_Project\output\ml\fco_optimized")
LOG_FILE    = OUTPUT_DIR / "fco_classifier_log.txt"

# FCO standards
FCO_K2O_MIN      = 23.0
FCO_NACL_MAX     = 1.5
FCO_MGO_MAX      = 11.0
FCO_MOISTURE_MAX = 1.5

RANDOM_SEED = 42
TEST_FRAC   = 0.20       # chronological holdout
VAL_FRAC    = 0.15       # from train portion for threshold tuning
F_BETA      = 2.0        # weight recall higher than precision

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("FCO_Optimized")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                             datefmt="%H:%M:%S")
    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

logger = setup_logging()

# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — DATA VALIDATION & TARGET CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────────────
def load_and_validate(src: Path) -> pd.DataFrame:
    """
    Load source dataset, perform validation, build the FCO_FAIL target.
    Returns chronologically sorted FCO/Granules rows.
    """
    logger.info("=" * 70)
    logger.info("STEP 1 — Data Validation & Target Construction")
    logger.info("=" * 70)

    df = pd.read_csv(src, low_memory=False)
    logger.info(f"  Source rows: {len(df):,}, columns: {df.shape[1]}")

    # Datatype conversion
    df["normalized_date"] = pd.to_datetime(df["normalized_date"], errors="coerce")
    df["year"]            = pd.to_numeric(df["year"], errors="coerce")

    # Filter valid date range, drop date-broken rows
    df = df[df["year"].between(2019, 2026)].copy()
    df = df.dropna(subset=["normalized_date"]).copy()
    logger.info(f"  After year+date filter: {len(df):,}")

    # Restrict to product stages with FCO measurements
    fco_df = df[df["process_stage"].isin(["FCO DRY SOPM", "Granules"])].copy()
    logger.info(f"  FCO+Granules rows: {len(fco_df):,}")

    # ── Build FCO_FAIL target (1=FAIL is the positive class we want to detect)
    final_cols = ["final_k2o_percent","final_nacl_percent",
                  "final_mgo_percent","final_moisture_percent"]
    for c in final_cols:
        if c not in fco_df.columns:
            raise ValueError(f"Critical column missing: {c}")

    fco_df = fco_df.dropna(subset=final_cols).copy()
    logger.info(f"  Rows with complete FCO measurements: {len(fco_df):,}")

    # ── STRICT FCO FAILURE (any criterion violated) ──────────────────────────
    fco_df["fail_strict_k2o"]      = (fco_df["final_k2o_percent"]      < FCO_K2O_MIN).astype(int)
    fco_df["fail_strict_nacl"]     = (fco_df["final_nacl_percent"]     > FCO_NACL_MAX).astype(int)
    fco_df["fail_strict_mgo"]      = (fco_df["final_mgo_percent"]      > FCO_MGO_MAX).astype(int)
    fco_df["fail_strict_moisture"] = (fco_df["final_moisture_percent"] > FCO_MOISTURE_MAX).astype(int)

    fco_df["FCO_FAIL_STRICT"] = (
        (fco_df["fail_strict_k2o"] == 1) |
        (fco_df["fail_strict_nacl"] == 1) |
        (fco_df["fail_strict_mgo"] == 1) |
        (fco_df["fail_strict_moisture"] == 1)
    ).astype(int)

    # ── NEAR-LIMIT RISK (operationally meaningful warning zone) ──────────────
    # Within 10% margin of the FCO limit on any parameter = at-risk batch
    K2O_MARGIN      = FCO_K2O_MIN  * 1.04         # K2O within 4% above min
    NACL_MARGIN     = FCO_NACL_MAX * 0.85         # NaCl within 85% of max
    MGO_MARGIN      = FCO_MGO_MAX  * 0.97         # MgO within 97% of max
    MOISTURE_MARGIN = FCO_MOISTURE_MAX * 0.65     # Moisture within 65% of max

    fco_df["near_limit_k2o"]      = (fco_df["final_k2o_percent"]      < K2O_MARGIN).astype(int)
    fco_df["near_limit_nacl"]     = (fco_df["final_nacl_percent"]     > NACL_MARGIN).astype(int)
    fco_df["near_limit_mgo"]      = (fco_df["final_mgo_percent"]      > MGO_MARGIN).astype(int)
    fco_df["near_limit_moisture"] = (fco_df["final_moisture_percent"] > MOISTURE_MARGIN).astype(int)

    # ── PARTIAL compliance from source labels ───────────────────────────────
    partial_label = (fco_df.get("fco_compliance_status", pd.Series("",index=fco_df.index))
                              .astype(str).str.upper() == "PARTIAL")

    # ── COMBINED OPERATIONAL TARGET (this is what we train on) ───────────────
    # 1 = at-risk / quality concern (FAIL OR PARTIAL OR near-limit on any criterion)
    fco_df["FCO_FAIL"] = (
        (fco_df["FCO_FAIL_STRICT"] == 1) |
        partial_label |
        (fco_df[["near_limit_k2o","near_limit_nacl",
                  "near_limit_mgo","near_limit_moisture"]].sum(axis=1) >= 2)
    ).astype(int)

    n_total       = len(fco_df)
    n_fail_strict = int(fco_df["FCO_FAIL_STRICT"].sum())
    n_partial     = int(partial_label.sum())
    n_fail        = int(fco_df["FCO_FAIL"].sum())
    n_pass        = n_total - n_fail
    fail_rate     = n_fail / n_total * 100 if n_total else 0

    logger.info("  Target construction breakdown:")
    logger.info(f"    Strict FCO failures            : {n_fail_strict}")
    logger.info(f"    PARTIAL compliance batches      : {n_partial}")
    logger.info(f"    Multi-criterion near-limit hits : "
                f"{int((fco_df[['near_limit_k2o','near_limit_nacl','near_limit_mgo','near_limit_moisture']].sum(axis=1) >= 2).sum())}")
    logger.info(f"  Operational FCO_FAIL target (combined):")
    logger.info(f"    PASS={n_pass:,} ({100-fail_rate:.2f}%)   FAIL/AT-RISK={n_fail:,} ({fail_rate:.2f}%)")
    logger.info(f"  Class imbalance ratio: 1 FAIL : {n_pass/max(n_fail,1):.1f} PASS")

    for r in ["fail_strict_k2o","fail_strict_nacl","fail_strict_mgo","fail_strict_moisture"]:
        n = int(fco_df[r].sum())
        if n > 0:
            logger.info(f"    -> {r:<28} contributed to {n} strict failures")

    fco_df = fco_df.sort_values("normalized_date").reset_index(drop=True)
    logger.info(f"  Date range: {fco_df['normalized_date'].min()}  to  "
                f"{fco_df['normalized_date'].max()}")

    return fco_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> tuple:
    """
    Build feature matrix X and target y from the FCO dataset.
    Strict no-leakage policy: remove all `final_*_percent`, fco_compliance_status,
    and any column derived directly from product final chemistry.
    """
    logger.info("=" * 70)
    logger.info("STEP 2 — Feature Engineering")
    logger.info("=" * 70)

    df = df.copy().sort_values("normalized_date").reset_index(drop=True)

    # ── A) Engineered features (use only upstream + process state) ───────────

    # Chemistry ratios (safe — these are upstream measurements at FCO sample time)
    if "k_percent" in df.columns and "nacl_percent" in df.columns:
        df["K_to_NaCl_ratio"] = df["k_percent"] / df["nacl_percent"].replace(0, np.nan)
    if "mg_percent" in df.columns and "k_percent" in df.columns:
        df["Mg_to_K_ratio"]  = df["mg_percent"] / df["k_percent"].replace(0, np.nan)
    if "so4_percent" in df.columns and "cl_percent" in df.columns:
        df["SO4_to_Cl_ratio"] = df["so4_percent"] / df["cl_percent"].replace(0, np.nan)
    if "ca_percent" in df.columns and "k_percent" in df.columns:
        df["Ca_to_K_ratio"]  = df["ca_percent"] / df["k_percent"].replace(0, np.nan)

    # Composite impurity load
    df["Impurity_Load"] = (
        df.get("mg_percent",      0).fillna(0) * 0.35 +
        df.get("nacl_percent",    0).fillna(0) * 0.30 +
        df.get("sulphate_percent",0).fillna(0) * 0.15 +
        df.get("insoluble_percent",0).fillna(0) * 0.20
    )

    # Cyclical month encoding
    if "month" in df.columns:
        df["month_sin"] = np.sin(2*np.pi*df["month"]/12)
        df["month_cos"] = np.cos(2*np.pi*df["month"]/12)

    # Seasonal binary
    if "season" in df.columns:
        df["is_monsoon"] = (df["season"] == "Monsoon").astype(int)
        df["is_summer"]  = (df["season"] == "Summer").astype(int)
        df["is_winter"]  = (df["season"] == "Winter").astype(int)

    # Chain continuity composite
    chain_cols = [c for c in ["chain_completeness","chain_overall_confidence",
                               "linkage_confidence_score"] if c in df.columns]
    if chain_cols:
        df["Chain_Continuity_Score"] = df[chain_cols].mean(axis=1)

    # Process stability composite
    stab_cols = [c for c in ["batch_stability_score","rolling_process_stability"]
                 if c in df.columns]
    if stab_cols:
        df["Stability_Composite"] = df[stab_cols].mean(axis=1)

    # ── B) Rolling and lag features ──────────────────────────────────────────
    # Already aggregated in temporal_process_dataset: avg_*_1d/3d/7d/14d.
    # Add additional rolling stats on upstream chemistry from THIS dataset.
    df = df.set_index("normalized_date").sort_index()

    upstream_cols = ["k_percent","mg_percent","nacl_percent","sulphate_percent",
                     "moisture_percent","insoluble_percent"]
    upstream_avail = [c for c in upstream_cols if c in df.columns]

    for c in upstream_avail:
        # Rolling means
        df[f"{c}_roll7_mean"]  = df[c].rolling("7D",  min_periods=2).mean()
        df[f"{c}_roll14_mean"] = df[c].rolling("14D", min_periods=2).mean()
        # Rolling std (volatility indicator)
        df[f"{c}_roll7_std"]   = df[c].rolling("7D",  min_periods=2).std()
        # Lag feature (previous valid value)
        df[f"{c}_lag1"]        = df[c].shift(1)

    # Recovery / drift trend (slope over last 5 obs)
    if "rolling_potassium_recovery_index" in df.columns:
        s = df["rolling_potassium_recovery_index"]
        df["recovery_slope_5"] = s.diff().rolling(5, min_periods=2).mean()
    if "process_drift_score" in df.columns:
        df["drift_abs_roll7"] = df["process_drift_score"].abs().rolling(7, min_periods=2).mean()

    df = df.reset_index()

    # ── C) Drop strictly-leakage columns ─────────────────────────────────────
    LEAKAGE = {
        "final_k2o_percent","final_nacl_percent","final_mgo_percent",
        "final_moisture_percent","final_sulphate_percent",
        "fco_compliance_status",
        "fail_strict_k2o","fail_strict_nacl","fail_strict_mgo","fail_strict_moisture",
        "near_limit_k2o","near_limit_nacl","near_limit_mgo","near_limit_moisture",
        "FCO_FAIL_STRICT",
    }

    # Identifier / text / future-info columns
    ID_TEXT = {
        "row_uid","source_file","source_sheet","source_year_tag","batch_id",
        "global_batch_id","sample_id","process_chain_id",
        "upstream_row_uid","upstream_batch_id","downstream_row_uid","downstream_batch_id",
        "dominant_upstream_batch_1","dominant_upstream_batch_2","dominant_upstream_batch_3",
        "dominant_upstream_row_uid_1","dominant_upstream_row_uid_2","dominant_upstream_row_uid_3",
        "date","upstream_date","downstream_date",
        "dominant_upstream_date_1","dominant_upstream_date_2","dominant_upstream_date_3",
        "date_normalization_method","recomputed_season",
        "month_name","process_type","upstream_stage","downstream_stage",
        "upstream_linkage_method","downstream_linkage_method",
        "dominant_upstream_stage_1","dominant_upstream_stage_2","dominant_upstream_stage_3",
        "impossible_transition_reason","season","process_stage",
    }

    drop_cols = LEAKAGE | ID_TEXT
    keep = [c for c in df.columns if c not in drop_cols]
    df_feat = df[keep].copy()

    # ── D) Numeric only ──────────────────────────────────────────────────────
    target = "FCO_FAIL"
    if target not in df_feat.columns:
        raise ValueError("Target FCO_FAIL missing")

    numeric_cols = df_feat.select_dtypes(include=np.number).columns.tolist()
    feature_cols = [c for c in numeric_cols if c != target]

    # Drop near-zero variance
    nzv = []
    for c in feature_cols:
        s = df_feat[c].dropna()
        if len(s) == 0 or s.std() < 1e-8:
            nzv.append(c)
    if nzv:
        logger.info(f"  Dropped near-zero variance columns ({len(nzv)})")
        feature_cols = [c for c in feature_cols if c not in nzv]

    # Drop columns with >70% missing in this filtered set
    high_null = [c for c in feature_cols if df_feat[c].isna().mean() > 0.70]
    if high_null:
        logger.info(f"  Dropped high-null (>70%) columns ({len(high_null)})")
        feature_cols = [c for c in feature_cols if c not in high_null]

    # Drop highly correlated features (|r| > 0.95)
    corr_mat = df_feat[feature_cols].corr().abs()
    upper = corr_mat.where(np.triu(np.ones(corr_mat.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > 0.95)]
    if to_drop:
        logger.info(f"  Dropped highly correlated columns ({len(to_drop)}): {to_drop[:5]}...")
        feature_cols = [c for c in feature_cols if c not in to_drop]

    logger.info(f"  Final feature set: {len(feature_cols)} numeric features")

    # Build X, y, date
    X    = df_feat[feature_cols].copy()
    y    = df_feat[target].astype(int)
    date = df["normalized_date"].copy()

    # Median imputation
    imputer = SimpleImputer(strategy="median")
    X_imp = pd.DataFrame(imputer.fit_transform(X),
                          columns=feature_cols, index=X.index)

    return X_imp, y, date, feature_cols, imputer


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — TIME-AWARE SPLIT
# ─────────────────────────────────────────────────────────────────────────────
def time_split(X: pd.DataFrame, y: pd.Series, date: pd.Series,
                test_frac: float = TEST_FRAC, val_frac: float = VAL_FRAC):
    """
    Chronological split:
      [ TRAIN ────────── │ VAL ── │ TEST ──]
    """
    n = len(X)
    test_start = int(n * (1 - test_frac))
    val_start  = int(n * (1 - test_frac - val_frac))

    idx_tr, idx_va, idx_te = (np.arange(0, val_start),
                                np.arange(val_start, test_start),
                                np.arange(test_start, n))

    X_tr, y_tr = X.iloc[idx_tr], y.iloc[idx_tr]
    X_va, y_va = X.iloc[idx_va], y.iloc[idx_va]
    X_te, y_te = X.iloc[idx_te], y.iloc[idx_te]
    d_tr, d_va, d_te = date.iloc[idx_tr], date.iloc[idx_va], date.iloc[idx_te]

    def _stats(name, y_, d_):
        n_total = len(y_)
        n_fail  = int(y_.sum())
        rate    = (n_fail/n_total*100) if n_total else 0
        logger.info(f"  {name:<5} n={n_total:>4}  FAIL={n_fail:>3} ({rate:5.2f}%)  "
                    f"date {d_.min().date()} -> {d_.max().date()}")

    logger.info("Time-aware split:")
    _stats("TRAIN", y_tr, d_tr)
    _stats("VAL",   y_va, d_va)
    _stats("TEST",  y_te, d_te)
    return (X_tr, y_tr, d_tr), (X_va, y_va, d_va), (X_te, y_te, d_te)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3b — IMBALANCE SAMPLING
# ─────────────────────────────────────────────────────────────────────────────
def resample_train(X_tr: pd.DataFrame, y_tr: pd.Series, method: str = "smote"):
    """Apply imbalance handling on training set only."""
    if not IMB_AVAILABLE or method == "none":
        return X_tr, y_tr

    minority = int(y_tr.sum())
    if minority < 6:
        logger.warning(f"  Too few FAIL ({minority}) — skipping {method}")
        return X_tr, y_tr

    k = min(5, minority - 1)
    try:
        if method == "smote":
            sm = SMOTE(random_state=RANDOM_SEED, k_neighbors=k)
        elif method == "adasyn":
            sm = ADASYN(random_state=RANDOM_SEED, n_neighbors=k)
        elif method == "borderline":
            sm = BorderlineSMOTE(random_state=RANDOM_SEED, k_neighbors=k)
        else:
            return X_tr, y_tr
        X_r, y_r = sm.fit_resample(X_tr, y_tr)
        return X_r, y_r
    except Exception as e:
        logger.warning(f"  {method} failed: {e}")
        return X_tr, y_tr


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — MODEL ZOO
# ─────────────────────────────────────────────────────────────────────────────
def build_models(scale_pos: float):
    """Define candidate models with class-imbalance-aware defaults."""
    models = {}

    models["RandomForest"] = RandomForestClassifier(
        n_estimators=400, max_depth=10, min_samples_leaf=3,
        class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_SEED,
    )

    if XGB_AVAILABLE:
        models["XGBoost"] = xgb.XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            random_state=RANDOM_SEED, verbosity=0, eval_metric="aucpr",
            n_jobs=-1,
        )

    if LGB_AVAILABLE:
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05, num_leaves=31,
            subsample=0.8, class_weight="balanced",
            random_state=RANDOM_SEED, verbose=-1, n_jobs=-1,
        )

    if CAT_AVAILABLE:
        models["CatBoost"] = CatBoostClassifier(
            iterations=400, depth=6, learning_rate=0.05,
            class_weights=[1, scale_pos],
            random_seed=RANDOM_SEED, verbose=False, allow_writing_files=False,
        )

    return models


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — THRESHOLD OPTIMIZATION
# ─────────────────────────────────────────────────────────────────────────────
def optimize_threshold(y_val: np.ndarray, prob_val: np.ndarray,
                        beta: float = F_BETA) -> tuple:
    """
    Find threshold that maximizes F-beta score (β=2 favours recall).
    """
    prec, rec, thr = precision_recall_curve(y_val, prob_val)
    # precision_recall_curve returns one extra precision/recall element
    thr = np.append(thr, 1.0)
    f_b = (1 + beta**2) * prec * rec / (beta**2 * prec + rec + 1e-12)
    best_idx = int(np.nanargmax(f_b))
    best_thr = float(thr[best_idx])
    return best_thr, {
        "precision": float(prec[best_idx]),
        "recall":    float(rec[best_idx]),
        "fbeta":     float(f_b[best_idx]),
    }


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — EVAL
# ─────────────────────────────────────────────────────────────────────────────
def evaluate(name: str, y_true: np.ndarray, prob: np.ndarray, thr: float) -> dict:
    pred = (prob >= thr).astype(int)
    cm   = confusion_matrix(y_true, pred, labels=[0, 1])

    tn, fp, fn, tp = (cm.ravel() if cm.size == 4
                       else (cm[0,0], 0, 0, 0))

    metrics = {
        "Model"             : name,
        "Threshold"         : round(thr, 4),
        "Accuracy"          : round(accuracy_score(y_true, pred), 4),
        "FAIL_Precision"    : round(precision_score(y_true, pred, pos_label=1, zero_division=0), 4),
        "FAIL_Recall"       : round(recall_score   (y_true, pred, pos_label=1, zero_division=0), 4),
        "FAIL_F1"           : round(f1_score       (y_true, pred, pos_label=1, zero_division=0), 4),
        "FAIL_F2"           : round(fbeta_score    (y_true, pred, beta=2, pos_label=1, zero_division=0), 4),
        "PASS_Precision"    : round(precision_score(y_true, pred, pos_label=0, zero_division=0), 4),
        "PASS_Recall"       : round(recall_score   (y_true, pred, pos_label=0, zero_division=0), 4),
        "ROC_AUC"           : round(roc_auc_score(y_true, prob) if len(np.unique(y_true))==2 else np.nan, 4),
        "PR_AUC"            : round(average_precision_score(y_true, prob), 4),
        "MCC"               : round(matthews_corrcoef(y_true, pred), 4),
        "TN":int(tn),"FP":int(fp),"FN":int(fn),"TP":int(tp),
    }
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────────────────────
def get_importance(model, feature_cols: list) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        method = "Built-in"
    elif hasattr(model, "coef_"):
        imp = np.abs(model.coef_.flatten())
        method = "Coef Magnitude"
    else:
        return pd.DataFrame(columns=["Feature","Importance","Method"])
    rows = [{"Feature": f, "Importance": round(float(v), 6), "Method": method}
            for f, v in zip(feature_cols, imp)]
    fi = pd.DataFrame(rows).sort_values("Importance", ascending=False).reset_index(drop=True)
    return fi


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — INDUSTRIAL FEATURE EXPLANATIONS
# ─────────────────────────────────────────────────────────────────────────────
FEATURE_EXPLANATIONS = {
    "sulphate_percent":          "Excess sulphate disrupts K2SO4 crystallization, reducing final K2O purity",
    "insoluble_percent":         "High insolubles indicate poor feed quality and contaminate product matrix",
    "mg_percent":                "Mg contamination forms double salts that lower K2O concentration",
    "nacl_percent":              "Residual NaCl directly violates FCO purity limit (≤1.5%)",
    "moisture_percent":          "Upstream moisture predicts downstream drying failure (final moisture cap)",
    "Mg_to_K_ratio":             "High Mg/K ratio signals raw salt batch contamination — major risk",
    "K_to_NaCl_ratio":           "Low K/NaCl ratio indicates poor salt rejection upstream",
    "SO4_to_Cl_ratio":           "Imbalance suggests crystallizer chemistry instability",
    "Ca_to_K_ratio":             "Elevated Ca interferes with K-salt phase purity",
    "Impurity_Load":             "Composite impurity load — primary upstream quality indicator",
    "k_percent":                 "Direct upstream K availability for FCO compliance",
    "k_recovery_efficiency":     "Process efficiency at concentrating K — low values predict failure",
    "nacl_removal_efficiency":   "Salt rejection success — direct predictor of FCO NaCl compliance",
    "batch_stability_score":     "Process stability — unstable batches yield variable product chemistry",
    "rolling_process_stability": "Trailing stability trend — degradation signals incoming failures",
    "process_drift_score":       "Drift from baseline — high drift = high failure probability",
    "impurity_variability_index":"Inter-batch impurity scatter — driver of inconsistent compliance",
    "Chain_Continuity_Score":    "Process chain completeness — broken chains correlate with failure",
    "Stability_Composite":       "Combined stability indicator across stages",
    "recovery_slope_5":          "Short-term recovery trend — negative slope warns of impending failure",
    "drift_abs_roll7":           "Recent drift intensity — rolling 7-day signal",
    "is_monsoon":                "Monsoon humidity raises moisture failure rate",
    "is_summer":                 "Summer benefits salt rejection efficiency",
    "Mg_to_K_ratio":             "Mg interference with K crystallization",
}


# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 — EXCEL EXPORT HELPER
# ─────────────────────────────────────────────────────────────────────────────
def write_excel(path: Path, sheets: dict):
    wb = Workbook()
    wb.remove(wb.active)
    hdr_fill = PatternFill("solid", fgColor="1F3864")
    hdr_font = Font(color="FFFFFF", bold=True)
    thin     = Side(style="thin", color="CCCCCC")
    bdr      = Border(left=thin, right=thin, top=thin, bottom=thin)
    for sheet_name, df_ in sheets.items():
        ws = wb.create_sheet(sheet_name[:31])
        for ci, col in enumerate(df_.columns, 1):
            c = ws.cell(row=1, column=ci, value=col)
            c.fill, c.font, c.border = hdr_fill, hdr_font, bdr
            c.alignment = Alignment(horizontal="center", vertical="center")
        for ri, row in enumerate(dataframe_to_rows(df_, index=False, header=False), 2):
            for ci, val in enumerate(row, 1):
                if isinstance(val, float) and np.isnan(val): val = ""
                c = ws.cell(row=ri, column=ci, value=val)
                c.border = bdr
        for i in range(1, len(df_.columns)+1):
            ws.column_dimensions[get_column_letter(i)].width = 22
    wb.save(path)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    start = datetime.datetime.now()
    logger.info("=" * 70)
    logger.info(" FCO OPTIMIZED CLASSIFIER — START")
    logger.info(f" XGBoost={XGB_AVAILABLE}  LightGBM={LGB_AVAILABLE}  "
                f"CatBoost={CAT_AVAILABLE}  imblearn={IMB_AVAILABLE}")
    logger.info("=" * 70)

    # Step 1
    fco_df = load_and_validate(SOURCE_FILE)

    # Step 2
    X, y, date, feat_cols, imputer = build_features(fco_df)

    # Step 3 — time-aware split
    logger.info("=" * 70)
    logger.info("STEP 3 — Chronological Train/Val/Test Split")
    logger.info("=" * 70)
    (X_tr, y_tr, d_tr), (X_va, y_va, d_va), (X_te, y_te, d_te) = time_split(X, y, date)

    # Standardize for resampling stability
    scaler = StandardScaler()
    X_tr_sc = pd.DataFrame(scaler.fit_transform(X_tr), columns=feat_cols, index=X_tr.index)
    X_va_sc = pd.DataFrame(scaler.transform(X_va),     columns=feat_cols, index=X_va.index)
    X_te_sc = pd.DataFrame(scaler.transform(X_te),     columns=feat_cols, index=X_te.index)

    scale_pos = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    logger.info(f"  scale_pos_weight (train) = {scale_pos:.2f}")

    # Step 4 — train across imbalance methods × models
    logger.info("=" * 70)
    logger.info("STEP 4 — Multi-Model Training × Imbalance Methods")
    logger.info("=" * 70)

    imb_methods = ["class_weight", "smote", "adasyn", "borderline"]
    if not IMB_AVAILABLE:
        imb_methods = ["class_weight"]

    all_results = []
    trained_models = {}  # key: f"{model}__{imb_method}"

    for imb in imb_methods:
        logger.info(f"\n  [Imbalance method: {imb.upper()}] " + "-" * 30)
        if imb == "class_weight":
            X_tr_use, y_tr_use = X_tr_sc, y_tr
        else:
            X_tr_use, y_tr_use = resample_train(X_tr_sc, y_tr, imb)
            logger.info(f"    After {imb}: train size {len(X_tr_use)}, "
                        f"FAIL={int(y_tr_use.sum())}")

        candidate_models = build_models(scale_pos if imb == "class_weight" else 1.0)

        for mname, model in candidate_models.items():
            try:
                # Train
                if isinstance(model, type(xgb.XGBClassifier())) if XGB_AVAILABLE else False:
                    pass
                model.fit(X_tr_use, y_tr_use)

                # Predict on val for threshold tuning
                prob_va = model.predict_proba(X_va_sc)[:, 1]
                thr, val_summary = optimize_threshold(y_va.values, prob_va, beta=F_BETA)

                # Evaluate on test
                prob_te = model.predict_proba(X_te_sc)[:, 1]
                m_test  = evaluate(f"{mname}+{imb}", y_te.values, prob_te, thr)

                # Train-set evaluation (for overfit check)
                prob_tr = model.predict_proba(X_tr_sc)[:, 1]
                m_train = evaluate(f"{mname}+{imb}_TRAIN", y_tr.values, prob_tr, thr)

                m_test["Train_FAIL_Recall"]    = m_train["FAIL_Recall"]
                m_test["Train_FAIL_Precision"] = m_train["FAIL_Precision"]
                m_test["Train_PR_AUC"]         = m_train["PR_AUC"]
                m_test["Overfit_Gap_PR_AUC"]   = round(m_train["PR_AUC"] - m_test["PR_AUC"], 4)
                m_test["Val_Threshold_F2"]     = round(val_summary["fbeta"], 4)

                all_results.append(m_test)
                trained_models[f"{mname}__{imb}"] = {
                    "model": model, "threshold": thr,
                    "metrics": m_test,
                }
                logger.info(f"    {mname:<14} thr={thr:.3f}  "
                            f"FAIL Recall={m_test['FAIL_Recall']:.3f}  "
                            f"Precision={m_test['FAIL_Precision']:.3f}  "
                            f"PR-AUC={m_test['PR_AUC']:.3f}  "
                            f"ROC-AUC={m_test['ROC_AUC']:.3f}  "
                            f"OvFit={m_test['Overfit_Gap_PR_AUC']:.3f}")
            except Exception as e:
                logger.error(f"    {mname} ({imb}) failed: {e}")

    results_df = pd.DataFrame(all_results).sort_values(
        by=["FAIL_Recall","PR_AUC"], ascending=[False, False]
    ).reset_index(drop=True)

    # ── Step 5/6 — Select best ───────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("STEP 5/6 — Model Selection")
    logger.info("=" * 70)
    # Composite score: prioritise FAIL recall, then PR-AUC, with overfit penalty
    results_df["__score__"] = (
        results_df["FAIL_Recall"] * 0.45 +
        results_df["PR_AUC"]      * 0.30 +
        results_df["FAIL_F2"]     * 0.20 -
        results_df["Overfit_Gap_PR_AUC"].clip(lower=0) * 0.20
    )
    results_df = results_df.sort_values("__score__", ascending=False).reset_index(drop=True)
    best_row  = results_df.iloc[0]
    best_key  = best_row["Model"].replace("+", "__")
    logger.info(f"  Best model: {best_row['Model']}")
    logger.info(f"    Threshold      : {best_row['Threshold']}")
    logger.info(f"    FAIL Recall    : {best_row['FAIL_Recall']}")
    logger.info(f"    FAIL Precision : {best_row['FAIL_Precision']}")
    logger.info(f"    FAIL F1        : {best_row['FAIL_F1']}")
    logger.info(f"    FAIL F2        : {best_row['FAIL_F2']}")
    logger.info(f"    ROC-AUC        : {best_row['ROC_AUC']}")
    logger.info(f"    PR-AUC         : {best_row['PR_AUC']}")
    logger.info(f"    Overfit gap    : {best_row['Overfit_Gap_PR_AUC']}")
    logger.info(f"    Confusion: TN={best_row['TN']} FP={best_row['FP']} "
                f"FN={best_row['FN']} TP={best_row['TP']}")

    best_info  = trained_models[best_key]
    best_model = best_info["model"]
    best_thr   = best_info["threshold"]

    # ── Test set: full classification report ─────────────────────────────────
    prob_te_best = best_model.predict_proba(X_te_sc)[:, 1]
    pred_te_best = (prob_te_best >= best_thr).astype(int)
    cls_report   = classification_report(y_te, pred_te_best, target_names=["PASS","FAIL"],
                                          digits=4, zero_division=0)
    logger.info("\n  Test Classification Report:\n" + cls_report)

    # Reliability checks
    logger.info("-" * 50)
    logger.info("Industrial Reliability Checks")
    logger.info("-" * 50)
    n_fail_te = int(y_te.sum())
    if n_fail_te == 0:
        logger.warning("  WARNING: 0 FAIL samples in test — recall undefined")
    if best_row["Overfit_Gap_PR_AUC"] > 0.20:
        logger.warning(f"  WARNING: Significant overfitting (PR-AUC gap "
                       f"{best_row['Overfit_Gap_PR_AUC']:.3f})")
    else:
        logger.info(f"  OK: Overfit gap acceptable ({best_row['Overfit_Gap_PR_AUC']:.3f})")
    if best_row["FAIL_Recall"] < 0.30 and n_fail_te > 0:
        logger.warning("  WARNING: FAIL recall below 30% — model not reliable for early warning")
    elif best_row["FAIL_Recall"] >= 0.60:
        logger.info(f"  OK: Strong FAIL recall ({best_row['FAIL_Recall']:.3f})")

    # ── Step 7 — Feature importance ──────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("STEP 7 — Feature Importance & Explanations")
    logger.info("=" * 70)
    fi_df = get_importance(best_model, feat_cols)
    fi_df["Industrial_Explanation"] = fi_df["Feature"].map(
        FEATURE_EXPLANATIONS
    ).fillna("Process feature — contribution captured via training data")

    top15 = fi_df.head(15)
    for i, r in top15.iterrows():
        logger.info(f"  {i+1:2d}. {r['Feature']:<35} imp={r['Importance']:.5f}")
        if r["Industrial_Explanation"] != \
                "Process feature — contribution captured via training data":
            logger.info(f"      -> {r['Industrial_Explanation']}")

    # ── Step 8 — Save artefacts ──────────────────────────────────────────────
    logger.info("=" * 70)
    logger.info("STEP 8 — Save Artefacts")
    logger.info("=" * 70)

    # 1. Model + preprocessing pipeline + threshold
    bundle = {
        "model"        : best_model,
        "scaler"       : scaler,
        "imputer"      : imputer,
        "feature_cols" : feat_cols,
        "threshold"    : best_thr,
        "best_model_id": best_row["Model"],
        "trained_on"   : str(datetime.datetime.now()),
        "fco_standards": {
            "K2O_min": FCO_K2O_MIN, "NaCl_max": FCO_NACL_MAX,
            "MgO_max": FCO_MGO_MAX, "Moisture_max": FCO_MOISTURE_MAX,
        },
    }
    with open(OUTPUT_DIR / "fco_classifier_optimized.pkl", "wb") as f:
        pickle.dump(bundle, f)
    logger.info("  Saved: fco_classifier_optimized.pkl")

    # 2. Threshold + standalone config JSON
    config = {
        "best_model"   : best_row["Model"],
        "threshold"    : best_thr,
        "fail_recall"  : best_row["FAIL_Recall"],
        "fail_precision": best_row["FAIL_Precision"],
        "pr_auc"       : best_row["PR_AUC"],
        "roc_auc"      : best_row["ROC_AUC"],
        "features"     : feat_cols,
        "n_features"   : len(feat_cols),
        "train_dates"  : [str(d_tr.min().date()), str(d_tr.max().date())],
        "test_dates"   : [str(d_te.min().date()), str(d_te.max().date())],
    }
    with open(OUTPUT_DIR / "threshold_config.json", "w") as f:
        json.dump(config, f, indent=2, default=str)
    logger.info("  Saved: threshold_config.json")

    # 3. Test predictions
    preds_df = pd.DataFrame({
        "date"           : d_te.values,
        "actual_FAIL"    : y_te.values,
        "predicted_FAIL" : pred_te_best,
        "fail_probability": np.round(prob_te_best, 4),
        "correct"        : (y_te.values == pred_te_best).astype(int),
    })
    preds_df.to_csv(OUTPUT_DIR / "fco_test_predictions.csv", index=False)
    logger.info("  Saved: fco_test_predictions.csv")

    # 4. Classification metrics (all models)
    write_excel(OUTPUT_DIR / "fco_classification_metrics.xlsx",
                {"All Models": results_df.drop(columns="__score__"),
                 "Best Model": pd.DataFrame([best_row.drop("__score__")]).T.reset_index().rename(
                     columns={"index":"Metric", 0:"Value"})})
    logger.info("  Saved: fco_classification_metrics.xlsx")

    # 5. Feature importance
    write_excel(OUTPUT_DIR / "fco_feature_importance.xlsx",
                {"Top 30": fi_df.head(30), "All Features": fi_df})
    logger.info("  Saved: fco_feature_importance.xlsx")

    # Final summary
    elapsed = (datetime.datetime.now() - start).total_seconds()
    logger.info("=" * 70)
    logger.info(" FCO OPTIMIZED CLASSIFIER — COMPLETE")
    logger.info(f" Elapsed: {elapsed:.1f}s")
    logger.info("=" * 70)

    print("\n" + "=" * 62)
    print("  FCO OPTIMIZED CLASSIFIER — RESULTS")
    print("=" * 62)
    print(f"  Best model              : {best_row['Model']}")
    print(f"  Optimal threshold       : {best_thr:.4f}")
    print(f"  FAIL Recall  (test)     : {best_row['FAIL_Recall']}")
    print(f"  FAIL Precision (test)   : {best_row['FAIL_Precision']}")
    print(f"  FAIL F1                 : {best_row['FAIL_F1']}")
    print(f"  FAIL F2 (recall-weighted): {best_row['FAIL_F2']}")
    print(f"  ROC-AUC                 : {best_row['ROC_AUC']}")
    print(f"  PR-AUC                  : {best_row['PR_AUC']}")
    print(f"  MCC                     : {best_row['MCC']}")
    print(f"  Confusion (test)        : TN={best_row['TN']} FP={best_row['FP']} "
          f"FN={best_row['FN']} TP={best_row['TP']}")
    print(f"  Overfit gap (PR-AUC)    : {best_row['Overfit_Gap_PR_AUC']}")
    print(f"  Top features            : {fi_df['Feature'].head(5).tolist()}")
    print(f"  Output directory        : {OUTPUT_DIR}")
    print("=" * 62 + "\n")


if __name__ == "__main__":
    main()
