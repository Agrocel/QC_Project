"""
train_early_warning.py
======================
Industrial AI — Live Early-Warning Prediction Platform
(Agrocel Mix Salt → SOP/FCO process)

Trains TWO leakage-safe models from UPSTREAM Mix Salt chemistry only:
    * Model A  CatBoostClassifier  →  FCO failure risk  (0 = PASS, 1 = AT_RISK)
                                       tuned for F2 (recall priority)
    * Model B  CatBoostRegressor   →  Expected Recovery Index
                                       (rolling_potassium_recovery_index)

Strict design constraints
-------------------------
1.  ONLY Mix Salt stage QC data is used as features.
    No downstream chemistry (Mother Liquor, NaCl, Dry SOPM, FCO, Granules)
    and no recovery measurement appear as a feature -- prevents target leakage.
2.  FCO targets are aligned to their dominant upstream Mix Salt batch using
    the `dominant_upstream_row_uid_1` link.
3.  Chronological split: train 2019-2023, validation 2024, test 2025-2026.

Outputs (under QC_Project/output/ml/early_warning/)
---------------------------------------------------
    early_warning_model.pkl           (Classifier bundle + SHAP explainer)
    recovery_prediction_model.pkl     (Regressor bundle)
    early_warning_predictions.csv
    recovery_forecasts.csv
    upstream_feature_importance.xlsx
    upstream_model_metrics.xlsx
    operational_recommendations.txt
    early_warning_dashboard_dataset.csv
    early_warning_training_log.txt
"""

from __future__ import annotations

import sys
import json
import pickle
import logging
import datetime
import warnings
from pathlib import Path
from typing import Optional

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    precision_recall_curve,
    mean_absolute_error, mean_squared_error, r2_score,
)

from catboost import CatBoostClassifier, CatBoostRegressor

try:
    import shap
    SHAP_OK = True
except Exception:
    SHAP_OK = False

warnings.filterwarnings("ignore")


# ───────────────────────── CONFIG ────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent
SRC_CSV     = PROJECT_DIR / "output" / "analytics" / "temporal_process_dataset.csv"
OUT_DIR     = PROJECT_DIR / "output" / "ml" / "early_warning"
LOG_FILE    = OUT_DIR / "early_warning_training_log.txt"

CLF_PKL     = OUT_DIR / "early_warning_model.pkl"
REG_PKL     = OUT_DIR / "recovery_prediction_model.pkl"
PRED_CSV    = OUT_DIR / "early_warning_predictions.csv"
REC_CSV     = OUT_DIR / "recovery_forecasts.csv"
IMP_XLSX    = OUT_DIR / "upstream_feature_importance.xlsx"
MET_XLSX    = OUT_DIR / "upstream_model_metrics.xlsx"
REC_TXT     = OUT_DIR / "operational_recommendations.txt"
DASH_CSV    = OUT_DIR / "early_warning_dashboard_dataset.csv"

# FCO industrial pass/fail thresholds (same as retrain_fco_safe.py)
FCO_K2O_MIN        = 23.0
FCO_NACL_MAX       = 1.5
FCO_MGO_MAX        = 11.0
FCO_MOISTURE_MAX   = 1.5

# Upstream Mix Salt chemistry features (canonical column names in
# temporal_process_dataset). NOTE: `moisture_percent` is intentionally
# kept even though typically empty at Mix Salt stage -- the spec requires it.
MIX_SALT_CHEM_COLS = [
    "mg_percent",
    "nacl_percent",
    "moisture_percent",
    "insoluble_percent",
    "sulphate_percent",
    "k_percent",
    "ca_percent",
    "mgcl2_percent",
    "kcl_percent",
    "cl_percent",
    "so4_percent",
    "caso4_percent",
    "mgso4_percent",
    "k2so4_percent",
]

# Rolling/lag are computed on these (subset that is reliably populated).
ROLL_COLS = [
    "mg_percent", "nacl_percent", "insoluble_percent",
    "sulphate_percent", "k_percent", "ca_percent",
    "mgcl2_percent", "kcl_percent",
]


# ───────────────────────── LOGGING ───────────────────────────────────────────
def setup_logger() -> logging.Logger:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("early_warning_trainer")
    log.handlers.clear()
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8"); fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout); ch.setFormatter(fmt)
    log.addHandler(fh); log.addHandler(ch)
    return log


logger = setup_logger()


# ───────────────────── DOMAIN HELPERS ────────────────────────────────────────
def _season_for_month(m: int) -> str:
    """Indian-process seasonal map: Summer / Monsoon / Winter."""
    if m in (3, 4, 5):
        return "Summer"
    if m in (6, 7, 8, 9, 10):
        return "Monsoon"
    return "Winter"


def _safe_div(a, b):
    return a / b.replace(0, np.nan)


# ───────────────────── DATA PREPARATION ──────────────────────────────────────
def load_temporal_dataset(path: Path) -> pd.DataFrame:
    logger.info(f"Loading temporal dataset: {path}")
    df = pd.read_csv(path, low_memory=False)
    df["normalized_date"] = pd.to_datetime(df["normalized_date"], errors="coerce")
    df["year"]  = pd.to_numeric(df["year"],  errors="coerce")
    df["month"] = pd.to_numeric(df["month"], errors="coerce")
    logger.info(f"  Total rows: {len(df):,}  (process_stage distribution: "
                f"{df['process_stage'].value_counts().to_dict()})")
    return df


def build_fco_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the FCO_FAIL outcome label using the four final product specs
    and the partial-compliance flag (mirrors `retrain_fco_safe.py`).
    """
    fco = df[df["process_stage"].isin(["FCO DRY SOPM", "Granules"])].copy()
    needed = ["final_k2o_percent", "final_nacl_percent",
              "final_mgo_percent", "final_moisture_percent"]
    fco = fco.dropna(subset=needed)
    if fco.empty:
        raise RuntimeError("No FCO/Granules rows with complete final-product chemistry.")

    strict = (
        (fco["final_k2o_percent"]      < FCO_K2O_MIN) |
        (fco["final_nacl_percent"]     > FCO_NACL_MAX) |
        (fco["final_mgo_percent"]      > FCO_MGO_MAX) |
        (fco["final_moisture_percent"] > FCO_MOISTURE_MAX)
    )
    near = (
        (fco["final_k2o_percent"]      < FCO_K2O_MIN * 1.04).astype(int) +
        (fco["final_nacl_percent"]     > FCO_NACL_MAX * 0.85).astype(int) +
        (fco["final_mgo_percent"]      > FCO_MGO_MAX  * 0.97).astype(int) +
        (fco["final_moisture_percent"] > FCO_MOISTURE_MAX * 0.65).astype(int)
    ) >= 2
    partial = (
        fco.get("fco_compliance_status", pd.Series("", index=fco.index))
           .astype(str).str.upper() == "PARTIAL"
    )
    fco["FCO_FAIL"] = (strict | partial | near).astype(int)
    logger.info(f"  FCO labeled rows: {len(fco):,}  FAIL rate: "
                f"{fco['FCO_FAIL'].mean()*100:.2f}%")
    return fco


def link_fco_to_upstream(df_full: pd.DataFrame,
                         fco_df: pd.DataFrame) -> pd.DataFrame:
    """
    For every FCO/Granules row, attach the chemistry of the dominant upstream
    Mix Salt batch.

    Two-step linking strategy:
        1. Primary  - use `dominant_upstream_row_uid_1`  (highest confidence)
        2. Fallback - date-based asof join: nearest Mix Salt batch on or
                      before the FCO/Granules normalized_date

    The fallback is required for years where the temporal-attribution pipeline
    did not run (e.g. 2025-2026 Granules) but Mix Salt data is still present.
    """
    mix = df_full[df_full["process_stage"] == "Mix Salt"].copy()
    chem_present = [c for c in MIX_SALT_CHEM_COLS if c in mix.columns]

    # ── Step 1: primary join via dominant_upstream_row_uid_1 ─────────────
    mix_by_uid = mix.set_index("row_uid")[chem_present].copy()
    # Context columns kept for traceability
    for c in ("batch_id", "normalized_date", "year", "month"):
        if c in mix.columns:
            mix_by_uid[f"upstream_{c}"] = mix.set_index("row_uid")[c]

    fco_df = fco_df.copy().reset_index(drop=True)
    primary = fco_df.merge(
        mix_by_uid,
        left_on="dominant_upstream_row_uid_1",
        right_index=True,
        how="left",
        suffixes=("", "_mix"),
    )
    for c in chem_present:
        mix_col = f"{c}_mix"
        if mix_col in primary.columns:
            primary[c] = primary[mix_col].combine_first(primary[c])
            primary = primary.drop(columns=[mix_col])

    # ── Step 2: date-based asof fallback for rows missing upstream chem ──
    has_chem = primary[chem_present].notna().any(axis=1)
    missing_mask = ~has_chem
    if missing_mask.any():
        logger.info(f"  Primary link covered {(~missing_mask).sum()} rows; "
                    f"attempting asof fallback for {missing_mask.sum()} rows")

        mix_dated = mix.dropna(subset=["normalized_date"]).copy()
        mix_dated["normalized_date"] = pd.to_datetime(
            mix_dated["normalized_date"], errors="coerce")
        keep_cols = ["normalized_date"] + chem_present + ["row_uid", "batch_id"]
        keep_cols = [c for c in keep_cols if c in mix_dated.columns]
        mix_dated = mix_dated[keep_cols].sort_values("normalized_date")
        mix_dated = mix_dated.rename(columns={"row_uid": "upstream_row_uid_asof",
                                                "batch_id": "upstream_batch_id_asof"})

        miss = primary[missing_mask].copy()
        miss["normalized_date"] = pd.to_datetime(miss["normalized_date"],
                                                  errors="coerce")
        miss = miss.dropna(subset=["normalized_date"]).sort_values("normalized_date")
        if len(miss) > 0 and len(mix_dated) > 0:
            asof = pd.merge_asof(
                miss[["normalized_date"]].reset_index(),
                mix_dated,
                on="normalized_date",
                direction="backward",
                tolerance=pd.Timedelta(days=14),
            ).set_index("index")
            for c in chem_present:
                if c in asof.columns:
                    primary.loc[asof.index, c] = asof[c].values
            if "upstream_batch_id_asof" in asof.columns:
                primary.loc[asof.index, "upstream_batch_id"] = (
                    asof["upstream_batch_id_asof"].values
                )
            if "upstream_normalized_date" in primary.columns:
                primary.loc[asof.index, "upstream_normalized_date"] = (
                    asof["normalized_date"].values
                )
            else:
                primary["upstream_normalized_date"] = pd.NaT
                primary.loc[asof.index, "upstream_normalized_date"] = (
                    asof["normalized_date"].values
                )

    final_has = primary[chem_present].notna().any(axis=1).sum()
    logger.info(f"  FCO ↔ Mix Salt aligned rows: {len(primary):,} "
                f"({final_has} with chemistry present)")
    return primary


# ───────────────────── FEATURE ENGINEERING ───────────────────────────────────
def engineer_upstream_features(df: pd.DataFrame,
                                roll_window: int = 5) -> pd.DataFrame:
    """
    Build the upstream-only feature matrix.

    Adds:
        * Ratios   : Mg_to_K, K_to_NaCl, SO4_to_Cl, Ca_to_K
        * Temporal : month, year, season (Summer/Monsoon/Winter), month_sin/cos
        * Rolling  : prev-5-batch means, prev-5-batch stds, diffs, instability_idx
    """
    df = df.sort_values("normalized_date").reset_index(drop=True).copy()

    # ── Ratios (Mix-Salt-only) ───────────────────────────────────────────
    if {"mg_percent", "k_percent"} <= set(df.columns):
        df["Mg_to_K"]  = _safe_div(df["mg_percent"],  df["k_percent"])
    if {"k_percent", "nacl_percent"} <= set(df.columns):
        df["K_to_NaCl"] = _safe_div(df["k_percent"],   df["nacl_percent"])
    if {"so4_percent", "cl_percent"} <= set(df.columns):
        df["SO4_to_Cl"] = _safe_div(df["so4_percent"], df["cl_percent"])
    if {"ca_percent", "k_percent"} <= set(df.columns):
        df["Ca_to_K"]   = _safe_div(df["ca_percent"],  df["k_percent"])

    # ── Temporal encodings ───────────────────────────────────────────────
    if "normalized_date" in df.columns:
        df["year"]  = df["normalized_date"].dt.year
        df["month"] = df["normalized_date"].dt.month
        df["season"] = df["month"].apply(
            lambda m: _season_for_month(int(m)) if pd.notna(m) else "Winter"
        )
    m = pd.to_numeric(df["month"], errors="coerce").fillna(0).astype(int)
    df["month_sin"] = np.sin(2 * np.pi * m / 12)
    df["month_cos"] = np.cos(2 * np.pi * m / 12)
    df["is_monsoon"] = (df["season"] == "Monsoon").astype(int)
    df["is_summer"]  = (df["season"] == "Summer").astype(int)
    df["is_winter"]  = (df["season"] == "Winter").astype(int)

    # ── Rolling: prior-5-batch means, stds, diffs ────────────────────────
    for c in ROLL_COLS:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce")
            df[f"{c}_roll5_mean"] = s.shift(1).rolling(roll_window, min_periods=1).mean()
            df[f"{c}_roll5_std"]  = s.shift(1).rolling(roll_window, min_periods=2).std()
            df[f"{c}_prev_diff"]  = s.diff(1)

    # ── Composite instability index ──────────────────────────────────────
    std_cols = [f"{c}_roll5_std" for c in ROLL_COLS if f"{c}_roll5_std" in df.columns]
    if std_cols:
        df["instability_index"] = df[std_cols].mean(axis=1)
    else:
        df["instability_index"] = 0.0

    return df


# Final feature-column list (built dynamically — only keep upstream-derived)
def select_features(df: pd.DataFrame) -> list[str]:
    """Return the columns that are safe to use as model inputs."""
    base = []
    base += [c for c in MIX_SALT_CHEM_COLS if c in df.columns]
    base += [c for c in
             ["Mg_to_K", "K_to_NaCl", "SO4_to_Cl", "Ca_to_K"]
             if c in df.columns]
    base += [c for c in
             ["month", "year", "month_sin", "month_cos",
              "is_monsoon", "is_summer", "is_winter"]
             if c in df.columns]
    for c in ROLL_COLS:
        for suf in ("_roll5_mean", "_roll5_std", "_prev_diff"):
            col = f"{c}{suf}"
            if col in df.columns:
                base.append(col)
    if "instability_index" in df.columns:
        base.append("instability_index")
    # Deduplicate while preserving order
    seen, ordered = set(), []
    for c in base:
        if c not in seen:
            ordered.append(c); seen.add(c)
    return ordered


# ───────────────────── SPLITTING (CHRONOLOGICAL) ─────────────────────────────
def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train: 2019-2023 · Val: 2024 · Test: 2025-2026."""
    df = df.sort_values("normalized_date").reset_index(drop=True)
    y = df["normalized_date"].dt.year

    train = df[y.between(2019, 2023)].copy()
    val   = df[y == 2024].copy()
    test  = df[y.between(2025, 2026)].copy()
    return train, val, test


# ───────────────────── CLASSIFIER (Model A) ──────────────────────────────────
def train_classifier(train, val, test, feat_cols):
    logger.info("\n──────────── MODEL A — CatBoostClassifier (Risk) ────────────")

    X_tr, y_tr = train[feat_cols], train["FCO_FAIL"].astype(int)
    X_va, y_va = val[feat_cols],   val["FCO_FAIL"].astype(int)
    X_te, y_te = test[feat_cols],  test["FCO_FAIL"].astype(int)

    logger.info(f"  Train: {len(X_tr)}  (FAIL={int(y_tr.sum())} | "
                f"rate={y_tr.mean()*100:.2f}%)")
    logger.info(f"  Val  : {len(X_va)}  (FAIL={int(y_va.sum())} | "
                f"rate={y_va.mean()*100:.2f}%)")
    logger.info(f"  Test : {len(X_te)}  (FAIL={int(y_te.sum())} | "
                f"rate={y_te.mean()*100:.2f}%)")

    imp = SimpleImputer(strategy="median")
    X_tr_i = pd.DataFrame(imp.fit_transform(X_tr), columns=feat_cols, index=X_tr.index)
    X_va_i = pd.DataFrame(imp.transform(X_va),     columns=feat_cols, index=X_va.index)
    X_te_i = pd.DataFrame(imp.transform(X_te),     columns=feat_cols, index=X_te.index)

    scale_pos = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
    logger.info(f"  scale_pos_weight (class balance): {scale_pos:.2f}")

    model = CatBoostClassifier(
        iterations=600,
        depth=6,
        learning_rate=0.05,
        class_weights=[1.0, float(scale_pos)],
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        early_stopping_rounds=50,
        loss_function="Logloss",
        eval_metric="F1",
    )
    if len(X_va_i) > 0 and y_va.nunique() > 1:
        model.fit(X_tr_i, y_tr, eval_set=(X_va_i, y_va), use_best_model=True)
    else:
        model.fit(X_tr_i, y_tr)

    # ── Threshold tuning ─────────────────────────────────────────────────
    # The 2024 validation set has very few positives (the FCO fail-rate that
    # year is below 4%), so F2-max on val alone collapses to a degenerate
    # threshold. We combine train+val to build a stable PR curve, apply a
    # precision floor (>= 0.30) and then pick the F2-max within that band.
    prob_tr = model.predict_proba(X_tr_i)[:, 1]
    prob_va = (model.predict_proba(X_va_i)[:, 1]
                if len(X_va_i) > 0 else np.array([]))
    y_combo  = np.concatenate([y_tr.values, y_va.values]) if len(X_va_i) \
                else y_tr.values
    p_combo  = np.concatenate([prob_tr, prob_va]) if len(X_va_i) else prob_tr

    if len(p_combo) > 0 and len(np.unique(y_combo)) > 1:
        prec, rec, thr = precision_recall_curve(y_combo, p_combo)
        thr = np.append(thr, 1.0)
        f2 = (1 + 4) * prec * rec / (4 * prec + rec + 1e-12)
        precision_floor = 0.30
        eligible = (prec >= precision_floor) & (rec >= 0.4)
        if eligible.any():
            f2_e = np.where(eligible, f2, -np.inf)
            best = int(np.nanargmax(f2_e))
            tuning_basis = f"train+val with floor P>={precision_floor}, R>=0.40"
        else:
            # Looser fallback: relax recall and use precision floor only
            eligible2 = (prec >= precision_floor)
            if eligible2.any():
                f2_e = np.where(eligible2, f2, -np.inf)
                best = int(np.nanargmax(f2_e))
                tuning_basis = f"train+val with floor P>={precision_floor}"
            else:
                best = int(np.nanargmax(f2))
                tuning_basis = "train+val (no floor satisfied)"
        best_thr = float(np.clip(thr[best], 0.05, 0.95))
        logger.info(f"  Threshold ({tuning_basis}): {best_thr:.4f}  "
                    f"(F2={f2[best]:.4f}, P={prec[best]:.3f}, R={rec[best]:.3f})")
    else:
        best_thr = 0.5
        logger.warning("  Insufficient labels — falling back to threshold=0.50")

    # ── TEST metrics ──────────────────────────────────────────────────────
    test_metrics = {}
    if len(X_te_i) > 0:
        prob_te = model.predict_proba(X_te_i)[:, 1]
        pred_te = (prob_te >= best_thr).astype(int)
        if y_te.nunique() > 1:
            cm = confusion_matrix(y_te, pred_te, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            test_metrics = {
                "precision": round(precision_score(y_te, pred_te, zero_division=0), 4),
                "recall":    round(recall_score   (y_te, pred_te, zero_division=0), 4),
                "f1":        round(f1_score       (y_te, pred_te, zero_division=0), 4),
                "f2":        round(fbeta_score    (y_te, pred_te, beta=2, zero_division=0), 4),
                "roc_auc":   round(roc_auc_score(y_te, prob_te), 4),
                "pr_auc":    round(average_precision_score(y_te, prob_te), 4),
                "mcc":       round(matthews_corrcoef(y_te, pred_te), 4),
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            }
            logger.info(f"  TEST F2={test_metrics['f2']}  "
                        f"P={test_metrics['precision']}  "
                        f"R={test_metrics['recall']}  "
                        f"PR-AUC={test_metrics['pr_auc']}")
        else:
            logger.warning("  TEST set has only one class — metrics skipped")

    # ── SHAP explainer (TreeExplainer over CatBoost) ──────────────────────
    explainer = None
    if SHAP_OK:
        try:
            explainer = shap.TreeExplainer(model)
            logger.info("  SHAP TreeExplainer fitted (Model A)")
        except Exception as e:
            logger.warning(f"  SHAP explainer failed: {e}")
            explainer = None

    return {
        "model":       model,
        "imputer":     imp,
        "explainer":   explainer,
        "feature_cols": feat_cols,
        "threshold":   best_thr,
        "test_metrics": test_metrics,
        "scale_pos_weight": float(scale_pos),
    }


# ───────────────────── REGRESSOR (Model B) ───────────────────────────────────
def train_regressor(train, val, test, feat_cols):
    logger.info("\n──────────── MODEL B — CatBoostRegressor (Recovery) ────────────")

    # Prefer the rolling potassium recovery index; if it is unpopulated in
    # the most recent years, fall back to k_recovery_efficiency which is
    # available throughout the dataset.
    primary_target = "rolling_potassium_recovery_index"
    fallback_target = "k_recovery_efficiency"
    target_col = primary_target
    if target_col not in train.columns:
        target_col = fallback_target
    # If primary target has < 30 non-null rows in test/val, fall back.
    val_nn  = val[target_col].notna().sum()  if target_col in val.columns  else 0
    test_nn = test[target_col].notna().sum() if target_col in test.columns else 0
    if (test_nn < 30) and fallback_target in train.columns:
        logger.info(f"  Primary target '{primary_target}' sparse in test "
                    f"(non-null={test_nn}); switching to '{fallback_target}'.")
        target_col = fallback_target

    if target_col not in train.columns:
        logger.warning(f"  Recovery target columns missing — skipping regressor")
        return None

    tr = train.dropna(subset=[target_col]).copy()
    va = val.dropna(subset=[target_col]).copy()
    te = test.dropna(subset=[target_col]).copy()

    X_tr, y_tr = tr[feat_cols], tr[target_col].astype(float)
    X_va, y_va = va[feat_cols], va[target_col].astype(float)
    X_te, y_te = te[feat_cols], te[target_col].astype(float)

    logger.info(f"  Train: {len(X_tr)}   Val: {len(X_va)}   Test: {len(X_te)}")

    if len(X_tr) < 25:
        logger.warning("  Too few training rows for regression — aborting Model B")
        return None

    imp = SimpleImputer(strategy="median")
    X_tr_i = pd.DataFrame(imp.fit_transform(X_tr), columns=feat_cols, index=X_tr.index)
    X_va_i = pd.DataFrame(imp.transform(X_va),     columns=feat_cols, index=X_va.index) \
                if len(X_va) else None
    X_te_i = pd.DataFrame(imp.transform(X_te),     columns=feat_cols, index=X_te.index) \
                if len(X_te) else None

    reg = CatBoostRegressor(
        iterations=800,
        depth=6,
        learning_rate=0.04,
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        early_stopping_rounds=60,
        loss_function="RMSE",
    )
    if X_va_i is not None and len(X_va_i):
        reg.fit(X_tr_i, y_tr, eval_set=(X_va_i, y_va), use_best_model=True)
    else:
        reg.fit(X_tr_i, y_tr)

    test_metrics = {}
    if X_te_i is not None and len(X_te_i):
        pred_te = reg.predict(X_te_i)
        test_metrics = {
            "mae":  round(mean_absolute_error(y_te, pred_te), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y_te, pred_te))), 4),
            "r2":   round(r2_score(y_te, pred_te), 4),
            "mean_actual":    round(float(np.mean(y_te)), 4),
            "mean_predicted": round(float(np.mean(pred_te)), 4),
        }
        logger.info(f"  TEST MAE={test_metrics['mae']}  "
                    f"RMSE={test_metrics['rmse']}  R2={test_metrics['r2']}")
    return {
        "model":       reg,
        "imputer":     imp,
        "feature_cols": feat_cols,
        "test_metrics": test_metrics,
        "target":      target_col,
    }


# ───────────────────── RECOMMENDATIONS PLAYBOOK ──────────────────────────────
def make_recommendations(row: pd.Series) -> list[str]:
    """
    Convert a single FCO upstream-feature row + prediction into a small list
    of operator-actionable suggestions.
    """
    recs: list[str] = []
    mg   = row.get("mg_percent")
    nacl = row.get("nacl_percent")
    insol = row.get("insoluble_percent")
    so4  = row.get("sulphate_percent")
    inst = row.get("instability_index")

    if pd.notna(mg) and mg > 4.0:
        recs.append(
            "Elevated upstream Mg (%.2f%%): tighten Mg precipitation pH / contact-time "
            "before SOP loop." % mg
        )
    if pd.notna(nacl) and nacl > 25:
        recs.append(
            "High NaCl carry-over (%.2f%%): increase NaCl wash and verify mother-liquor "
            "recycle rate." % nacl
        )
    if pd.notna(insol) and insol > 2.0:
        recs.append(
            "Insoluble matter is high (%.2f%%): inspect dust/dirt ingress in salt "
            "stockpile and screen feed." % insol
        )
    if pd.notna(so4) and so4 < 35:
        recs.append(
            "Low SO4 (%.2f%%): expected K2O recovery may suffer — verify sulphate dosing."
            % so4
        )
    if pd.notna(inst) and inst > 1.0:
        recs.append(
            "Instability index high (%.2f): upstream chemistry variability detected — "
            "tighten Mix Salt sampling cadence." % inst
        )
    if not recs:
        recs.append("Upstream chemistry is within historical safe ranges — continue.")
    return recs


def write_operational_recommendations(df: pd.DataFrame) -> None:
    lines = [
        "OPERATIONAL EARLY-WARNING RECOMMENDATIONS",
        "Generated: " + datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Source   : train_early_warning.py",
        "=" * 78, "",
    ]
    at_risk = df[df["EARLY_WARNING_LABEL"] == "AT_RISK"]
    lines.append(f"Total batches analysed   : {len(df):,}")
    lines.append(f"AT-RISK batches          : {len(at_risk):,} "
                  f"({len(at_risk)/max(len(df),1)*100:.1f}%)")
    lines.append("")
    lines.append("Top 30 recommendation patterns")
    lines.append("-" * 78)
    rec_freq: dict[str, int] = {}
    for recs in df["EARLY_WARNING_RECOMMENDATIONS"]:
        for r in str(recs).split(" | "):
            r = r.strip()
            if r:
                rec_freq[r] = rec_freq.get(r, 0) + 1
    for rec, n in sorted(rec_freq.items(), key=lambda x: -x[1])[:30]:
        lines.append(f"[{n:4d}x]  {rec}")
    REC_TXT.write_text("\n".join(lines), encoding="utf-8")


# ───────────────────── MAIN ──────────────────────────────────────────────────
def main() -> dict:
    start = datetime.datetime.now()
    logger.info("=" * 78)
    logger.info("  INDUSTRIAL EARLY-WARNING TRAINING PIPELINE")
    logger.info(f"  Started: {start.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 78)

    df_full = load_temporal_dataset(SRC_CSV)

    # ── A. Build FCO labels & align to upstream ───────────────────────────
    fco_df = build_fco_target(df_full)
    fco_df = link_fco_to_upstream(df_full, fco_df)

    # ── B. Build upstream-only features ───────────────────────────────────
    fco_eng = engineer_upstream_features(fco_df)
    feat_cols = select_features(fco_eng)
    logger.info(f"  Final upstream feature count: {len(feat_cols)}")

    # Drop rows where ALL chemistry features are missing
    chem_now = [c for c in MIX_SALT_CHEM_COLS if c in fco_eng.columns]
    fco_eng = fco_eng.dropna(subset=chem_now, how="all").reset_index(drop=True)
    logger.info(f"  Rows with usable upstream chemistry: {len(fco_eng):,}")

    # ── C. Chronological split ────────────────────────────────────────────
    train, val, test = chronological_split(fco_eng)
    logger.info(f"  Split sizes  →  train={len(train)} | val={len(val)} | test={len(test)}")

    # ── D. Train Model A (Classifier) ─────────────────────────────────────
    clf_bundle = train_classifier(train, val, test, feat_cols)

    # ── E. Train Model B (Regressor) ──────────────────────────────────────
    reg_bundle = train_regressor(train, val, test, feat_cols)

    # ── F. Predictions on full labelled set ───────────────────────────────
    model  = clf_bundle["model"]
    imp_c  = clf_bundle["imputer"]
    thr    = clf_bundle["threshold"]
    X_all  = pd.DataFrame(imp_c.transform(fco_eng[feat_cols]),
                          columns=feat_cols, index=fco_eng.index)
    prob_all = model.predict_proba(X_all)[:, 1]
    pred_all = (prob_all >= thr).astype(int)

    pred_df = pd.DataFrame({
        "row_uid":          fco_eng.get("row_uid"),
        "normalized_date":  fco_eng.get("normalized_date"),
        "fco_batch_id":     fco_eng.get("batch_id"),
        "upstream_batch_id": fco_eng.get("upstream_batch_id"),
        "year":             fco_eng.get("year"),
        "month":            fco_eng.get("month"),
        "season":           fco_eng.get("season"),
        "FAILURE_PROBABILITY": np.round(prob_all, 4),
        "EARLY_WARNING_LABEL": np.where(pred_all == 1, "AT_RISK", "PASS"),
        "THRESHOLD_APPLIED":   thr,
        "FCO_FAIL_ACTUAL":     fco_eng["FCO_FAIL"].astype(int),
    })

    # ── G. Recommendations & Recovery Forecast ────────────────────────────
    pred_df["EARLY_WARNING_RECOMMENDATIONS"] = [
        " | ".join(make_recommendations(fco_eng.iloc[i]))
        for i in range(len(fco_eng))
    ]

    recovery_df = pd.DataFrame()
    if reg_bundle is not None:
        imp_r  = reg_bundle["imputer"]
        reg    = reg_bundle["model"]
        X_all_r = pd.DataFrame(imp_r.transform(fco_eng[feat_cols]),
                               columns=feat_cols, index=fco_eng.index)
        rec_pred = reg.predict(X_all_r)
        pred_df["EXPECTED_RECOVERY_INDEX"] = np.round(rec_pred, 3)
        recovery_df = pd.DataFrame({
            "row_uid": fco_eng.get("row_uid"),
            "normalized_date": fco_eng.get("normalized_date"),
            "upstream_batch_id": fco_eng.get("upstream_batch_id"),
            "EXPECTED_RECOVERY_INDEX": np.round(rec_pred, 3),
            "ACTUAL_RECOVERY_INDEX":   fco_eng.get(reg_bundle["target"]),
        })

    pred_df.to_csv(PRED_CSV, index=False)
    if not recovery_df.empty:
        recovery_df.to_csv(REC_CSV, index=False)
    logger.info(f"  Saved predictions       → {PRED_CSV.name}")
    if not recovery_df.empty:
        logger.info(f"  Saved recovery forecast → {REC_CSV.name}")

    # ── H. Feature Importance & Metrics workbooks ─────────────────────────
    fi_clf = pd.DataFrame({
        "feature": feat_cols,
        "importance": model.get_feature_importance(),
    }).sort_values("importance", ascending=False)

    with pd.ExcelWriter(IMP_XLSX, engine="openpyxl") as xw:
        fi_clf.to_excel(xw, sheet_name="Classifier", index=False)
        if reg_bundle is not None:
            fi_reg = pd.DataFrame({
                "feature": feat_cols,
                "importance": reg_bundle["model"].get_feature_importance(),
            }).sort_values("importance", ascending=False)
            fi_reg.to_excel(xw, sheet_name="Regressor", index=False)
    logger.info(f"  Saved feature importance → {IMP_XLSX.name}")

    met_rows = [{"model": "Classifier (Risk)", **clf_bundle["test_metrics"]}]
    if reg_bundle is not None:
        met_rows.append({"model": "Regressor (Recovery)", **reg_bundle["test_metrics"]})
    pd.DataFrame(met_rows).to_excel(MET_XLSX, index=False)
    logger.info(f"  Saved metrics workbook  → {MET_XLSX.name}")

    # ── I. Dashboard dataset (historic baseline used at inference time) ──
    dash_cols = ["row_uid", "normalized_date", "batch_id", "year", "month",
                 "season", "FCO_FAIL"] + chem_now + [
        c for c in feat_cols if c not in chem_now
    ]
    dash_cols = [c for c in dash_cols if c in fco_eng.columns]
    dash_df = fco_eng[dash_cols].copy()
    dash_df["FAILURE_PROBABILITY"]   = pred_df["FAILURE_PROBABILITY"].values
    dash_df["EARLY_WARNING_LABEL"]   = pred_df["EARLY_WARNING_LABEL"].values
    if reg_bundle is not None:
        dash_df["EXPECTED_RECOVERY_INDEX"] = pred_df["EXPECTED_RECOVERY_INDEX"].values
    dash_df.to_csv(DASH_CSV, index=False)
    logger.info(f"  Saved dashboard dataset → {DASH_CSV.name}  ({len(dash_df):,} rows)")

    # ── J. Operational recommendations text ──────────────────────────────
    write_operational_recommendations(pred_df)
    logger.info(f"  Saved recommendations txt → {REC_TXT.name}")

    # ── K. Pickle bundles ────────────────────────────────────────────────
    clf_save = {
        "model":         clf_bundle["model"],
        "imputer":       clf_bundle["imputer"],
        "explainer":     clf_bundle["explainer"],
        "feature_cols":  feat_cols,
        "threshold":     clf_bundle["threshold"],
        "test_metrics":  clf_bundle["test_metrics"],
        "fco_standards": {
            "K2O_min": FCO_K2O_MIN, "NaCl_max": FCO_NACL_MAX,
            "MgO_max": FCO_MGO_MAX, "Moisture_max": FCO_MOISTURE_MAX,
        },
        "mix_salt_chem_cols": MIX_SALT_CHEM_COLS,
        "roll_cols":     ROLL_COLS,
        "trained_on":    str(datetime.datetime.now()),
        "model_id":      "EarlyWarning_Classifier_v1",
    }
    with open(CLF_PKL, "wb") as f:
        pickle.dump(clf_save, f)
    logger.info(f"  Pickled classifier  → {CLF_PKL.name}")

    if reg_bundle is not None:
        reg_save = {
            "model":         reg_bundle["model"],
            "imputer":       reg_bundle["imputer"],
            "feature_cols":  feat_cols,
            "test_metrics":  reg_bundle["test_metrics"],
            "target":        reg_bundle["target"],
            "trained_on":    str(datetime.datetime.now()),
            "model_id":      "EarlyWarning_Regressor_v1",
        }
        with open(REG_PKL, "wb") as f:
            pickle.dump(reg_save, f)
        logger.info(f"  Pickled regressor   → {REG_PKL.name}")

    elapsed = (datetime.datetime.now() - start).total_seconds()
    logger.info("=" * 78)
    logger.info(f"  TRAINING COMPLETE — {elapsed:.1f}s")
    logger.info("=" * 78)

    return {
        "status": "success",
        "elapsed_sec": round(elapsed, 2),
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "threshold": clf_bundle["threshold"],
        "classifier_metrics": clf_bundle["test_metrics"],
        "regressor_metrics": (reg_bundle or {}).get("test_metrics", {}),
        "outputs": {
            "early_warning_model.pkl":           str(CLF_PKL),
            "recovery_prediction_model.pkl":     str(REG_PKL) if reg_bundle else None,
            "early_warning_predictions.csv":     str(PRED_CSV),
            "recovery_forecasts.csv":            str(REC_CSV) if reg_bundle else None,
            "upstream_feature_importance.xlsx":  str(IMP_XLSX),
            "upstream_model_metrics.xlsx":       str(MET_XLSX),
            "operational_recommendations.txt":   str(REC_TXT),
            "early_warning_dashboard_dataset.csv": str(DASH_CSV),
        },
    }


if __name__ == "__main__":
    try:
        result = main()
        print(json.dumps({k: v for k, v in result.items() if k != "outputs"},
                         indent=2, default=str))
        sys.exit(0)
    except Exception as e:
        logger.exception(f"Training failed: {e}")
        sys.exit(1)
