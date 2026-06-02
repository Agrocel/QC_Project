"""
early_warning_engine.py
=======================
Live inference engine for the Industrial Early-Warning Prediction Platform.

Given a freshly uploaded Mix Salt workbook (already cleaned and standardized
to snake_case chemistry columns by `DataLoader`), this engine:

    1. Concatenates the new rows with the historical Mix-Salt dashboard
       dataset (`early_warning_dashboard_dataset.csv`) to compute rolling
       features that take prior-batch context into account.
    2. Reproduces the EXACT feature pipeline used during training
       (`train_early_warning.py`):
           - chemistry ratios
           - month / season encodings
           - prior-5-batch rolling means, stds, diffs
           - composite instability_index
    3. Loads the saved CatBoost classifier (Model A) and regressor (Model B)
       bundles and emits:
           - FAILURE_PROBABILITY (calibrated, capped at 0.97)
           - EARLY_WARNING_LABEL  ("AT_RISK" / "PASS")
           - EXPECTED_RECOVERY_INDEX
           - SHAP value array for each prediction
           - operator-actionable recommendations
    4. Returns a structured result dict that the live pipeline / Streamlit
       page can render directly.

This module is the runtime-companion of `train_early_warning.py`.
"""

from __future__ import annotations

import io
import logging
import pickle
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


# ─────────────────────────────────────────────────────────────────────────────
# Tolerant unpickler
# ─────────────────────────────────────────────────────────────────────────────
# Model bundles trained on Python 3.11+ may embed a SHAP TreeExplainer whose
# numba-compiled sub-pickles include code objects that take 18 constructor
# arguments. On Python 3.9, ``code.__init__`` accepts at most 16, so the
# nested ``loads()`` blows up with ``TypeError: code() takes at most 16
# arguments (18 given)``. The CatBoost model, imputer, feature list and
# threshold themselves are version-portable — only SHAP's compiled functions
# fail. We stub out the numba rebuild path so the rest of the bundle
# deserialises; SHAP attribution is then disabled (``clf_explainer is None``)
# but predictions still run.


class _SkippedNumbaRebuild:
    """Dummy ctor target for numba ``custom_rebuild`` when code objects fail."""

    @classmethod
    def _rebuild(cls, **_states):
        return None


class _SkippedCustomPickled:
    """Minimal stand-in for ``numba.core.serialize._CustomPickled``."""

    __slots__ = ("ctor", "states")

    def __init__(self):
        self.ctor = _SkippedNumbaRebuild
        self.states = {}


def _unpickle_custom_pickled_stub(_serialized=None):
    """Replacement for ``numba.core.serialize._unpickle__CustomPickled``."""
    return _SkippedCustomPickled()


def _custom_rebuild_stub(custom_pickled):
    """Replacement for ``numba.core.serialize.custom_rebuild``."""
    if custom_pickled is None:
        return None
    try:
        ctor = custom_pickled.ctor
        states = custom_pickled.states
    except AttributeError:
        return None
    try:
        return ctor._rebuild(**states)
    except (TypeError, AttributeError):
        return None


class _SafeBundleUnpickler(pickle.Unpickler):
    """``pickle.Unpickler`` that stubs numba's CustomPickled rebuild path."""

    def find_class(self, module: str, name: str):
        if module == "numba.core.serialize":
            if name == "_unpickle__CustomPickled":
                return _unpickle_custom_pickled_stub
            if name == "custom_rebuild":
                return _custom_rebuild_stub
        return super().find_class(module, name)


def _is_numba_code_typeerror(exc: BaseException) -> bool:
    return isinstance(exc, TypeError) and "code()" in str(exc) and "arguments" in str(exc)


def _safe_pickle_load(path: Path):
    """Load a model bundle, skipping incompatible SHAP/numba sub-pickles."""
    raw = path.read_bytes()
    log = logging.getLogger(__name__)

    # On Python < 3.10 always use the tolerant path — bundles trained on 3.11+
    # will hit the code()-argument mismatch during a plain ``pickle.loads``.
    if sys.version_info < (3, 10):
        log.warning(
            "  Python %s.%s: loading %s with SHAP/numba stubs "
            "(predictions work; SHAP attribution disabled).",
            sys.version_info.major, sys.version_info.minor, path.name,
        )
        return _SafeBundleUnpickler(io.BytesIO(raw)).load()

    try:
        return pickle.loads(raw)
    except TypeError as e:
        if _is_numba_code_typeerror(e):
            log.warning(
                "  Bundle has a SHAP/numba sub-pickle incompatible with this "
                "Python version (%s). Loading without SHAP attribution.", e,
            )
            return _SafeBundleUnpickler(io.BytesIO(raw)).load()
        raise

logger = logging.getLogger("inference.early_warning")


# ───────────────────────── DEFAULT PATHS ─────────────────────────────────────
_PROJECT_DIR = Path(__file__).resolve().parents[1]
_EW_DIR      = _PROJECT_DIR / "output" / "ml" / "early_warning"

DEFAULT_CLF_BUNDLE = _EW_DIR / "early_warning_model.pkl"
DEFAULT_REG_BUNDLE = _EW_DIR / "recovery_prediction_model.pkl"
DEFAULT_HISTORY    = _EW_DIR / "early_warning_dashboard_dataset.csv"


# ───────────────────────── CONFIG ────────────────────────────────────────────
MIX_SALT_CHEM_COLS = [
    "mg_percent", "nacl_percent", "moisture_percent", "insoluble_percent",
    "sulphate_percent", "k_percent", "ca_percent", "mgcl2_percent",
    "kcl_percent", "cl_percent", "so4_percent", "caso4_percent",
    "mgso4_percent", "k2so4_percent",
]

ROLL_COLS = [
    "mg_percent", "nacl_percent", "insoluble_percent",
    "sulphate_percent", "k_percent", "ca_percent",
    "mgcl2_percent", "kcl_percent",
]

# Industrial humility cap — no batch is ever 100% certain to fail
PROBABILITY_CAP = 0.97


# ───────────────────────── HELPERS ───────────────────────────────────────────
def _season_for_month(m) -> str:
    try:
        mi = int(m)
    except Exception:
        return "Winter"
    if mi in (3, 4, 5):
        return "Summer"
    if mi in (6, 7, 8, 9, 10):
        return "Monsoon"
    return "Winter"


def _safe_div(a, b):
    return a / b.replace(0, np.nan)


def _classify_risk_level(prob: float, label: str) -> str:
    """Coarse risk level used by the gauge chart."""
    if pd.isna(prob):
        return "UNKNOWN"
    if label == "AT_RISK":
        if prob >= 0.85:
            return "CRITICAL"
        if prob >= 0.65:
            return "HIGH"
        return "MODERATE"
    # PASS labels are always SAFE
    return "SAFE"


def _make_recommendations(row: pd.Series, label: str,
                          recovery: Optional[float]) -> list[str]:
    """Operator-actionable recommendation playbook (matches train script)."""
    recs: list[str] = []
    mg    = row.get("mg_percent")
    nacl  = row.get("nacl_percent")
    insol = row.get("insoluble_percent")
    so4   = row.get("sulphate_percent")
    inst  = row.get("instability_index")
    k     = row.get("k_percent")

    if pd.notna(mg) and mg > 4.0:
        recs.append(f"Upstream Mg high ({mg:.2f}%): tighten Mg precipitation "
                    f"pH / contact-time before SOP loop.")
    if pd.notna(nacl) and nacl > 25:
        recs.append(f"NaCl carry-over high ({nacl:.2f}%): boost NaCl wash and "
                    f"verify mother-liquor recycle rate.")
    if pd.notna(insol) and insol > 2.0:
        recs.append(f"Insoluble matter elevated ({insol:.2f}%): inspect "
                    f"dust/dirt ingress in salt stockpile, tighten feed screen.")
    if pd.notna(so4) and so4 < 35:
        recs.append(f"SO4 low ({so4:.2f}%): expected K2O recovery may drop — "
                    f"verify sulphate dosing schedule.")
    if pd.notna(inst) and inst > 1.0:
        recs.append(f"Chemistry instability index high ({inst:.2f}): increase "
                    f"Mix Salt sampling cadence; review feed mixing.")
    if pd.notna(k) and k < 3.0:
        recs.append(f"Upstream K low ({k:.2f}%): yield will suffer — check "
                    f"raw-salt source quality and dryer throughput.")

    if label == "AT_RISK" and not recs:
        recs.append("AT_RISK predicted but no single chemistry parameter is "
                    "out of band — review combined drift in feed ratios.")
    if pd.notna(recovery) and recovery < 220:
        recs.append(f"Expected recovery low ({recovery:.1f}): consider holding "
                    f"this batch / re-blending feed before granulation.")

    if not recs:
        recs.append("Upstream chemistry is within historical safe ranges — "
                    "continue normal operation.")
    return recs


# ───────────────────────── ENGINE ────────────────────────────────────────────
class EarlyWarningEngine:
    """
    Live runtime engine for upstream-only Early-Warning prediction.

    Typical usage:

        engine = EarlyWarningEngine()
        engine.load()
        result = engine.predict(df_mix_salt_uploaded)
        result["per_batch"]     # DataFrame with predictions per row
        result["summary"]       # dict of headline metrics
        result["recommendations_per_batch"]  # list[list[str]]
        result["shap"]          # 2-D ndarray of SHAP values
        result["feature_cols"]  # list of model feature names
    """

    def __init__(self,
                 clf_bundle_path: Path = DEFAULT_CLF_BUNDLE,
                 reg_bundle_path: Path = DEFAULT_REG_BUNDLE,
                 history_path:    Path = DEFAULT_HISTORY,
                 probability_cap: float = PROBABILITY_CAP):
        self.clf_path = Path(clf_bundle_path)
        self.reg_path = Path(reg_bundle_path)
        self.history_path = Path(history_path)
        self.probability_cap = float(probability_cap)

        self.clf = None
        self.clf_imputer = None
        self.clf_explainer = None
        self.clf_features: list[str] = []
        self.threshold: float = 0.5
        self.fco_standards: dict = {}

        self.reg = None
        self.reg_imputer = None
        self.reg_features: list[str] = []
        self.reg_target: str = ""

        self.history_df: Optional[pd.DataFrame] = None

    # ─────────────────────────────────────────────────────────────────────
    def load(self) -> None:
        if not self.clf_path.exists():
            raise FileNotFoundError(
                f"Early-warning classifier not found at {self.clf_path}. "
                f"Run `python train_early_warning.py` first."
            )
        logger.info(f"Loading early-warning classifier: {self.clf_path.name}")
        clf_bundle = _safe_pickle_load(self.clf_path)

        self.clf          = clf_bundle["model"]
        self.clf_imputer  = clf_bundle["imputer"]
        # If the tolerant unpickler had to replace the SHAP explainer with a
        # ``None`` placeholder (or one of its inner numba code objects became
        # ``None``), treat the whole explainer as missing so downstream code
        # falls back to z-score attribution without crashing.
        _explainer = clf_bundle.get("explainer")
        try:
            # A real SHAP explainer responds to ``shap_values`` / has trees.
            # If the tolerant load left a stub, calling any attribute on it
            # is fine — we just won't try to use it for SHAP.
            if _explainer is None or not hasattr(_explainer, "shap_values"):
                self.clf_explainer = None
            else:
                self.clf_explainer = _explainer
        except Exception:
            self.clf_explainer = None
        self.clf_features = list(clf_bundle["feature_cols"])
        self.threshold    = float(clf_bundle["threshold"])
        self.fco_standards = dict(clf_bundle.get("fco_standards", {}))
        logger.info(f"  Threshold     : {self.threshold:.4f}")
        logger.info(f"  Features      : {len(self.clf_features)}")
        logger.info(f"  SHAP explainer: "
                    f"{'available' if self.clf_explainer is not None else 'NONE'}")

        if self.reg_path.exists():
            logger.info(f"Loading recovery regressor:    {self.reg_path.name}")
            reg_bundle = _safe_pickle_load(self.reg_path)
            self.reg         = reg_bundle["model"]
            self.reg_imputer = reg_bundle["imputer"]
            self.reg_features = list(reg_bundle["feature_cols"])
            self.reg_target  = str(reg_bundle.get("target", "EXPECTED_RECOVERY"))
        else:
            logger.warning("  Recovery regressor missing — expected_recovery "
                           "will be unavailable.")
            self.reg = None

        if self.history_path.exists():
            try:
                self.history_df = pd.read_csv(self.history_path, low_memory=False)
                if "normalized_date" in self.history_df.columns:
                    self.history_df["normalized_date"] = pd.to_datetime(
                        self.history_df["normalized_date"], errors="coerce")
                logger.info(f"  Historical context loaded: "
                            f"{len(self.history_df):,} prior Mix Salt rows")
            except Exception as e:
                logger.warning(f"  Could not load historical context: {e}")
                self.history_df = None
        else:
            self.history_df = None
            logger.info("  No historical context CSV — rolling features will "
                        "use upload-only data.")

    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _normalize_input(df: pd.DataFrame) -> pd.DataFrame:
        """Coerce the uploaded Mix Salt frame into the canonical schema."""
        df = df.copy()
        if "normalized_date" not in df.columns and "date" in df.columns:
            df["normalized_date"] = pd.to_datetime(df["date"], errors="coerce")
        if "normalized_date" in df.columns:
            df["normalized_date"] = pd.to_datetime(df["normalized_date"],
                                                    errors="coerce")
        if "process_stage" not in df.columns:
            df["process_stage"] = "Mix Salt"

        # Numeric coercion for chemistry columns
        for c in MIX_SALT_CHEM_COLS:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        # Synonyms / fallbacks
        if "sulphate_percent" not in df.columns and "so4_percent" in df.columns:
            df["sulphate_percent"] = df["so4_percent"]
        if "so4_percent" not in df.columns and "sulphate_percent" in df.columns:
            df["so4_percent"] = df["sulphate_percent"]
        if "cl_percent" not in df.columns:
            df["cl_percent"] = np.nan
        return df

    # ─────────────────────────────────────────────────────────────────────
    def _engineer(self, df_new: pd.DataFrame) -> pd.DataFrame:
        """
        Build the feature matrix exactly as the trainer does, using the
        prior historical Mix Salt rows for rolling context.
        """
        df_new = self._normalize_input(df_new)
        df_new["__is_new__"] = True

        # ── Concatenate with historical context ───────────────────────────
        hist_chunk = None
        if self.history_df is not None and len(self.history_df) > 0:
            hist = self.history_df.copy()
            hist["__is_new__"] = False
            common = [c for c in
                      set(df_new.columns).union(hist.columns)
                      if c in df_new.columns or c in hist.columns]
            for c in common:
                if c not in hist.columns:
                    hist[c] = np.nan
                if c not in df_new.columns:
                    df_new[c] = np.nan
            hist_chunk = hist[common]
            df_new = df_new[common]
            combo = pd.concat([hist_chunk, df_new], axis=0, ignore_index=True)
        else:
            combo = df_new

        # ── Sort temporally ───────────────────────────────────────────────
        combo["normalized_date"] = pd.to_datetime(combo["normalized_date"],
                                                    errors="coerce")
        combo = combo.sort_values("normalized_date").reset_index(drop=True)

        # ── Ratios ────────────────────────────────────────────────────────
        if {"mg_percent", "k_percent"} <= set(combo.columns):
            combo["Mg_to_K"]   = _safe_div(combo["mg_percent"],  combo["k_percent"])
        if {"k_percent", "nacl_percent"} <= set(combo.columns):
            combo["K_to_NaCl"] = _safe_div(combo["k_percent"],   combo["nacl_percent"])
        if {"so4_percent", "cl_percent"} <= set(combo.columns):
            combo["SO4_to_Cl"] = _safe_div(combo["so4_percent"], combo["cl_percent"])
        if {"ca_percent", "k_percent"} <= set(combo.columns):
            combo["Ca_to_K"]   = _safe_div(combo["ca_percent"],  combo["k_percent"])

        # ── Temporal encodings ────────────────────────────────────────────
        if "normalized_date" in combo.columns:
            combo["year"]  = combo["normalized_date"].dt.year
            combo["month"] = combo["normalized_date"].dt.month
            combo["season"] = combo["month"].apply(
                lambda m: _season_for_month(m) if pd.notna(m) else "Winter"
            )
        m = pd.to_numeric(combo["month"], errors="coerce").fillna(0).astype(int)
        combo["month_sin"]  = np.sin(2 * np.pi * m / 12)
        combo["month_cos"]  = np.cos(2 * np.pi * m / 12)
        combo["is_monsoon"] = (combo["season"] == "Monsoon").astype(int)
        combo["is_summer"]  = (combo["season"] == "Summer").astype(int)
        combo["is_winter"]  = (combo["season"] == "Winter").astype(int)

        # ── Rolling/lag (prev-5-batch context) ────────────────────────────
        for c in ROLL_COLS:
            if c in combo.columns:
                s = pd.to_numeric(combo[c], errors="coerce")
                combo[f"{c}_roll5_mean"] = (
                    s.shift(1).rolling(5, min_periods=1).mean()
                )
                combo[f"{c}_roll5_std"]  = (
                    s.shift(1).rolling(5, min_periods=2).std()
                )
                combo[f"{c}_prev_diff"]  = s.diff(1)

        # ── Instability composite ─────────────────────────────────────────
        std_cols = [f"{c}_roll5_std" for c in ROLL_COLS
                    if f"{c}_roll5_std" in combo.columns]
        if std_cols:
            combo["instability_index"] = combo[std_cols].mean(axis=1)
        else:
            combo["instability_index"] = 0.0

        # ── Extract back only the new rows ────────────────────────────────
        new_rows = combo[combo["__is_new__"] == True].copy()  # noqa: E712
        new_rows = new_rows.drop(columns=["__is_new__"], errors="ignore")
        return new_rows

    # ─────────────────────────────────────────────────────────────────────
    def _align(self, df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
        """Build the model-aligned numeric feature matrix."""
        cols = [c for c in feature_cols if c in df.columns]
        X = df[cols].copy()
        # Add NaN-filled columns for any feature the engineer didn't emit
        for c in feature_cols:
            if c not in X.columns:
                X[c] = np.nan
        return X[feature_cols].apply(pd.to_numeric, errors="coerce")

    # ─────────────────────────────────────────────────────────────────────
    def predict(self, df_mix_salt: pd.DataFrame) -> dict:
        """
        Run the live inference pipeline against an uploaded Mix Salt frame.

        Returns
        -------
        dict with keys:
            per_batch                pd.DataFrame
            summary                  dict
            recommendations_per_batch list[list[str]]
            shap                     np.ndarray | None
            shap_base_value          float | None
            feature_cols             list[str]
            engineered               pd.DataFrame
        """
        if self.clf is None:
            self.load()
        if df_mix_salt is None or df_mix_salt.empty:
            raise ValueError("EarlyWarningEngine: input frame is empty")

        df_eng = self._engineer(df_mix_salt)
        if df_eng.empty:
            raise ValueError("EarlyWarningEngine: no new rows after engineering")

        # ── Classifier ────────────────────────────────────────────────────
        X = self._align(df_eng, self.clf_features)
        X_i = pd.DataFrame(self.clf_imputer.transform(X),
                            columns=self.clf_features, index=X.index)

        prob_raw = self.clf.predict_proba(X_i)[:, 1]
        prob = np.clip(prob_raw, 0.0, self.probability_cap)
        pred = (prob >= self.threshold).astype(int)

        # ── Regressor (optional) ──────────────────────────────────────────
        recovery = np.full(len(df_eng), np.nan, dtype=float)
        if self.reg is not None:
            Xr = self._align(df_eng, self.reg_features)
            Xr_i = pd.DataFrame(self.reg_imputer.transform(Xr),
                                 columns=self.reg_features, index=Xr.index)
            try:
                recovery = self.reg.predict(Xr_i)
            except Exception as e:
                logger.warning(f"  Recovery prediction failed: {e}")
                recovery = np.full(len(df_eng), np.nan, dtype=float)

        # ── SHAP values ───────────────────────────────────────────────────
        shap_vals: Optional[np.ndarray] = None
        shap_base: Optional[float] = None
        if self.clf_explainer is not None:
            try:
                sv = self.clf_explainer.shap_values(X_i)
                if isinstance(sv, list):
                    sv = sv[1] if len(sv) > 1 else sv[0]
                shap_vals = np.asarray(sv)
                ev = self.clf_explainer.expected_value
                if isinstance(ev, (list, tuple, np.ndarray)):
                    ev_arr = np.asarray(ev).ravel()
                    shap_base = float(ev_arr[-1])
                else:
                    shap_base = float(ev)
            except Exception as e:
                logger.warning(f"  SHAP computation failed: {e}")
                shap_vals = None

        # ── Risk level + recommendations ──────────────────────────────────
        labels = np.where(pred == 1, "AT_RISK", "PASS")
        risk_levels = [
            _classify_risk_level(p, lbl) for p, lbl in zip(prob, labels)
        ]
        recs_all: list[list[str]] = []
        for i in range(len(df_eng)):
            recs_all.append(_make_recommendations(
                df_eng.iloc[i],
                labels[i],
                float(recovery[i]) if not np.isnan(recovery[i]) else None,
            ))

        # ── Per-batch output frame ────────────────────────────────────────
        per_batch = pd.DataFrame({
            "batch_id":              df_eng.get("batch_id", pd.Series(index=df_eng.index)),
            "normalized_date":       df_eng.get("normalized_date",
                                                  pd.Series(index=df_eng.index)),
            "FAILURE_PROBABILITY":   np.round(prob, 4),
            "EARLY_WARNING_LABEL":   labels,
            "RISK_LEVEL":            risk_levels,
            "CONFIDENCE_PCT":        np.round(np.maximum(prob, 1.0 - prob) * 100, 1),
            "EXPECTED_RECOVERY_INDEX": np.round(recovery, 3),
            "THRESHOLD_APPLIED":     self.threshold,
        }, index=df_eng.index)

        per_batch["RECOMMENDATIONS"] = [" | ".join(r) for r in recs_all]

        # Carry forward chemistry for downstream display/storage
        carry = [c for c in MIX_SALT_CHEM_COLS if c in df_eng.columns]
        for c in carry:
            per_batch[c] = df_eng[c].values
        per_batch["instability_index"] = df_eng.get(
            "instability_index", pd.Series(0.0, index=df_eng.index)
        ).values

        # ── Summary ───────────────────────────────────────────────────────
        n_total   = len(per_batch)
        n_at_risk = int((labels == "AT_RISK").sum())
        n_critical = int(sum(1 for r in risk_levels if r == "CRITICAL"))
        n_high     = int(sum(1 for r in risk_levels if r == "HIGH"))
        mean_recovery = (float(np.nanmean(recovery))
                          if np.isfinite(np.nanmean(recovery)) else None)
        summary = {
            "n_batches":         n_total,
            "n_at_risk":         n_at_risk,
            "n_pass":            n_total - n_at_risk,
            "at_risk_rate_pct":  round(n_at_risk / max(n_total, 1) * 100, 2),
            "n_critical":        n_critical,
            "n_high":            n_high,
            "mean_failure_probability": round(float(np.mean(prob)), 4),
            "mean_expected_recovery":   (round(mean_recovery, 3)
                                          if mean_recovery is not None else None),
            "threshold_used":    self.threshold,
            "model_id":          "EarlyWarning_Classifier_v1",
        }

        logger.info(f"  Early Warning: {n_at_risk}/{n_total} AT_RISK  "
                    f"(critical={n_critical}, high={n_high})")

        return {
            "per_batch":               per_batch.reset_index(drop=True),
            "summary":                 summary,
            "recommendations_per_batch": recs_all,
            "shap":                    shap_vals,
            "shap_base_value":         shap_base,
            "feature_cols":            self.clf_features,
            "engineered":              df_eng.reset_index(drop=True),
        }


__all__ = ["EarlyWarningEngine", "MIX_SALT_CHEM_COLS"]
