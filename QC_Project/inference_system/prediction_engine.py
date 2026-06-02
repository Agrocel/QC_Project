"""
prediction_engine.py
====================
Loads the trained CatBoost FCO classifier bundle and produces FAIL
probability + binary prediction using the optimized threshold (0.0831).

Bundle contract (from training):
    {
        "model":          CatBoostClassifier,
        "scaler":         StandardScaler,
        "imputer":        SimpleImputer,
        "feature_cols":   list[str],   # 134 features
        "threshold":      float,
        "best_model_id":  str,
        "trained_on":     iso datetime,
        "fco_standards":  dict,
    }
"""

import logging
import pickle
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

# Tolerant unpickler shared with the early-warning bundle. Same root cause:
# bundles trained on Python 3.11+ may include SHAP/numba sub-pickles whose
# inner ``code`` objects fail to reconstruct on Python 3.9. The CatBoost
# model + imputer + scaler themselves are version-portable, so we can drop
# the SHAP explainer (if present) and let inference proceed.
from .early_warning_engine import _safe_pickle_load  # noqa: E402

logger = logging.getLogger("inference.prediction_engine")


class PredictionEngine:
    REQUIRED_KEYS = (
        "model", "scaler", "imputer", "feature_cols",
        "threshold", "best_model_id", "fco_standards",
    )

    def __init__(self, model_bundle_path: Path):
        self.bundle_path = Path(model_bundle_path)
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {self.bundle_path}")
        self.bundle = None
        self.model = None
        self.scaler = None
        self.imputer = None
        self.calibrator = None
        self.calibration_method: str = "none"
        self.probability_cap: float = 0.97        # industrial humility default
        self.feature_cols: List[str] = []
        self.threshold: float = 0.5
        self.fco_standards: dict = {}
        self.model_id: str = ""

    # ─────────────────────────────────────────────────────────────────────
    def load(self) -> dict:
        """Load and validate the model bundle."""
        logger.info(f"Loading model bundle: {self.bundle_path.name}")
        self.bundle = _safe_pickle_load(self.bundle_path)

        missing = [k for k in self.REQUIRED_KEYS if k not in self.bundle]
        if missing:
            raise ValueError(f"Model bundle missing keys: {missing}")

        self.model              = self.bundle["model"]
        self.scaler             = self.bundle["scaler"]
        self.imputer            = self.bundle["imputer"]
        self.calibrator         = self.bundle.get("calibrator", None)
        self.calibration_method = str(self.bundle.get("calibration_method", "auto"))
        self.probability_cap    = float(self.bundle.get("probability_cap", 0.97))
        self.feature_cols       = list(self.bundle["feature_cols"])
        self.threshold          = float(self.bundle["threshold"])
        self.fco_standards      = dict(self.bundle["fco_standards"])
        self.model_id           = str(self.bundle["best_model_id"])

        logger.info(f"  Model        : {self.model_id}")
        logger.info(f"  Type         : {type(self.model).__name__}")
        logger.info(f"  Threshold    : {self.threshold:.4f}")
        logger.info(f"  Features     : {len(self.feature_cols)}")
        logger.info(f"  Calibrator   : {self.calibration_method if self.calibrator else 'NONE'}")
        logger.info(f"  Prob cap     : {self.probability_cap:.3f}")
        logger.info(f"  FCO standards: {self.fco_standards}")
        return self.bundle

    # ─────────────────────────────────────────────────────────────────────
    def _validate_schema(self, X: pd.DataFrame) -> pd.DataFrame:
        """Reorder and validate feature columns."""
        if list(X.columns) != self.feature_cols:
            # Reindex to expected order
            missing = [c for c in self.feature_cols if c not in X.columns]
            extra   = [c for c in X.columns if c not in self.feature_cols]
            if missing:
                logger.warning(f"  Schema fill-in for missing cols (n={len(missing)})")
            if extra:
                logger.debug(f"  Dropping {len(extra)} extra cols not used by model")
            X = X.reindex(columns=self.feature_cols)
        return X

    # ─────────────────────────────────────────────────────────────────────
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply imputer + scaler + model and return DataFrame:
            failure_probability, fco_predicted_label, threshold_applied
        """
        if self.model is None:
            self.load()

        X = self._validate_schema(X)

        # Impute then scale exactly as in training
        X_imp = pd.DataFrame(self.imputer.transform(X),
                              columns=self.feature_cols, index=X.index)
        X_sc  = pd.DataFrame(self.scaler.transform(X_imp),
                              columns=self.feature_cols, index=X.index)

        prob_raw = self.model.predict_proba(X_sc)[:, 1]

        # Apply calibrator (supports both Platt/sklearn classifier and
        # IsotonicRegression objects)
        if self.calibrator is None:
            prob_cal = prob_raw
        elif hasattr(self.calibrator, "predict_proba"):
            # Platt scaling (LogisticRegression on raw probabilities)
            prob_cal = self.calibrator.predict_proba(prob_raw.reshape(-1, 1))[:, 1]
        elif hasattr(self.calibrator, "transform"):
            prob_cal = self.calibrator.transform(prob_raw)
        else:
            prob_cal = prob_raw

        # Industrial humility cap — no batch is ever 100% certain
        prob_fail = np.clip(prob_cal, 0.0, float(self.probability_cap))
        pred      = (prob_fail >= self.threshold).astype(int)

        out = pd.DataFrame({
            "failure_probability":  np.round(prob_fail, 4),
            "fco_predicted_label":  np.where(pred == 1, "AT_RISK", "PASS"),
            "fco_pass_flag":        (1 - pred).astype(int),
            "threshold_applied":    self.threshold,
        }, index=X.index)

        n_at_risk = int(pred.sum())
        logger.info(f"  Predictions  : {len(out):,}   "
                    f"AT_RISK={n_at_risk}   PASS={len(out) - n_at_risk}")
        return out, X_sc

    # ─────────────────────────────────────────────────────────────────────
    def get_feature_cols(self) -> List[str]:
        if self.model is None:
            self.load()
        return list(self.feature_cols)
