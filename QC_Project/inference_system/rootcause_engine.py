"""
rootcause_engine.py
===================
Explainable-AI engine. For each HIGH or CRITICAL batch, produces an
operator-readable explanation of WHY the model flagged it.

Two complementary signals are used:
    1. SHAP values (if available) — model-based attribution
    2. Feature deviation from historical baseline — z-score based

The result is a ranked list of top drivers per row, plus a single
human-readable sentence.
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    import shap
    SHAP_OK = True
except ImportError:
    SHAP_OK = False

logger = logging.getLogger("inference.rootcause_engine")


# Human-readable, operator-actionable feature descriptions
DRIVER_LANGUAGE = {
    "moisture_percent":      "Upstream moisture is elevated — drying load increased",
    "moisture_rolling_std_5":"Moisture is fluctuating — process drying instability",
    "nacl_percent":          "Residual NaCl is high — salt rejection is degrading",
    "nacl_percent_roll7_mean":"7-day NaCl trend is rising — sustained salt carryover",
    "mg_percent":            "Magnesium contamination is high — feed ore quality concern",
    "mg_percent_roll7_mean": "7-day Mg trend is rising — upstream feed degrading",
    "mgo_percent":           "MgO approaching FCO upper limit",
    "mg_k_ratio":            "Mg/K ratio elevated — chemistry imbalance",
    "k_percent":             "Upstream K availability is low",
    "k_percent_roll7_mean":  "7-day K trend is declining — recovery at risk",
    "k2o_percent":           "K2O level below safe operating zone",
    "sulphate_percent":      "Sulphate elevated — crystallizer chemistry unstable",
    "sulphate_percent_roll7_mean":"Sulphate trend rising — sustained chemistry drift",
    "insoluble_percent":     "Insolubles elevated — feed ore contamination",
    "batch_stability_score": "Batch stability has degraded",
    "Stability_Composite":   "Process stability composite has degraded",
    "Chain_Continuity_Score":"Process chain continuity is weak — broken upstream linkage",
    "drift_abs_roll7":       "7-day process drift is escalating",
    "process_drift_score":   "Current drift exceeds operating bounds",
    "impurity_variability_index":"Impurity variability is high — inconsistent feed",
    "Impurity_Load":         "Composite impurity load is elevated",
    "K_to_NaCl_ratio":       "K/NaCl ratio degraded — poor salt rejection upstream",
    "Mg_to_K_ratio":         "Mg/K ratio above safe range",
    "SO4_to_Cl_ratio":       "SO4/Cl chemistry imbalance",
    "is_monsoon":            "Monsoon season — moisture/humidity contributing",
    "is_summer":             "Summer dry conditions affecting chemistry balance",
    "is_winter":             "Winter conditions — Mg ore variability typical",
    "month_sin":             "Seasonal cycle position",
    "month_cos":             "Seasonal cycle position",
    "recovery_slope_5":      "Short-term recovery trend declining",
    "nacl_removal_efficiency":"NaCl removal efficiency dropping",
    "k_recovery_efficiency": "Upstream K recovery efficiency dropping",
}


class RootCauseEngine:
    """Compute per-batch root-cause attribution using SHAP and z-score deviation."""

    def __init__(self,
                 model,
                 feature_cols: List[str],
                 historical_baseline: Optional[pd.DataFrame] = None,
                 max_shap_samples: int = 500):
        """
        Args:
            model               : trained classifier (must expose .predict_proba)
            feature_cols        : ordered list of features the model expects
            historical_baseline : optional reference dataset for z-score
                                  deviation (same schema as inference X_sc)
            max_shap_samples    : SHAP can be slow — cap how many we explain
        """
        self.model = model
        self.feature_cols = list(feature_cols)
        self.max_shap_samples = max_shap_samples

        # Precompute baseline stats (means + stds)
        if historical_baseline is not None:
            self.baseline_mean = historical_baseline[self.feature_cols].mean()
            self.baseline_std  = historical_baseline[self.feature_cols].std().replace(0, np.nan)
        else:
            self.baseline_mean = None
            self.baseline_std  = None

        self._explainer = None
        if SHAP_OK:
            try:
                self._explainer = shap.TreeExplainer(model)
                logger.info("  SHAP TreeExplainer initialized")
            except Exception as e:
                logger.warning(f"  SHAP init failed: {e}")
                self._explainer = None
        else:
            logger.warning("  SHAP not available — using deviation-only attribution")

    # ─────────────────────────────────────────────────────────────────────
    def explain(self,
                X_sc: pd.DataFrame,
                df_risk: pd.DataFrame,
                only_levels=("HIGH", "CRITICAL")) -> pd.DataFrame:
        """
        Returns DataFrame with one row per high/critical batch:
            index, top_drivers (list[(feature, contribution)]),
            top_driver_str, explanation_sentence
        """
        mask = df_risk["PROCESS_RISK_LEVEL"].isin(only_levels)
        targets = X_sc[mask.values].copy()
        target_idx = targets.index.tolist()
        n = len(targets)
        logger.info(f"  Computing root cause for {n} HIGH/CRITICAL batches")

        if n == 0:
            return pd.DataFrame(columns=["top_drivers", "top_driver_str",
                                         "explanation_sentence"])

        # ── SHAP attribution ──────────────────────────────────────────────
        shap_df: Optional[pd.DataFrame] = None
        if self._explainer is not None:
            sample = targets if n <= self.max_shap_samples else targets.iloc[:self.max_shap_samples]
            try:
                vals = self._explainer.shap_values(sample)
                if isinstance(vals, list):
                    vals = vals[1]
                shap_df = pd.DataFrame(vals, columns=self.feature_cols,
                                        index=sample.index)
            except Exception as e:
                logger.warning(f"  SHAP shap_values failed: {e}")
                shap_df = None

        # ── Z-score deviation attribution (always available) ──────────────
        if self.baseline_mean is not None:
            z = (targets - self.baseline_mean) / self.baseline_std
        else:
            z = (targets - targets.mean()) / targets.std().replace(0, np.nan)
        z_abs = z.abs().fillna(0)

        # ── Build per-row driver lists ────────────────────────────────────
        results = []
        for idx in target_idx:
            # SHAP contributions if available
            shap_row = shap_df.loc[idx] if shap_df is not None and idx in shap_df.index else None
            z_row    = z_abs.loc[idx]
            raw_z    = z.loc[idx]

            # Combine: rank by SHAP magnitude (positive contributions to FAIL)
            # then break ties / fall back with z-score.
            if shap_row is not None:
                # SHAP positive values push toward FAIL; we want those
                pos = shap_row.clip(lower=0)
                combined = pos * 0.7 + (z_row / z_row.max() if z_row.max() > 0 else 0) * 0.3
            else:
                combined = z_row / max(z_row.max(), 1e-9)

            top = combined.sort_values(ascending=False).head(5)
            drivers = []
            for feat in top.index:
                if top[feat] <= 0:
                    continue
                direction = "elevated" if raw_z[feat] > 0 else "depressed"
                drivers.append({
                    "feature":      feat,
                    "contribution": round(float(top[feat]), 4),
                    "z_score":      round(float(raw_z[feat]), 3),
                    "direction":    direction,
                })

            sentence = self._compose_sentence(drivers,
                                               df_risk.loc[idx, "PROCESS_RISK_LEVEL"])
            results.append({
                "index": idx,
                "top_drivers": drivers,
                "top_driver_str": " | ".join(d["feature"] for d in drivers[:3]),
                "explanation_sentence": sentence,
            })

        rc_df = pd.DataFrame(results).set_index("index")
        return rc_df

    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _compose_sentence(drivers: List[dict], risk_level: str) -> str:
        if not drivers:
            return f"{risk_level} risk detected (no dominant driver identified)."
        lines = [f"{risk_level} FCO failure risk because:"]
        for d in drivers[:4]:
            desc = DRIVER_LANGUAGE.get(d["feature"], d["feature"])
            arrow = "↑" if d["direction"] == "elevated" else "↓"
            lines.append(f"  - {desc} ({arrow} z={d['z_score']:+.2f})")
        return "\n".join(lines)
