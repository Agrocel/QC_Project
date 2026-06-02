"""
risk_engine.py
==============
Composite industrial risk scoring system. Combines model failure
probability with upstream stability/drift/impurity signals to assign
a four-level risk category and an anomaly severity score.
"""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger("inference.risk_engine")


class RiskEngine:
    """
    Computes COMPOSITE_RISK_SCORE in [0, 1] and PROCESS_RISK_LEVEL in
    {LOW, MEDIUM, HIGH, CRITICAL}. Also produces an ANOMALY_SEVERITY_SCORE
    based on deviation from historical baselines.
    """

    # Risk-level cutoffs tuned for the threshold-anchored risk axis:
    #   risk_fail_prob == 0.5  is exactly the model's decision threshold.
    #   Below threshold = safe; above threshold = at-risk territory.
    RISK_BANDS = [
        ("LOW",      0.00, 0.45),
        ("MEDIUM",   0.45, 0.60),
        ("HIGH",     0.60, 0.78),
        ("CRITICAL", 0.78, 1.01),
    ]

    # Composite weights — model probability is dominant (0.70).
    # Operational signals contribute the remaining 30% as adjustments,
    # not as primary risk drivers.
    WEIGHTS = {
        "fail_prob":       0.70,   # Primary signal: model probability
        "stability":       0.10,   # Process stability degradation
        "drift":           0.08,   # Drift away from baseline
        "impurity":        0.07,   # Impurity variability
        "chain_continuity":0.05,   # Upstream chain integrity
    }

    def __init__(self, baselines: Dict[str, dict] = None,
                  model_threshold: float = 0.5,
                  probability_cap: float = 0.97):
        """
        baselines : optional historical {column: {"mean": x, "std": y, "p95": z}}
        used for anomaly severity. If None, anomaly is computed against
        in-batch statistics.

        model_threshold : the calibrated model's decision threshold. We
            anchor this value to 0.5 on the risk axis so the RiskEngine
            is invariant to whether the model was Platt-calibrated
            (max ~0.4) or raw (max ~1.0).

        probability_cap : the maximum probability the calibrated model can
            produce (used to define the high end of the risk axis).
        """
        self.baselines = baselines or {}
        self.model_threshold = float(model_threshold)
        self.probability_cap = float(probability_cap)

    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _clip01(x):
        return np.clip(x, 0.0, 1.0)

    def _normalize(self, s: pd.Series, lo: float, hi: float) -> pd.Series:
        """Min-max normalize with safe clipping."""
        return self._clip01((s - lo) / max(hi - lo, 1e-9))

    def _anchor_probability(self, p: pd.Series) -> pd.Series:
        """
        Piecewise-linear remap of calibrated probability onto the [0,1]
        risk axis so the model threshold lands at exactly 0.5.

            p == 0            -> 0.0
            p == threshold    -> 0.5  (boundary of "at risk")
            p == prob_cap     -> 1.0

        This makes the RiskEngine independent of which calibration was
        used (raw, isotonic, Platt) — bands stay industrially meaningful.
        """
        thr = max(min(self.model_threshold, self.probability_cap - 1e-6), 1e-6)
        cap = self.probability_cap
        p = pd.to_numeric(p, errors="coerce").fillna(0).clip(0, cap)
        below = (p <= thr)
        out = pd.Series(0.0, index=p.index, dtype=float)
        out.loc[below]  = 0.5 * (p.loc[below] / thr)
        out.loc[~below] = 0.5 + 0.5 * (p.loc[~below] - thr) / max(cap - thr, 1e-6)
        return self._clip01(out)

    # ─────────────────────────────────────────────────────────────────────
    def compute(self, df_pred: pd.DataFrame, df_feat: pd.DataFrame) -> pd.DataFrame:
        """
        Args:
            df_pred : DataFrame from PredictionEngine.predict()
            df_feat : feature-engineered DataFrame (post-FeatureEngineer.transform)

        Returns:
            DataFrame with risk fields appended.
        """
        df = df_pred.copy()
        # Preserve batch identifiers through the risk pipeline so the
        # dashboard CSV can render them and operators can trace HIGH-risk
        # predictions back to a specific batch / sample. Forensic audit
        # found that omitting `batch_id` here was the root cause of the
        # NaN-Batch-ID column in the master export.
        df = df.join(df_feat[[c for c in [
            "batch_id", "sample_id",
            "batch_stability_score", "process_drift_score",
            "impurity_variability_index", "Chain_Continuity_Score",
            "Stability_Composite", "Impurity_Load",
            "moisture_percent", "nacl_percent", "mg_percent",
            "rolling_potassium_recovery_index", "drift_abs_roll7",
            "normalized_date", "year", "season", "process_stage",
            "process_type", "source_sheet", "Source_Sheet",
        ] if c in df_feat.columns]], how="left")

        # ── Component risks (0=safe, 1=risky) ─────────────────────────────
        # Each component falls back to NEUTRAL (0.0) when its underlying
        # signal is missing — so missing data does NOT inflate risk score.
        # Threshold-anchored remap so risk bands are independent of how
        # the model was calibrated (raw / isotonic / Platt).
        df["risk_fail_prob"] = self._anchor_probability(df["failure_probability"])

        stab = df.get("Stability_Composite", df.get("batch_stability_score"))
        if stab is not None:
            df["risk_stability"] = self._clip01(1 - stab.fillna(0.7))
        else:
            df["risk_stability"] = 0.0

        drift_series = df.get("drift_abs_roll7", df.get("process_drift_score"))
        if drift_series is not None:
            # Normalize against 95th-percentile-like value (0.05 is plant-wide max-ish)
            df["risk_drift"] = self._clip01(drift_series.abs().fillna(0) / 0.05)
        else:
            df["risk_drift"] = 0.0

        imp = df.get("impurity_variability_index")
        if imp is not None:
            df["risk_impurity"] = self._clip01(imp.fillna(0) / 0.5)
        else:
            df["risk_impurity"] = 0.0

        chain = df.get("Chain_Continuity_Score", df.get("chain_completeness"))
        if chain is not None:
            df["risk_chain"] = self._clip01(1 - chain.fillna(0.8))
        else:
            df["risk_chain"] = 0.0

        # ── Composite weighted score ──────────────────────────────────────
        df["COMPOSITE_RISK_SCORE"] = (
            df["risk_fail_prob"]  * self.WEIGHTS["fail_prob"]  +
            df["risk_stability"]  * self.WEIGHTS["stability"]  +
            df["risk_drift"]      * self.WEIGHTS["drift"]      +
            df["risk_impurity"]   * self.WEIGHTS["impurity"]   +
            df["risk_chain"]      * self.WEIGHTS["chain_continuity"]
        ).round(4)

        # ── Risk level ────────────────────────────────────────────────────
        def _to_level(score: float) -> str:
            for lvl, lo, hi in self.RISK_BANDS:
                if lo <= score < hi:
                    return lvl
            return "CRITICAL"
        df["PROCESS_RISK_LEVEL"] = df["COMPOSITE_RISK_SCORE"].apply(_to_level)

        # ── Anomaly severity (deviation from baseline) ───────────────────
        df["ANOMALY_SEVERITY_SCORE"] = self._compute_anomaly_severity(df, df_feat)

        # ── Warning priority ──────────────────────────────────────────────
        df["WARNING_PRIORITY"] = df.apply(self._warning_priority, axis=1)
        df["EARLY_WARNING_FLAG"] = (df["WARNING_PRIORITY"].isin(
            ["HIGH ALERT", "CRITICAL ALERT"])).astype(int)

        # Logging summary
        level_counts = df["PROCESS_RISK_LEVEL"].value_counts().to_dict()
        wp_counts    = df["WARNING_PRIORITY"].value_counts().to_dict()
        logger.info(f"  Risk levels      : {level_counts}")
        logger.info(f"  Warning priority : {wp_counts}")
        logger.info(f"  Early warnings   : {int(df['EARLY_WARNING_FLAG'].sum())}")

        return df

    # ─────────────────────────────────────────────────────────────────────
    def _compute_anomaly_severity(self, df: pd.DataFrame, df_feat: pd.DataFrame) -> pd.Series:
        """
        Z-score based anomaly across critical chemistry columns.
        Higher = more abnormal.
        """
        monitor_cols = ["mg_percent", "nacl_percent", "moisture_percent",
                         "Impurity_Load", "drift_abs_roll7"]
        z_scores = []
        for c in monitor_cols:
            if c not in df_feat.columns:
                continue
            s = pd.to_numeric(df_feat[c], errors="coerce")
            if c in self.baselines:
                mu, sd = self.baselines[c]["mean"], self.baselines[c]["std"]
            else:
                mu, sd = s.mean(), s.std()
            if sd and not np.isnan(sd) and sd > 0:
                z_scores.append(np.abs((s - mu) / sd))
        if not z_scores:
            return pd.Series(0.0, index=df.index)
        z_max = pd.concat(z_scores, axis=1).max(axis=1).fillna(0)
        # Normalize to 0-1 via tanh. Divisor=5 is conservative — only
        # genuine z>5 (extreme outliers) produce severity near 1.
        return np.round(np.tanh(z_max / 5.0), 4)

    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _warning_priority(row) -> str:
        score = row["COMPOSITE_RISK_SCORE"]
        anom  = row.get("ANOMALY_SEVERITY_SCORE", 0)
        if score >= 0.78 or anom > 0.90:
            return "CRITICAL ALERT"
        if score >= 0.60 or anom > 0.75:
            return "HIGH ALERT"
        if score >= 0.45:
            return "WARNING"
        return "INFO"
