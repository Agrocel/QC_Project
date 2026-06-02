"""
feature_engineering.py
======================
Replicates the EXACT feature engineering performed during model training
in fco_classifier_optimized.py.

Any change here that diverges from training will cause silent prediction
quality degradation. Treat this module as part of the model contract.
"""

import logging
from typing import List

import numpy as np
import pandas as pd

logger = logging.getLogger("inference.feature_engineering")


# Upstream chemistry columns used for rolling/lag features
ROLLING_UPSTREAM_COLS = [
    "k_percent", "mg_percent", "nacl_percent",
    "sulphate_percent", "moisture_percent", "insoluble_percent",
]


class FeatureEngineer:
    """
    Apply training-equivalent feature engineering to incoming inference data.

    Required input: pd.DataFrame containing temporal-process columns
    (chemistry + chain + stability + season + date). The transformer:
        1. Computes chemistry ratios
        2. Builds composite indices (Impurity_Load, Stability_Composite, etc.)
        3. Encodes seasonality cyclically + binary
        4. Computes rolling means / std / lags for upstream chemistry
        5. Adds recovery / drift trend features
    """

    def __init__(self, expected_feature_cols: List[str]):
        # The model contract — the order in which features must be aligned
        self.expected_feature_cols = list(expected_feature_cols)

    # ─────────────────────────────────────────────────────────────────────
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns engineered DataFrame.
        Does NOT drop columns — the prediction engine handles alignment.
        """
        if df is None or len(df) == 0:
            raise ValueError("FeatureEngineer: empty input")

        df = df.copy()
        n_before = df.shape[1]

        # ── Sort temporally (required for rolling/lag) ────────────────────
        if "normalized_date" in df.columns:
            df = df.sort_values("normalized_date").reset_index(drop=True)

        # ── A. Chemistry ratios ───────────────────────────────────────────
        df = self._add_ratio_features(df)

        # ── B. Composite indices ──────────────────────────────────────────
        df = self._add_composites(df)

        # ── C. Seasonality ────────────────────────────────────────────────
        df = self._add_seasonality(df)

        # ── D. Rolling + lag features ─────────────────────────────────────
        df = self._add_rolling_lag_features(df)

        # ── E. Trend features ─────────────────────────────────────────────
        df = self._add_trend_features(df)

        n_added = df.shape[1] - n_before
        logger.info(f"  Feature engineering added {n_added} engineered columns; "
                    f"total columns now: {df.shape[1]}")
        return df

    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
        return a / b.replace(0, np.nan)

    def _add_ratio_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "k_percent" in df.columns and "nacl_percent" in df.columns:
            df["K_to_NaCl_ratio"] = self._safe_div(df["k_percent"], df["nacl_percent"])
        if "mg_percent" in df.columns and "k_percent" in df.columns:
            df["Mg_to_K_ratio"]  = self._safe_div(df["mg_percent"], df["k_percent"])
        if "so4_percent" in df.columns and "cl_percent" in df.columns:
            df["SO4_to_Cl_ratio"] = self._safe_div(df["so4_percent"], df["cl_percent"])
        if "ca_percent" in df.columns and "k_percent" in df.columns:
            df["Ca_to_K_ratio"]  = self._safe_div(df["ca_percent"], df["k_percent"])
        return df

    def _add_composites(self, df: pd.DataFrame) -> pd.DataFrame:
        df["Impurity_Load"] = (
            df.get("mg_percent",       0).fillna(0) * 0.35 +
            df.get("nacl_percent",     0).fillna(0) * 0.30 +
            df.get("sulphate_percent", 0).fillna(0) * 0.15 +
            df.get("insoluble_percent",0).fillna(0) * 0.20
        )
        # Chain continuity composite
        chain_cols = [c for c in
                      ["chain_completeness", "chain_overall_confidence",
                       "linkage_confidence_score"] if c in df.columns]
        if chain_cols:
            df["Chain_Continuity_Score"] = df[chain_cols].mean(axis=1)

        # Stability composite
        stab_cols = [c for c in
                     ["batch_stability_score", "rolling_process_stability"]
                     if c in df.columns]
        if stab_cols:
            df["Stability_Composite"] = df[stab_cols].mean(axis=1)

        return df

    def _add_seasonality(self, df: pd.DataFrame) -> pd.DataFrame:
        if "month" in df.columns:
            m = pd.to_numeric(df["month"], errors="coerce").fillna(0).astype(int)
            df["month_sin"] = np.sin(2 * np.pi * m / 12)
            df["month_cos"] = np.cos(2 * np.pi * m / 12)
        if "season" in df.columns:
            s = df["season"].astype(str)
            df["is_monsoon"] = (s == "Monsoon").astype(int)
            df["is_summer"]  = (s == "Summer").astype(int)
            df["is_winter"]  = (s == "Winter").astype(int)
        else:
            for k in ["is_monsoon", "is_summer", "is_winter"]:
                if k not in df.columns:
                    df[k] = 0
        return df

    def _add_rolling_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "normalized_date" not in df.columns:
            logger.warning("    No 'normalized_date' - skipping rolling features")
            return df

        # Separate rows with valid dates (rolling-eligible) from invalid
        valid_mask = df["normalized_date"].notna()
        df_valid   = df[valid_mask].copy()
        df_invalid = df[~valid_mask].copy()

        if df_valid.empty:
            logger.warning("    All dates are NaT - skipping rolling features")
            for c in ROLLING_UPSTREAM_COLS:
                if c in df.columns:
                    for suffix in ("roll7_mean", "roll14_mean", "roll7_std", "lag1"):
                        df[f"{c}_{suffix}"] = np.nan
            return df

        df_idx = df_valid.set_index("normalized_date").sort_index()
        for c in ROLLING_UPSTREAM_COLS:
            if c in df_idx.columns:
                s = pd.to_numeric(df_idx[c], errors="coerce")
                df_idx[f"{c}_roll7_mean"]  = s.rolling("7D",  min_periods=1).mean()
                df_idx[f"{c}_roll14_mean"] = s.rolling("14D", min_periods=1).mean()
                df_idx[f"{c}_roll7_std"]   = s.rolling("7D",  min_periods=2).std()
                df_idx[f"{c}_lag1"]        = s.shift(1)

        df_valid_out = df_idx.reset_index()

        # For invalid-date rows, fill rolling features with NaN
        new_cols = [c for c in df_valid_out.columns if c not in df.columns]
        for c in new_cols:
            df_invalid[c] = np.nan

        # Recombine and restore original row order via index
        out = pd.concat([df_valid_out, df_invalid], axis=0, ignore_index=False)
        # Sort by date (NaT last) so downstream code receives a clean order
        out = out.sort_values("normalized_date", na_position="last").reset_index(drop=True)
        return out

    def _add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        if "rolling_potassium_recovery_index" in df.columns:
            s = pd.to_numeric(df["rolling_potassium_recovery_index"], errors="coerce")
            df["recovery_slope_5"] = s.diff().rolling(5, min_periods=1).mean()
        else:
            df["recovery_slope_5"] = 0.0

        if "process_drift_score" in df.columns:
            s = pd.to_numeric(df["process_drift_score"], errors="coerce").abs()
            df["drift_abs_roll7"] = s.rolling(7, min_periods=1).mean()
        else:
            df["drift_abs_roll7"] = 0.0

        return df

    # ─────────────────────────────────────────────────────────────────────
    def align_to_model(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build the final feature matrix aligned to the trained model's
        expected column order. Missing columns are added as NaN.
        Uses pd.concat for performance (avoids DataFrame fragmentation).
        """
        missing = [c for c in self.expected_feature_cols if c not in df.columns]
        if missing:
            logger.info(f"    Missing model features filled with NaN (n={len(missing)}): "
                        f"{missing[:5]}{'...' if len(missing)>5 else ''}")

        present_cols = [c for c in self.expected_feature_cols if c in df.columns]
        # Numeric-coerce all present columns in one shot
        X_present = df[present_cols].apply(pd.to_numeric, errors="coerce")
        # Build NaN frame for missing columns in one shot
        if missing:
            X_missing = pd.DataFrame(np.nan, index=df.index, columns=missing)
            X = pd.concat([X_present, X_missing], axis=1)
        else:
            X = X_present
        # Reindex to enforce exact training column order
        return X[self.expected_feature_cols].copy()
