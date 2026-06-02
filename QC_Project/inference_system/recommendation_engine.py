"""
recommendation_engine.py
========================
Rule-based industrial recommendation generator. Maps detected drivers,
chemistry deviations, and risk levels into operator-actionable advice.

All thresholds are derived from FCO standards and industrial process
knowledge. No model retraining is involved.
"""

import logging
from typing import List, Dict

import pandas as pd
import numpy as np

logger = logging.getLogger("inference.recommendation_engine")


class RecommendationEngine:
    """
    Generates per-row recommendations based on:
        - PROCESS_RISK_LEVEL
        - failure_probability
        - upstream chemistry deviations
        - season
        - top root-cause drivers
    """

    # Trigger -> recommendation rules. Each rule receives the row Series
    # and returns either a list of recommendation strings or [].
    def __init__(self,
                 fco_standards: Dict[str, float],
                 driver_cache: Dict[int, list] = None):
        self.fco_standards = fco_standards
        # driver_cache: per-row top driver list from RootCauseEngine
        self.driver_cache = driver_cache or {}

    # ─────────────────────────────────────────────────────────────────────
    def generate(self, df_risk: pd.DataFrame, df_feat: pd.DataFrame) -> pd.DataFrame:
        """
        Args:
            df_risk : DataFrame with predictions + risk + warning fields
            df_feat : engineered feature DataFrame
        Returns:
            DataFrame with RECOMMENDATIONS column (joined string) and
            RECOMMENDATION_LIST column (list of strings).
        """
        recs_list = []
        for idx in df_risk.index:
            row_risk = df_risk.loc[idx]
            row_feat = df_feat.loc[idx] if idx in df_feat.index else pd.Series(dtype=float)
            recs = self._build_recs(row_risk, row_feat, idx)
            recs_list.append(recs)

        df_out = df_risk.copy()
        df_out["RECOMMENDATION_LIST"] = recs_list
        df_out["RECOMMENDATIONS"] = ["; ".join(r) if r else "Normal operation — continue monitoring"
                                       for r in recs_list]
        df_out["N_RECOMMENDATIONS"] = [len(r) for r in recs_list]

        n_with = int((df_out["N_RECOMMENDATIONS"] > 0).sum())
        logger.info(f"  Recommendations generated for {n_with}/{len(df_out)} batches")
        return df_out

    # ─────────────────────────────────────────────────────────────────────
    def _build_recs(self, r, f, idx) -> List[str]:
        recs = []
        risk_level = r.get("PROCESS_RISK_LEVEL", "LOW")
        season = str(r.get("season", ""))

        # Pull commonly used values
        moisture  = self._g(f, "moisture_percent")
        nacl      = self._g(f, "nacl_percent")
        mg        = self._g(f, "mg_percent")
        sulphate  = self._g(f, "sulphate_percent")
        insoluble = self._g(f, "insoluble_percent")
        mg_k      = self._g(f, "mg_k_ratio")
        drift     = self._g(f, "drift_abs_roll7") or abs(self._g(f, "process_drift_score") or 0)
        stability = self._g(f, "Stability_Composite") or self._g(f, "batch_stability_score")
        chain     = self._g(f, "Chain_Continuity_Score") or self._g(f, "chain_completeness")
        nacl_eff  = self._g(f, "nacl_removal_efficiency")
        k_eff     = self._g(f, "k_recovery_efficiency")

        # ── Chemistry-driven rules ────────────────────────────────────────
        if moisture is not None and moisture > 0.70:
            recs.append("Increase drying temperature 3-5°C and extend drying cycle "
                        "(upstream moisture above safe operating range)")

        if nacl is not None and nacl > 0.70:
            recs.append("Inspect NaCl rejection at crystallizer — increase wash "
                        "water flow and verify agitation speed")

        if mg is not None and mg > 0.50:
            recs.append("Mg contamination elevated — inspect raw ore quality and "
                        "consider Mg precipitation pre-treatment")

        if sulphate is not None and sulphate > 60:
            recs.append("Sulphate level high — verify K2SO4 crystallization balance "
                        "and operating temperature profile")

        if insoluble is not None and insoluble > 1.0:
            recs.append("Insolubles elevated — inspect raw feed acceptance and "
                        "pre-screening filters")

        if mg_k is not None and mg_k > 0.75:
            recs.append("Mg/K ratio above 0.75 — review ore source batch and "
                        "tighten upstream acceptance criteria")

        # ── Process-control rules ─────────────────────────────────────────
        if stability is not None and stability < 0.45:
            recs.append("Batch stability degraded — schedule maintenance review "
                        "on feed weighing and conveyor systems")

        if drift > 0.025:
            recs.append("Process drift escalating — inspect crystallizer fouling "
                        "and verify temperature profile consistency")

        if chain is not None and chain < 0.60:
            recs.append("Process chain continuity weak — verify all upstream "
                        "stage records are present and timestamps are valid")

        if nacl_eff is not None and nacl_eff < 0.90:
            recs.append("NaCl removal efficiency below 90% — review wash cycle "
                        "and recovery loop balance")

        if k_eff is not None and k_eff < 0.75:
            recs.append("K recovery efficiency declining — inspect upstream "
                        "chemistry feed rates and recovery loop temperature")

        # ── Seasonal context ──────────────────────────────────────────────
        if season == "Monsoon" and moisture is not None and moisture > 0.50:
            recs.append("MONSOON: increase raw material pre-drying capacity and "
                        "tighten moisture monitoring to every 2 hours")
        if season == "Summer" and risk_level in ("HIGH", "CRITICAL"):
            recs.append("SUMMER: optimize evaporation efficiency — typically peak "
                        "season for NaCl rejection")
        if season == "Winter" and mg is not None and mg > 0.45:
            recs.append("WINTER: ore Mg variability typical — increase Mg "
                        "monitoring frequency to 2x per shift")

        # ── Driver-aware addition from root-cause engine ─────────────────
        drivers = self.driver_cache.get(idx, [])
        for d in drivers[:2]:
            feat = d.get("feature", "")
            if "lag1" in feat or "_roll" in feat:
                base_feat = feat.split("_")[0] + "_percent"
                if d.get("z_score", 0) > 1.5:
                    recs.append(f"Trend alert: {base_feat} 7-day trend is "
                                f"abnormally elevated (z={d['z_score']:+.2f})")

        # ── Risk-level escalation guidance ────────────────────────────────
        if risk_level == "CRITICAL":
            recs.append("CRITICAL: place batch on quality hold; perform full "
                        "FCO chemistry verification before release")
        elif risk_level == "HIGH":
            recs.append("HIGH risk: notify shift supervisor and increase QC "
                        "sampling frequency for this and adjacent batches")

        # De-duplicate while preserving order
        seen = set()
        clean = []
        for r_ in recs:
            if r_ not in seen:
                clean.append(r_)
                seen.add(r_)
        return clean

    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _g(series, key):
        if key not in series.index:
            return None
        v = series[key]
        try:
            f = float(v)
            return None if np.isnan(f) else f
        except (TypeError, ValueError):
            return None
