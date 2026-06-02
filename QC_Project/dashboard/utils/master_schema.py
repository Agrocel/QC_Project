"""
master_schema.py
================
Canonical master DataFrame normalization — single preprocessing layer
applied immediately after ``load_dashboard_data()`` and before any page
or validator touches the frame.

Every page must consume data that has passed through
``normalize_master_dataframe()``.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Optional

import numpy as np
import pandas as pd

from .metrics import RISK_LEVELS

logger = logging.getLogger("dashboard.master_schema")

# Aliases seen in legacy exports / advanced EDA — mapped to canonical labels.
_RISK_ALIASES = {
    "SAFE": "LOW",
    "LOW RISK": "LOW",
    "MODERATE": "MEDIUM",
    "MODERATE RISK": "MEDIUM",
    "MEDIUM RISK": "MEDIUM",
    "HIGH RISK": "HIGH",
    "AT RISK": "HIGH",
    "AT_RISK": "HIGH",
    "WARNING": "MEDIUM",
    "CRITICAL RISK": "CRITICAL",
}

_CANONICAL_STAGES = {
    "mix salt": "Mix Salt",
    "mixsalt": "Mix Salt",
    "nacl": "NaCl",
    "nacl stream": "NaCl",
    "granules": "Granules",
    "mother liquor": "Mother Liquor",
    "motherliquor": "Mother Liquor",
    "fco dry sopm": "FCO DRY SOPM",
    "fco": "FCO DRY SOPM",
}


def normalize_risk_label(value: object) -> Optional[str]:
    """Map any risk string to LOW | MEDIUM | HIGH | CRITICAL."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().upper()
    if s in RISK_LEVELS:
        return s
    return _RISK_ALIASES.get(s)


def normalize_process_stage(value: object) -> Optional[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    raw = str(value).strip()
    key = raw.lower()
    if key in _CANONICAL_STAGES:
        return _CANONICAL_STAGES[key]
    return raw


def _synthetic_batch_id(row: pd.Series) -> str:
    """Deterministic batch id when upstream CSV lacks batch_id."""
    parts = [
        str(row.get("normalized_date", "")),
        str(row.get("process_stage", "")),
        str(row.get("season", "")),
    ]
    digest = hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()[:12]
    return f"BATCH_{digest}"


def normalize_master_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize the inference master dataset in-place (returns a copy).

    Steps
    -----
    1. Parse ``normalized_date`` with ``dayfirst=True`` (Indian lab formats).
    2. Drop future-dated rows.
    3. Ensure ``batch_id`` exists.
    4. Normalize ``PROCESS_RISK_LEVEL`` to canonical vocabulary.
    5. Normalize ``process_stage`` strings.
    6. Derive calendar columns from validated dates.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()

    if "normalized_date" in out.columns:
        out["normalized_date"] = pd.to_datetime(
            out["normalized_date"], errors="coerce", dayfirst=True, format="mixed",
        )
        future_cutoff = pd.Timestamp.now().normalize()
        future_mask = out["normalized_date"] > future_cutoff
        n_future = int(future_mask.sum())
        if n_future > 0:
            logger.warning(
                "[normalize_master] Dropping %d future-dated rows.", n_future,
            )
            out = out.loc[~future_mask].reset_index(drop=True)

        out["date_only"]  = out["normalized_date"].dt.date
        out["year"]       = out["normalized_date"].dt.year
        out["month"]      = out["normalized_date"].dt.month
        out["month_name"] = out["normalized_date"].dt.strftime("%b %Y")

    if "batch_id" not in out.columns or out["batch_id"].isna().all():
        out["batch_id"] = out.apply(_synthetic_batch_id, axis=1)
    else:
        out["batch_id"] = out["batch_id"].astype(str).str.strip()
        missing = out["batch_id"].isin(["", "nan", "None", "none"])
        if missing.any():
            out.loc[missing, "batch_id"] = out.loc[missing].apply(
                _synthetic_batch_id, axis=1,
            )

    if "PROCESS_RISK_LEVEL" in out.columns:
        mapped = out["PROCESS_RISK_LEVEL"].map(normalize_risk_label)
        unknown = mapped.isna() & out["PROCESS_RISK_LEVEL"].notna()
        if unknown.any():
            n_unk = int(unknown.sum())
            logger.warning(
                "[normalize_master] %d rows had non-canonical risk labels; "
                "defaulting to LOW.", n_unk,
            )
        # Only fill missing risk labels for stages that the FCO classifier
        # actually scores. Upstream stages (Mix Salt, Mother Liquor) have
        # no FCO prediction and must NOT be coerced into "LOW" — that
        # would inflate the LOW slice of the risk donut and corrupt the
        # at-risk percentage on Overview.
        scored_stages = {"FCO DRY SOPM", "Dry SOPM", "Granules"}
        if "process_stage" in out.columns:
            stage = out["process_stage"].astype(str)
            scored_mask = stage.isin(scored_stages)
            mapped = mapped.where(~scored_mask | mapped.notna(), other="LOW")
            mapped = mapped.where(scored_mask | mapped.notna(), other=pd.NA)
            out["PROCESS_RISK_LEVEL"] = mapped
        else:
            out["PROCESS_RISK_LEVEL"] = mapped.fillna("LOW")

    if "process_stage" in out.columns:
        out["process_stage"] = out["process_stage"].map(normalize_process_stage)
        
        # Split FCO DRY SOPM into FCO DRY SOPM vs Dry SOPM using process_type / source_sheet
        pre_fco_mask = pd.Series(False, index=out.index)
        if "process_type" in out.columns:
            pre_fco_mask |= (out["process_stage"] == "FCO DRY SOPM") & (out["process_type"] == "Pre-FCO Dry SOPM")
        for col in ["source_sheet", "Source_Sheet"]:
            if col in out.columns:
                sheet_lower = out[col].astype(str).str.lower()
                pre_fco_mask |= (out["process_stage"] == "FCO DRY SOPM") & (sheet_lower.str.contains("dry") & ~sheet_lower.str.contains("fco"))
        
        out.loc[pre_fco_mask, "process_stage"] = "Dry SOPM"

    if "season" in out.columns:
        out["season"] = out["season"].astype(str).str.strip().str.title()
        out["season"] = out["season"].replace({"Monsoon": "Monsoon"})

    return out.reset_index(drop=True)
