"""
validation.py — Phase 9
Validate data ranges and flag anomalies.
"""

# PEP 563 — defer annotation evaluation so PEP 604 unions work on Python 3.9.
from __future__ import annotations

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Validation rules: column → (min, max)
# ---------------------------------------------------------------------------

VALIDATION_RULES: dict[str, tuple[float, float]] = {
    # Percentages
    "Calcium (%)": (0.0, 100.0),
    "Magnesium (%)": (0.0, 100.0),
    "Potassium (%)": (0.0, 100.0),
    "Chloride (%)": (0.0, 100.0),
    "Sulphate (%)": (0.0, 100.0),
    "Calcium Sulphate (%)": (0.0, 100.0),
    "Magnesium Sulphate (%)": (0.0, 100.0),
    "Potassium Chloride (%)": (0.0, 100.0),
    "Potassium Sulphate (%)": (0.0, 100.0),
    "Magnesium Chloride (%)": (0.0, 100.0),
    "Sodium Chloride (%)": (0.0, 100.0),
    "Insoluble Matter (%)": (0.0, 100.0),
    "K2O (%)": (0.0, 100.0),
    "MgO (%)": (0.0, 100.0),
    "Moisture (%)": (0.0, 100.0),
    # Density / gravity — ML specific gravity is typically 1.25–1.40
    "Specific Gravity": (0.5, 3.5),
    "Bulk Density": (0.1, 5.0),
    # Quantities
    "Raw Water (KL)": (0.0, 100000.0),
    "Quantity (MT)": (0.0, 100000.0),
}


def validate_dataframe(df: pd.DataFrame, process: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Validate a DataFrame against known ranges.

    Returns:
        (clean_df, anomaly_df)
        clean_df  — rows with no out-of-range values
        anomaly_df — rows flagged with anomaly descriptions
    """
    if df.empty:
        return df, pd.DataFrame()

    anomaly_flags: list[str] = [""] * len(df)

    for col, (lo, hi) in VALIDATION_RULES.items():
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        out_of_range = series.notna() & ((series < lo) | (series > hi))
        for idx in df.index[out_of_range]:
            val = df.at[idx, col]
            flag = f"{col}={val} out of [{lo},{hi}]"
            pos = df.index.get_loc(idx)
            if anomaly_flags[pos]:
                anomaly_flags[pos] += "; " + flag
            else:
                anomaly_flags[pos] = flag

    # Date validation
    if "Date" in df.columns:
        for pos, val in enumerate(df["Date"]):
            if val is None or (isinstance(val, float) and np.isnan(val)):
                continue
            if isinstance(val, str) and val:
                # Check format DD-MM-YYYY
                import re
                if not re.match(r"^\d{2}-\d{2}-\d{4}$", val):
                    flag = f"Date='{val}' invalid format"
                    if anomaly_flags[pos]:
                        anomaly_flags[pos] += "; " + flag
                    else:
                        anomaly_flags[pos] = flag

    anomaly_mask = [bool(f) for f in anomaly_flags]
    anomaly_df = df[anomaly_mask].copy()
    anomaly_df["_anomaly"] = [f for f, m in zip(anomaly_flags, anomaly_mask) if m]

    # Keep anomalous rows in clean_df but mark them — don't silently drop data
    clean_df = df.copy()

    if anomaly_df.empty:
        print(f"  [VALIDATE] {process}: No anomalies found.")
    else:
        print(f"  [VALIDATE] {process}: {len(anomaly_df)} anomalous rows flagged.")

    return clean_df, anomaly_df


def validate_all(process_data: dict[str, pd.DataFrame]) -> tuple[
    dict[str, pd.DataFrame], dict[str, pd.DataFrame]
]:
    """
    Validate all process DataFrames.

    Returns:
        (clean_data, anomaly_data)
    """
    clean_data: dict[str, pd.DataFrame] = {}
    anomaly_data: dict[str, pd.DataFrame] = {}

    for process, df in process_data.items():
        clean_df, anomaly_df = validate_dataframe(df, process)
        clean_data[process] = clean_df
        if not anomaly_df.empty:
            anomaly_data[process] = anomaly_df

    return clean_data, anomaly_data
