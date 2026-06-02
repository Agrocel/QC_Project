"""
schema_mapper.py — Phase 5
Normalize raw column headers into canonical schema names using
rule-based fuzzy matching.
"""

# PEP 563 — defer annotation evaluation so PEP 604 unions work on Python 3.9.
from __future__ import annotations

import re
from rapidfuzz import process as rfprocess, fuzz

# ---------------------------------------------------------------------------
# Canonical schemas per process
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Process-specific schema TIGHTENING (per industrial spec).
#
# Only canonical columns listed below are retained for each process.
# Anything else extracted from the raw sheets is dropped during schema
# mapping → output is compact, ML-ready, and free of irrelevant columns.
# ---------------------------------------------------------------------------

CANONICAL_SCHEMAS: dict[str, list[str]] = {
    "Mix Salt": [
        "Date",
        "Batch Number",
        "Sample ID",
        "Calcium (%)",
        "Magnesium (%)",
        "Potassium (%)",
        "Chloride (%)",
        "Sulphate (%)",
        "Calcium Sulphate (%)",
        "Magnesium Sulphate (%)",
        "Potassium Chloride (%)",
        "Magnesium Chloride (%)",
        "Sodium Chloride (%)",
        "Insoluble Matter (%)",
    ],
    "NaCl": [
        "Date",
        "Batch Number",
        "Sample ID",
        "Calcium (%)",
        "Magnesium (%)",
        "Potassium (%)",
        "Chloride (%)",
        "Sulphate (%)",
        "Calcium Sulphate (%)",
        "Magnesium Sulphate (%)",
        "Potassium Sulphate (%)",
        "Magnesium Chloride (%)",
        "Sodium Chloride (%)",
    ],
    "ML": [
        "Date",
        "Batch Number",
        "Sample ID",
        "Calcium (%)",
        "Magnesium (%)",
        "Potassium (%)",
        "Chloride (%)",
        "Sulphate (%)",
        "Calcium Sulphate (%)",
        "Magnesium Sulphate (%)",
        "Potassium Sulphate (%)",
        "Magnesium Chloride (%)",
        "Sodium Chloride (%)",
        "Specific Gravity",
    ],
    "Dry SOPM": [
        "Date",
        "Batch Number",
        "Sample ID",
        "Calcium (%)",
        "Magnesium (%)",
        "Potassium (%)",
        "Chloride (%)",
        "Sulphate (%)",
        "Calcium Sulphate (%)",
        "Magnesium Sulphate (%)",
        "Potassium Sulphate (%)",
        "Sodium Chloride (%)",
        "Moisture (%)",
        "Insoluble Matter (%)",
        "K2O (%)",
        "MgO (%)",
    ],
    "FCO Dry SOPM": [
        "Date",
        "Batch Number",
        "Sample ID",
        "Calcium (%)",
        "Magnesium (%)",
        "Potassium (%)",
        "Chloride (%)",
        "Sulphate (%)",
        "Calcium Sulphate (%)",
        "Magnesium Sulphate (%)",
        "Potassium Sulphate (%)",
        "Sodium Chloride (%)",
        "Moisture (%)",
        "Insoluble Matter (%)",
        "K2O (%)",
        "MgO (%)",
    ],
    "Granules": [
        "Date",
        "Batch Number",
        "Sample ID",
        "Calcium (%)",
        "Magnesium (%)",
        "Potassium (%)",
        "Chloride (%)",
        "Sulphate (%)",
        "Calcium Sulphate (%)",
        "Magnesium Sulphate (%)",
        "Potassium Sulphate (%)",
        "Sodium Chloride (%)",
        "Moisture (%)",
        "Insoluble Matter (%)",
        "K2O (%)",
        "MgO (%)",
        "Bulk Density",
    ],
}

# ---------------------------------------------------------------------------
# Alias map: raw header patterns → canonical name
# Order matters — more specific patterns first
# ---------------------------------------------------------------------------

ALIAS_MAP: list[tuple[re.Pattern, str]] = [
    # Date / Batch / Sample
    (re.compile(r"^date$", re.I), "Date"),
    (re.compile(r"^(batch\s*(no\.?|number|#)?|b\.?no\.?)$", re.I), "Batch Number"),
    (re.compile(r"^(sample\s*(id|no\.?|#)?|sr\.?\s*no\.?)$", re.I), "Sample ID"),

    # Calcium
    (re.compile(r"^ca\s*%?$", re.I), "Calcium (%)"),
    (re.compile(r"^calcium\s*\(?%?\)?$", re.I), "Calcium (%)"),

    # Magnesium
    (re.compile(r"^mg\s*%?$", re.I), "Magnesium (%)"),
    (re.compile(r"^magnesium\s*\(?%?\)?$", re.I), "Magnesium (%)"),

    # Potassium (elemental)
    (re.compile(r"^k\s*%?$", re.I), "Potassium (%)"),
    (re.compile(r"^potassium\s*\(?%?\)?$", re.I), "Potassium (%)"),

    # Chloride (elemental)
    (re.compile(r"^cl\s*%?$", re.I), "Chloride (%)"),
    (re.compile(r"^chloride\s*\(?%?\)?$", re.I), "Chloride (%)"),

    # Sulphate (elemental)
    (re.compile(r"^so4\s*%?$", re.I), "Sulphate (%)"),
    (re.compile(r"^sulphate?\s*\(?%?\)?$", re.I), "Sulphate (%)"),
    (re.compile(r"^sulfate?\s*\(?%?\)?$", re.I), "Sulphate (%)"),

    # Calcium Sulphate
    (re.compile(r"^caso4\s*%?$", re.I), "Calcium Sulphate (%)"),
    (re.compile(r"^calcium\s*sul[fp]hate?\s*\(?%?\)?$", re.I), "Calcium Sulphate (%)"),

    # Magnesium Sulphate
    (re.compile(r"^mgso4\s*%?$", re.I), "Magnesium Sulphate (%)"),
    (re.compile(r"^magnesium\s*sul[fp]hate?\s*\(?%?\)?$", re.I), "Magnesium Sulphate (%)"),

    # Potassium Sulphate — must come BEFORE generic Potassium Chloride
    (re.compile(r"^k2so4\s*%?$", re.I), "Potassium Sulphate (%)"),
    (re.compile(r"^potassium\s*sul[fp]hate?\s*\(?%?\)?$", re.I), "Potassium Sulphate (%)"),

    # Potassium Chloride
    (re.compile(r"^kcl\s*%?$", re.I), "Potassium Chloride (%)"),
    (re.compile(r"^kcl\s+%?$", re.I), "Potassium Chloride (%)"),
    (re.compile(r"^potassium\s*chloride\s*\(?%?\)?$", re.I), "Potassium Chloride (%)"),

    # Magnesium Chloride
    (re.compile(r"^mgcl2?\s*%?$", re.I), "Magnesium Chloride (%)"),
    (re.compile(r"^magnesium\s*chloride\s*\(?%?\)?$", re.I), "Magnesium Chloride (%)"),

    # Sodium Chloride
    (re.compile(r"^nacl\s*%?$", re.I), "Sodium Chloride (%)"),
    (re.compile(r"^sodium\s*chloride\s*\(?%?\)?$", re.I), "Sodium Chloride (%)"),

    # Insoluble Matter — "Water in-" and "Water in-soluble" are insoluble matter in SOPM context
    (re.compile(r"^insol(uble)?\s*(matter)?\s*\(?%?\)?$", re.I), "Insoluble Matter (%)"),
    (re.compile(r"^i\.?\s*m\.?\s*%?$", re.I), "Insoluble Matter (%)"),
    (re.compile(r"^water\s*in[-\s]?(soluble)?\s*\(?%?\)?$", re.I), "Insoluble Matter (%)"),
    (re.compile(r"^w\.?\s*i\.?\s*%?$", re.I), "Insoluble Matter (%)"),

    # Specific Gravity — all variants found in raw data
    (re.compile(r"^sp\.?\s*gr\.?\s*(gm[/\\]ml)?$", re.I), "Specific Gravity"),
    (re.compile(r"^spgr\s*(gm[/\\]ml)?$", re.I), "Specific Gravity"),
    (re.compile(r"^specific\s*gravity$", re.I), "Specific Gravity"),
    (re.compile(r"^s\.?\s*g\.?$", re.I), "Specific Gravity"),
    (re.compile(r"^gm[/\\]ml$", re.I), "Specific Gravity"),

    # Raw Water
    (re.compile(r"^raw\s*water\s*\(?kl?\)?$", re.I), "Raw Water (KL)"),
    (re.compile(r"^r\.?\s*w\.?\s*\(?kl?\)?$", re.I), "Raw Water (KL)"),
    (re.compile(r"^water\s*\(?kl?\)?$", re.I), "Raw Water (KL)"),

    # Quantity
    (re.compile(r"^qty\.?\s*\(?mt?\)?$", re.I), "Quantity (MT)"),
    (re.compile(r"^quantity\s*\(?mt?\)?$", re.I), "Quantity (MT)"),
    (re.compile(r"^q\.?\s*\(?mt?\)?$", re.I), "Quantity (MT)"),

    # K2O
    (re.compile(r"^k2o\s*%?$", re.I), "K2O (%)"),
    (re.compile(r"^potassium\s*oxide\s*\(?%?\)?$", re.I), "K2O (%)"),

    # MgO
    (re.compile(r"^mgo\s*%?$", re.I), "MgO (%)"),
    (re.compile(r"^magnesium\s*oxide\s*\(?%?\)?$", re.I), "MgO (%)"),

    # Moisture
    (re.compile(r"^moisture\s*%?$", re.I), "Moisture (%)"),
    (re.compile(r"^moisture\s*\(?%?\)?$", re.I), "Moisture (%)"),
    (re.compile(r"^m\.?\s*c\.?\s*%?$", re.I), "Moisture (%)"),

    # Bulk Density — B.D, B.D %, BD, Bulk Density
    (re.compile(r"^b\.?\s*d\.?\s*%?$", re.I), "Bulk Density"),
    (re.compile(r"^bulk\s*density$", re.I), "Bulk Density"),
    (re.compile(r"^bd\s*%?$", re.I), "Bulk Density"),
]


_TITLE_PATTERN = re.compile(
    r"(analysis\s*data|analysis\s+report|data\s+\w+\s*[-–]\s*\d{4})",
    re.I,
)

# Chemistry keywords that confirm a row is a real header
_HEADER_KEYWORDS = {
    "date", "batch", "ca%", "mg%", "k%", "cl%", "so4%", "nacl%",
    "k2so4%", "caso4%", "mgso4%", "mgcl2%", "moisture%", "k2o%", "mgo%",
    "sample", "spgr", "batch no",
}


def _row_looks_like_header(row_values: list) -> bool:
    """Return True if a data row contains chemistry column names."""
    hits = 0
    for v in row_values:
        if v is None:
            continue
        token = str(v).strip().lower()
        if token in _HEADER_KEYWORDS:
            hits += 1
    return hits >= 3


def _recover_buried_header(df: "pd.DataFrame") -> "pd.DataFrame":
    """
    Detect the stacked-month layout used in 2022-23 / 2023-24 xlsx files:
      - Column names are title strings like 'NaCl Analysis Data Month-Year'
      - Row 0 contains the real chemistry header (Date, BATCH NO, Ca%, ...)
      - Row 1+ contains the actual data

    When detected, promote row 0 to column names and drop it from data.
    """
    import pandas as pd
    import numpy as np

    if df.empty:
        return df

    # Check if current column names look like title strings
    title_cols = sum(
        1 for c in df.columns if _TITLE_PATTERN.search(str(c))
    )
    if title_cols < (len(df.columns) // 2):
        return df  # Not a title-header table

    # Check if row 0 looks like a real chemistry header
    row0 = list(df.iloc[0])
    if not _row_looks_like_header(row0):
        return df

    # Promote row 0 to column names
    new_cols: list[str] = []
    seen: dict[str, int] = {}
    for v in row0:
        name = str(v).strip() if v is not None and str(v).strip() not in ("", "nan", "None") else f"_col_{len(new_cols)}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        new_cols.append(name)

    df = df.iloc[1:].copy()
    df.columns = new_cols
    df = df.reset_index(drop=True)

    # Replace dash/empty placeholders
    df.replace({"-": np.nan, "—": np.nan, "--": np.nan}, inplace=True)

    return df


def _strip_suffix(col: str) -> str:
    """Remove trailing .1 .2 etc. added by pandas for duplicate columns."""
    return re.sub(r"\.\d+$", "", col).strip()


def _map_single_column(raw: str) -> str | None:
    """
    Map a single raw column name to its canonical name.
    Returns None if no mapping found.
    """
    cleaned = _strip_suffix(raw).strip()

    # Direct alias match
    for pattern, canonical in ALIAS_MAP:
        if pattern.match(cleaned):
            return canonical

    # Fuzzy fallback against all canonical names (threshold 80)
    all_canonical = list({c for schema in CANONICAL_SCHEMAS.values() for c in schema})
    match, score, _ = rfprocess.extractOne(
        cleaned, all_canonical, scorer=fuzz.token_sort_ratio
    )
    if score >= 80:
        return match

    return None


def map_schema(df: "pd.DataFrame", process: str) -> "pd.DataFrame":
    """
    Rename columns of df to canonical names for the given process.
    Drops columns that don't map to the process schema.
    Reorders columns to match canonical order.
    """
    import pandas as pd

    # Recover buried real header from stacked-month title layout
    df = _recover_buried_header(df)

    canonical_for_process = CANONICAL_SCHEMAS.get(process, [])

    rename_map: dict[str, str] = {}
    for col in df.columns:
        mapped = _map_single_column(col)
        if mapped and mapped not in rename_map.values():
            rename_map[col] = mapped

    df = df.rename(columns=rename_map)

    # Keep only columns that are in the canonical schema for this process
    keep = [c for c in canonical_for_process if c in df.columns]

    if not keep:
        return df

    return df[keep]
