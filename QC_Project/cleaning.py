"""
cleaning.py — Phase 7 & 8
Data cleaning: remove junk rows, normalize dates, clean numeric values.
"""

# PEP 563 — defer annotation evaluation so PEP 604 union syntax (``X | None``)
# works under Python 3.9 (the dashboard's ``.venv`` runtime).
from __future__ import annotations

import re
import warnings
from datetime import datetime, date

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Date normalization (Phase 8)
# ---------------------------------------------------------------------------

# Excel serial date epoch
EXCEL_EPOCH = datetime(1899, 12, 30)

# Date patterns to try in order
DATE_FORMATS = [
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y",
    "%Y/%m/%d", "%Y-%m-%d",
    "%d/%m/%y", "%d-%m-%y",
    "%d %b %Y", "%d %B %Y",
    "%b %d, %Y", "%B %d, %Y",
    "%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S",
    "%d-%m-%Y %H:%M:%S", "%d.%m.%Y %H:%M:%S",
]

# Regex to detect obvious typos in year (e.g. 2027 when data is from 2021)
YEAR_RANGE = (2015, 2030)


def _excel_serial_to_date(serial: float) -> datetime | None:
    """Convert Excel serial number to datetime."""
    try:
        n = int(serial)
        if n < 1 or n > 60000:
            return None
        return EXCEL_EPOCH + pd.Timedelta(days=n)
    except Exception:
        return None


def _parse_date(val) -> str | None:
    """
    Parse a date value from any common format.
    Returns 'DD-MM-YYYY' string or None.
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None

    # Already a datetime/date object
    if isinstance(val, (datetime, date, pd.Timestamp)):
        try:
            dt = pd.Timestamp(val)
            year = dt.year
            if YEAR_RANGE[0] <= year <= YEAR_RANGE[1]:
                return dt.strftime("%d-%m-%Y")
        except Exception:
            pass
        return None

    val_str = str(val).strip()

    # Empty or placeholder
    if not val_str or val_str in ("-", "—", "N/A", "n/a", "nan", "None"):
        return None

    # Excel serial number stored as string
    try:
        serial = float(val_str.replace(",", ""))
        if 30000 < serial < 50000:  # plausible Excel date range
            dt = _excel_serial_to_date(serial)
            if dt:
                return dt.strftime("%d-%m-%Y")
    except ValueError:
        pass

    # Try known string formats
    for fmt in DATE_FORMATS:
        try:
            dt = datetime.strptime(val_str, fmt)
            year = dt.year
            if YEAR_RANGE[0] <= year <= YEAR_RANGE[1]:
                return dt.strftime("%d-%m-%Y")
        except ValueError:
            continue

    # Partial date like "15/04" — skip
    return None


def _parse_date_with_batch(val, batch_val) -> str | None:
    """
    Parse a date value, using the Batch Number (format NNN/YY/MM) to resolve
    ambiguity where day and month were swapped by Excel (e.g. parsed as MM/DD/YYYY
    instead of DD/MM/YYYY).
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None

    # Parse batch year and month if present
    batch_year = None
    batch_month = None
    if batch_val is not None and not (isinstance(batch_val, float) and np.isnan(batch_val)):
        batch_str = str(batch_val).strip()
        match = re.match(r"^\d{3}/(\d{2})/(\d{2})$", batch_str)
        if match:
            batch_year = 2000 + int(match.group(1))
            batch_month = int(match.group(2))

    # Helper to check match
    def matches_batch(y, m):
        return (batch_year is None or y == batch_year) and (batch_month is None or m == batch_month)

    # 1. Already a datetime/date object (or Timestamp)
    if isinstance(val, (datetime, date, pd.Timestamp)):
        try:
            dt = pd.Timestamp(val)
            year, month, day = dt.year, dt.month, dt.day
            if YEAR_RANGE[0] <= year <= YEAR_RANGE[1]:
                if matches_batch(year, month):
                    return dt.strftime("%d-%m-%Y")
                # Swap day and month if it makes the month match the batch month
                if day <= 12 and matches_batch(year, day):
                    return f"{month:02d}-{day:02d}-{year:04d}"
                return dt.strftime("%d-%m-%Y")
        except Exception:
            pass
        return None

    val_str = str(val).strip()
    if not val_str or val_str in ("-", "—", "N/A", "n/a", "nan", "None", "Date", "DATE"):
        return None

    # Excel serial number stored as string
    try:
        serial = float(val_str.replace(",", ""))
        if 30000 < serial < 50000:
            dt = _excel_serial_to_date(serial)
            if dt:
                year, month, day = dt.year, dt.month, dt.day
                if YEAR_RANGE[0] <= year <= YEAR_RANGE[1]:
                    if matches_batch(year, month):
                        return dt.strftime("%d-%m-%Y")
                    if day <= 12 and matches_batch(year, day):
                        return f"{month:02d}-{day:02d}-{year:04d}"
                    return dt.strftime("%d-%m-%Y")
    except ValueError:
        pass

    # Try known string formats
    for fmt in DATE_FORMATS:
        try:
            dt = datetime.strptime(val_str, fmt)
            year, month, day = dt.year, dt.month, dt.day
            if YEAR_RANGE[0] <= year <= YEAR_RANGE[1]:
                if matches_batch(year, month):
                    return dt.strftime("%d-%m-%Y")
                if day <= 12 and matches_batch(year, day):
                    return f"{month:02d}-{day:02d}-{year:04d}"
                return dt.strftime("%d-%m-%Y")
        except ValueError:
            continue

    return None


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the 'Date' column to DD-MM-YYYY strings, resolving ambiguities using Batch Number."""
    if "Date" not in df.columns:
        return df
    df = df.copy()
    if "Batch Number" in df.columns:
        df["Date"] = df.apply(
            lambda r: _parse_date_with_batch(r["Date"], r["Batch Number"]),
            axis=1
        )
    else:
        df["Date"] = df["Date"].apply(_parse_date)
    return df


# ---------------------------------------------------------------------------
# Numeric cleaning
# ---------------------------------------------------------------------------

def _clean_numeric(val) -> float | None:
    """Convert a cell value to float, returning None on failure."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s or s in ("-", "—", "N/A", "n/a", "nan", "None", "#VALUE!", "########"):
        return None
    # Remove commas, percent signs, trailing units
    s = re.sub(r"[,%]", "", s)
    s = re.sub(r"\s*(kg|mt|kl|l|g|ml)\s*$", "", s, flags=re.I)
    try:
        return float(s)
    except ValueError:
        return None


def clean_numeric_columns(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    """Convert specified columns to numeric, coercing errors to NaN."""
    df = df.copy()
    for col in numeric_cols:
        if col in df.columns:
            df[col] = df[col].apply(_clean_numeric)
    return df


# ---------------------------------------------------------------------------
# Row-level cleaning
# ---------------------------------------------------------------------------

# Patterns for rows to discard
_JUNK_PATTERNS = [
    re.compile(r"^\s*(specification|spec\.?)\s*$", re.I),
    re.compile(r"^\s*average\s*$", re.I),
    re.compile(r"^\s*avg\.?\s*$", re.I),
    re.compile(r"^\s*total\s*$", re.I),
    re.compile(r"^\s*std\.?\s*(dev\.?)?\s*$", re.I),
    re.compile(r"^\s*min\.?\s*$", re.I),
    re.compile(r"^\s*max\.?\s*$", re.I),
    re.compile(r"^\s*remarks?\s*$", re.I),
    re.compile(r"^\s*note\s*$", re.I),
    re.compile(r"^\s*month\s*$", re.I),
    re.compile(r"^\s*year\s*$", re.I),
]

# Strict header-repeat tokens: if any of these appear as a CELL VALUE the
# row is a duplicated header band (e.g. SAMPLE ID column contains the
# literal string "SAMPLE ID") and must be discarded.
_HEADER_REPEAT_TOKENS = {
    "sample id", "sample no", "sample no.", "sample#", "sr no", "sr.no", "sr no.",
    "date", "batch no", "batch no.", "batch number", "batch#",
    "ca%", "mg%", "k%", "cl%", "so4%", "caso4%", "mgso4%", "kcl", "kcl%",
    "mgcl2%", "nacl%", "insoluble", "k2so4%", "k2o%", "mgo%", "moisture%",
    "spgr", "sp.gr", "specific gravity",
    "calcium (%)", "magnesium (%)", "potassium (%)", "chloride (%)",
    "sulphate (%)", "calcium sulphate (%)", "magnesium sulphate (%)",
    "potassium chloride (%)", "potassium sulphate (%)",
    "magnesium chloride (%)", "sodium chloride (%)", "insoluble matter (%)",
    "moisture (%)", "k2o (%)", "mgo (%)",
}

# Cells that look like headers regardless of which column they appear in
def _is_header_token(val: str) -> bool:
    s = val.strip().lower()
    if not s:
        return False
    return s in _HEADER_REPEAT_TOKENS


def _row_is_repeated_header(row: pd.Series) -> bool:
    """True if ≥50% of non-empty cells in the row are header tokens."""
    non_empty = [str(v).strip() for v in row
                 if v is not None and str(v).strip() not in ("", "nan", "None")]
    if not non_empty:
        return False
    hits = sum(1 for v in non_empty if _is_header_token(v))
    if hits == 0:
        return False
    # If any IDENTITY column literally contains "BATCH NO", "DATE", "SAMPLE ID"
    # this is an unambiguous duplicated header — drop unconditionally.
    return hits >= max(2, len(non_empty) // 2)


def _is_junk_row(row: pd.Series) -> bool:
    """Return True if the row should be discarded."""
    non_null = [str(v).strip() for v in row if v is not None and str(v).strip() not in ("", "nan", "None")]
    if not non_null:
        return True  # fully empty

    first = non_null[0]
    for pat in _JUNK_PATTERNS:
        if pat.match(first):
            return True

    # Row where all non-null values are identical (formatting band)
    unique = set(non_null)
    if len(unique) == 1 and len(non_null) > 2:
        return True

    # Row that looks like a repeated header (cell values match schema tokens)
    if _row_is_repeated_header(row):
        return True

    return False


def remove_junk_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove empty, metadata, summary, formatting and repeated-header rows."""
    df = df.copy()
    mask = df.apply(_is_junk_row, axis=1)
    df = df[~mask].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Strict identity-cell repeated-header rejection
# ---------------------------------------------------------------------------

_IDENTITY_HEADER_LITERALS = {
    "batch number": {"batch no", "batch no.", "batch number", "batch#",
                     "batchno", "b.no", "b.no."},
    "date":         {"date"},
    "sample id":    {"sample id", "sample no", "sample no.", "sample#",
                     "sr no", "sr.no", "sr no.", "sr. no.", "sample"},
}


def _identity_cell_is_header(col: str, val) -> bool:
    """True if the identity cell literally contains its own header token."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    s = str(val).strip().lower()
    if not s:
        return False
    key = col.strip().lower()
    bucket = _IDENTITY_HEADER_LITERALS.get(key, set())
    return s in bucket


def reject_identity_header_repeats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where ANY identity column (Batch Number / Date / Sample ID)
    literally contains its own header text — these are duplicated header
    bands disguised as data rows (e.g. Batch Number == 'BATCH NO').
    """
    if df.empty:
        return df

    identity_cols = [c for c in ("Batch Number", "Date", "Sample ID")
                     if c in df.columns]
    if not identity_cols:
        return df

    mask_drop = pd.Series([False] * len(df), index=df.index)
    for col in identity_cols:
        mask_drop |= df[col].apply(lambda v, c=col: _identity_cell_is_header(c, v))

    dropped = int(mask_drop.sum())
    if dropped:
        print(f"    [HEADER-REPEAT] dropped {dropped} identity-header rows.")
    return df[~mask_drop].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Valid-row rule: real batch + date + ≥2 chemistry values
# ---------------------------------------------------------------------------

import re as _re
_BATCH_PATTERN = _re.compile(r"^\d{3}/\d{2}/\d{2}$")


def _has_real_batch(val) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", ""):
        return False
    return bool(_BATCH_PATTERN.match(s))


def _has_real_date(val) -> bool:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "date"):
        return False
    return True


def enforce_valid_row_rule(df: pd.DataFrame, process: str,
                            min_chemistry: int = 2) -> pd.DataFrame:
    """
    A valid analytical row must satisfy ALL of:
      • Real batch number  (matches NNN/YY/MM)
      • Real date          (non-empty, not 'DATE')
      • ≥ `min_chemistry` non-null numeric values in chemistry columns

    Rows that don't satisfy this are dropped. Chemistry columns are
    everything except identity columns (Date / Batch Number / Sample ID).
    """
    if df.empty:
        return df

    identity = {"Date", "Batch Number", "Sample ID"}
    chem_cols = [c for c in df.columns if c not in identity]

    has_batch = df["Batch Number"].apply(_has_real_batch) if "Batch Number" in df.columns \
                else pd.Series([True] * len(df), index=df.index)
    has_date  = df["Date"].apply(_has_real_date) if "Date" in df.columns \
                else pd.Series([True] * len(df), index=df.index)

    if chem_cols:
        chem_counts = df[chem_cols].apply(
            lambda s: pd.to_numeric(s, errors="coerce").notna()
        ).sum(axis=1)
        has_chem = chem_counts >= min_chemistry
    else:
        has_chem = pd.Series([True] * len(df), index=df.index)

    keep = has_batch & has_date & has_chem
    dropped = int((~keep).sum())
    if dropped:
        print(f"    [VALID-ROW] {process}: dropped {dropped} rows "
              f"(missing batch/date/<{min_chemistry} chem values).")
    return df[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Row-quality filter (>80% chemistry null OR <2 chemistry non-null)
# ---------------------------------------------------------------------------

def filter_low_quality_rows(df: pd.DataFrame, process: str) -> pd.DataFrame:
    """Drop rows whose chemistry columns are mostly null (>80% null)."""
    if df.empty:
        return df
    identity = {"Date", "Batch Number", "Sample ID"}
    chem_cols = [c for c in df.columns if c not in identity]
    if not chem_cols:
        return df

    coerced = df[chem_cols].apply(lambda s: pd.to_numeric(s, errors="coerce"))
    non_null_per_row = coerced.notna().sum(axis=1)
    null_ratio = 1.0 - (non_null_per_row / len(chem_cols))
    keep = (null_ratio <= 0.80) & (non_null_per_row >= 2)
    dropped = int((~keep).sum())
    if dropped:
        print(f"    [ROW-QUALITY] {process}: dropped {dropped} sparse rows.")
    return df[keep].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Column cleaning
# ---------------------------------------------------------------------------

def remove_empty_columns(df: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """Drop columns where more than `threshold` fraction of values are null."""
    min_non_null = int((1 - threshold) * len(df))
    df = df.dropna(axis=1, thresh=max(1, min_non_null))
    return df


def remove_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate columns (keep first occurrence)."""
    seen: set[str] = set()
    keep: list[str] = []
    for col in df.columns:
        if col not in seen:
            seen.add(col)
            keep.append(col)
    return df[keep]


# ---------------------------------------------------------------------------
# Full cleaning pipeline for a single DataFrame
# ---------------------------------------------------------------------------

# Columns that should be numeric for each process
NUMERIC_COLS_BY_PROCESS: dict[str, list[str]] = {
    "Mix Salt": [
        "Calcium (%)", "Magnesium (%)", "Potassium (%)", "Chloride (%)",
        "Sulphate (%)", "Calcium Sulphate (%)", "Magnesium Sulphate (%)",
        "Potassium Chloride (%)", "Magnesium Chloride (%)", "Sodium Chloride (%)",
        "Insoluble Matter (%)", "Quantity (MT)",
    ],
    "NaCl": [
        "Calcium (%)", "Magnesium (%)", "Potassium (%)", "Chloride (%)",
        "Sulphate (%)", "Calcium Sulphate (%)", "Magnesium Sulphate (%)",
        "Potassium Sulphate (%)", "Magnesium Chloride (%)", "Sodium Chloride (%)",
        "Insoluble Matter (%)",
    ],
    "ML": [
        "Calcium (%)", "Magnesium (%)", "Potassium (%)", "Chloride (%)",
        "Sulphate (%)", "Calcium Sulphate (%)", "Magnesium Sulphate (%)",
        "Potassium Sulphate (%)", "Magnesium Chloride (%)", "Sodium Chloride (%)",
        "Specific Gravity",
    ],
    "Dry SOPM": [
        "Calcium (%)", "Magnesium (%)", "Potassium (%)", "Chloride (%)",
        "Sulphate (%)", "Calcium Sulphate (%)", "Magnesium Sulphate (%)",
        "Potassium Sulphate (%)", "Sodium Chloride (%)",
        "Moisture (%)", "Insoluble Matter (%)", "K2O (%)", "MgO (%)",
    ],
    "FCO Dry SOPM": [
        "Calcium (%)", "Magnesium (%)", "Potassium (%)", "Chloride (%)",
        "Sulphate (%)", "Calcium Sulphate (%)", "Magnesium Sulphate (%)",
        "Potassium Sulphate (%)", "Sodium Chloride (%)",
        "Moisture (%)", "Insoluble Matter (%)", "K2O (%)", "MgO (%)",
    ],
    "Granules": [
        "Calcium (%)", "Magnesium (%)", "Potassium (%)", "Chloride (%)",
        "Sulphate (%)", "Calcium Sulphate (%)", "Magnesium Sulphate (%)",
        "Potassium Sulphate (%)", "Sodium Chloride (%)",
        "Moisture (%)", "Insoluble Matter (%)", "K2O (%)", "MgO (%)",
        "Bulk Density",
    ],
}


def clean_dataframe(df: pd.DataFrame, process: str) -> pd.DataFrame:
    """
    Full cleaning pipeline for a single process DataFrame.

    Order of operations (all deterministic, no AI):
      1. Drop empty / junk / formatting-band / repeated-header rows.
      2. Drop rows where identity columns literally hold their own header
         (Batch Number == "BATCH NO", Date == "DATE", Sample ID == "SAMPLE ID").
      3. Drop empty + duplicate columns.
      4. Normalize dates → DD-MM-YYYY.
      5. Coerce process-specific numeric columns.
      6. Enforce valid-row rule (real batch + real date + ≥2 chemistry vals).
      7. Drop low-quality rows (>80 % chemistry null).
    """
    df = remove_junk_rows(df)
    df = reject_identity_header_repeats(df)
    df = remove_empty_columns(df)
    df = remove_duplicate_columns(df)
    df = normalize_dates(df)

    numeric_cols = NUMERIC_COLS_BY_PROCESS.get(process, [])
    df = clean_numeric_columns(df, numeric_cols)

    df = enforce_valid_row_rule(df, process, min_chemistry=2)
    df = filter_low_quality_rows(df, process)

    df = df.dropna(how="all").reset_index(drop=True)
    return df
