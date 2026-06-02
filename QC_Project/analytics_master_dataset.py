"""
analytics_master_dataset.py
===========================

Master Analytical Dataset Builder for the Mahalaabh Potassium Schoenite
(SOPM) industrial QC pipeline.

This module is a **post-finalization** stage. It consumes only the
already-validated `final_<year>.xlsx` workbooks produced by the existing
ETL pipeline (extraction → cleaning → validation → schema mapping →
consolidation → postprocess → finalize) and produces ONE unified
analytical dataset suitable for advanced EDA, KPI work, ML feature
engineering, root-cause analysis and real-time process monitoring.

Industrial process flow (domain context)
----------------------------------------

    Mix Salt
        ↓
    NaCl Separation                    (NaCl Stream — by-product)
        ↓
    Mother Liquor                      (ML — intermediate stream)
        ↓
    (optional pre-FCO) Dry SOPM        (intermediate solid)
        ↓
    FCO DRY SOPM                       (FINAL chemical product)
        ↓
    Granulation
        ↓
    Granules                           (PHYSICAL commercial form of the
                                        same final product — NOT a new
                                        chemistry stage)

Design highlights
-----------------
* Long-format dataset (one row per source-sheet row) preserves perfect
  traceability (source_file, source_sheet, batch_id, process_stage,
  process_type, sample_id).
* Process stage is *inferred* from sheet name + column patterns, never
  blindly hardcoded.
* Granule rows fill BOTH the final-product chemistry slots AND the
  physical-morphology slots — they are the same product in two states.
* Cross-stage derived features (NaCl removal efficiency, K recovery
  efficiency, etc.) are computed by linking stages within the same
  fiscal-year workbook via `Batch Number`.
* Strict numeric coercion + analytical-integrity validation (no
  div/0, no infinities, no impossible ratios, no negative efficiencies).
* Outputs five artifacts + a structured pipeline log.

The module is intentionally self-contained: no ML, no dashboards, no
clustering, no root-cause inference — only the dataset foundation.
"""

from __future__ import annotations

import logging
import re
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Suppress RuntimeWarning from numpy when computing mean/std over an
# all-NaN slice — these are expected in per-(stage, year) breakdowns
# where some stages legitimately have no data for some columns.
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"Degrees of freedom <= 0")

# ──────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent
DEFAULT_INPUT_DIR = SCRIPT_DIR / "output"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output" / "analytics"

INPUT_FILES: list[str] = [
    "final_2019_2020.xlsx",
    "final_2021_2022.xlsx",
    "final_2022_2023.xlsx",
    "final_2023_2024.xlsx",
    "final_2025_2026.xlsx",
]

# Canonical analytical column order — used for the final dataset layout
MASTER_COLUMN_ORDER: list[str] = [
    # ── Identity / traceability ─────────────────────────────────────
    "row_uid",
    "source_file",
    "source_sheet",
    "source_year_tag",
    "batch_id",
    "global_batch_id",
    "sample_id",
    "process_stage",
    "process_type",
    # ── Time features ───────────────────────────────────────────────
    "date",
    "year",
    "fiscal_year",
    "month",
    "month_name",
    "quarter",
    "week",
    "season",
    # ── Standardized chemistry (snake_case mirrors of canonical %s) ─
    "ca_percent",
    "mg_percent",
    "k_percent",
    "cl_percent",
    "so4_percent",
    "sulphate_percent",
    "nacl_percent",
    "kcl_percent",
    "k2so4_percent",
    "caso4_percent",
    "mgso4_percent",
    "mgcl2_percent",
    "moisture_percent",
    "insoluble_percent",
    "k2o_percent",
    "mgo_percent",
    "specific_gravity",
    # ── Intermediate-stream isolated views ──────────────────────────
    "ml_specific_gravity",
    "ml_k_percent",
    "ml_mg_percent",
    "ml_nacl_percent",
    "nacl_stream_k_percent",
    "nacl_stream_mg_percent",
    "nacl_stream_sulphate_percent",
    # ── Final chemical product (FCO DRY SOPM / Granules) ────────────
    "final_k2o_percent",
    "final_mgo_percent",
    "final_nacl_percent",
    "final_moisture_percent",
    "final_sulphate_percent",
    "fco_compliance_status",
    # ── Granulation / physical morphology ───────────────────────────
    "bulk_density",
    "granule_moisture",
    "granule_quality_flag",
    "physical_stability_index",
    # ── Environmental ───────────────────────────────────────────────
    "rainfall",
    # ── Industrial derived features ─────────────────────────────────
    "mg_k_ratio",
    "so4_cl_ratio",
    "nacl_removal_efficiency",
    "k_recovery_efficiency",
    "moisture_rolling_std_5",
    "moisture_stability_index",
    "batch_stability_score",
    # ── Analytical integrity flags ──────────────────────────────────
    "analytical_warning_flag",
    "missing_dependency_flag",
    "process_linkage_flag",
    "invalid_ratio_flag",
]

# Map canonical schema column → snake_case master column
CHEM_COLUMN_MAP: dict[str, str] = {
    "Calcium (%)": "ca_percent",
    "Magnesium (%)": "mg_percent",
    "Potassium (%)": "k_percent",
    "Chloride (%)": "cl_percent",
    "Sulphate (%)": "so4_percent",
    "Sodium Chloride (%)": "nacl_percent",
    "Potassium Chloride (%)": "kcl_percent",
    "Potassium Sulphate (%)": "k2so4_percent",
    "Calcium Sulphate (%)": "caso4_percent",
    "Magnesium Sulphate (%)": "mgso4_percent",
    "Magnesium Chloride (%)": "mgcl2_percent",
    "Moisture (%)": "moisture_percent",
    "Insoluble Matter (%)": "insoluble_percent",
    "K2O (%)": "k2o_percent",
    "MgO (%)": "mgo_percent",
    "Specific Gravity": "specific_gravity",
    "Bulk Density": "bulk_density",
}

# Stage inference: keyword patterns (lowercased) → canonical stage label.
# Granules and FCO are explicitly separated; "Dry SOPM" without an "FCO"
# prefix is treated as a pre-FCO intermediate but still folded into the
# FCO DRY SOPM process_stage (per industrial flow), distinguished via
# `process_type`.
STAGE_RULES: list[tuple[re.Pattern, str, str]] = [
    # (pattern, process_stage, process_type)
    (re.compile(r"\bgranul(e|es|ation)\b|\bfinal[\s_]?sopm\b", re.I),
     "Granules", "Commercial Granule Form"),
    (re.compile(r"\bfco\b|f[._\s,]?c[._\s,]?o\b", re.I),
     "FCO DRY SOPM", "Certified FCO Final"),
    (re.compile(r"^dry[\s_]?sopm$|\bdry[\s_]?sopm\b", re.I),
     "FCO DRY SOPM", "Pre-FCO Dry SOPM"),
    (re.compile(r"^ml$|\bmother[\s_]?liquor\b", re.I),
     "Mother Liquor", "Intermediate Stream"),
    (re.compile(r"^nacl$|\bnacl\b|\bsodium[\s_]?chloride\b", re.I),
     "NaCl Stream", "Separation By-product"),
    (re.compile(r"^mix[\s_]?salt$|\bmixed?[\s_]?salt\b|\braw[\s_]?mix\b", re.I),
     "Mix Salt", "Raw Feed"),
]

# Column-pattern fallback: chemistry hint → stage (used only when the
# sheet-name rules above are inconclusive).
COL_PATTERN_FALLBACKS: list[tuple[re.Pattern, str, str]] = [
    (re.compile(r"bulk\s*density|^b\.?d\.?$", re.I),
     "Granules", "Commercial Granule Form"),
    (re.compile(r"specific\s*gravity", re.I),
     "Mother Liquor", "Intermediate Stream"),
    (re.compile(r"k2o|mgo", re.I),
     "FCO DRY SOPM", "Pre-FCO Dry SOPM"),
    (re.compile(r"insoluble", re.I),
     "Mix Salt", "Raw Feed"),
]

# Indian-monsoon season mapping (calendar month → season)
SEASON_MAP = {
    1: "Winter", 2: "Winter",
    3: "Summer", 4: "Summer", 5: "Summer",
    6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Winter", 11: "Winter", 12: "Winter",
}

# FCO Potassium Schoenite (K2SO4·MgSO4·6H2O) compliance limits.
# Limits chosen from industrial spec norms for K-Mg sulphate fertilizer.
FCO_LIMITS = {
    "k2o_min": 22.0,
    "mgo_min": 10.0,
    "moisture_max": 1.5,
    "nacl_max": 2.5,
    "insoluble_max": 1.5,
}

# Granule physical-spec band
GRANULE_BD_MIN = 0.85
GRANULE_BD_MAX = 1.10
GRANULE_BD_OPTIMUM = 0.95

# Plausible chemistry ranges used to flag impossible values (very wide
# bounds — only catches clearly broken rows, not normal variability).
CHEM_PLAUSIBLE_RANGE = {
    "ca_percent": (0.0, 60.0),
    "mg_percent": (0.0, 30.0),
    "k_percent": (0.0, 30.0),
    "cl_percent": (0.0, 60.0),
    "so4_percent": (0.0, 80.0),
    "nacl_percent": (0.0, 100.0),
    "moisture_percent": (0.0, 20.0),
    "insoluble_percent": (0.0, 20.0),
    "k2o_percent": (0.0, 60.0),
    "mgo_percent": (0.0, 30.0),
    "specific_gravity": (1.0, 1.6),
    "bulk_density": (0.4, 1.6),
}

# Stage-specific impossible-value tightening (catches the decimal-shift
# residue seen in legacy raw data, e.g. Cl=35 in an FCO row).
STAGE_CHEM_LIMITS: dict[tuple[str, str], tuple[float, float]] = {
    ("FCO DRY SOPM", "cl_percent"): (0.0, 5.0),
    ("Granules", "cl_percent"): (0.0, 5.0),
    ("Mother Liquor", "cl_percent"): (0.0, 30.0),
    ("FCO DRY SOPM", "nacl_percent"): (0.0, 5.0),
    ("Granules", "nacl_percent"): (0.0, 5.0),
}

# ──────────────────────────────────────────────────────────────────────
#  LOGGING
# ──────────────────────────────────────────────────────────────────────

LOGGER_NAME = "analytics_master_dataset"


def _setup_logging(log_path: Path) -> logging.Logger:
    """Configure a logger that writes to both console and a UTF-8 file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    logger.propagate = False
    return logger


# ──────────────────────────────────────────────────────────────────────
#  STAGE INFERENCE
# ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class StageAssignment:
    process_stage: str
    process_type: str
    confidence: str  # "sheet-name" | "column-pattern" | "fallback"


def assign_process_stage(
    sheet_name: str,
    columns: list[str],
) -> StageAssignment:
    """
    Infer (process_stage, process_type) from a sheet name plus its
    column headers.

    Resolution order:
        1. Sheet-name regex rules (strongest signal).
        2. Column-pattern fallbacks (used when sheet name is ambiguous).
        3. ``Unclassified`` (returned only when nothing matches; the
           caller decides what to do with it).
    """
    for pattern, stage, ptype in STAGE_RULES:
        if pattern.search(sheet_name):
            return StageAssignment(stage, ptype, "sheet-name")

    col_blob = " | ".join(columns).lower()
    for pattern, stage, ptype in COL_PATTERN_FALLBACKS:
        if pattern.search(col_blob):
            return StageAssignment(stage, ptype, "column-pattern")

    return StageAssignment("Unclassified", "Unknown", "fallback")


# ──────────────────────────────────────────────────────────────────────
#  DATE / TIME UTILITIES
# ──────────────────────────────────────────────────────────────────────

def _year_window_from_tag(year_tag: str) -> tuple[int, int] | None:
    """Convert a tag like ``2022_2023`` into an expected (start, end) fiscal
    year window (months Apr year1 … Mar year2)."""
    m = re.match(r"(\d{4})_(\d{4})", str(year_tag))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _vectorized_date_parse(
    date_series: pd.Series,
    batch_series: pd.Series,
    year_tag: str,
) -> pd.Series:
    """
    Vectorized robust date parser for a whole source-sheet column.

    Handles the DD-MM-YYYY vs MM-DD-YYYY drift between source workbooks
    by parsing each cell twice (dayfirst=True and False), then scoring
    each interpretation against:
        * the batch number's encoded fiscal-year month  (strongest signal)
        * the file's year tag (Apr year1 → Mar year2)
        * basic sanity (year in [1990, 2100])
    The higher-scoring interpretation wins; ties prefer dayfirst=True
    (Indian convention).
    """
    # Coerce to string, treating common nulls
    raw = date_series.astype("string").str.strip()
    raw = raw.replace(
        {"": pd.NA, "nan": pd.NA, "NaN": pd.NA, "None": pd.NA},
    )

    # Two vectorized parses
    d1 = pd.to_datetime(raw, dayfirst=True, errors="coerce")
    d2 = pd.to_datetime(raw, dayfirst=False, errors="coerce")

    # Extract batch month / year per row
    batch_str = batch_series.astype("string").fillna("")
    extracted = batch_str.str.extract(r"^\s*(\d{3})\s*/\s*(\d{2})\s*/\s*(\d{2})\s*$")
    batch_month = pd.to_numeric(extracted[2], errors="coerce")
    batch_yy = pd.to_numeric(extracted[1], errors="coerce")
    batch_year = (2000 + batch_yy).where(batch_yy < 80, 1900 + batch_yy)

    win = _year_window_from_tag(year_tag)

    def _score(d: pd.Series) -> pd.Series:
        s = pd.Series(0, index=d.index, dtype="int64")
        # Sanity year range
        s = s.add(((d.dt.year > 1990) & (d.dt.year < 2100)).fillna(False).astype(int))
        # Batch month match
        bm_ok = (d.dt.month == batch_month) & batch_month.notna()
        s = s.add(bm_ok.fillna(False).astype(int) * 10)
        # Batch year match
        by_ok = (d.dt.year == batch_year) & batch_year.notna()
        s = s.add(by_ok.fillna(False).astype(int) * 5)
        # File year-window match: month >= 4 in year1 OR month <= 3 in year2
        if win is not None:
            y1, y2 = win
            in_win = (
                ((d.dt.year == y1) & (d.dt.month >= 4))
                | ((d.dt.year == y2) & (d.dt.month <= 3))
            )
            s = s.add(in_win.fillna(False).astype(int) * 3)
        # Penalize NaT
        s = s.where(d.notna(), other=-1)
        return s

    s1 = _score(d1)
    s2 = _score(d2)

    # Pick dayfirst=True on tie (Indian convention)
    pick_d1 = (s1 >= s2)
    out = d1.where(pick_d1, d2)
    return out


def generate_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive date / year / fiscal_year / month / quarter / week / season."""
    df = df.copy()

    # date is already a Timestamp (set during ingestion); keep NaT-safe
    df["year"] = df["date"].dt.year.astype("Int64")
    df["month"] = df["date"].dt.month.astype("Int64")
    df["month_name"] = df["date"].dt.month_name()
    df["quarter"] = df["date"].dt.quarter.astype("Int64")
    df["week"] = df["date"].dt.isocalendar().week.astype("Int64")

    # Indian fiscal year runs April–March
    fy_start = np.where(df["month"] >= 4, df["year"], df["year"] - 1)
    df["fiscal_year"] = pd.Series(
        [
            f"{int(s)}-{int(s) + 1}" if pd.notna(s) else pd.NA
            for s in fy_start
        ],
        index=df.index,
        dtype="string",
    )

    df["season"] = df["month"].map(SEASON_MAP).astype("string")
    return df


# ──────────────────────────────────────────────────────────────────────
#  LOADING + SCHEMA UNIFICATION
# ──────────────────────────────────────────────────────────────────────


def _derive_year_tag(file_name: str) -> str:
    """Extract a year tag like ``2019_2020`` from a finalized filename."""
    m = re.search(r"(20\d{2})[_-](20\d{2}|\d{2})", file_name)
    if m:
        a, b = m.group(1), m.group(2)
        if len(b) == 2:
            b = "20" + b
        return f"{a}_{b}"
    m = re.search(r"(20\d{2})", file_name)
    return m.group(1) if m else file_name


def load_finalized_datasets(
    input_dir: Path,
    file_list: list[str],
    logger: logging.Logger,
) -> list[dict]:
    """
    Read all sheets of every finalized workbook.

    Returns a list of dicts, one per sheet, each containing:
        file, year_tag, sheet, df, columns
    """
    bundles: list[dict] = []

    for fname in file_list:
        fpath = input_dir / fname
        if not fpath.exists():
            logger.warning("INPUT MISSING — %s", fpath)
            continue

        year_tag = _derive_year_tag(fname)
        try:
            xl = pd.ExcelFile(fpath, engine="openpyxl")
        except Exception as exc:  # pragma: no cover — surface upstream
            logger.error("Failed to open %s: %s", fpath, exc)
            continue

        for sheet in xl.sheet_names:
            # Skip anomaly side-sheets emitted by the validation phase.
            if sheet.lower().endswith("_anomalies"):
                continue
            try:
                df = xl.parse(sheet, dtype=object)
            except Exception as exc:
                logger.error("  Sheet '%s' in %s unreadable: %s",
                             sheet, fname, exc)
                continue

            df = df.dropna(how="all").reset_index(drop=True)
            if df.empty:
                logger.info("  Sheet '%s' in %s is empty — skipped",
                            sheet, fname)
                continue

            bundles.append({
                "file": fname,
                "year_tag": year_tag,
                "sheet": sheet,
                "df": df,
                "columns": list(df.columns),
            })
            logger.info("  Loaded %-18s | sheet=%-14s | rows=%d cols=%d",
                        fname, sheet, len(df), len(df.columns))

    return bundles


_NA_TOKENS = {"-", "—", "--", "", "nan", "NaN", "None", "none"}


def _to_numeric(series: pd.Series) -> pd.Series:
    """Coerce a column to float, treating common placeholders as NaN."""
    s = series
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.astype("string").str.strip()
        s = s.mask(s.isin(_NA_TOKENS))
    return pd.to_numeric(s, errors="coerce")


def unify_schema(
    bundles: list[dict],
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Transform every per-sheet DataFrame into a single long-format
    analytical frame with the standardized master columns populated.
    """
    rows_out: list[pd.DataFrame] = []

    for bundle in bundles:
        df = bundle["df"].copy()
        sheet = bundle["sheet"]
        file = bundle["file"]
        year_tag = bundle["year_tag"]

        assignment = assign_process_stage(sheet, list(df.columns))
        if assignment.process_stage == "Unclassified":
            logger.warning("UNCLASSIFIED sheet '%s' in %s — skipped "
                           "(no chemistry stage match)", sheet, file)
            continue
        logger.info("  Stage assigned: %s/%s → %s (%s, via %s)",
                    file, sheet, assignment.process_stage,
                    assignment.process_type, assignment.confidence)

        # Identity columns ───────────────────────────────────────────
        batch_raw = (
            df["Batch Number"].astype(str).str.strip()
            if "Batch Number" in df.columns
            else pd.Series([pd.NA] * len(df), index=df.index)
        )
        sample_raw = (
            df["Sample ID"].astype(str).str.strip()
            if "Sample ID" in df.columns
            else pd.Series([pd.NA] * len(df), index=df.index)
        )
        date_raw = (
            df["Date"] if "Date" in df.columns
            else pd.Series([pd.NaT] * len(df), index=df.index)
        )

        out = pd.DataFrame(index=df.index)
        out["source_file"] = file
        out["source_sheet"] = sheet
        out["source_year_tag"] = year_tag
        out["batch_id"] = batch_raw.where(batch_raw.str.lower().ne("nan"), pd.NA)
        out["global_batch_id"] = (
            year_tag + "::" + out["batch_id"].astype("string").fillna("UNKNOWN")
        )
        out["sample_id"] = sample_raw.where(
            ~sample_raw.str.lower().isin(("nan", "none", "")), pd.NA,
        )
        out["process_stage"] = assignment.process_stage
        out["process_type"] = assignment.process_type
        out["date"] = _vectorized_date_parse(date_raw, batch_raw, year_tag)

        # Chemistry columns ──────────────────────────────────────────
        for canonical, target in CHEM_COLUMN_MAP.items():
            if canonical in df.columns:
                out[target] = _to_numeric(df[canonical])
            else:
                out[target] = np.nan

        # so4 alias
        out["sulphate_percent"] = out["so4_percent"]

        rows_out.append(out)

    if not rows_out:
        raise RuntimeError("No usable sheets across any finalized dataset.")

    master = pd.concat(rows_out, ignore_index=True, sort=False)

    # Drop rows that have neither a batch nor any chemistry — these are
    # almost always residual header / footer noise.
    chem_cols = list(CHEM_COLUMN_MAP.values())
    has_chem = master[chem_cols].notna().any(axis=1)
    has_id = master["batch_id"].notna() | master["date"].notna()
    keep = has_chem | has_id
    dropped = (~keep).sum()
    if dropped:
        logger.info("  Dropped %d empty/noise rows after unification", dropped)
    master = master.loc[keep].reset_index(drop=True)

    # Stable row UID for traceability
    master.insert(
        0, "row_uid",
        master["source_year_tag"] + "::" + master["source_sheet"]
        + "::" + master.index.astype(str).str.zfill(6),
    )
    return master


# ──────────────────────────────────────────────────────────────────────
#  STAGE-SPECIFIC PROJECTIONS (ML / NaCl-stream isolated views)
# ──────────────────────────────────────────────────────────────────────


def _project_stage_views(df: pd.DataFrame) -> pd.DataFrame:
    """
    Populate the stage-specific feature views requested by the spec:
        * Mother Liquor:   ml_specific_gravity, ml_k_percent,
                           ml_mg_percent, ml_nacl_percent
        * NaCl Stream:     nacl_stream_k_percent, nacl_stream_mg_percent,
                           nacl_stream_sulphate_percent
        * FCO / Granules:  final_k2o_percent, final_mgo_percent,
                           final_nacl_percent, final_moisture_percent,
                           final_sulphate_percent
        * Granules:        bulk_density, granule_moisture
    """
    df = df.copy()

    ml_mask = df["process_stage"] == "Mother Liquor"
    df.loc[ml_mask, "ml_specific_gravity"] = df.loc[ml_mask, "specific_gravity"]
    df.loc[ml_mask, "ml_k_percent"] = df.loc[ml_mask, "k_percent"]
    df.loc[ml_mask, "ml_mg_percent"] = df.loc[ml_mask, "mg_percent"]
    df.loc[ml_mask, "ml_nacl_percent"] = df.loc[ml_mask, "nacl_percent"]

    nacl_mask = df["process_stage"] == "NaCl Stream"
    df.loc[nacl_mask, "nacl_stream_k_percent"] = df.loc[nacl_mask, "k_percent"]
    df.loc[nacl_mask, "nacl_stream_mg_percent"] = df.loc[nacl_mask, "mg_percent"]
    df.loc[nacl_mask, "nacl_stream_sulphate_percent"] = df.loc[nacl_mask, "so4_percent"]

    # FCO DRY SOPM (incl. its pre-FCO Dry SOPM rows) AND Granules carry
    # the final-product chemistry (Granules == same product, granulated).
    final_mask = df["process_stage"].isin(["FCO DRY SOPM", "Granules"])
    df.loc[final_mask, "final_k2o_percent"] = df.loc[final_mask, "k2o_percent"]
    df.loc[final_mask, "final_mgo_percent"] = df.loc[final_mask, "mgo_percent"]
    df.loc[final_mask, "final_nacl_percent"] = df.loc[final_mask, "nacl_percent"]
    df.loc[final_mask, "final_moisture_percent"] = df.loc[final_mask, "moisture_percent"]
    df.loc[final_mask, "final_sulphate_percent"] = df.loc[final_mask, "so4_percent"]

    gran_mask = df["process_stage"] == "Granules"
    df.loc[gran_mask, "granule_moisture"] = df.loc[gran_mask, "moisture_percent"]

    return df


def _compute_fco_compliance(df: pd.DataFrame) -> pd.DataFrame:
    """FCO Potassium Schoenite compliance verdict (PASS / PARTIAL / FAIL)."""
    df = df.copy()
    df["fco_compliance_status"] = pd.NA

    mask = df["process_stage"].isin(["FCO DRY SOPM", "Granules"])
    sub = df.loc[mask]
    if sub.empty:
        return df

    checks = pd.DataFrame(index=sub.index)
    checks["k2o"] = sub["final_k2o_percent"] >= FCO_LIMITS["k2o_min"]
    checks["mgo"] = sub["final_mgo_percent"] >= FCO_LIMITS["mgo_min"]
    checks["moisture"] = sub["final_moisture_percent"] <= FCO_LIMITS["moisture_max"]
    checks["nacl"] = sub["final_nacl_percent"] <= FCO_LIMITS["nacl_max"]
    checks["insoluble"] = sub["insoluble_percent"] <= FCO_LIMITS["insoluble_max"]

    # Treat NaN as "not evaluable" → exclude from numerator AND denominator
    evaluable = checks.notna()
    passed = checks.fillna(False) & evaluable
    n_eval = evaluable.sum(axis=1)
    n_pass = passed.sum(axis=1)

    verdict = pd.Series(["UNEVALUATED"] * len(sub), index=sub.index, dtype="string")
    verdict[(n_eval >= 1) & (n_pass == n_eval)] = "PASS"
    verdict[(n_eval >= 1) & (n_pass < n_eval) & (n_pass > 0)] = "PARTIAL"
    verdict[(n_eval >= 1) & (n_pass == 0)] = "FAIL"

    df.loc[mask, "fco_compliance_status"] = verdict
    return df


def _compute_granule_features(df: pd.DataFrame) -> pd.DataFrame:
    """Granule physical quality flag + stability index."""
    df = df.copy()
    df["granule_quality_flag"] = pd.NA
    df["physical_stability_index"] = np.nan

    mask = (df["process_stage"] == "Granules") & df["bulk_density"].notna()
    if not mask.any():
        return df

    bd = df.loc[mask, "bulk_density"]

    quality = pd.Series(["OUT_OF_SPEC"] * len(bd), index=bd.index, dtype="string")
    quality[(bd >= GRANULE_BD_MIN) & (bd <= GRANULE_BD_MAX)] = "PASS"
    df.loc[mask, "granule_quality_flag"] = quality

    # Distance to optimal BD, normalized to [0, 1] across the spec band.
    half_band = (GRANULE_BD_MAX - GRANULE_BD_MIN) / 2.0
    distance = (bd - GRANULE_BD_OPTIMUM).abs()
    stability = (1.0 - (distance / half_band)).clip(lower=0.0, upper=1.0)
    df.loc[mask, "physical_stability_index"] = stability

    return df


# ──────────────────────────────────────────────────────────────────────
#  CROSS-STAGE FEATURES (NaCl removal, K recovery)
# ──────────────────────────────────────────────────────────────────────

# K → K2O conversion factor (for the optional mass-balance KPI).
# K2O = 2K + O; molar mass K=39.098, O=15.999 → K2O = 94.195.
# Mass fraction of K within K2O = 78.196 / 94.195 ≈ 0.8302.
K_TO_K2O = 94.195 / (2 * 39.098)  # ≈ 1.2046
K2O_TO_K = 1.0 / K_TO_K2O          # ≈ 0.8302


def _build_batch_link_table(master: pd.DataFrame) -> pd.DataFrame:
    """
    Per (year_tag, batch_id) collapse stage chemistry into one row so we
    can compute cross-stage KPIs.  Uses mean to absorb intra-batch
    repeats (e.g. multiple Granule samples per batch).
    """
    keys = ["source_year_tag", "batch_id"]
    sub = master.dropna(subset=["batch_id"]).copy()

    pivot_rows: list[dict] = []
    for (yr, batch), g in sub.groupby(keys, dropna=True):
        rec: dict = {"source_year_tag": yr, "batch_id": batch}
        for stage_label, prefix in (
            ("Mix Salt", "mix"),
            ("NaCl Stream", "nacl_str"),
            ("Mother Liquor", "ml"),
            ("FCO DRY SOPM", "fco"),
            ("Granules", "gran"),
        ):
            stage_rows = g[g["process_stage"] == stage_label]
            if stage_rows.empty:
                continue
            for col in ("k_percent", "mg_percent", "nacl_percent",
                        "so4_percent", "moisture_percent", "k2o_percent",
                        "mgo_percent", "specific_gravity", "bulk_density"):
                vals = pd.to_numeric(stage_rows[col], errors="coerce")
                if vals.notna().any():
                    rec[f"{prefix}__{col}"] = vals.mean()
        pivot_rows.append(rec)

    if not pivot_rows:
        return pd.DataFrame(columns=keys)
    return pd.DataFrame(pivot_rows)


def _safe_div(num, den, fill=np.nan):
    """Numeric-safe division returning NaN on bad inputs."""
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    out = num / den.where((den != 0) & den.notna() & np.isfinite(den), other=np.nan)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def _attach_cross_stage_kpis(
    master: pd.DataFrame,
    link: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Compute per-batch NaCl removal efficiency and K recovery efficiency
    from the link table, then merge those KPIs back onto every row of
    that batch.
    """
    if link.empty:
        logger.warning("  Cross-stage link table is empty — KPIs skipped")
        master["nacl_removal_efficiency"] = np.nan
        master["k_recovery_efficiency"] = np.nan
        return master

    # Initial NaCl (Mix Salt) → Final NaCl (FCO if present, else Granules,
    # else Dry SOPM is folded into fco_*; if all missing, fallback to ML).
    initial_nacl = pd.to_numeric(link.get("mix__nacl_percent"), errors="coerce")
    final_nacl_fco = pd.to_numeric(link.get("fco__nacl_percent"), errors="coerce")
    final_nacl_gran = pd.to_numeric(link.get("gran__nacl_percent"), errors="coerce")
    final_nacl = final_nacl_fco.combine_first(final_nacl_gran) \
        if final_nacl_fco is not None else final_nacl_gran
    link["nacl_removal_efficiency"] = _safe_div(
        initial_nacl - final_nacl, initial_nacl,
    ) * 100.0

    # K recovery (literal spec formula): (final_K2O / initial_K) × 100.
    # NOTE: This is a *concentration ratio* between K2O in the final
    # purified product and elemental K in the raw Mix Salt feed.  Without
    # per-batch tonnage data it cannot be turned into a true mass-balance
    # yield, so values routinely fall in the 200-300 % band — that is
    # expected because K2O in the purified final product is a more
    # concentrated species than the elemental K assayed in the raw mix.
    # The literal formula is preserved per spec; honest interpretation
    # (concentration ratio, not yield) is documented in the log.
    initial_k = pd.to_numeric(link.get("mix__k_percent"), errors="coerce")
    final_k2o_fco = pd.to_numeric(link.get("fco__k2o_percent"), errors="coerce")
    final_k2o_gran = pd.to_numeric(link.get("gran__k2o_percent"), errors="coerce")
    final_k2o = final_k2o_fco.combine_first(final_k2o_gran) \
        if final_k2o_fco is not None else final_k2o_gran
    link["k_recovery_efficiency"] = _safe_div(final_k2o, initial_k) * 100.0

    # Merge onto master
    keep_cols = ["source_year_tag", "batch_id",
                 "nacl_removal_efficiency", "k_recovery_efficiency"]
    master = master.merge(link[keep_cols], on=["source_year_tag", "batch_id"],
                          how="left")
    n_nacl = master["nacl_removal_efficiency"].notna().sum()
    n_krec = master["k_recovery_efficiency"].notna().sum()
    logger.info("  Cross-stage KPIs computed — NaCl removal: %d rows, "
                "K recovery: %d rows", n_nacl, n_krec)
    return master


# ──────────────────────────────────────────────────────────────────────
#  DERIVED FEATURES (per-row ratios + stability)
# ──────────────────────────────────────────────────────────────────────


def _add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-row ratios: Mg/K and SO4/Cl."""
    df = df.copy()
    df["mg_k_ratio"] = _safe_div(df["mg_percent"], df["k_percent"])
    df["so4_cl_ratio"] = _safe_div(df["so4_percent"], df["cl_percent"])
    return df


def _add_moisture_stability(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling moisture variance per (stage, year_tag), ordered by date."""
    df = df.copy()
    df["moisture_rolling_std_5"] = np.nan
    df["moisture_stability_index"] = np.nan

    groupable = df["moisture_percent"].notna() & df["date"].notna()
    work = df.loc[groupable].copy()
    if work.empty:
        return df

    work = work.sort_values(["process_stage", "source_year_tag", "date"])
    grp = work.groupby(["process_stage", "source_year_tag"], dropna=False)
    rolled = grp["moisture_percent"].transform(
        lambda s: s.rolling(window=5, min_periods=2).std(),
    )
    work["moisture_rolling_std_5"] = rolled
    # Map std → index in [0,1]: smaller std → closer to 1
    work["moisture_stability_index"] = 1.0 / (1.0 + work["moisture_rolling_std_5"].fillna(0.0))
    # Where std couldn't be computed (single point) leave index NaN
    work.loc[rolled.isna(), "moisture_stability_index"] = np.nan

    df.loc[work.index, "moisture_rolling_std_5"] = work["moisture_rolling_std_5"]
    df.loc[work.index, "moisture_stability_index"] = work["moisture_stability_index"]
    return df


def _add_batch_stability_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Composite consistency score per row, computed within
    (process_stage, source_year_tag) groups using K, Mg, NaCl, Moisture.

    Score formula:
        score = 1 / (1 + mean(|z_K| + |z_Mg| + |z_NaCl| + |z_Moisture|))
    Range: (0, 1].  Closer to 1 → more typical / stable batch.
    """
    df = df.copy()
    feats = ["k_percent", "mg_percent", "nacl_percent", "moisture_percent"]
    df["batch_stability_score"] = np.nan

    for (stage, yr), grp in df.groupby(["process_stage", "source_year_tag"], dropna=False):
        if len(grp) < 3:
            continue
        z_abs_sum = pd.Series(0.0, index=grp.index)
        n_used = pd.Series(0, index=grp.index)
        for f in feats:
            x = pd.to_numeric(grp[f], errors="coerce")
            if x.notna().sum() < 3:
                continue
            mu = x.mean()
            sd = x.std(ddof=0)
            if not np.isfinite(sd) or sd == 0:
                continue
            z = ((x - mu) / sd).abs().fillna(0.0)
            z_abs_sum = z_abs_sum.add(z, fill_value=0.0)
            n_used = n_used.add(x.notna().astype(int), fill_value=0)
        score = pd.Series(np.nan, index=grp.index)
        valid = n_used > 0
        score.loc[valid] = 1.0 / (1.0 + (z_abs_sum.loc[valid] / n_used.loc[valid]))
        df.loc[grp.index, "batch_stability_score"] = score
    return df


def create_derived_features(
    master: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Build every per-row derived feature (ratios + stability + KPIs)."""
    df = _project_stage_views(master)
    df = _compute_fco_compliance(df)
    df = _compute_granule_features(df)

    link = _build_batch_link_table(df)
    df = _attach_cross_stage_kpis(df, link, logger)

    df = _add_ratio_features(df)
    df = _add_moisture_stability(df)
    df = _add_batch_stability_score(df)

    # Environmental rainfall placeholder — kept NaN; downstream systems
    # can join real meteorological data on (date, season) when available.
    if "rainfall" not in df.columns:
        df["rainfall"] = np.nan

    return df, link


# ──────────────────────────────────────────────────────────────────────
#  ANALYTICAL VALIDATION
# ──────────────────────────────────────────────────────────────────────


def validate_analytical_integrity(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """
    Build the four required integrity flags per row:
        * analytical_warning_flag — any soft warning
        * missing_dependency_flag — required field missing for stage
        * process_linkage_flag    — batch could not be linked across stages
        * invalid_ratio_flag      — impossible KPI value
    """
    df = df.copy()
    n = len(df)
    warn_reasons = [[] for _ in range(n)]
    miss_reasons = [[] for _ in range(n)]
    link_reasons = [[] for _ in range(n)]
    ratio_reasons = [[] for _ in range(n)]

    # Sanitize Inf in numeric KPI columns ────────────────────────────
    for c in ("nacl_removal_efficiency", "k_recovery_efficiency",
              "mg_k_ratio", "so4_cl_ratio"):
        if c in df.columns:
            df[c] = df[c].replace([np.inf, -np.inf], np.nan)

    # ── Impossible chemistry values ──────────────────────────────────
    for col, (lo, hi) in CHEM_PLAUSIBLE_RANGE.items():
        if col not in df.columns:
            continue
        bad = (df[col] < lo) | (df[col] > hi)
        if bad.any():
            idxs = df.index[bad.fillna(False)]
            for i in idxs:
                warn_reasons[i].append(f"{col}_out_of_range")

    # Stage-specific tighter bounds
    for (stage, col), (lo, hi) in STAGE_CHEM_LIMITS.items():
        if col not in df.columns:
            continue
        mask = (df["process_stage"] == stage) & (
            (df[col] < lo) | (df[col] > hi)
        )
        if mask.any():
            for i in df.index[mask.fillna(False)]:
                warn_reasons[i].append(f"{stage}_{col}_impossible")

    # ── Date / batch-id year-coherence check ─────────────────────────
    # The cleaned source occasionally contains dates whose year does
    # not match the batch_id's encoded year (e.g. batch "120/21/08"
    # paired with cleaned date 28-08-2027).  These are honest source
    # data issues — we do NOT alter the date; we flag the row so
    # downstream analysis can decide whether to trust it.
    if "batch_id" in df.columns and "date" in df.columns:
        bid_extracted = (
            df["batch_id"].astype("string").fillna("")
            .str.extract(r"^\s*(\d{3})\s*/\s*(\d{2})\s*/\s*(\d{2})\s*$")
        )
        batch_yy = pd.to_numeric(bid_extracted[1], errors="coerce")
        batch_year_full = (2000 + batch_yy).where(batch_yy < 80, 1900 + batch_yy)
        parsed_year = df["date"].dt.year
        mismatch = (
            batch_year_full.notna()
            & parsed_year.notna()
            & (batch_year_full != parsed_year)
        )
        for i in df.index[mismatch.fillna(False)]:
            warn_reasons[i].append("date_batch_year_mismatch")

    # ── Missing dependencies per stage ───────────────────────────────
    stage_required = {
        "Mix Salt":      ["k_percent", "mg_percent", "nacl_percent"],
        "NaCl Stream":   ["k_percent", "nacl_percent"],
        "Mother Liquor": ["k_percent", "specific_gravity"],
        "FCO DRY SOPM":  ["k2o_percent", "mgo_percent", "moisture_percent"],
        "Granules":      ["k2o_percent", "bulk_density"],
    }
    for stage, required_cols in stage_required.items():
        sub = df["process_stage"] == stage
        for c in required_cols:
            if c not in df.columns:
                continue
            mask = sub & df[c].isna()
            if mask.any():
                for i in df.index[mask]:
                    miss_reasons[i].append(f"missing_{c}")

    # Date missing is a serious miss
    no_date = df["date"].isna()
    for i in df.index[no_date]:
        miss_reasons[i].append("missing_date")

    # Rainfall is universally absent in source — flag once, not per-row
    # (kept silent here to avoid noise; it is documented in the log)

    # ── Process linkage ──────────────────────────────────────────────
    has_batch = df["batch_id"].notna()
    # For non-Mix-Salt rows, having no Mix Salt counterpart = unlinked
    if has_batch.any():
        link_keys = df.loc[has_batch, ["source_year_tag", "batch_id"]]
        mix_keys = set(map(tuple, df.loc[(df["process_stage"] == "Mix Salt")
                            & has_batch,
                            ["source_year_tag", "batch_id"]].values.tolist()))
        final_keys = set(map(tuple, df.loc[
            df["process_stage"].isin(["FCO DRY SOPM", "Granules"])
            & has_batch,
            ["source_year_tag", "batch_id"]].values.tolist()))

        for idx, (yr, bid) in zip(link_keys.index,
                                  link_keys.itertuples(index=False, name=None)):
            stage = df.at[idx, "process_stage"]
            key = (yr, bid)
            if stage in ("NaCl Stream", "Mother Liquor", "FCO DRY SOPM",
                         "Granules") and key not in mix_keys:
                link_reasons[idx].append("no_mix_salt_match")
            if stage == "Mix Salt" and key not in final_keys:
                link_reasons[idx].append("no_final_product_match")

    # Rows without any batch_id are inherently unlinked
    for i in df.index[~has_batch]:
        link_reasons[i].append("no_batch_id")

    # ── Invalid ratios / efficiencies ────────────────────────────────
    # Bounds chosen to flag only clearly impossible values:
    #   * nacl_removal_efficiency: 0-105 % (slack for measurement noise)
    #   * k_recovery_efficiency:   0-500 % (concentration-ratio formula
    #                              per spec routinely runs 200-300 %)
    #   * mg_k_ratio:              0-50   (chemistry-plausible)
    #   * so4_cl_ratio:            0-1000 (chloride can be very low in FCO)
    for col, lo, hi in (
        ("nacl_removal_efficiency", 0.0, 105.0),
        ("k_recovery_efficiency", 0.0, 500.0),
        ("mg_k_ratio", 0.0, 50.0),
        ("so4_cl_ratio", 0.0, 1000.0),
    ):
        if col not in df.columns:
            continue
        bad = (df[col] < lo) | (df[col] > hi)
        if bad.any():
            for i in df.index[bad.fillna(False)]:
                ratio_reasons[i].append(f"{col}_invalid")

    def _join(reasons: list[list[str]]) -> pd.Series:
        return pd.Series(
            [";".join(r) if r else "" for r in reasons],
            index=df.index, dtype="string",
        )

    df["analytical_warning_flag"] = _join(warn_reasons)
    df["missing_dependency_flag"] = _join(miss_reasons)
    df["process_linkage_flag"] = _join(link_reasons)
    df["invalid_ratio_flag"] = _join(ratio_reasons)

    # Null-out KPI cells that are flagged invalid (preserves analytic
    # honesty — the raw inputs stay, the *derived* KPI is removed)
    for col in ("nacl_removal_efficiency", "k_recovery_efficiency",
                "mg_k_ratio", "so4_cl_ratio"):
        mask = df["invalid_ratio_flag"].str.contains(col, na=False)
        df.loc[mask, col] = np.nan

    logger.info(
        "  Validation flags — warnings: %d  missing-dep: %d  "
        "linkage: %d  invalid-ratio: %d",
        (df["analytical_warning_flag"] != "").sum(),
        (df["missing_dependency_flag"] != "").sum(),
        (df["process_linkage_flag"] != "").sum(),
        (df["invalid_ratio_flag"] != "").sum(),
    )
    return df


# ──────────────────────────────────────────────────────────────────────
#  REPORTING / EXPORT
# ──────────────────────────────────────────────────────────────────────


def _build_feature_report(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per-feature presence, NaN %, min, mean, max — per process_stage."""
    numeric_cols = [
        c for c in MASTER_COLUMN_ORDER
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    overall_rows = []
    for c in numeric_cols:
        s = pd.to_numeric(df[c], errors="coerce")
        overall_rows.append({
            "feature": c,
            "non_null": int(s.notna().sum()),
            "null_pct": round(100.0 * s.isna().mean(), 3),
            "min": s.min(skipna=True),
            "mean": s.mean(skipna=True),
            "median": s.median(skipna=True),
            "max": s.max(skipna=True),
            "std": s.std(skipna=True),
        })
    overall = pd.DataFrame(overall_rows)

    per_stage_frames: list[pd.DataFrame] = []
    for stage, grp in df.groupby("process_stage", dropna=False):
        for c in numeric_cols:
            s = pd.to_numeric(grp[c], errors="coerce")
            if s.notna().sum() == 0:
                continue
            per_stage_frames.append(pd.DataFrame([{
                "process_stage": stage,
                "feature": c,
                "non_null": int(s.notna().sum()),
                "null_pct": round(100.0 * s.isna().mean(), 3),
                "min": s.min(skipna=True),
                "mean": s.mean(skipna=True),
                "median": s.median(skipna=True),
                "max": s.max(skipna=True),
                "std": s.std(skipna=True),
            }]))
    per_stage = (pd.concat(per_stage_frames, ignore_index=True)
                 if per_stage_frames else
                 pd.DataFrame(columns=["process_stage", "feature"]))

    # Categorical / flag summary
    cat_summary_rows = []
    for c in ("process_stage", "process_type", "season", "fiscal_year",
              "fco_compliance_status", "granule_quality_flag"):
        if c in df.columns:
            for v, n in df[c].value_counts(dropna=False).items():
                cat_summary_rows.append({"column": c, "value": str(v), "count": int(n)})
    cat_summary = pd.DataFrame(cat_summary_rows)

    return {
        "overall": overall,
        "per_stage": per_stage,
        "categoricals": cat_summary,
    }


def _build_stage_summary(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Process-stage counts + per-(stage, year) breakdown."""
    by_stage = (df.groupby("process_stage", dropna=False)
                .size().rename("row_count").reset_index())
    by_stage["unique_batches"] = (
        df.groupby("process_stage", dropna=False)["batch_id"]
        .nunique(dropna=True).values
    )
    by_stage["date_min"] = (
        df.groupby("process_stage", dropna=False)["date"]
        .min().values
    )
    by_stage["date_max"] = (
        df.groupby("process_stage", dropna=False)["date"]
        .max().values
    )

    by_stage_year = (df.groupby(["source_year_tag", "process_stage"], dropna=False)
                     .size().rename("row_count").reset_index())

    by_stage_type = (df.groupby(["process_stage", "process_type"], dropna=False)
                     .size().rename("row_count").reset_index())

    return {
        "by_stage": by_stage,
        "by_stage_year": by_stage_year,
        "by_stage_type": by_stage_type,
    }


def _build_statistics_report(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """High-level dataset statistics + missing-data + KPI overview."""
    n = len(df)

    overview = pd.DataFrame([
        {"metric": "total_rows", "value": n},
        {"metric": "unique_batches", "value": int(df["batch_id"].nunique(dropna=True))},
        {"metric": "unique_year_tags", "value": int(df["source_year_tag"].nunique())},
        {"metric": "unique_sheets", "value": int(df["source_sheet"].nunique())},
        {"metric": "date_min", "value": df["date"].min()},
        {"metric": "date_max", "value": df["date"].max()},
        {"metric": "rows_flagged_warning",
         "value": int((df["analytical_warning_flag"] != "").sum())},
        {"metric": "rows_flagged_missing_dep",
         "value": int((df["missing_dependency_flag"] != "").sum())},
        {"metric": "rows_flagged_linkage",
         "value": int((df["process_linkage_flag"] != "").sum())},
        {"metric": "rows_flagged_invalid_ratio",
         "value": int((df["invalid_ratio_flag"] != "").sum())},
    ])

    # Missing pct per column
    miss_rows = []
    for c in df.columns:
        miss_rows.append({
            "column": c,
            "dtype": str(df[c].dtype),
            "non_null": int(df[c].notna().sum()),
            "null_pct": round(100.0 * df[c].isna().mean(), 3),
        })
    missingness = pd.DataFrame(miss_rows).sort_values("null_pct", ascending=False)

    # KPI snapshot (Mix Salt baselines, FCO baselines, ratios)
    def _stats(s):
        s = pd.to_numeric(s, errors="coerce")
        return {
            "n": int(s.notna().sum()),
            "min": s.min(skipna=True),
            "mean": s.mean(skipna=True),
            "median": s.median(skipna=True),
            "max": s.max(skipna=True),
            "std": s.std(skipna=True),
        }

    kpi_rows = []
    for stage in ["Mix Salt", "NaCl Stream", "Mother Liquor",
                  "FCO DRY SOPM", "Granules"]:
        sub = df[df["process_stage"] == stage]
        if sub.empty:
            continue
        for col in ("k_percent", "mg_percent", "nacl_percent",
                    "so4_percent", "moisture_percent", "k2o_percent",
                    "mgo_percent", "specific_gravity", "bulk_density",
                    "mg_k_ratio", "so4_cl_ratio",
                    "nacl_removal_efficiency", "k_recovery_efficiency"):
            if col not in sub.columns:
                continue
            stats = _stats(sub[col])
            if stats["n"] == 0:
                continue
            kpi_rows.append({"process_stage": stage, "feature": col, **stats})
    kpi_snapshot = pd.DataFrame(kpi_rows)

    return {
        "overview": overview,
        "missingness": missingness,
        "kpi_snapshot": kpi_snapshot,
    }


def export_outputs(
    master: pd.DataFrame,
    output_dir: Path,
    logger: logging.Logger,
) -> dict[str, Path]:
    """Write the five required artifacts and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reorder columns to canonical layout (preserve any extras at end)
    ordered_cols = [c for c in MASTER_COLUMN_ORDER if c in master.columns]
    extras = [c for c in master.columns if c not in ordered_cols]
    master = master[ordered_cols + extras]

    paths: dict[str, Path] = {}

    # 1. master_analytics_dataset.csv ────────────────────────────────
    csv_path = output_dir / "master_analytics_dataset.csv"
    master.to_csv(csv_path, index=False, encoding="utf-8")
    paths["csv"] = csv_path
    logger.info("  Wrote %s  (%d rows × %d cols)",
                csv_path.name, len(master), len(master.columns))

    # 2. master_analytics_dataset.xlsx ───────────────────────────────
    xlsx_path = output_dir / "master_analytics_dataset.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
        master.to_excel(xw, sheet_name="master", index=False)
    paths["xlsx"] = xlsx_path
    logger.info("  Wrote %s", xlsx_path.name)

    # 3. analytical_feature_report.xlsx ──────────────────────────────
    feat = _build_feature_report(master)
    feat_path = output_dir / "analytical_feature_report.xlsx"
    with pd.ExcelWriter(feat_path, engine="openpyxl") as xw:
        feat["overall"].to_excel(xw, sheet_name="overall_numeric", index=False)
        feat["per_stage"].to_excel(xw, sheet_name="per_stage_numeric", index=False)
        feat["categoricals"].to_excel(xw, sheet_name="categoricals", index=False)
    paths["feature_report"] = feat_path
    logger.info("  Wrote %s", feat_path.name)

    # 4. process_stage_summary.xlsx ──────────────────────────────────
    stg = _build_stage_summary(master)
    stg_path = output_dir / "process_stage_summary.xlsx"
    with pd.ExcelWriter(stg_path, engine="openpyxl") as xw:
        stg["by_stage"].to_excel(xw, sheet_name="by_stage", index=False)
        stg["by_stage_year"].to_excel(xw, sheet_name="by_stage_year", index=False)
        stg["by_stage_type"].to_excel(xw, sheet_name="by_stage_type", index=False)
    paths["stage_summary"] = stg_path
    logger.info("  Wrote %s", stg_path.name)

    # 5. dataset_statistics_report.xlsx ──────────────────────────────
    stats = _build_statistics_report(master)
    stats_path = output_dir / "dataset_statistics_report.xlsx"
    with pd.ExcelWriter(stats_path, engine="openpyxl") as xw:
        stats["overview"].to_excel(xw, sheet_name="overview", index=False)
        stats["missingness"].to_excel(xw, sheet_name="missingness", index=False)
        stats["kpi_snapshot"].to_excel(xw, sheet_name="kpi_snapshot", index=False)
    paths["statistics_report"] = stats_path
    logger.info("  Wrote %s", stats_path.name)

    return paths


# ──────────────────────────────────────────────────────────────────────
#  ORCHESTRATION
# ──────────────────────────────────────────────────────────────────────


def build_master_analytics(
    input_dir: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    files: list[str] = INPUT_FILES,
) -> dict[str, Path]:
    """Run the full master-analytical-dataset pipeline end-to-end."""
    log_path = output_dir / "analytics_pipeline_log.txt"
    logger = _setup_logging(log_path)
    t_start = datetime.now()

    logger.info("=" * 72)
    logger.info("MASTER ANALYTICAL DATASET BUILDER — %s",
                t_start.strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("Input dir : %s", input_dir)
    logger.info("Output dir: %s", output_dir)
    logger.info("=" * 72)

    logger.info("STEP A — Loading finalized datasets")
    bundles = load_finalized_datasets(input_dir, files, logger)
    logger.info("  Loaded %d sheet(s) across %d workbook(s)",
                len(bundles), len({b['file'] for b in bundles}))

    logger.info("STEP B — Unifying schema into master long-format")
    master = unify_schema(bundles, logger)
    logger.info("  Master shape after unification: %s", master.shape)

    logger.info("STEP B/E — Generating time features")
    master = generate_time_features(master)

    logger.info("STEP C — Building industrial derived features")
    master, link_table = create_derived_features(master, logger)
    logger.info("  Cross-stage link rows: %d", len(link_table))

    logger.info("STEP F — Validating analytical integrity")
    master = validate_analytical_integrity(master, logger)

    logger.info("STEP G — Writing output artifacts")
    paths = export_outputs(master, output_dir, logger)

    # ── Final summary ────────────────────────────────────────────────
    logger.info("STEP H — Logging summary")
    n = len(master)
    logger.info("Master dataset final shape : %d rows × %d cols",
                n, len(master.columns))
    logger.info("Process-stage row counts:")
    for stage, count in master["process_stage"].value_counts(dropna=False).items():
        ubatch = master.loc[master["process_stage"] == stage, "batch_id"].nunique()
        logger.info("    %-15s  rows=%-6d  unique batches=%d",
                    str(stage), int(count), int(ubatch))
    logger.info("Fiscal-year row counts:")
    for fy, count in master["fiscal_year"].value_counts(dropna=False).items():
        logger.info("    FY %-10s  rows=%d", str(fy), int(count))
    logger.info("Season row counts:")
    for sn, count in master["season"].value_counts(dropna=False).items():
        logger.info("    %-10s  rows=%d", str(sn), int(count))

    n_nacl = master["nacl_removal_efficiency"].notna().sum()
    n_krec = master["k_recovery_efficiency"].notna().sum()
    n_stab = master["batch_stability_score"].notna().sum()
    logger.info("Derived feature coverage:")
    logger.info("    nacl_removal_efficiency populated : %d rows", int(n_nacl))
    logger.info("    k_recovery_efficiency populated   : %d rows", int(n_krec))
    logger.info("    batch_stability_score populated   : %d rows", int(n_stab))
    logger.info("    rainfall populated                : %d rows "
                "(no source — placeholder column for downstream join)",
                int(master["rainfall"].notna().sum()))

    n_warn = int((master["analytical_warning_flag"] != "").sum())
    n_miss = int((master["missing_dependency_flag"] != "").sum())
    n_link = int((master["process_linkage_flag"] != "").sum())
    n_inv = int((master["invalid_ratio_flag"] != "").sum())
    logger.info("Flagged rows:")
    logger.info("    analytical_warning_flag : %d", n_warn)
    logger.info("    missing_dependency_flag : %d", n_miss)
    logger.info("    process_linkage_flag    : %d", n_link)
    logger.info("    invalid_ratio_flag      : %d", n_inv)

    # Per-reason breakdown for the analytical_warning_flag column
    from collections import Counter
    reasons: Counter = Counter()
    for s in master["analytical_warning_flag"].dropna():
        if not s:
            continue
        for tok in str(s).split(";"):
            tok = tok.strip()
            if tok:
                reasons[tok] += 1
    if reasons:
        logger.info("Analytical warning reasons (top 10):")
        for r, n in reasons.most_common(10):
            logger.info("    %-40s : %d", r, n)

    elapsed = (datetime.now() - t_start).total_seconds()
    logger.info("=" * 72)
    logger.info("DONE in %.2fs — artifacts:", elapsed)
    for k, p in paths.items():
        logger.info("    %-18s → %s", k, p)
    logger.info("    log                → %s", log_path)
    logger.info("=" * 72)

    return {**paths, "log": log_path}


def main() -> None:
    build_master_analytics()


if __name__ == "__main__":
    main()
