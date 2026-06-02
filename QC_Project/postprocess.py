"""
postprocess.py
==============
Senior-grade post-processing script for QC process-wise Excel/CSV outputs.

Handles:
  1. Scraped border noise removal (empty index rows)
  2. Decimal-shift repair for percentage columns (values > 100)
  3. Raw-data cross-validation (spot-checks cleaned values against source)
  4. Re-consolidation and export back to Excel

Usage:
    python postprocess.py                          # uses defaults below
    python postprocess.py --input_dir output/      # custom input dir
    python postprocess.py --validate               # enable raw cross-check
"""

# PEP 563 — defer annotation evaluation so PEP 604 unions work on Python 3.9.
from __future__ import annotations

import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Directory containing the cleaned Excel/CSV files to post-process
DEFAULT_INPUT_DIR = Path(r"d:\manthan new\QC_Project\output")

# Output file for the post-processed workbook
DEFAULT_OUTPUT_FILE = Path(r"d:\manthan new\QC_Project\output\postprocessed_qc.xlsx")

# Source raw files for cross-validation
RAW_SOURCE_FILES = [
    Path(r"d:\manthan new\LAB ANALYSIS DATA  2025-2026.xlsx"),
    Path(r"d:\manthan new\Lab Analysis Data 2019-20.ods"),
    Path(r"d:\manthan new\Lab Analysis Data 2021-2022.ods"),
    Path(r"d:\manthan new\LAB ANALYSIS DATA 2022-23.xlsx"),
    Path(r"d:\manthan new\LAB ANALYSIS DATA 2023-24.xlsx"),
]

# Process sheets to target (exact sheet names inside the Excel workbook)
TARGET_SHEETS = ["Mix Salt", "NaCl", "ML", "Dry SOPM", "FCO Dry SOPM", "Granules"]

# Columns that are identity / non-numeric — never touched by decimal repair
IDENTITY_COLS = {"Date", "Batch Number", "Sample ID", "_anomaly"}

# Columns subject to percentage-range semantic checks (0–100).
PERCENT_PATTERN = re.compile(r"%|K2O|MgO", re.I)

# Specific Gravity / Bulk Density semantic ranges.
SPGR_PATTERN = re.compile(r"specific\s*gravity|spgr", re.I)
BD_PATTERN   = re.compile(r"bulk\s*density|^bd$|b\.d", re.I)

# Cross-validation tolerance: cleaned value must match raw within this fraction
VALIDATION_TOLERANCE = 0.02   # 2 % relative tolerance

# Semantic-validation bounds (used by `enforce_semantic_bounds`).
SEMANTIC_RANGES: dict[str, tuple[float, float]] = {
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
    # Physical properties
    "Specific Gravity": (0.5, 3.5),
    "Bulk Density":     (0.1, 5.0),
}

# ---------------------------------------------------------------------------
# Rule 1 — Scraped border noise removal
# ---------------------------------------------------------------------------

def _is_chemical_col(col: str) -> bool:
    """True if the column carries chemistry data (not identity)."""
    return col not in IDENTITY_COLS


def remove_border_noise(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows that are pure visual artefacts:
      a) Both Date AND Batch Number are null/empty  →  drop unconditionally.
      b) Date + Batch Number present but ALL chemistry columns are null  →  drop.
    """
    if df.empty:
        return df

    chem_cols = [c for c in df.columns if _is_chemical_col(c)
                 and c not in ("Date", "Batch Number", "Sample ID")]

    def _null_or_blank(val) -> bool:
        if val is None:
            return True
        if isinstance(val, float) and np.isnan(val):
            return True
        return str(val).strip() in ("", "nan", "None", "NaT")

    keep_mask = []
    for _, row in df.iterrows():
        date_missing  = _null_or_blank(row.get("Date"))
        batch_missing = _null_or_blank(row.get("Batch Number"))

        # Rule 1a — both identity fields absent
        if date_missing and batch_missing:
            keep_mask.append(False)
            continue

        # Rule 1b — identity present but all chemistry null
        if chem_cols:
            all_chem_null = all(_null_or_blank(row.get(c)) for c in chem_cols)
            if all_chem_null:
                keep_mask.append(False)
                continue

        keep_mask.append(True)

    cleaned = df[keep_mask].reset_index(drop=True)
    dropped = len(df) - len(cleaned)
    if dropped:
        print(f"    [NOISE] Dropped {dropped} border/empty rows.")
    return cleaned


# ---------------------------------------------------------------------------
# Rule 2 — Strict semantic-range rejection (NO repair, preserves raw match)
#
# The pipeline must reproduce raw values EXACTLY. Therefore we DO NOT try to
# "repair" suspicious-looking values with decimal shifts (e.g. 644 -> 6.44).
# Instead, any value that is semantically impossible for its column type is
# rejected outright (set to NaN). This guarantees the final output is a
# subset of valid raw values - never a transformed/derived value.
# ---------------------------------------------------------------------------

def _column_bounds(col: str) -> tuple[float, float] | None:
    """Return (lo, hi) bounds for `col`, or None if no rule applies."""
    if col in SEMANTIC_RANGES:
        return SEMANTIC_RANGES[col]
    if SPGR_PATTERN.search(col):
        return (0.5, 3.5)
    if BD_PATTERN.search(col):
        return (0.1, 5.0)
    if PERCENT_PATTERN.search(col):
        return (0.0, 100.0)
    return None


def reject_impossible_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Set any value outside the semantic range for its column to NaN.

    No 'repair' is attempted; values are either preserved as-is when valid
    or replaced with NaN when impossible. This keeps the cleaned dataset
    aligned exactly with raw values that pass validation.
    """
    if df.empty:
        return df

    df = df.copy()
    total_nulled = 0
    nulled_by_col: dict[str, int] = {}

    for col in df.columns:
        if col in IDENTITY_COLS:
            continue
        bounds = _column_bounds(col)
        if bounds is None:
            continue
        lo, hi = bounds
        series = pd.to_numeric(df[col], errors="coerce")
        bad = series.notna() & ((series < lo) | (series > hi))
        n_bad = int(bad.sum())
        if n_bad == 0:
            continue
        series.loc[bad] = np.nan
        df[col] = series
        nulled_by_col[col] = n_bad
        total_nulled += n_bad

    if total_nulled:
        details = ", ".join(f"{c}:{n}" for c, n in nulled_by_col.items())
        print(f"    [VALIDATE] nulled {total_nulled} out-of-range "
              f"values  ({details}).")
    return df


# Backwards-compatible alias - finalize_2021_2022.py imports this name.
def repair_decimal_shifts(df: pd.DataFrame) -> pd.DataFrame:
    """Deprecated name. Now performs strict semantic rejection (no repair)."""
    return reject_impossible_values(df)


# ---------------------------------------------------------------------------
# Rule 3 — Raw-data cross-validation
# ---------------------------------------------------------------------------

def _load_raw_values(batch_col: str = "BATCH NO") -> dict[str, dict[str, list[float]]]:
    """
    Load all raw source files and build a lookup:
        { batch_number: { col_token: [raw_values] } }

    col_token is the lower-cased, stripped column name without % signs.
    Used for spot-checking cleaned values against source truth.
    """
    lookup: dict[str, dict[str, list[float]]] = {}

    for fpath in RAW_SOURCE_FILES:
        if not fpath.exists():
            continue
        try:
            engine = "odf" if fpath.suffix.lower() == ".ods" else "openpyxl"
            xl = pd.ExcelFile(str(fpath), engine=engine)
            for sheet in xl.sheet_names:
                try:
                    raw = xl.parse(sheet, header=None, dtype=str)
                except Exception:
                    continue

                # Find header row (first row with 'batch' keyword)
                header_row = None
                for i, row in raw.iterrows():
                    vals = [str(v).lower().strip() for v in row if pd.notna(v)]
                    if any("batch" in v for v in vals):
                        header_row = i
                        break
                if header_row is None:
                    continue

                raw.columns = [str(raw.iloc[header_row, c]).strip()
                                for c in range(raw.shape[1])]
                raw = raw.iloc[header_row + 1:].reset_index(drop=True)

                # Find batch column
                batch_candidates = [c for c in raw.columns
                                    if "batch" in c.lower()]
                if not batch_candidates:
                    continue
                bcol = batch_candidates[0]

                for _, row in raw.iterrows():
                    batch = str(row.get(bcol, "")).strip()
                    if not batch or batch in ("nan", "None", ""):
                        continue
                    if batch not in lookup:
                        lookup[batch] = {}
                    for col, val in row.items():
                        if col == bcol:
                            continue
                        try:
                            fval = float(str(val).replace(",", "").strip())
                        except (ValueError, TypeError):
                            continue
                        token = re.sub(r"[%\s]", "", str(col)).lower()
                        lookup[batch].setdefault(token, []).append(fval)
        except Exception:
            continue

    return lookup


def cross_validate(df: pd.DataFrame, raw_lookup: dict,
                   process_name: str) -> pd.DataFrame:
    """
    Spot-check cleaned numeric values against raw source values.
    Flags rows where the cleaned value deviates > VALIDATION_TOLERANCE
    from every raw value found for that batch number.

    Adds a '_validation_flag' column with mismatch descriptions.
    Does NOT modify the cleaned values — only flags.
    """
    if df.empty or not raw_lookup:
        return df

    if "Batch Number" not in df.columns:
        return df

    flags: list[str] = [""] * len(df)

    chem_cols = [c for c in df.columns
                 if c not in IDENTITY_COLS and PERCENT_PATTERN.search(c)]

    for pos, (_, row) in enumerate(df.iterrows()):
        batch = str(row.get("Batch Number", "")).strip()
        if not batch or batch in ("nan", "None"):
            continue
        if batch not in raw_lookup:
            continue

        mismatches: list[str] = []
        for col in chem_cols:
            cleaned_val = row.get(col)
            if cleaned_val is None or (isinstance(cleaned_val, float)
                                       and np.isnan(cleaned_val)):
                continue
            try:
                cv = float(cleaned_val)
            except (ValueError, TypeError):
                continue

            token = re.sub(r"[%\s]", "", col).lower()
            raw_vals = raw_lookup[batch].get(token, [])
            if not raw_vals:
                continue

            # Check if cleaned value is within tolerance of ANY raw value
            matched = any(
                abs(cv - rv) <= VALIDATION_TOLERANCE * max(abs(rv), 1e-9)
                for rv in raw_vals
            )
            if not matched:
                closest = min(raw_vals, key=lambda rv: abs(cv - rv))
                mismatches.append(
                    f"{col}: cleaned={cv:.4f} vs raw≈{closest:.4f}"
                )

        if mismatches:
            flags[pos] = " | ".join(mismatches)

    flagged = sum(1 for f in flags if f)
    if flagged:
        print(f"    [VALIDATE] {process_name}: {flagged} rows have "
              f"value mismatches vs raw source.")
    else:
        print(f"    [VALIDATE] {process_name}: All spot-checked values "
              f"match raw source within {VALIDATION_TOLERANCE*100:.0f}% tolerance.")

    df = df.copy()
    df["_validation_flag"] = flags
    # Drop the flag column if nothing was flagged (keep output clean)
    if not flagged:
        df.drop(columns=["_validation_flag"], inplace=True)
    return df


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _read_input(input_path: Path) -> dict[str, pd.DataFrame]:
    """
    Read a single Excel workbook and return {sheet_name: DataFrame}.
    Only loads sheets whose names are in TARGET_SHEETS.
    """
    result: dict[str, pd.DataFrame] = {}
    try:
        xl = pd.ExcelFile(str(input_path), engine="openpyxl")
        for sheet in xl.sheet_names:
            if sheet in TARGET_SHEETS:
                df = xl.parse(sheet, dtype=str)
                result[sheet] = df
                print(f"  [READ] '{sheet}': {len(df)} rows")
    except Exception as e:
        print(f"  [ERROR] Cannot read {input_path.name}: {e}")
    return result


def _collect_input_files(input_dir: Path) -> list[Path]:
    """Return all .xlsx files in input_dir that are not the output file."""
    return sorted(
        p for p in input_dir.glob("*.xlsx")
        if "postprocessed" not in p.name.lower()
    )


def _export(sheets: dict[str, pd.DataFrame], output_path: Path) -> None:
    """Write all sheets to a styled Excel workbook."""
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(str(output_path), engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df_out = df.copy()
            if "Date" in df_out.columns:
                df_out["Date"] = df_out["Date"].astype(str).replace(
                    {"nan": "", "None": "", "NaT": ""}
                )
            df_out.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    # Apply minimal styling
    wb = load_workbook(str(output_path))
    header_fill = PatternFill("solid", fgColor="1F4E79")
    header_font = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
    alt_fill    = PatternFill("solid", fgColor="D6E4F0")
    thin        = Side(style="thin")
    border      = Border(left=thin, right=thin, top=thin, bottom=thin)

    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        n_cols = ws.max_column

        # Header row
        for c in range(1, n_cols + 1):
            cell = ws.cell(1, c)
            cell.fill   = header_fill
            cell.font   = header_font
            cell.border = border
            cell.alignment = Alignment(horizontal="center",
                                       vertical="center", wrap_text=True)
        ws.row_dimensions[1].height = 28
        ws.freeze_panes = "A2"

        # Data rows
        for r in range(2, ws.max_row + 1):
            fill = alt_fill if r % 2 == 0 else PatternFill()
            for c in range(1, n_cols + 1):
                cell = ws.cell(r, c)
                cell.border    = border
                cell.alignment = Alignment(horizontal="center",
                                           vertical="center")
                if fill.fill_type:
                    cell.fill = fill

        # Auto-width
        for col_cells in ws.columns:
            max_len = max(
                (len(str(cell.value)) for cell in col_cells
                 if cell.value is not None),
                default=8,
            )
            ws.column_dimensions[
                get_column_letter(col_cells[0].column)
            ].width = min(max_len + 2, 40)

    wb.save(str(output_path))
    print(f"\n  [SAVED] {output_path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(input_dir: Path, output_file: Path, validate: bool = False) -> None:
    print("\n" + "=" * 62)
    print("  QC POST-PROCESSOR  —  Decimal Repair + Noise Removal")
    print("=" * 62)

    # Collect input files
    input_files = _collect_input_files(input_dir)
    if not input_files:
        print(f"  [ABORT] No .xlsx files found in {input_dir}")
        sys.exit(1)

    print(f"\n  Input files found: {len(input_files)}")
    for f in input_files:
        print(f"    • {f.name}")

    # Optionally load raw lookup for cross-validation
    raw_lookup: dict = {}
    if validate:
        print("\n  Loading raw source files for cross-validation...")
        raw_lookup = _load_raw_values()
        print(f"  Raw lookup: {len(raw_lookup)} unique batch numbers indexed.")

    # Process each file
    all_sheets: dict[str, pd.DataFrame] = {}

    for fpath in input_files:
        print(f"\n  ── Processing: {fpath.name} ──")
        sheets = _read_input(fpath)

        for sheet_name, df in sheets.items():
            print(f"\n  [{sheet_name}]  {len(df)} rows in")

            # ── Rule 1: border noise ──────────────────────────────────────
            df = remove_border_noise(df)

            # ── Rule 2: decimal-shift repair ─────────────────────────────
            df = repair_decimal_shifts(df)

            # ── Rule 3: cross-validation ──────────────────────────────────
            if validate:
                df = cross_validate(df, raw_lookup, sheet_name)

            # Final drop of fully-null rows
            df.dropna(how="all", inplace=True)
            df.reset_index(drop=True, inplace=True)

            print(f"  [{sheet_name}]  {len(df)} rows out")

            # Merge with any same-named sheet from a previous file
            if sheet_name in all_sheets:
                all_sheets[sheet_name] = pd.concat(
                    [all_sheets[sheet_name], df],
                    axis=0, ignore_index=True, sort=False
                ).drop_duplicates().reset_index(drop=True)
            else:
                all_sheets[sheet_name] = df

    if not all_sheets:
        print("  [ABORT] No usable data after processing.")
        sys.exit(1)

    # ── Export ────────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  EXPORT SUMMARY")
    print("=" * 62)
    for name, df in all_sheets.items():
        print(f"  {name:<22} {len(df):>6} rows  {len(df.columns):>3} cols")

    _export(all_sheets, output_file)
    print("\n  Done.\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="QC post-processor: noise removal + decimal repair"
    )
    parser.add_argument(
        "--input_dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing cleaned .xlsx files",
    )
    parser.add_argument(
        "--output_file",
        type=Path,
        default=DEFAULT_OUTPUT_FILE,
        help="Path for the post-processed output workbook",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        default=False,
        help="Cross-check cleaned values against raw source files",
    )
    args = parser.parse_args()
    run(args.input_dir, args.output_file, args.validate)
