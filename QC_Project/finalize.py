"""finalize.py — Generic post-process + raw-alignment check.

Works on ANY Lab Analysis Data workbook that follows the standard
QC sheet layout. Handles .xlsx (openpyxl) and .ods (odf) sources.

Sheet → process mapping is auto-discovered by reusing the pipeline's
`classification.classify_table` — no per-file config required.

Usage
-----
    python finalize.py --raw "<raw_path>" [--cleaned <cleaned_path>] [--output <final_path>]

Defaults (when omitted):
    --cleaned  =  output/cleaned_qc_<tag>.xlsx
    --output   =  output/final_<tag>.xlsx
where <tag> is derived from the raw filename, e.g. "2019_2020".

Examples:
    python finalize.py --raw "d:\\manthan new\\Lab Analysis Data 2021-2022.ods"
    python finalize.py --raw "d:\\Manthan Varma\\LAB ANALYSIS DATA 2023-24.xlsx"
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

# ── Reuse pipeline modules (no pipeline code is modified) ─────────────
sys.path.insert(0, str(Path(__file__).parent))
from classification import classify_table          # noqa: E402
from postprocess import (                          # noqa: E402
    remove_border_noise,
    repair_decimal_shifts,
    _export,
)

ABS_TOL = 0.01
OUTPUT_DIR = Path(__file__).parent / "output"


# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def _engine_for(path: Path) -> str:
    """openpyxl for .xlsx, odf for .ods."""
    return "odf" if path.suffix.lower() == ".ods" else "openpyxl"


def _derive_tag(path: Path) -> str:
    """Extract a year tag like '2019_2020' from the raw filename.

    Handles all these patterns:
        Lab Analysis Data 2019-20.ods         -> 2019_2020
        Lab Analysis Data 2021-2022.ods       -> 2021_2022
        LAB ANALYSIS DATA 2022-23.xlsx        -> 2022_2023
        LAB ANALYSIS DATA  2025-2026.xlsx     -> 2025_2026
    """
    stem = path.stem.lower()
    m = re.search(r"(20\d{2})[\s_\-]+(\d{2,4})", stem)
    if m:
        yr1, yr2 = m.group(1), m.group(2)
        if len(yr2) == 2:
            yr2 = "20" + yr2
        return f"{yr1}_{yr2}"
    m = re.search(r"(20\d{2})", stem)
    if m:
        return m.group(1)
    return re.sub(r"\W+", "_", path.stem)


def _find_header_row(raw_df: pd.DataFrame, max_scan: int = 20) -> int | None:
    """Return index of the first row that looks like a chemistry header."""
    for i in range(min(max_scan, len(raw_df))):
        vals = [str(v).strip() for v in raw_df.iloc[i]
                if pd.notna(v) and str(v).strip()]
        if len(vals) < 6:
            continue
        density = len(vals) / raw_df.shape[1] if raw_df.shape[1] else 0
        if density < 0.25:
            continue
        joined = " ".join(v.lower() for v in vals)
        if any(kw in joined for kw in (
            "batch", "ca%", "mg%", "k%", "k2so4", "nacl%", "moisture"
        )):
            return i
    return None


def detect_sheet_map(raw_path: Path) -> dict[str, list[str]]:
    """
    Auto-build {process_name: [raw_sheet, ...]} by reading each raw
    sheet's header row and running it through classification.classify_table.
    """
    engine = _engine_for(raw_path)
    xl = pd.ExcelFile(str(raw_path), engine=engine)
    mapping: dict[str, list[str]] = {}

    for sheet in xl.sheet_names:
        try:
            raw = xl.parse(sheet, header=None, dtype=str)
        except Exception:
            continue
        if raw.empty:
            continue

        hdr_idx = _find_header_row(raw)
        if hdr_idx is None:
            continue

        header_cols = [str(raw.iloc[hdr_idx, c]).strip()
                       for c in range(raw.shape[1])]
        header_cols = [c for c in header_cols if c]

        process = classify_table(sheet, header_cols)
        if not process:
            continue
        mapping.setdefault(process, []).append(sheet)

    return mapping


# ──────────────────────────────────────────────────────────────────────
# Raw-value lookup (vertical + horizontal layouts)
# ──────────────────────────────────────────────────────────────────────

_BATCH_PAT = re.compile(r"^\d{3}/\d{2}/\d{2}$")


def _tok(col_name: str) -> str:
    s = str(col_name).lower()
    s = re.sub(r"[\s%\(\)\/\\\.]+", "", s)
    s = s.replace("sulphate", "so4").replace("sulfate", "so4")
    s = s.replace("chloride", "cl").replace("calcium", "ca")
    s = s.replace("magnesium", "mg").replace("potassium", "k")
    s = s.replace("sodium", "na").replace("insoluble", "insol")
    s = s.replace("specific", "").replace("gravity", "spgr")
    s = s.replace("bulk", "bd").replace("density", "bd")
    return s


def build_lookup(raw_path: Path,
                 sheet_names: list[str]) -> dict[str, dict[str, list[float]]]:
    """{batch_number: {col_token: [values]}} from specific raw sheets.
    Handles both vertical (single block) and horizontal (side-by-side
    monthly blocks) layouts."""
    engine = _engine_for(raw_path)
    lookup: dict[str, dict[str, list[float]]] = {}
    raw_xl = pd.ExcelFile(str(raw_path), engine=engine)

    for sheet in sheet_names:
        if sheet not in raw_xl.sheet_names:
            continue
        try:
            raw = raw_xl.parse(sheet, header=None, dtype=str)
        except Exception:
            continue

        hdr_idx = _find_header_row(raw)
        if hdr_idx is None:
            continue

        header_row = [str(raw.iloc[hdr_idx, c]).strip()
                      for c in range(raw.shape[1])]
        batch_positions = [j for j, h in enumerate(header_row)
                           if "batch" in h.lower() and h.strip()]

        if len(batch_positions) > 1:
            block_width = batch_positions[1] - batch_positions[0]
            for start_col in batch_positions:
                end_col = start_col + block_width
                block_headers = header_row[start_col:end_col]
                batch_idx = next(
                    (j for j, h in enumerate(block_headers)
                     if "batch" in h.lower()), None,
                )
                if batch_idx is None:
                    continue
                for i in range(hdr_idx + 1, len(raw)):
                    row_vals = [
                        str(raw.iloc[i, start_col + j]).strip()
                        if start_col + j < raw.shape[1] else ""
                        for j in range(len(block_headers))
                    ]
                    batch = row_vals[batch_idx] if batch_idx < len(row_vals) else ""
                    if not _BATCH_PAT.match(batch):
                        continue
                    lookup.setdefault(batch, {})
                    for j, col in enumerate(block_headers):
                        if j == batch_idx or not col.strip():
                            continue
                        v = row_vals[j] if j < len(row_vals) else ""
                        try:
                            fval = float(v.replace(",", ""))
                            if np.isnan(fval):
                                continue
                        except Exception:
                            continue
                        lookup[batch].setdefault(_tok(col), []).append(fval)
        else:
            cols = header_row
            data = raw.iloc[hdr_idx + 1:].copy()
            data.columns = range(len(data.columns))
            batch_col_idx = next(
                (j for j, h in enumerate(cols)
                 if "batch" in h.lower()), None,
            )
            if batch_col_idx is None:
                continue
            for _, row in data.iterrows():
                batch = str(row.get(batch_col_idx, "")).strip()
                if not _BATCH_PAT.match(batch):
                    continue
                lookup.setdefault(batch, {})
                for j, col in enumerate(cols):
                    if j == batch_col_idx or not col.strip():
                        continue
                    try:
                        fval = float(str(row.get(j, "")).replace(",", ""))
                        if np.isnan(fval):
                            continue
                    except Exception:
                        continue
                    lookup[batch].setdefault(_tok(col), []).append(fval)

    return lookup


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

IDENTITY = {"Date", "Batch Number", "Sample ID", "_anomaly", "_validation_flag"}
CHEM_RE  = re.compile(r"%|K2O|MgO|Specific|Gravity|Bulk|Density", re.I)


def run(raw_path: Path, cleaned_path: Path, output_path: Path) -> int:
    if not raw_path.exists():
        print(f"  [ERROR] Raw file not found: {raw_path}")
        return 2
    if not cleaned_path.exists():
        print(f"  [ERROR] Cleaned file not found: {cleaned_path}")
        print(f"          Run `python main.py` first (point it at {raw_path.name}).")
        return 2

    # ── Post-process ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"  POST-PROCESSING: {raw_path.name}")
    print("=" * 60)

    xl = pd.ExcelFile(str(cleaned_path), engine="openpyxl")
    sheets_out: dict[str, pd.DataFrame] = {}

    for sheet in xl.sheet_names:
        if sheet.endswith("_Anomalies"):
            continue
        df = xl.parse(sheet, dtype=str)
        print(f"\n  [{sheet}]  {len(df)} rows in")
        df = remove_border_noise(df)
        df = repair_decimal_shifts(df)  # strict semantic rejection alias
        df.dropna(how="all", inplace=True)
        df.reset_index(drop=True, inplace=True)
        print(f"  [{sheet}]  {len(df)} rows out")
        sheets_out[sheet] = df

    _export(sheets_out, output_path)

    # ── Auto-discover SHEET_MAP from raw workbook ───────────────────
    print("\n" + "=" * 60)
    print(f"  ALIGNMENT CHECK vs Raw: {raw_path.name}")
    print("=" * 60)

    sheet_map = detect_sheet_map(raw_path)
    print("\n  Auto-detected sheet mapping:")
    for proc, sheets in sheet_map.items():
        print(f"    {proc:<14} <- {sheets}")

    # ── Per-process alignment check ──────────────────────────────────
    grand_checked = grand_matched = grand_mismatch = grand_missed = 0

    for sheet_name, df in sheets_out.items():
        if "Batch Number" not in df.columns:
            continue

        raw_sheets = sheet_map.get(sheet_name, [])
        if not raw_sheets:
            print(f"\n  [{sheet_name}]  SKIPPED - no matching raw sheet detected")
            continue

        print(f"\n  Building lookup for [{sheet_name}] from raw sheets: {raw_sheets}")
        raw_lookup = build_lookup(raw_path, raw_sheets)
        print(f"  Lookup: {len(raw_lookup)} batch numbers")

        chem_cols = [c for c in df.columns
                     if c not in IDENTITY and CHEM_RE.search(c)]

        s_checked = s_matched = s_mismatch = s_missed = 0
        mismatches: list[str] = []

        for _, row in df.iterrows():
            batch = str(row.get("Batch Number", "")).strip()
            if not batch or batch in ("nan", "None"):
                continue
            if batch not in raw_lookup:
                s_missed += 1
                continue
            rb = raw_lookup[batch]
            for col in chem_cols:
                try:
                    cv = float(str(row.get(col, "")).replace(",", ""))
                    if np.isnan(cv):
                        continue
                except Exception:
                    continue
                raw_vals = rb.get(_tok(col), [])
                if not raw_vals:
                    continue
                s_checked += 1
                if any(abs(cv - rv) <= ABS_TOL for rv in raw_vals):
                    s_matched += 1
                else:
                    s_mismatch += 1
                    closest = min(raw_vals, key=lambda rv: abs(cv - rv))
                    mismatches.append(
                        f"    Batch={batch}  Col={col}  "
                        f"cleaned={cv:.4f}  raw={closest:.4f}  "
                        f"diff={abs(cv - closest):.4f}"
                    )

        pct = (s_matched / s_checked * 100) if s_checked else 0
        status = "PASS" if s_mismatch == 0 else "MISMATCH"
        print(f"  [{sheet_name}]  {status}")
        print(f"    Rows          : {len(df)}")
        print(f"    Batch in raw  : {len(df) - s_missed}  |  not in raw: {s_missed}")
        print(f"    Values checked: {s_checked}")
        print(f"    Matched       : {s_matched}  ({pct:.1f}%)")
        print(f"    Mismatches    : {s_mismatch}")
        if mismatches:
            print("    --- Mismatch detail (first 10) ---")
            for m in mismatches[:10]:
                print(m)

        grand_checked  += s_checked
        grand_matched  += s_matched
        grand_mismatch += s_mismatch
        grand_missed   += s_missed

    overall = (grand_matched / grand_checked * 100) if grand_checked else 0
    print("\n" + "=" * 60)
    print(f"  TOTAL values checked : {grand_checked}")
    print(f"  TOTAL matched        : {grand_matched}  ({overall:.2f}%)")
    print(f"  TOTAL mismatches     : {grand_mismatch}")
    print(f"  TOTAL missed batches : {grand_missed}")
    verdict = ("ALL VALUES ALIGN WITH RAW SOURCE"
               if grand_mismatch == 0
               else f"{grand_mismatch} MISMATCHES - REVIEW ABOVE")
    print(f"\n  {'OK' if grand_mismatch == 0 else 'WARN'}  {verdict}")
    print("=" * 60)
    print(f"\n  Final output: {output_path}\n")

    return 0 if grand_mismatch == 0 else 1


# ──────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--raw", required=True, type=Path,
                   help="Path to the raw Lab Analysis Data workbook (.xlsx or .ods)")
    p.add_argument("--cleaned", type=Path, default=None,
                   help="Path to cleaned_qc_*.xlsx (default: output/cleaned_qc_<tag>.xlsx)")
    p.add_argument("--output", type=Path, default=None,
                   help="Path for final_<tag>.xlsx (default: output/final_<tag>.xlsx)")
    args = p.parse_args()

    raw_path: Path = args.raw
    tag = _derive_tag(raw_path)

    cleaned_path = args.cleaned or (OUTPUT_DIR / f"cleaned_qc_{tag}.xlsx")
    output_path  = args.output  or (OUTPUT_DIR / f"final_{tag}.xlsx")

    exit_code = run(raw_path, cleaned_path, output_path)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
