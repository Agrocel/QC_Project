"""
extraction.py — Phase 1 & 2 & 3
Geometry extraction, table detection, and table extraction from Excel/ODS files.

Key design decisions:
- ODS sheets: single-pass whole-sheet extraction (finds header once, reads all data below)
- XLSX sheets: density-based region detection with gap tolerance for blank rows between months
- Header detection: scans up to 15 rows deep, handles buried headers
"""

# PEP 563 — defer annotation evaluation so PEP 604 union syntax (``X | None``)
# and PEP 585 generics (``dict[str]``) work on Python 3.9, which still uses
# ``types.GenericAlias.__or__`` only on 3.10+.
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Chemistry keywords used for header detection
# ---------------------------------------------------------------------------
CHEMISTRY_KEYWORDS = {
    "date", "batch", "sample", "mg", "nacl", "so4", "k2so4", "moisture",
    "mgo", "k2o", "spgr", "ca", "cl", "caso4", "mgso4", "mgcl", "mgcl2",
    "kcl", "insoluble", "quantity", "gravity", "density", "b.d",
    "raw", "water", "kl", "mt", "sr.no", "sr no",
    "potassium", "sodium", "calcium", "magnesium", "sulphate", "chloride",
    "insol", "bd", "bulk", "k2o%", "mgo%", "ca%", "mg%", "k%", "cl%",
    "so4%", "nacl%", "caso4%", "mgso4%", "k2so4%", "mgcl2%",
}

# Patterns that indicate non-data rows to skip
SKIP_ROW_PATTERNS = [
    re.compile(r"^\s*specification\s*$", re.I),
    re.compile(r"^\s*average\s*$", re.I),
    re.compile(r"^\s*avg\.?\s*$", re.I),
    re.compile(r"^\s*total\s*$", re.I),
    re.compile(r"^\s*std\.?\s*$", re.I),
    re.compile(r"^\s*min\.?\s*$", re.I),
    re.compile(r"^\s*max\.?\s*$", re.I),
    re.compile(r"^\s*remarks?\s*$", re.I),
    re.compile(r"^\s*note\s*$", re.I),
]

# Title-row pattern — rows like "NaCl Analysis Data April-2021-22"
_TITLE_PATTERN = re.compile(
    r"(analysis\s*data|analysis\s+report|\bdata\b.{0,20}\d{4})",
    re.I,
)


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _cell_to_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    return str(val).strip()


def _row_density(row: list[str]) -> float:
    if not row:
        return 0.0
    filled = sum(1 for c in row if c != "")
    return filled / len(row)


def _is_chemistry_header(row: list[str]) -> bool:
    """Return True if the row looks like a chemistry table header (≥2 keyword hits)."""
    non_empty = [c for c in row if c.strip()]
    if len(non_empty) < 6:
        return False
    density = len(non_empty) / len(row) if row else 0
    if density < 0.25:
        return False

    hits = 0
    for cell in row:
        token = re.sub(r"[\s%\(\)]", "", cell.lower())
        for kw in CHEMISTRY_KEYWORDS:
            kw_clean = re.sub(r"[\s%\(\)]", "", kw)
            if kw_clean and kw_clean in token:
                hits += 1
                break
    return hits >= 2


def _is_skip_row(row: list[str]) -> bool:
    non_empty = [c for c in row if c]
    if not non_empty:
        return True
    first = non_empty[0]
    for pat in SKIP_ROW_PATTERNS:
        if pat.match(first):
            return True
    # Formatting band: all non-empty cells identical
    unique_vals = set(c for c in non_empty if c)
    if len(unique_vals) == 1 and len(non_empty) > 2:
        return True
    return False


def _is_title_row(row: list[str]) -> bool:
    """True if the row is a merged-cell month/year title (not real data)."""
    non_empty = [c for c in row if c]
    if not non_empty:
        return False
    # Title rows typically have 1-2 non-empty cells with analysis/data keywords
    if len(non_empty) <= 3 and _TITLE_PATTERN.search(non_empty[0]):
        return True
    return False


def _row_has_any_numeric(row: list[str]) -> bool:
    for c in row:
        try:
            float(c.replace(",", ""))
            return True
        except ValueError:
            pass
    return False


# ---------------------------------------------------------------------------
# XLSX reader — unmerges cells, returns matrix
# ---------------------------------------------------------------------------

def _read_xlsx_sheet(wb_path: str, sheet_name: str) -> list[list[str]]:
    import openpyxl
    wb = openpyxl.load_workbook(wb_path, data_only=True)
    ws = wb[sheet_name]

    merge_map: dict[tuple[int, int], str] = {}
    for merged_range in list(ws.merged_cells.ranges):
        top_left = ws.cell(merged_range.min_row, merged_range.min_col).value
        val = _cell_to_str(top_left)
        for r in range(merged_range.min_row, merged_range.max_row + 1):
            for c in range(merged_range.min_col, merged_range.max_col + 1):
                merge_map[(r, c)] = val

    max_row = ws.max_row or 0
    max_col = ws.max_column or 0
    matrix: list[list[str]] = []
    for r in range(1, max_row + 1):
        row: list[str] = []
        for c in range(1, max_col + 1):
            if (r, c) in merge_map:
                row.append(merge_map[(r, c)])
            else:
                row.append(_cell_to_str(ws.cell(r, c).value))
        matrix.append(row)
    wb.close()
    return matrix


# ---------------------------------------------------------------------------
# ODS reader — returns matrix
# ---------------------------------------------------------------------------

def _read_ods_sheet(file_path: str, sheet_name: str) -> list[list[str]]:
    df = pd.read_excel(file_path, sheet_name=sheet_name,
                       header=None, engine="odf", dtype=str)
    df = df.fillna("")
    return df.values.tolist()


# ---------------------------------------------------------------------------
# ODS whole-sheet extractor (single-pass, handles buried headers)
# ---------------------------------------------------------------------------

def _extract_ods_sheet(matrix: list[list[str]], sheet_name: str,
                       file_name: str) -> list[dict]:
    """
    For ODS sheets: find the real chemistry header row (scanning up to row 15),
    then collect ALL data rows below it as one single DataFrame.

    Handles:
    - Blank rows before the header (rows 0-3 may be empty/title)
    - Blank rows between months (treated as separators, not table-enders)
    - Title rows like "NaCl Analysis Data April-2021-22" (skipped)
    - Repeated header rows mid-sheet (skipped)
    - First data row used as header (promoted correctly)
    - HORIZONTAL stacking: months placed side-by-side in extra columns
      (detected when sheet width >> expected chemistry columns)
    """
    if not matrix:
        return []

    # ── Detect horizontal stacking ────────────────────────────────────────
    # If the sheet is very wide (>30 cols) and contains repeated header
    # patterns across columns, de-stack horizontally first.
    raw_width = max(len(row) for row in matrix) if matrix else 0
    if raw_width > 30:
        result = _try_horizontal_destack(matrix, sheet_name, file_name)
        if result:
            return result

    # Cap width for normal processing
    max_col = 60
    matrix = [row[:max_col] for row in matrix]

    # ── Step 1: Find the real header row ─────────────────────────────────
    header_idx = None
    for i in range(min(20, len(matrix))):
        row = matrix[i]
        if _is_chemistry_header(row):
            header_idx = i
            break

    if header_idx is None:
        for i in range(min(10, len(matrix))):
            row = matrix[i]
            non_empty = [c for c in row if c]
            if len(non_empty) >= 4 and _row_has_any_numeric(row):
                if i > 0 and _is_chemistry_header(matrix[i - 1]):
                    header_idx = i - 1
                    break
                header_idx = i
                break

    if header_idx is None:
        return []

    raw_headers = matrix[header_idx]

    # Trim trailing empty columns
    last_col = len(raw_headers)
    while last_col > 0 and raw_headers[last_col - 1] == "":
        last_col -= 1
    raw_headers = raw_headers[:last_col]

    if len(raw_headers) < 4:
        return []

    # Check if the "header" row is actually a data row
    first_cell = raw_headers[0].strip().lower()
    PROCESS_NAMES = {"dry sopm", "mixed salt", "nacl", "ml", "fco", "granules",
                     "dry_sopm", "mixed_salt"}
    header_is_data = any(pn in first_cell for pn in PROCESS_NAMES)

    if header_is_data:
        found_real = False
        for i in range(header_idx - 1, max(-1, header_idx - 10), -1):
            if i < 0:
                break
            if _is_chemistry_header(matrix[i]):
                header_idx = i
                raw_headers = matrix[i][:last_col]
                header_is_data = False
                found_real = True
                break
        if not found_real:
            n = last_col
            raw_headers = [f"_col_{j}" for j in range(n)]

    # Deduplicate column names
    seen: dict[str, int] = {}
    clean_headers: list[str] = []
    for h in raw_headers:
        if h == "":
            h = f"_unnamed_{len(clean_headers)}"
        if h in seen:
            seen[h] += 1
            h = f"{h}_{seen[h]}"
        else:
            seen[h] = 0
        clean_headers.append(h)

    # ── Step 2: Collect ALL data rows below the header ────────────────────
    data_rows: list[list[str]] = []
    consecutive_empty = 0
    MAX_CONSECUTIVE_EMPTY = 8

    for i in range(header_idx + 1, len(matrix)):
        row = matrix[i][:last_col]
        while len(row) < last_col:
            row.append("")

        if _is_title_row(row):
            consecutive_empty = 0
            continue

        row_stripped = [c.strip() for c in row]
        header_stripped = [c.strip() for c in raw_headers]
        if row_stripped == header_stripped:
            consecutive_empty = 0
            continue

        if _is_skip_row(row):
            consecutive_empty += 1
            if consecutive_empty > MAX_CONSECUTIVE_EMPTY:
                break
            continue

        non_empty = [c for c in row if c.strip()]
        if not non_empty:
            consecutive_empty += 1
            if consecutive_empty > MAX_CONSECUTIVE_EMPTY:
                break
            continue

        consecutive_empty = 0
        data_rows.append(row)

    if len(data_rows) < 3:
        return []

    df = pd.DataFrame(data_rows, columns=clean_headers)
    df.replace({"-": np.nan, "—": np.nan, "--": np.nan,
                "N/A": np.nan, "n/a": np.nan, "": np.nan}, inplace=True)

    null_thresh = max(1, int(0.05 * len(df)))
    df.dropna(axis=1, thresh=null_thresh, inplace=True)
    df = df[[c for c in df.columns if not c.startswith("_unnamed_")]]

    if df.shape[1] < 4:
        return []

    return [{"file": file_name, "sheet": sheet_name, "df": df}]


def _try_horizontal_destack(matrix: list[list[str]], sheet_name: str,
                             file_name: str) -> list[dict] | None:
    """
    Handle sheets where months are placed side-by-side in extra columns.
    Detects repeated header patterns across columns and stacks them vertically.

    Returns list of dicts if successful, None if not a horizontal layout.

    Robustness improvements:
      • Uses the SMALLEST consistent diff between repeated-anchor positions
        as block_width — protects against the case where the FIRST block
        (at col 0) is followed by a huge empty gap before the next repeat
        (e.g. Mixed_salt 2021-22: anchor at col 0, then cols 518, 532, 546…
        with the true block width being 14, not 518).
      • Anchor candidates are restricted to identity columns that are
        always present (BATCH NO / SAMPLE ID / DATE) so spurious matches
        on chemistry cells don't pollute the detection.
      • Empty / repeated-header / junk rows in each block are filtered.
      • Empty blocks (no data rows with a valid batch number) are skipped.
    """
    if not matrix:
        return None

    # Find the header row (scan first 20 rows)
    header_row_idx = None
    for i in range(min(20, len(matrix))):
        row = matrix[i]
        if _is_chemistry_header(row):
            header_row_idx = i
            break

    if header_row_idx is None:
        return None

    header_row = matrix[header_row_idx]

    # ── Pick a stable identity anchor (BATCH NO / SAMPLE ID / DATE) ─────
    # Identity headers are stable across all blocks; chemistry tokens can
    # collide across processes and produce noisy anchors.
    IDENTITY_ANCHORS = [
        re.compile(r"^batch\s*(no\.?|number|#)?$", re.I),
        re.compile(r"^sample\s*(id|no\.?|#)?$", re.I),
        re.compile(r"^sr\.?\s*no\.?$", re.I),
        re.compile(r"^date$", re.I),
    ]

    key_positions: list[int] = []
    for pat in IDENTITY_ANCHORS:
        pos = [j for j, c in enumerate(header_row) if pat.match(c.strip())]
        if len(pos) >= 2:
            key_positions = pos
            break

    # Fallback: first non-empty cell in header
    if not key_positions:
        first_key = next((c.strip() for c in header_row if c.strip()), None)
        if not first_key:
            return None
        key_positions = [j for j, c in enumerate(header_row)
                         if c.strip() == first_key]
        if len(key_positions) < 2:
            return None

    # ── Block-width detection ────────────────────────────────────────────
    # Use the SMALLEST consistent diff between adjacent anchor positions as
    # the true block width. This protects against the col-0 → col-518 false
    # detection when the first block is followed by a wide empty gap before
    # the next repeat (real Mixed_salt 2021-22 case: block width = 14).
    diffs = sorted(
        d for d in (
            key_positions[i + 1] - key_positions[i]
            for i in range(len(key_positions) - 1)
        )
        if d >= 4
    )
    if not diffs:
        return None
    block_width = diffs[0]
    if block_width < 4:
        return None

    # ── Anchor offset within block ───────────────────────────────────────
    # The anchor (e.g. BATCH NO) is rarely the leftmost cell of a block.
    # Find the leftmost non-empty cell in [anchor − block_width, anchor]
    # of the FIRST block — that cell defines the block start.
    first_anchor = key_positions[0]
    left_lo = max(0, first_anchor - block_width + 1)
    leftmost = first_anchor
    for j in range(left_lo, first_anchor):
        if header_row[j].strip():
            leftmost = j
            break
    anchor_offset = first_anchor - leftmost
    block_starts = [p - anchor_offset for p in key_positions if p - anchor_offset >= 0]

    # Deduplicate / sort block_starts and enforce minimum spacing
    block_starts = sorted(set(block_starts))
    pruned: list[int] = []
    for s in block_starts:
        if not pruned or (s - pruned[-1]) >= block_width:
            pruned.append(s)
    block_starts = pruned

    # ── Block-level header (taken from the FIRST block) ──────────────────
    first_start = block_starts[0]
    block_headers = header_row[first_start: first_start + block_width]
    while block_headers and not block_headers[-1].strip():
        block_headers = block_headers[:-1]
    if len(block_headers) < 4:
        return None

    # Deduplicate block headers
    seen: dict[str, int] = {}
    clean_block_headers: list[str] = []
    for h in block_headers:
        h = h.strip()
        if not h:
            h = f"_unnamed_{len(clean_block_headers)}"
        if h in seen:
            seen[h] += 1
            h = f"{h}_{seen[h]}"
        else:
            seen[h] = 0
        clean_block_headers.append(h)

    bw = len(clean_block_headers)

    # Collect all data rows from all blocks
    all_data_rows: list[list[str]] = []
    BATCH_PATTERN = re.compile(r"^\d{3}/\d{2}/\d{2}$")

    # Build header signature set (lowercased + stripped) for repeated-header
    # detection inside each block.
    header_sig_set = {c.strip().lower() for c in block_headers if c.strip()}

    def _row_matches_header(row_vals: list[str]) -> bool:
        """True if ≥50% of non-empty cells in this row are header tokens
        (i.e. the row is a duplicated header band, not real data)."""
        non_empty = [c.strip().lower() for c in row_vals if c.strip()]
        if not non_empty:
            return False
        hits = sum(1 for c in non_empty if c in header_sig_set)
        return hits >= max(2, len(non_empty) // 2)

    blocks_kept = 0
    for start_col in block_starts:
        end_col = start_col + bw
        block_rows: list[list[str]] = []
        for i in range(header_row_idx + 1, len(matrix)):
            row = matrix[i]
            while len(row) < end_col:
                row = row + [""]
            block_row = row[start_col:end_col]

            non_empty = [c for c in block_row if c.strip()]
            if not non_empty:
                continue

            if _row_matches_header(block_row):
                continue

            if _is_title_row(block_row):
                continue
            if _is_skip_row(block_row):
                continue

            block_rows.append(block_row)

        # Validate this block — require valid batch numbers in batch col
        batch_col_idx = None
        for j, h in enumerate(clean_block_headers):
            if "batch" in h.lower():
                batch_col_idx = j
                break

        if batch_col_idx is not None:
            valid_batch_rows = [
                r for r in block_rows
                if batch_col_idx < len(r)
                and BATCH_PATTERN.match(str(r[batch_col_idx]).strip())
            ]
            if not valid_batch_rows:
                continue  # Block is empty / reference table — skip
            all_data_rows.extend(valid_batch_rows)
            blocks_kept += 1
        else:
            if block_rows:
                all_data_rows.extend(block_rows)
                blocks_kept += 1

    if len(all_data_rows) < 3:
        return None

    df = pd.DataFrame(all_data_rows, columns=clean_block_headers)
    df.replace({"-": np.nan, "—": np.nan, "--": np.nan,
                "N/A": np.nan, "n/a": np.nan, "": np.nan}, inplace=True)

    null_thresh = max(1, int(0.05 * len(df)))
    df.dropna(axis=1, thresh=null_thresh, inplace=True)
    df = df[[c for c in df.columns if not c.startswith("_unnamed_")]]

    if df.shape[1] < 4:
        return None

    # Remove duplicate rows (same data may appear in overlapping blocks)
    df = df.drop_duplicates().reset_index(drop=True)

    print(f"  [DESTACK] '{sheet_name}': {blocks_kept} non-empty horizontal "
          f"block(s) of width {bw} → {len(df)} rows x {len(df.columns)} cols")

    return [{"file": file_name, "sheet": sheet_name, "df": df}]


# ---------------------------------------------------------------------------
# XLSX table detection (density-based, with gap tolerance)
# ---------------------------------------------------------------------------

def _detect_table_regions(matrix: list[list[str]]) -> list[tuple[int, int]]:
    """
    Density-based region detection with gap tolerance.
    - density > 30% for 2+ consecutive rows → table starts
    - density < 10% for > GAP_TOLERANCE consecutive rows → table ends
    GAP_TOLERANCE=5 handles blank rows between months in xlsx files.
    """
    GAP_TOLERANCE = 5

    regions: list[tuple[int, int]] = []
    in_table = False
    start = 0
    consecutive_high = 0
    consecutive_low = 0

    for i, row in enumerate(matrix):
        d = _row_density(row)

        if d >= 0.30:
            consecutive_high += 1
            consecutive_low = 0
            if not in_table and consecutive_high >= 2:
                in_table = True
                start = i - (consecutive_high - 1)
        elif d < 0.10:
            consecutive_high = 0
            if in_table:
                consecutive_low += 1
                if consecutive_low > GAP_TOLERANCE:
                    regions.append((start, i - consecutive_low))
                    in_table = False
                    consecutive_low = 0
        else:
            # medium density
            consecutive_low = 0
            if not in_table:
                consecutive_high = 0

    if in_table:
        regions.append((start, len(matrix) - 1))

    return regions


# ---------------------------------------------------------------------------
# Header detection within a region (for XLSX)
# ---------------------------------------------------------------------------

def _find_header_row(matrix: list[list[str]], start: int, end: int) -> int:
    """Find the first chemistry header row within [start..end], scanning up to 15 rows."""
    for i in range(start, min(start + 15, end + 1)):
        row = matrix[i]
        if _is_chemistry_header(row):
            return i
    return start


# ---------------------------------------------------------------------------
# Build DataFrame from a detected XLSX region
# ---------------------------------------------------------------------------

def _region_to_dataframe(
    matrix: list[list[str]], start: int, end: int
) -> pd.DataFrame | None:
    header_row_idx = _find_header_row(matrix, start, end)
    raw_headers = matrix[header_row_idx]

    # Trim trailing empty columns
    last_col = len(raw_headers)
    while last_col > 0 and raw_headers[last_col - 1] == "":
        last_col -= 1
    raw_headers = raw_headers[:last_col]

    if len(raw_headers) < 4:
        return None

    # Deduplicate
    seen: dict[str, int] = {}
    clean_headers: list[str] = []
    for h in raw_headers:
        if h == "":
            h = f"_unnamed_{len(clean_headers)}"
        if h in seen:
            seen[h] += 1
            h = f"{h}_{seen[h]}"
        else:
            seen[h] = 0
        clean_headers.append(h)

    # Collect data rows
    data_rows: list[list[str]] = []
    for i in range(header_row_idx + 1, end + 1):
        row = matrix[i][:last_col]
        while len(row) < last_col:
            row.append("")
        if _is_skip_row(row):
            continue
        if _is_title_row(row):
            continue
        if [c.strip() for c in row] == [c.strip() for c in raw_headers]:
            continue
        data_rows.append(row)

    if len(data_rows) < 3:
        return None

    df = pd.DataFrame(data_rows, columns=clean_headers)
    df.replace({"-": np.nan, "—": np.nan, "--": np.nan,
                "N/A": np.nan, "n/a": np.nan}, inplace=True)

    null_thresh = int(0.95 * len(df))
    df.dropna(axis=1, thresh=len(df) - null_thresh, inplace=True)
    df = df[[c for c in df.columns if not c.startswith("_unnamed_")]]

    if df.shape[1] < 4:
        return None

    total_cells = df.shape[0] * df.shape[1]
    null_cells = df.isnull().sum().sum()
    if total_cells > 0 and (null_cells / total_cells) > 0.60:
        return None

    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_all_tables(file_path: str) -> list[dict]:
    """
    Extract all valid table DataFrames from all sheets of an Excel/ODS file.

    ODS files: single-pass whole-sheet extraction per sheet (handles buried
               headers and blank rows between months).
    XLSX files: density-based region detection with gap tolerance.

    Returns list of dicts: {"file": str, "sheet": str, "df": DataFrame}
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    results: list[dict] = []

    if suffix == ".xlsx":
        import openpyxl
        wb = openpyxl.load_workbook(file_path, read_only=True)
        sheet_names = wb.sheetnames
        wb.close()

        for sheet in sheet_names:
            try:
                matrix = _read_xlsx_sheet(file_path, sheet)
            except Exception as e:
                print(f"  [WARN] Could not read sheet '{sheet}' in {path.name}: {e}")
                continue
            if not matrix:
                continue

            matrix = [row[:60] for row in matrix]
            regions = _detect_table_regions(matrix)
            if not regions:
                regions = [(0, len(matrix) - 1)]

            for start, end in regions:
                df = _region_to_dataframe(matrix, start, end)
                if df is not None:
                    results.append({
                        "file": str(path.name),
                        "sheet": sheet,
                        "df": df,
                    })

    elif suffix == ".ods":
        xl = pd.ExcelFile(file_path, engine="odf")
        sheet_names = xl.sheet_names

        for sheet in sheet_names:
            try:
                matrix = _read_ods_sheet(file_path, sheet)
            except Exception as e:
                print(f"  [WARN] Could not read sheet '{sheet}' in {path.name}: {e}")
                continue
            if not matrix:
                continue

            # ODS: single-pass whole-sheet extraction (no column cap — handled internally)
            extracted = _extract_ods_sheet(matrix, sheet, str(path.name))
            results.extend(extracted)

    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    return results
