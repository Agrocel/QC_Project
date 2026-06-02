"""
exporter.py — Phase 10
Export final cleaned data to final_cleaned_qc_data.xlsx
One sheet per process, human-readable, ML-ready.
"""

# PEP 563 — defer annotation evaluation so PEP 604 unions work on Python 3.9.
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import (
    Font, PatternFill, Alignment, Border, Side, numbers
)
from openpyxl.utils import get_column_letter

from classification import PROCESS_ORDER

# ---------------------------------------------------------------------------
# Sheet name mapping (process → Excel sheet name)
# ---------------------------------------------------------------------------

SHEET_NAMES: dict[str, str] = {
    "Mix Salt": "Mix Salt",
    "NaCl": "NaCl",
    "ML": "ML",
    "Dry SOPM": "Dry SOPM",
    "FCO Dry SOPM": "FCO Dry SOPM",
    "Granules": "Granules",
}

# Header fill color (dark blue)
HEADER_FILL = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
HEADER_FONT = Font(name="Calibri", bold=True, color="FFFFFF", size=11)
DATA_FONT = Font(name="Calibri", size=10)
ALT_FILL = PatternFill(start_color="D6E4F0", end_color="D6E4F0", fill_type="solid")

THIN_BORDER = Border(
    left=Side(style="thin"),
    right=Side(style="thin"),
    top=Side(style="thin"),
    bottom=Side(style="thin"),
)


def _auto_width(ws) -> None:
    """Set column widths based on content."""
    for col in ws.columns:
        max_len = 0
        col_letter = get_column_letter(col[0].column)
        for cell in col:
            try:
                cell_len = len(str(cell.value)) if cell.value is not None else 0
                max_len = max(max_len, cell_len)
            except Exception:
                pass
        ws.column_dimensions[col_letter].width = min(max(max_len + 2, 10), 40)


def _style_sheet(ws, n_rows: int, n_cols: int) -> None:
    """Apply header styling and alternating row colors."""
    # Header row
    for col_idx in range(1, n_cols + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = THIN_BORDER

    ws.row_dimensions[1].height = 30

    # Data rows
    for row_idx in range(2, n_rows + 2):
        fill = ALT_FILL if row_idx % 2 == 0 else PatternFill()
        for col_idx in range(1, n_cols + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = DATA_FONT
            cell.border = THIN_BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if fill.fill_type:
                cell.fill = fill

    # Freeze header row
    ws.freeze_panes = "A2"


def export_to_excel(
    process_data: dict[str, pd.DataFrame],
    output_path: str,
    anomaly_data: dict[str, pd.DataFrame] | None = None,
    input_sheets: list[str] | None = None,
) -> None:
    """
    Write all process DataFrames to a single Excel workbook.
    One sheet per process/safe sheet name + optional anomaly sheets.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build list of (safe_name, sheet_name, df) tuples
    sheets_to_write: list[tuple[str, str, pd.DataFrame]] = []
    output_sheets = []

    for safe_name, df in process_data.items():
        if df is None or df.empty:
            print(f"  [EXPORT] {safe_name}: No data — skipping sheet.")
            continue
        
        # Determine output sheet name by appending _Cleaned and truncating to 31 chars
        sheet_name = f"{safe_name}_Cleaned"[:31]
        sheets_to_write.append((safe_name, sheet_name, df))
        
        # Retrieve original sheet name for validation step
        original_name = safe_name
        if "Source_Sheet" in df.columns and len(df) > 0:
            val = df["Source_Sheet"].dropna().iloc[0]
            if val:
                original_name = str(val)
        output_sheets.append(original_name)
        
        print(f"  [EXPORT] {safe_name}: {len(df)} rows -> sheet '{sheet_name}'")

    # Validation step: Compare input sheets vs output sheets
    if input_sheets:
        stripped_input = [s.strip() for s in input_sheets]
        stripped_output = [s.strip() for s in output_sheets]
        missing_sheets = set(stripped_input) - set(stripped_output)
        if missing_sheets:
            print("WARNING: Missing sheets:", missing_sheets)

    if not sheets_to_write:
        print("  [EXPORT] WARNING: No data to export.")
        return

    # Write with pandas ExcelWriter first
    with pd.ExcelWriter(str(output_path), engine="openpyxl") as writer:
        for safe_name, sheet_name, df in sheets_to_write:
            # Ensure Date column is string (not datetime) to avoid ########
            df_out = df.copy()
            if "Date" in df_out.columns:
                df_out["Date"] = df_out["Date"].astype(str).replace("nan", "")
                df_out["Date"] = df_out["Date"].replace("None", "")

            df_out.to_excel(writer, sheet_name=sheet_name, index=False)

        # Write anomaly sheets if provided
        if anomaly_data:
            for safe_name, adf in anomaly_data.items():
                if adf.empty:
                    continue
                asheet = f"{safe_name}_Anomalies"[:31]
                adf.to_excel(writer, sheet_name=asheet, index=False)
                print(f"  [EXPORT] Anomalies for {safe_name} -> sheet '{asheet}'")

    # Apply styling
    wb = load_workbook(str(output_path))
    for safe_name, sheet_name, df in sheets_to_write:
        if sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            _style_sheet(ws, len(df), len(df.columns))
            _auto_width(ws)

    # Style anomaly sheets too
    if anomaly_data:
        for safe_name, adf in anomaly_data.items():
            if adf.empty:
                continue
            asheet = f"{safe_name}_Anomalies"[:31]
            if asheet in wb.sheetnames:
                ws = wb[asheet]
                _style_sheet(ws, len(adf), len(adf.columns))
                _auto_width(ws)

    wb.save(str(output_path))
    print(f"\n  [EXPORT] Saved: {output_path}")
