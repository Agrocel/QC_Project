"""
consolidation.py — Phase 6
Merge all fragments of the same process into one master DataFrame.
"""

# PEP 563 — defer annotation evaluation so PEP 604 unions work on Python 3.9.
from __future__ import annotations

import pandas as pd
from classification import PROCESS_ORDER
from schema_mapper import CANONICAL_SCHEMAS


def _schema_compatible(df1: pd.DataFrame, df2: pd.DataFrame) -> bool:
    """
    Two DataFrames are schema-compatible if they share at least 2 common columns.
    """
    cols1 = set(df1.columns)
    cols2 = set(df2.columns)
    return len(cols1 & cols2) >= 2


def consolidate_by_process(classified_tables: list[dict]) -> dict[str, pd.DataFrame]:
    """
    Group all table fragments by process and merge into one DataFrame per process.

    Returns: { process_name: merged_DataFrame }
    """
    # Group fragments by process
    groups: dict[str, list[pd.DataFrame]] = {p: [] for p in PROCESS_ORDER}
    groups["Unknown"] = []

    for table in classified_tables:
        process = table.get("process", "Unknown")
        df = table.get("df")
        if df is not None and not df.empty:
            if process in groups:
                groups[process].append(df)
            else:
                groups["Unknown"].append(df)

    result: dict[str, pd.DataFrame] = {}

    for process in PROCESS_ORDER:
        fragments = groups.get(process, [])
        if not fragments:
            continue

        # Align columns: use union of all columns, fill missing with NaN
        merged = pd.concat(fragments, axis=0, ignore_index=True, sort=False)

        # Strictly enforce canonical schema — only keep canonical columns
        canonical = CANONICAL_SCHEMAS.get(process, [])
        present_canonical = [c for c in canonical if c in merged.columns]

        if not present_canonical:
            # Fallback: keep all non-unnamed columns
            present_canonical = [c for c in merged.columns if not c.startswith("_")]

        merged = merged[present_canonical]

        # Drop fully empty rows and columns
        merged = merged.dropna(how="all").reset_index(drop=True)
        merged = merged.dropna(axis=1, how="all")

        # Remove duplicate rows
        merged = merged.drop_duplicates().reset_index(drop=True)

        result[process] = merged
        print(f"  [CONSOLIDATE] {process}: {len(merged)} rows, {len(merged.columns)} cols")

    return result


def consolidate_by_sheet(
    classified_tables: list[dict]
) -> tuple[dict[str, pd.DataFrame], dict[str, str], dict[str, str]]:
    """
    Consolidate table fragments by safe sheet name instead of process name.
    
    Returns:
        process_data: { safe_sheet_name: merged_DataFrame }
        sheet_to_process: { safe_sheet_name: process_name }
        sheet_to_original: { safe_sheet_name: original_sheet_name }
    """
    # Group fragments by safe sheet name
    groups: dict[str, list[pd.DataFrame]] = {}
    sheet_to_process: dict[str, str] = {}
    sheet_to_original: dict[str, str] = {}

    for table in classified_tables:
        sheet_name = table.get("sheet", "Unknown")
        safe_name = sheet_name.strip().replace("/", "_").replace("\\", "_")
        df = table.get("df")
        process = table.get("process", "Unknown")

        if df is not None and not df.empty:
            groups.setdefault(safe_name, []).append(df)
            if safe_name not in sheet_to_process or sheet_to_process[safe_name] == "Unknown":
                sheet_to_process[safe_name] = process
            if safe_name not in sheet_to_original:
                sheet_to_original[safe_name] = sheet_name

    process_data: dict[str, pd.DataFrame] = {}
    for safe_name, fragments in groups.items():
        # Merge fragments of the same sheet in the workbook (e.g. if split into multiple tables)
        merged = pd.concat(fragments, axis=0, ignore_index=True, sort=False)
        merged = merged.drop_duplicates().reset_index(drop=True)
        process_data[safe_name] = merged

    return process_data, sheet_to_process, sheet_to_original

