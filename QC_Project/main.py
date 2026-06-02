"""
main.py — QC Laboratory ETL Pipeline Orchestrator
Deterministic, rule-based. No AI/ML training.

Pipeline:
  Phase 1-3  : Geometry extraction + table detection + extraction
  Phase 4    : Process classification
  Phase 5    : Schema standardization
  Phase 6    : Process-wise consolidation
  Phase 7-8  : Cleaning + date normalization
  Phase 9    : Validation
  Phase 10   : Export to final_cleaned_qc_data.xlsx
"""

import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Resolve data directory — look for files next to this script or in data/
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
DATA_DIR = REPO_ROOT / "data" / "raw"
OUTPUT_DIR = SCRIPT_DIR / "output"
OUTPUT_FILE = OUTPUT_DIR / "final_cleaned_qc_data.xlsx"

# Source files — anchored to <repo-root>/data/raw/
SOURCE_FILES = [
    str(DATA_DIR / "LAB ANALYSIS DATA  2025-2026.xlsx"),
    str(DATA_DIR / "Lab Analysis Data 2019-20.ods"),
    str(DATA_DIR / "Lab Analysis Data 2021-2022.ods"),
    str(DATA_DIR / "LAB ANALYSIS DATA 2022-23.xlsx"),
    str(DATA_DIR / "LAB ANALYSIS DATA 2023-24.xlsx"),
]

# ── Single-file run override ──────────────────────────────────────────────
RUN_ONLY_FILES: list[str] = []
RUN_ONLY_OUTPUT: str = ""



def _banner(text: str) -> None:
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def run_pipeline() -> None:
    t0 = time.time()

    # Force UTF-8 on stdout to prevent Windows console encoding crashes
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

    # Resolve active file list and output path
    active_files = RUN_ONLY_FILES if RUN_ONLY_FILES else SOURCE_FILES
    active_output = Path(RUN_ONLY_OUTPUT) if RUN_ONLY_OUTPUT else OUTPUT_FILE

    # Collect input sheets for validation
    input_sheets = []
    for fpath in active_files:
        p = Path(fpath)
        if not p.exists():
            continue
        try:
            if p.suffix.lower() == ".xlsx":
                import openpyxl
                wb = openpyxl.load_workbook(str(p), read_only=True)
                input_sheets.extend(list(wb.sheetnames))
                wb.close()
            elif p.suffix.lower() == ".ods":
                import pandas as pd
                xl = pd.ExcelFile(str(p), engine="odf")
                input_sheets.extend(list(xl.sheet_names))
        except Exception as e:
            print(f"  [WARN] Could not read sheets from {p.name}: {e}")

    # ------------------------------------------------------------------
    # Phase 1–3: Extract tables from all source files
    # ------------------------------------------------------------------
    _banner("PHASE 1-3: GEOMETRY EXTRACTION & TABLE DETECTION")

    from extraction import extract_all_tables

    all_tables: list[dict] = []
    for fpath in active_files:
        p = Path(fpath)
        if not p.exists():
            print(f"  [SKIP] File not found: {fpath}")
            continue
        print(f"\n  Processing: {p.name}")
        try:
            tables = extract_all_tables(str(p))
            print(f"    -> {len(tables)} table(s) extracted")
            all_tables.extend(tables)
        except Exception as e:
            print(f"  [ERROR] {p.name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n  Total tables extracted: {len(all_tables)}")

    if not all_tables:
        print("  [ABORT] No tables extracted. Check source files.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Phase 4: Classify tables into processes
    # ------------------------------------------------------------------
    _banner("PHASE 4: PROCESS CLASSIFICATION")

    from classification import classify_all
    all_tables = classify_all(all_tables)

    # Keep all tables to preserve all sheets (even if process is Unknown)
    known_tables = [t for t in all_tables]
    print(f"\n  Tables to process: {len(known_tables)}")

    # ------------------------------------------------------------------
    # Phase 5: Schema standardization
    # ------------------------------------------------------------------
    _banner("PHASE 5: SCHEMA STANDARDIZATION")

    from schema_mapper import map_schema, CANONICAL_SCHEMAS

    for table in known_tables:
        process = table["process"]
        df = table["df"]
        if process == "Unknown":
            # Keep original schema for Unknown sheets
            print(f"  [SCHEMA] {table['file']} / '{table['sheet']}' (Unknown): kept original columns")
            continue
        try:
            mapped = map_schema(df, process)
            table["df"] = mapped
            print(f"  [SCHEMA] {table['file']} / '{table['sheet']}' ({process}): "
                  f"{len(table['df'].columns)} cols after mapping")
        except Exception as e:
            print(f"  [WARN] Schema mapping failed for {table['sheet']}: {e}")

    # Filter out tables where schema mapping or loading produced no data
    known_tables = [t for t in known_tables if t.get("df") is not None]
    print(f"\n  Usable tables after schema mapping: {len(known_tables)}")

    # ------------------------------------------------------------------
    # Phase 6: Consolidation (Sheet-by-sheet)
    # ------------------------------------------------------------------
    _banner("PHASE 6: SHEET-BY-SHEET CONSOLIDATION")

    from consolidation import consolidate_by_sheet
    process_data, sheet_to_process, sheet_to_original = consolidate_by_sheet(known_tables)

    # ------------------------------------------------------------------
    # Phase 7–8: Cleaning + date normalization
    # ------------------------------------------------------------------
    _banner("PHASE 7-8: CLEANING & DATE NORMALIZATION")

    from cleaning import clean_dataframe

    for safe_name, df in list(process_data.items()):
        try:
            orig_name = sheet_to_original.get(safe_name, safe_name)
            process = sheet_to_process.get(safe_name, "Unknown")
            print(f"Processing sheet: {orig_name}")
            print(f"Rows extracted: {len(df)}")
            
            cleaned = clean_dataframe(df, process)
            # Add Source_Sheet column for traceability
            cleaned["Source_Sheet"] = orig_name
            process_data[safe_name] = cleaned
            
            print(f"Rows after cleaning: {len(cleaned)}")
            print(f"Output sheet created: {safe_name}_Cleaned")
            print("-" * 40)
        except Exception as e:
            print(f"  [WARN] Cleaning failed for {safe_name}: {e}")
            import traceback
            traceback.print_exc()

    # ------------------------------------------------------------------
    # Phase 9: Validation
    # ------------------------------------------------------------------
    _banner("PHASE 9: VALIDATION")

    from validation import validate_all
    process_data, anomaly_data = validate_all(process_data)

    # ------------------------------------------------------------------
    # Phase 10: Export
    # ------------------------------------------------------------------
    _banner("PHASE 10: EXPORT")

    from exporter import export_to_excel
    export_to_excel(
        process_data,
        str(active_output),
        anomaly_data=anomaly_data,
        input_sheets=input_sheets,
    )

    elapsed = time.time() - t0
    _banner(f"PIPELINE COMPLETE — {elapsed:.1f}s")
    print(f"  Output: {active_output}\n")

    # Summary table
    print("  SUMMARY")
    print(f"  {'Sheet Name':<30} {'Rows':>8} {'Columns':>10}")
    print(f"  {'-'*30} {'-'*8} {'-'*10}")
    for sheet_name, df in process_data.items():
        print(f"  {sheet_name:<30} {len(df):>8} {len(df.columns):>10}")


if __name__ == "__main__":
    run_pipeline()
