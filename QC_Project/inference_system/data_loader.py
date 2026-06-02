"""
data_loader.py
==============
File ingestion, schema validation, and data cleaning for live inference.

Supports:
    - .xlsx / .xls   (raw QC files OR temporal-processed exports)
    - .csv           (temporal_process_dataset format)

The loader is permissive about schema differences: it normalizes column
names and reports missing critical columns without failing the run.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("inference.data_loader")


# Critical upstream chemistry columns required for inference.
CRITICAL_COLUMNS = [
    "process_stage", "k_percent", "mg_percent", "nacl_percent",
    "moisture_percent",
]

# Final-product columns used for FCO_FAIL ground truth (optional at inference).
FINAL_COLUMNS = [
    "final_k2o_percent", "final_nacl_percent",
    "final_mgo_percent", "final_moisture_percent",
]

# Map canonical schema column -> snake_case master column
CHEM_COLUMN_MAP = {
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


class DataLoader:
    """Load and validate incoming QC data files for the inference pipeline."""

    def __init__(self, source: Path):
        self.source = Path(source)
        if not self.source.exists():
            raise FileNotFoundError(f"Input file not found: {self.source}")
        self.df_raw: Optional[pd.DataFrame] = None
        self.df_clean: Optional[pd.DataFrame] = None
        self.process_data: Optional[dict] = None
        self.metadata = {
            "source_file": str(self.source.name),
            "load_time": None,
            "n_rows_raw": 0,
            "n_rows_clean": 0,
            "n_invalid_rows": 0,
            "missing_critical": [],
            "file_type": "RAW INDUSTRIAL FILE",
            "extracted_tables": [],
        }

    def _detect_file_type(self) -> str:
        """Return 'RAW INDUSTRIAL FILE' or 'STRUCTURED TEMPLATE'."""
        try:
            ext = self.source.suffix.lower()
            if ext == ".csv":
                df = pd.read_csv(self.source, nrows=5)
                cols = [str(c).lower().strip() for c in df.columns]
                if "process_stage" in cols and ("normalized_date" in cols or "date" in cols):
                    return "STRUCTURED TEMPLATE"
            elif ext in {".xlsx", ".xls"}:
                xl = pd.ExcelFile(self.source)
                for sh in xl.sheet_names:
                    df = xl.parse(sh, nrows=5)
                    cols = [str(c).lower().strip() for c in df.columns]
                    if "process_stage" in cols and ("normalized_date" in cols or "date" in cols):
                        return "STRUCTURED TEMPLATE"
        except Exception:
            pass
        return "RAW INDUSTRIAL FILE"

    # ─────────────────────────────────────────────────────────────────────
    def load(self) -> pd.DataFrame:
        """Read the file in a format-aware manner, automatically detecting raw vs structured."""
        import datetime as _dt
        self.metadata["load_time"] = _dt.datetime.now().isoformat()
        ext = self.source.suffix.lower()
        
        file_type = self._detect_file_type()
        self.metadata["file_type"] = file_type
        
        # Collect sheet names from input workbook
        self.input_sheets = []
        try:
            if ext in {".xlsx", ".xls"}:
                import openpyxl
                wb = openpyxl.load_workbook(str(self.source), read_only=True)
                self.input_sheets = list(wb.sheetnames)
                wb.close()
            elif ext == ".ods":
                self.input_sheets = list(pd.ExcelFile(self.source, engine="odf").sheet_names)
        except Exception as e:
            logger.warning(f"Failed to read sheet names for validation: {e}")
        
        logger.info(f"Loading file: {self.source.name}  ({ext}) - Classified as {file_type}")
        
        if file_type == "STRUCTURED TEMPLATE":
            if ext in {".xlsx", ".xls"}:
                df = self._load_excel()
            elif ext == ".csv":
                df = pd.read_csv(self.source, low_memory=False)
            else:
                raise ValueError(f"Unsupported file extension: {ext}")
            self.df_raw = df
            self.metadata["n_rows_raw"] = len(df)
            logger.info(f"  Raw rows: {len(df):,}  columns: {df.shape[1]}")
            return df
        
        # RAW INDUSTRIAL FILE flow
        import sys
        project_dir = str(Path(__file__).resolve().parents[1])
        if project_dir not in sys.path:
            sys.path.insert(0, project_dir)
            
        from extraction import extract_all_tables
        from classification import classify_all
        from schema_mapper import map_schema
        from consolidation import consolidate_by_sheet
        from cleaning import clean_dataframe

        # 1. Extract tables
        all_tables = extract_all_tables(str(self.source))
        
        # 2. Classify tables
        all_tables = classify_all(all_tables)
        
        # 3. Filter unknown and map schemas
        known_tables = [t for t in all_tables if t["process"] != "Unknown"]
        for table in known_tables:
            table["df"] = map_schema(table["df"], table["process"])
            
        # 4. Filter empty dataframes
        known_tables = [t for t in known_tables if t.get("df") is not None and not t["df"].empty]
        
        # Save details of extracted tables
        self.metadata["extracted_tables"] = [
            {"sheet": t["sheet"], "process": t["process"], "rows": len(t["df"])}
            for t in known_tables
        ]
        
        if not known_tables:
            raise ValueError("No valid process tables could be extracted from the raw file.")
            
        # 5. Consolidate by sheet
        process_data, sheet_to_process, sheet_to_original = consolidate_by_sheet(known_tables)
        
        # 6. Clean process-wise (sheet-by-sheet)
        for safe_name, df in list(process_data.items()):
            process = sheet_to_process.get(safe_name, "Unknown")
            cleaned_df = clean_dataframe(df, process)
            orig_name = sheet_to_original.get(safe_name, safe_name)
            cleaned_df["Source_Sheet"] = orig_name
            process_data[safe_name] = cleaned_df
            
        self.process_data = process_data
        self.sheet_to_original = sheet_to_original
            
        # 7. Build standardized combined dataframe for FCO/Granules
        inference_frames = []
        for safe_name, df_proc in process_data.items():
            process_name = sheet_to_process.get(safe_name, "Unknown")
            if process_name in ("FCO Dry SOPM", "Granules"):
                if df_proc.empty:
                    continue
                
                # Build target dataframe matching Structured Template
                out = pd.DataFrame(index=df_proc.index)
                out["process_stage"] = "FCO DRY SOPM" if process_name == "FCO Dry SOPM" else "Granules"
                out["Source_Sheet"] = safe_name
                
                if "Date" in df_proc.columns:
                    out["normalized_date"] = pd.to_datetime(df_proc["Date"], errors="coerce", dayfirst=True)
                    out["date"] = out["normalized_date"]
                else:
                    out["normalized_date"] = pd.NaT
                    out["date"] = pd.NaT
                    
                out["batch_id"] = df_proc["Batch Number"] if "Batch Number" in df_proc.columns else pd.NA
                out["sample_id"] = df_proc["Sample ID"] if "Sample ID" in df_proc.columns else pd.NA
                
                # Map chemistry to standardized snake_case model feature columns
                for canonical, target in CHEM_COLUMN_MAP.items():
                    if canonical in df_proc.columns:
                        out[target] = pd.to_numeric(df_proc[canonical], errors="coerce")
                    else:
                        out[target] = np.nan
                        
                out["sulphate_percent"] = out["so4_percent"]
                
                if "normalized_date" in out.columns:
                    out["year"] = out["normalized_date"].dt.year
                    out["month"] = out["normalized_date"].dt.month
                    
                inference_frames.append(out)
                
        # Fallback: if FCO/Granules absent but Mix Salt present, build the
        # standardized frame from Mix Salt rows so the Early-Warning engine
        # can score upstream-only uploads.
        if not inference_frames:
            for safe_name, df_proc in process_data.items():
                process_name = sheet_to_process.get(safe_name, "Unknown")
                if process_name == "Mix Salt":
                    if df_proc.empty:
                        continue
                    out = pd.DataFrame(index=df_proc.index)
                    out["process_stage"] = "Mix Salt"
                    out["Source_Sheet"] = safe_name
                    if "Date" in df_proc.columns:
                        out["normalized_date"] = pd.to_datetime(
                            df_proc["Date"], errors="coerce", dayfirst=True)
                        out["date"] = out["normalized_date"]
                    else:
                        out["normalized_date"] = pd.NaT
                        out["date"] = pd.NaT
                    out["batch_id"] = (df_proc["Batch Number"]
                                        if "Batch Number" in df_proc.columns else pd.NA)
                    out["sample_id"] = (df_proc["Sample ID"]
                                         if "Sample ID" in df_proc.columns else pd.NA)
                    for canonical, target in CHEM_COLUMN_MAP.items():
                        if canonical in df_proc.columns:
                            out[target] = pd.to_numeric(df_proc[canonical], errors="coerce")
                        else:
                            out[target] = np.nan
                    out["sulphate_percent"] = out["so4_percent"]
                    if "normalized_date" in out.columns:
                        out["year"] = out["normalized_date"].dt.year
                        out["month"] = out["normalized_date"].dt.month
                    inference_frames.append(out)
                    self.metadata["file_type"] = "MIX SALT ONLY FILE"
                    logger.info("  No FCO/Granules sheet detected; using Mix Salt "
                                "rows for Early-Warning inference.")
                
        if not inference_frames:
            raise ValueError(
                "No FCO Dry SOPM, Granules, or Mix Salt sheets were detected. "
                "Upload either a downstream FCO/Granules workbook or a Mix "
                "Salt-only QC sheet for upstream early-warning prediction."
            )
            
        self.df_raw = pd.concat(inference_frames, ignore_index=True)
        self.metadata["n_rows_raw"] = len(self.df_raw)
        logger.info(f"  Raw rows (extracted & standardized): {len(self.df_raw):,}  columns: {self.df_raw.shape[1]}")
        return self.df_raw

    def _load_excel(self) -> pd.DataFrame:
        """Read Excel; if multiple sheets, concatenate."""
        xl = pd.ExcelFile(self.source)
        if len(xl.sheet_names) == 1:
            return xl.parse(xl.sheet_names[0])
        frames = []
        for sh in xl.sheet_names:
            try:
                d = xl.parse(sh)
                d["__source_sheet__"] = sh
                frames.append(d)
            except Exception as e:
                logger.warning(f"  Skipped sheet '{sh}': {e}")
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    # ─────────────────────────────────────────────────────────────────────
    def validate(self) -> dict:
        """Verify presence of critical columns; log missing ones."""
        if self.df_raw is None:
            self.load()
        df = self.df_raw

        missing = [c for c in CRITICAL_COLUMNS if c not in df.columns]
        self.metadata["missing_critical"] = missing
        if missing:
            logger.warning(f"  Missing critical columns: {missing}")
        else:
            logger.info("  All critical columns present")
        return {"missing": missing, "shape": df.shape}

    # ─────────────────────────────────────────────────────────────────────
    def clean(self) -> pd.DataFrame:
        """Standardize datatypes, parse dates, sort temporally."""
        if self.df_raw is None:
            self.load()
        df = self.df_raw.copy()

        if self.metadata.get("file_type") == "RAW INDUSTRIAL FILE":
            # For raw files, clean_dataframe has already run. Just ensure temporal sort.
            if "normalized_date" in df.columns:
                df["normalized_date"] = pd.to_datetime(df["normalized_date"], errors="coerce")
                df = df.sort_values("normalized_date").reset_index(drop=True)
            self.df_clean = df
            self.metadata["n_rows_clean"] = len(df)
            logger.info(f"  Cleaned rows (raw mode): {len(df):,}")
            return df

        # Datetime parsing
        for c in ("normalized_date", "date"):
            if c in df.columns:
                df[c] = pd.to_datetime(df[c], errors="coerce")

        # If only `date` exists, mirror to normalized_date
        if "normalized_date" not in df.columns and "date" in df.columns:
            df["normalized_date"] = df["date"]

        # Year/month from date if missing
        if "normalized_date" in df.columns:
            if "year" not in df.columns:
                df["year"] = df["normalized_date"].dt.year
            if "month" not in df.columns:
                df["month"] = df["normalized_date"].dt.month

        # Numeric coercion for chemistry columns
        chem_cols = [
            "k_percent", "mg_percent", "ca_percent", "cl_percent",
            "so4_percent", "sulphate_percent", "nacl_percent",
            "moisture_percent", "insoluble_percent",
            "k2o_percent", "mgo_percent",
            "kcl_percent", "k2so4_percent", "caso4_percent",
            "mgso4_percent", "mgcl2_percent",
        ]
        for c in chem_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        # Drop rows entirely empty
        n_before = len(df)
        df = df.dropna(how="all").reset_index(drop=True)
        self.metadata["n_invalid_rows"] = n_before - len(df)

        # Sort by date if available
        if "normalized_date" in df.columns:
            df = df.sort_values("normalized_date").reset_index(drop=True)

        self.df_clean = df
        self.metadata["n_rows_clean"] = len(df)
        logger.info(f"  Cleaned rows: {len(df):,} "
                    f"(dropped {self.metadata['n_invalid_rows']} empty/invalid)")
        return df

    # ─────────────────────────────────────────────────────────────────────
    def get_inference_rows(
        self,
        stages=("FCO DRY SOPM", "Granules", "Mix Salt"),
    ) -> pd.DataFrame:
        """
        Filter to product-stage rows where inference is meaningful.

        By default this includes the downstream stages (FCO DRY SOPM,
        Granules) and the upstream Mix Salt stage so that the Early-Warning
        engine can score Mix Salt-only uploads.
        """
        if self.df_clean is None:
            self.clean()
        df = self.df_clean
        if "process_stage" in df.columns:
            df_prod = df[df["process_stage"].isin(stages)].copy()
            logger.info(f"  Filtered to product stages {list(stages)}: {len(df_prod):,} rows")
            return df_prod
        logger.warning("  'process_stage' column absent — using all rows for inference")
        return df.copy()

    # ─────────────────────────────────────────────────────────────────────
    def summary(self) -> dict:
        return self.metadata
