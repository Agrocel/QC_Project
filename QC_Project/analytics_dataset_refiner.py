"""
analytics_dataset_refiner.py
============================
Production-grade Analytics Refinement Module

Transforms the engineering-heavy temporal_process_dataset.csv into a clean
industrial analytics architecture: executive, process-analytics, ML-ready,
root-cause, and per-stage datasets.

Source  : D:/manthan new/QC_Project/output/analytics/temporal_process_dataset.csv
Outputs : D:/manthan new/QC_Project/output/refined_analytics/
"""

import os
import re
import logging
import datetime
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import (
    PatternFill, Font, Alignment, Border, Side
)
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────────────────────
SOURCE_FILE = Path(r"D:\manthan new\QC_Project\output\analytics\temporal_process_dataset.csv")
OUTPUT_DIR  = Path(r"D:\manthan new\QC_Project\output\refined_analytics")

LOG_FILE     = OUTPUT_DIR / "analytics_refinement_log.txt"
README_FILE  = OUTPUT_DIR / "human_readable_dataset_guide.txt"
PROFILE_FILE = OUTPUT_DIR / "initial_dataset_profile.xlsx"
PRIORITY_FILE = OUTPUT_DIR / "column_priority_mapping.xlsx"
SUMMARY_FILE = OUTPUT_DIR / "refined_dataset_summary.xlsx"

# ─────────────────────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("AnalyticsRefiner")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    fh = logging.FileHandler(LOG_FILE, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    ch.setLevel(logging.INFO)

    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

logger = setup_logging()

# ─────────────────────────────────────────────────────────────────────────────
# COLUMN TIER DEFINITIONS
# ─────────────────────────────────────────────────────────────────────────────
TIER1_CORE_BUSINESS = [
    # Identity / temporal
    "normalized_date", "date", "year", "month", "month_name", "quarter",
    "week", "season", "fiscal_year",
    # Process context
    "process_stage", "process_type",
    # Final-product chemistry
    "final_k2o_percent", "final_nacl_percent", "final_mgo_percent",
    "final_moisture_percent", "final_sulphate_percent",
    # Core KPIs
    "rolling_potassium_recovery_index", "nacl_removal_efficiency",
    "k_recovery_efficiency", "batch_stability_score",
    # Compliance / physical
    "fco_compliance_status", "granule_quality_flag",
    "bulk_density", "granule_moisture", "physical_stability_index",
    # Process health
    "process_drift_score", "rainfall",
    # Seasonal flags
    "is_monsoon", "is_summer", "is_winter",
]

TIER2_PROCESS_ANALYTICS = [
    # Upstream chemistry
    "k_percent", "mg_percent", "nacl_percent", "cl_percent", "so4_percent",
    "moisture_percent", "insoluble_percent", "k2o_percent", "mgo_percent",
    # Mother-liquor chemistry
    "specific_gravity", "ml_specific_gravity",
    "ml_k_percent", "ml_mg_percent", "ml_nacl_percent",
    # NaCl stream chemistry
    "nacl_stream_k_percent", "nacl_stream_mg_percent",
    "nacl_stream_sulphate_percent",
    # Derived ratios
    "mg_k_ratio", "so4_cl_ratio",
    # Stability / variability
    "moisture_stability_index", "rolling_process_stability",
    "impurity_variability_index", "process_influence_confidence_score",
    "process_consistency_score", "moisture_rolling_std_5",
    # Rolling KPIs (7-day preferred window)
    "avg_mixsalt_k_7d", "avg_mixsalt_mg_7d", "avg_mixsalt_nacl_7d",
    "avg_mixsalt_cl_7d", "avg_mixsalt_so4_7d",
    "avg_ml_specific_gravity_7d", "avg_ml_k_7d", "avg_ml_mg_7d",
    "avg_ml_nacl_7d", "ml_variability_index_7d",
    "avg_nacl_rejection_7d", "nacl_process_variability_7d",
    # Chain / yield KPIs
    "chain_nacl_removal_efficiency", "chain_k_recovery_efficiency",
    "chain_mg_loss_to_ml", "chain_yield_mix_to_ml",
    "chain_yield_ml_to_fco", "chain_yield_fco_to_gran",
    "chain_process_stability_index", "chain_completeness",
    "chain_overall_confidence",
    # Rolling removal / trend
    "rolling_nacl_removal", "rolling_impurity_trend",
    "rolling_potassium_recovery_k_equivalent_pct",
    # Seasonal / monsoon
    "monsoon_process_impact_pct", "seasonal_process_efficiency",
    "season_mean_rolling_potassium_recovery_index",
    "season_mean_rolling_nacl_removal",
    "season_mean_process_influence_confidence_score",
    # Attribution
    "chosen_attribution_window_days",
    # Flags (process-facing)
    "analytical_warning_flag", "process_linkage_flag",
    "rainfall_missing_flag",
    # Linkage quality
    "linkage_confidence_score",
    "upstream_linkage_confidence", "downstream_linkage_confidence",
    "upstream_stage", "upstream_date",
    "downstream_stage", "downstream_date",
]

TIER3_ML_FEATURES = [
    # Extended chemistry
    "ca_percent", "kcl_percent", "k2so4_percent",
    "caso4_percent", "mgso4_percent", "mgcl2_percent", "sulphate_percent",
    # All rolling 1d
    "n_mixsalt_1d", "avg_mixsalt_k_1d", "avg_mixsalt_mg_1d",
    "avg_mixsalt_nacl_1d", "avg_mixsalt_cl_1d", "avg_mixsalt_so4_1d",
    "std_mixsalt_nacl_1d", "max_mixsalt_cl_1d", "cv_mixsalt_k_1d",
    "n_ml_1d", "avg_ml_specific_gravity_1d", "avg_ml_k_1d",
    "avg_ml_mg_1d", "avg_ml_nacl_1d", "ml_variability_index_1d",
    "n_nacl_1d", "avg_nacl_rejection_1d", "nacl_process_variability_1d",
    # All rolling 3d
    "n_mixsalt_3d", "avg_mixsalt_k_3d", "avg_mixsalt_mg_3d",
    "avg_mixsalt_nacl_3d", "avg_mixsalt_cl_3d", "avg_mixsalt_so4_3d",
    "std_mixsalt_nacl_3d", "max_mixsalt_cl_3d", "cv_mixsalt_k_3d",
    "n_ml_3d", "avg_ml_specific_gravity_3d", "avg_ml_k_3d",
    "avg_ml_mg_3d", "avg_ml_nacl_3d", "ml_variability_index_3d",
    "n_nacl_3d", "avg_nacl_rejection_3d", "nacl_process_variability_3d",
    # All rolling 7d (full set)
    "n_mixsalt_7d", "std_mixsalt_nacl_7d", "max_mixsalt_cl_7d",
    "cv_mixsalt_k_7d", "n_ml_7d", "n_nacl_7d",
    # All rolling 14d
    "n_mixsalt_14d", "avg_mixsalt_k_14d", "avg_mixsalt_mg_14d",
    "avg_mixsalt_nacl_14d", "avg_mixsalt_cl_14d", "avg_mixsalt_so4_14d",
    "std_mixsalt_nacl_14d", "max_mixsalt_cl_14d", "cv_mixsalt_k_14d",
    "n_ml_14d", "avg_ml_specific_gravity_14d", "avg_ml_k_14d",
    "avg_ml_mg_14d", "avg_ml_nacl_14d", "ml_variability_index_14d",
    "n_nacl_14d", "avg_nacl_rejection_14d", "nacl_process_variability_14d",
    # KPI cleaned variants
    "rolling_potassium_recovery_index_raw",
    "rolling_potassium_recovery_index_cleaned",
    "season_mean_rolling_potassium_recovery_k_equivalent_pct",
    "season_mean_rolling_potassium_recovery_index_cleaned",
    # Attribution
    "chem_fingerprint_window_days", "chem_fingerprint_pool_size",
    "chosen_attribution_window_used_fallback",
    "influence_weight_1", "influence_weight_2", "influence_weight_3",
    # Identifiers for joins
    "batch_id", "global_batch_id", "sample_id",
    "process_chain_id", "chain_position",
    "upstream_linkage_method", "downstream_linkage_method",
    "stages_skipped_to_upstream", "stages_skipped_to_downstream",
    "chain_stages_present",
]

TIER4_DEBUG = [
    # Raw source identifiers
    "row_uid", "source_file", "source_sheet", "source_year_tag",
    # Upstream debug
    "upstream_row_uid", "upstream_batch_id",
    "downstream_row_uid", "downstream_batch_id",
    # Dominant upstream diagnostics
    "dominant_upstream_batch_1", "dominant_upstream_stage_1",
    "dominant_upstream_row_uid_1", "dominant_upstream_date_1",
    "dominant_upstream_distance_1",
    "dominant_upstream_batch_2", "dominant_upstream_stage_2",
    "dominant_upstream_row_uid_2", "dominant_upstream_date_2",
    "dominant_upstream_distance_2",
    "dominant_upstream_batch_3", "dominant_upstream_stage_3",
    "dominant_upstream_row_uid_3", "dominant_upstream_date_3",
    "dominant_upstream_distance_3",
    # Date recomputation debug
    "recomputed_year", "recomputed_month", "recomputed_quarter",
    "recomputed_week_of_year", "recomputed_fiscal_year", "recomputed_season",
    "invalid_date_flag", "date_normalization_method",
    "future_date_flag", "fiscal_year_mismatch_flag",
    # Linkage debug flags
    "missing_upstream_link", "missing_downstream_link",
    "weak_linkage_flag", "timestamp_conflict_flag",
    "impossible_process_transition", "impossible_transition_reason",
    "impossible_temporal_order_flag",
    # Data quality debug
    "invalid_ratio_flag", "missing_dependency_flag",
    "invalid_attribution_window_flag",
]

# ─────────────────────────────────────────────────────────────────────────────
# HUMAN-READABLE COLUMN NAME MAP
# ─────────────────────────────────────────────────────────────────────────────
READABLE_NAME_MAP = {
    # Temporal
    "normalized_date":              "Date",
    "date":                         "Raw Date",
    "year":                         "Year",
    "month":                        "Month",
    "month_name":                   "Month Name",
    "quarter":                      "Quarter",
    "week":                         "Week",
    "season":                       "Season",
    "fiscal_year":                  "Fiscal Year",
    # Process
    "process_stage":                "Process Stage",
    "process_type":                 "Process Type",
    "process_chain_id":             "Process Chain ID",
    "chain_position":               "Chain Position",
    # Chemistry — raw
    "ca_percent":                   "Ca (%)",
    "mg_percent":                   "Mg (%)",
    "k_percent":                    "K (%)",
    "cl_percent":                   "Cl (%)",
    "so4_percent":                  "SO4 (%)",
    "sulphate_percent":             "Sulphate (%)",
    "nacl_percent":                 "NaCl (%)",
    "kcl_percent":                  "KCl (%)",
    "k2so4_percent":                "K2SO4 (%)",
    "caso4_percent":                "CaSO4 (%)",
    "mgso4_percent":                "MgSO4 (%)",
    "mgcl2_percent":                "MgCl2 (%)",
    "moisture_percent":             "Moisture (%)",
    "insoluble_percent":            "Insolubles (%)",
    "k2o_percent":                  "K2O (%)",
    "mgo_percent":                  "MgO (%)",
    # Mother liquor
    "specific_gravity":             "Specific Gravity",
    "ml_specific_gravity":          "ML Specific Gravity",
    "ml_k_percent":                 "ML K (%)",
    "ml_mg_percent":                "ML Mg (%)",
    "ml_nacl_percent":              "ML NaCl (%)",
    # NaCl stream
    "nacl_stream_k_percent":        "NaCl Stream K (%)",
    "nacl_stream_mg_percent":       "NaCl Stream Mg (%)",
    "nacl_stream_sulphate_percent": "NaCl Stream Sulphate (%)",
    # Final product
    "final_k2o_percent":            "Final K2O (%)",
    "final_nacl_percent":           "Final NaCl (%)",
    "final_mgo_percent":            "Final MgO (%)",
    "final_moisture_percent":       "Final Moisture (%)",
    "final_sulphate_percent":       "Final Sulphate (%)",
    "fco_compliance_status":        "FCO Compliance Status",
    # Granule physical
    "bulk_density":                 "Bulk Density (g/cc)",
    "granule_moisture":             "Granule Moisture (%)",
    "granule_quality_flag":         "Granule Quality Flag",
    "physical_stability_index":     "Physical Stability Index",
    # Environmental
    "rainfall":                     "Rainfall (mm)",
    "rainfall_missing_flag":        "Rainfall Missing Flag",
    "is_monsoon":                   "Is Monsoon",
    "is_summer":                    "Is Summer",
    "is_winter":                    "Is Winter",
    # Derived ratios
    "mg_k_ratio":                   "Mg/K Ratio",
    "so4_cl_ratio":                 "SO4/Cl Ratio",
    "nacl_removal_efficiency":      "NaCl Removal Efficiency (%)",
    "k_recovery_efficiency":        "K Recovery Efficiency (%)",
    # Stability
    "moisture_rolling_std_5":       "Moisture Rolling StdDev (5-Pt)",
    "moisture_stability_index":     "Moisture Stability Index",
    "batch_stability_score":        "Batch Stability Score",
    # Rolling KPIs — 1d
    "avg_mixsalt_k_1d":             "Avg Mix Salt K (1D)",
    "avg_mixsalt_mg_1d":            "Avg Mix Salt Mg (1D)",
    "avg_mixsalt_nacl_1d":          "Avg Mix Salt NaCl (1D)",
    "avg_mixsalt_cl_1d":            "Avg Mix Salt Cl (1D)",
    "avg_mixsalt_so4_1d":           "Avg Mix Salt SO4 (1D)",
    "std_mixsalt_nacl_1d":          "StdDev Mix Salt NaCl (1D)",
    "max_mixsalt_cl_1d":            "Max Mix Salt Cl (1D)",
    "cv_mixsalt_k_1d":              "CV Mix Salt K (1D)",
    "avg_ml_specific_gravity_1d":   "Avg ML SG (1D)",
    "avg_ml_k_1d":                  "Avg ML K (1D)",
    "avg_ml_mg_1d":                 "Avg ML Mg (1D)",
    "avg_ml_nacl_1d":               "Avg ML NaCl (1D)",
    "ml_variability_index_1d":      "ML Variability Index (1D)",
    "avg_nacl_rejection_1d":        "Avg NaCl Rejection (1D)",
    "nacl_process_variability_1d":  "NaCl Process Variability (1D)",
    # Rolling KPIs — 3d
    "avg_mixsalt_k_3d":             "Avg Mix Salt K (3D)",
    "avg_mixsalt_mg_3d":            "Avg Mix Salt Mg (3D)",
    "avg_mixsalt_nacl_3d":          "Avg Mix Salt NaCl (3D)",
    "avg_mixsalt_cl_3d":            "Avg Mix Salt Cl (3D)",
    "avg_mixsalt_so4_3d":           "Avg Mix Salt SO4 (3D)",
    "std_mixsalt_nacl_3d":          "StdDev Mix Salt NaCl (3D)",
    "max_mixsalt_cl_3d":            "Max Mix Salt Cl (3D)",
    "cv_mixsalt_k_3d":              "CV Mix Salt K (3D)",
    "avg_ml_specific_gravity_3d":   "Avg ML SG (3D)",
    "avg_ml_k_3d":                  "Avg ML K (3D)",
    "avg_ml_mg_3d":                 "Avg ML Mg (3D)",
    "avg_ml_nacl_3d":               "Avg ML NaCl (3D)",
    "ml_variability_index_3d":      "ML Variability Index (3D)",
    "avg_nacl_rejection_3d":        "Avg NaCl Rejection (3D)",
    "nacl_process_variability_3d":  "NaCl Process Variability (3D)",
    # Rolling KPIs — 7d
    "avg_mixsalt_k_7d":             "Avg Mix Salt K (7D)",
    "avg_mixsalt_mg_7d":            "Avg Mix Salt Mg (7D)",
    "avg_mixsalt_nacl_7d":          "Avg Mix Salt NaCl (7D)",
    "avg_mixsalt_cl_7d":            "Avg Mix Salt Cl (7D)",
    "avg_mixsalt_so4_7d":           "Avg Mix Salt SO4 (7D)",
    "std_mixsalt_nacl_7d":          "StdDev Mix Salt NaCl (7D)",
    "max_mixsalt_cl_7d":            "Max Mix Salt Cl (7D)",
    "cv_mixsalt_k_7d":              "CV Mix Salt K (7D)",
    "avg_ml_specific_gravity_7d":   "Avg ML SG (7D)",
    "avg_ml_k_7d":                  "Avg ML K (7D)",
    "avg_ml_mg_7d":                 "Avg ML Mg (7D)",
    "avg_ml_nacl_7d":               "Avg ML NaCl (7D)",
    "ml_variability_index_7d":      "ML Variability Index (7D)",
    "avg_nacl_rejection_7d":        "Avg NaCl Rejection (7D)",
    "nacl_process_variability_7d":  "NaCl Process Variability (7D)",
    # Rolling KPIs — 14d
    "avg_mixsalt_k_14d":            "Avg Mix Salt K (14D)",
    "avg_mixsalt_mg_14d":           "Avg Mix Salt Mg (14D)",
    "avg_mixsalt_nacl_14d":         "Avg Mix Salt NaCl (14D)",
    "avg_mixsalt_cl_14d":           "Avg Mix Salt Cl (14D)",
    "avg_mixsalt_so4_14d":          "Avg Mix Salt SO4 (14D)",
    "std_mixsalt_nacl_14d":         "StdDev Mix Salt NaCl (14D)",
    "max_mixsalt_cl_14d":           "Max Mix Salt Cl (14D)",
    "cv_mixsalt_k_14d":             "CV Mix Salt K (14D)",
    "avg_ml_specific_gravity_14d":  "Avg ML SG (14D)",
    "avg_ml_k_14d":                 "Avg ML K (14D)",
    "avg_ml_mg_14d":                "Avg ML Mg (14D)",
    "avg_ml_nacl_14d":              "Avg ML NaCl (14D)",
    "ml_variability_index_14d":     "ML Variability Index (14D)",
    "avg_nacl_rejection_14d":       "Avg NaCl Rejection (14D)",
    "nacl_process_variability_14d": "NaCl Process Variability (14D)",
    # Process intelligence
    "rolling_process_stability":    "Rolling Process Stability",
    "impurity_variability_index":   "Impurity Variability Index",
    "process_drift_score":          "Process Drift Score",
    "process_influence_confidence_score": "Process Influence Confidence",
    "rolling_potassium_recovery_index": "Rolling Potassium Recovery (%)",
    "rolling_potassium_recovery_k_equivalent_pct": "Potassium Recovery K-Equivalent (%)",
    "rolling_potassium_recovery_index_raw": "Rolling K Recovery (Raw)",
    "rolling_potassium_recovery_index_cleaned": "Rolling K Recovery (Cleaned)",
    "rolling_nacl_removal":         "Rolling NaCl Removal (%)",
    "rolling_impurity_trend":       "Rolling Impurity Trend",
    "process_consistency_score":    "Process Consistency Score",
    # Seasonal
    "monsoon_process_impact_pct":   "Monsoon Process Impact (%)",
    "seasonal_process_efficiency":  "Seasonal Process Efficiency",
    "season_mean_rolling_potassium_recovery_index": "Season Mean K Recovery (%)",
    "season_mean_rolling_potassium_recovery_k_equivalent_pct": "Season Mean K Recovery K-Eq (%)",
    "season_mean_rolling_potassium_recovery_index_cleaned": "Season Mean K Recovery (Cleaned)",
    "season_mean_rolling_nacl_removal": "Season Mean NaCl Removal (%)",
    "season_mean_process_influence_confidence_score": "Season Mean Process Confidence",
    # Attribution
    "chosen_attribution_window_days": "Attribution Window (Days)",
    "chem_fingerprint_window_days": "Chem Fingerprint Window (Days)",
    "chem_fingerprint_pool_size":   "Chem Fingerprint Pool Size",
    "influence_weight_1":           "Influence Weight 1",
    "influence_weight_2":           "Influence Weight 2",
    "influence_weight_3":           "Influence Weight 3",
    # Chain KPIs
    "chain_nacl_removal_efficiency": "Chain NaCl Removal Efficiency (%)",
    "chain_k_recovery_efficiency":  "Chain K Recovery Efficiency (%)",
    "chain_mg_loss_to_ml":          "Chain Mg Loss To ML (%)",
    "chain_yield_mix_to_ml":        "Chain Yield Mix→ML (%)",
    "chain_yield_ml_to_fco":        "Chain Yield ML→FCO (%)",
    "chain_yield_fco_to_gran":      "Chain Yield FCO→Granules (%)",
    "chain_process_stability_index": "Chain Process Stability Index",
    "chain_completeness":           "Chain Completeness",
    "chain_overall_confidence":     "Chain Overall Confidence",
    # Linkage
    "upstream_stage":               "Upstream Stage",
    "upstream_date":                "Upstream Date",
    "downstream_stage":             "Downstream Stage",
    "downstream_date":              "Downstream Date",
    "upstream_linkage_confidence":  "Upstream Linkage Confidence",
    "downstream_linkage_confidence": "Downstream Linkage Confidence",
    "linkage_confidence_score":     "Linkage Confidence Score",
    # Flags (process-facing)
    "analytical_warning_flag":      "Analytical Warning",
    "process_linkage_flag":         "Process Linkage Flag",
    # Batch identifiers
    "batch_id":                     "Batch ID",
    "global_batch_id":              "Global Batch ID",
    "sample_id":                    "Sample ID",
}

# ─────────────────────────────────────────────────────────────────────────────
# PROCESS-STAGE COLUMN CONFIGURATIONS
# ─────────────────────────────────────────────────────────────────────────────
STAGE_COLUMNS = {
    "Mix Salt": {
        "filename": "mixsalt_analytics_dataset.csv",
        "description": "Mix Salt process stage — upstream K/Mg/NaCl chemistry and rolling KPIs",
        "columns": [
            "normalized_date", "date", "year", "month", "month_name",
            "quarter", "season", "fiscal_year", "process_stage",
            "batch_id", "sample_id",
            # Raw chemistry
            "k_percent", "mg_percent", "nacl_percent", "cl_percent",
            "so4_percent", "moisture_percent", "insoluble_percent",
            "k2o_percent", "mgo_percent",
            # Derived ratios
            "mg_k_ratio", "so4_cl_ratio",
            # Environmental
            "rainfall", "is_monsoon", "is_summer", "is_winter",
            # Stability
            "moisture_stability_index", "batch_stability_score",
            "process_drift_score", "rolling_process_stability",
            "impurity_variability_index",
            # Rolling windows
            "avg_mixsalt_k_1d", "avg_mixsalt_mg_1d", "avg_mixsalt_nacl_1d",
            "avg_mixsalt_k_3d", "avg_mixsalt_mg_3d", "avg_mixsalt_nacl_3d",
            "avg_mixsalt_k_7d", "avg_mixsalt_mg_7d", "avg_mixsalt_nacl_7d",
            "avg_mixsalt_cl_7d", "avg_mixsalt_so4_7d",
            "avg_mixsalt_k_14d", "avg_mixsalt_mg_14d", "avg_mixsalt_nacl_14d",
            "cv_mixsalt_k_7d", "std_mixsalt_nacl_7d",
            # Attribution
            "process_influence_confidence_score", "chosen_attribution_window_days",
            # Chain KPIs relevant to Mix Salt
            "chain_nacl_removal_efficiency", "chain_k_recovery_efficiency",
            "chain_completeness",
            # Flags
            "analytical_warning_flag", "process_linkage_flag",
        ],
    },
    "Mother Liquor": {
        "filename": "motherliquor_analytics_dataset.csv",
        "description": "Mother Liquor process stage — specific gravity, K/Mg/NaCl concentrations",
        "columns": [
            "normalized_date", "date", "year", "month", "month_name",
            "quarter", "season", "fiscal_year", "process_stage",
            "batch_id", "sample_id",
            # ML chemistry
            "specific_gravity", "ml_specific_gravity",
            "ml_k_percent", "ml_mg_percent", "ml_nacl_percent",
            "k_percent", "mg_percent",
            # Environmental
            "rainfall", "is_monsoon", "is_summer", "is_winter",
            # Stability
            "moisture_stability_index", "batch_stability_score",
            "process_drift_score", "rolling_process_stability",
            # Rolling windows (ML-specific)
            "avg_ml_specific_gravity_1d", "avg_ml_k_1d", "avg_ml_mg_1d",
            "avg_ml_nacl_1d", "ml_variability_index_1d",
            "avg_ml_specific_gravity_3d", "avg_ml_k_3d", "avg_ml_mg_3d",
            "avg_ml_nacl_3d", "ml_variability_index_3d",
            "avg_ml_specific_gravity_7d", "avg_ml_k_7d", "avg_ml_mg_7d",
            "avg_ml_nacl_7d", "ml_variability_index_7d",
            "avg_ml_specific_gravity_14d", "avg_ml_k_14d", "avg_ml_mg_14d",
            "avg_ml_nacl_14d", "ml_variability_index_14d",
            # Chain yields
            "chain_mg_loss_to_ml", "chain_yield_mix_to_ml",
            "chain_completeness", "chain_overall_confidence",
            # Attribution
            "process_influence_confidence_score", "chosen_attribution_window_days",
            # Flags
            "analytical_warning_flag", "process_linkage_flag",
        ],
    },
    "NaCl Stream": {
        "filename": "naclstream_analytics_dataset.csv",
        "description": "NaCl Stream process stage — NaCl rejection and stream chemistry",
        "columns": [
            "normalized_date", "date", "year", "month", "month_name",
            "quarter", "season", "fiscal_year", "process_stage",
            "batch_id", "sample_id",
            # NaCl stream chemistry
            "nacl_stream_k_percent", "nacl_stream_mg_percent",
            "nacl_stream_sulphate_percent", "nacl_percent",
            # Efficiency KPIs
            "nacl_removal_efficiency", "k_recovery_efficiency",
            # Environmental
            "rainfall", "is_monsoon", "is_summer", "is_winter",
            # Rolling windows (NaCl-specific)
            "avg_nacl_rejection_1d", "nacl_process_variability_1d",
            "avg_nacl_rejection_3d", "nacl_process_variability_3d",
            "avg_nacl_rejection_7d", "nacl_process_variability_7d",
            "avg_nacl_rejection_14d", "nacl_process_variability_14d",
            # Stability
            "batch_stability_score", "process_drift_score",
            "rolling_process_stability", "impurity_variability_index",
            # Chain KPIs
            "chain_nacl_removal_efficiency", "chain_k_recovery_efficiency",
            "chain_completeness",
            # Attribution
            "process_influence_confidence_score",
            # Flags
            "analytical_warning_flag", "process_linkage_flag",
        ],
    },
    "FCO DRY SOPM": {
        "filename": "fco_analytics_dataset.csv",
        "description": "FCO DRY SOPM process stage — final product compliance and chain yields",
        "columns": [
            "normalized_date", "date", "year", "month", "month_name",
            "quarter", "season", "fiscal_year", "process_stage",
            "batch_id", "sample_id",
            # Final product chemistry
            "final_k2o_percent", "final_nacl_percent", "final_mgo_percent",
            "final_moisture_percent", "final_sulphate_percent",
            # Compliance
            "fco_compliance_status",
            # Environmental
            "rainfall", "is_monsoon", "is_summer", "is_winter",
            # Chain yields
            "chain_nacl_removal_efficiency", "chain_k_recovery_efficiency",
            "chain_mg_loss_to_ml", "chain_yield_mix_to_ml",
            "chain_yield_ml_to_fco", "chain_yield_fco_to_gran",
            "chain_process_stability_index", "chain_completeness",
            "chain_overall_confidence",
            # Rolling KPIs
            "rolling_potassium_recovery_index", "rolling_nacl_removal",
            "rolling_impurity_trend", "process_consistency_score",
            # Attribution
            "process_influence_confidence_score",
            "monsoon_process_impact_pct", "seasonal_process_efficiency",
            # Stability
            "batch_stability_score", "process_drift_score",
            # Flags
            "analytical_warning_flag", "process_linkage_flag",
        ],
    },
    "Granules": {
        "filename": "granules_analytics_dataset.csv",
        "description": "Granules process stage — physical quality, bulk density, and final chemistry",
        "columns": [
            "normalized_date", "date", "year", "month", "month_name",
            "quarter", "season", "fiscal_year", "process_stage",
            "batch_id", "sample_id",
            # Physical properties
            "bulk_density", "granule_moisture", "granule_quality_flag",
            "physical_stability_index",
            # Final chemistry
            "final_k2o_percent", "final_nacl_percent", "final_mgo_percent",
            "final_moisture_percent", "final_sulphate_percent",
            # Environmental
            "rainfall", "is_monsoon", "is_summer", "is_winter",
            # Chain yields
            "chain_yield_fco_to_gran", "chain_completeness",
            "chain_process_stability_index", "chain_overall_confidence",
            # Rolling KPIs
            "rolling_potassium_recovery_index",
            "process_consistency_score",
            # Attribution
            "process_influence_confidence_score",
            "monsoon_process_impact_pct",
            # Stability
            "batch_stability_score", "process_drift_score",
            # Flags
            "analytical_warning_flag", "process_linkage_flag",
        ],
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: filter columns that actually exist in dataframe
# ─────────────────────────────────────────────────────────────────────────────
def _safe_cols(df: pd.DataFrame, cols: list) -> list:
    return [c for c in cols if c in df.columns]


def _apply_readable_names(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to human-readable labels where mapping exists."""
    return df.rename(columns={k: v for k, v in READABLE_NAME_MAP.items() if k in df.columns})


def _auto_readable_name(col: str) -> str:
    """
    Fallback: convert snake_case engineering names to Title Case readable labels
    when no explicit mapping exists.
    """
    name = re.sub(r"_(\d+)d$", r" (\1D)", col)
    name = re.sub(r"_percent$", " (%)", name)
    name = re.sub(r"_flag$", " Flag", name)
    name = re.sub(r"_index$", " Index", name)
    name = re.sub(r"_score$", " Score", name)
    name = re.sub(r"_", " ", name)
    return name.title()


# ─────────────────────────────────────────────────────────────────────────────
# STEP A — LOAD & PROFILE DATASET
# ─────────────────────────────────────────────────────────────────────────────
def load_and_profile_dataset() -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("STEP A — Loading and profiling source dataset")
    logger.info("=" * 70)
    logger.info(f"Source: {SOURCE_FILE}")

    df = pd.read_csv(SOURCE_FILE, low_memory=False)
    logger.info(f"Loaded dataset: {df.shape[0]:,} rows × {df.shape[1]} columns")

    # Sort by normalized_date for temporal ordering
    if "normalized_date" in df.columns:
        df["normalized_date"] = pd.to_datetime(df["normalized_date"], errors="coerce")
        df = df.sort_values("normalized_date").reset_index(drop=True)
        logger.info("Dataset sorted by normalized_date")

    # ── Build profile DataFrame ─────────────────────────────────────────────
    profile_rows = []
    for col in df.columns:
        n_null     = int(df[col].isna().sum())
        null_pct   = round(n_null / len(df) * 100, 2)
        n_unique   = int(df[col].nunique(dropna=False))
        dtype      = str(df[col].dtype)
        is_const   = (n_unique <= 1)
        is_sparse  = (null_pct > 90)
        dup_of     = ""  # filled below

        profile_rows.append({
            "Column":           col,
            "Dtype":            dtype,
            "Non-Null Count":   len(df) - n_null,
            "Null Count":       n_null,
            "Null %":           null_pct,
            "Unique Values":    n_unique,
            "Is Constant":      is_const,
            "Is Sparse (>90%)": is_sparse,
            "Duplicate Of":     dup_of,
        })

    profile_df = pd.DataFrame(profile_rows)

    # Detect duplicate columns (same values)
    logger.info("Detecting duplicate columns…")
    col_fingerprints = {}
    for col in df.columns:
        try:
            fp = tuple(pd.util.hash_pandas_object(df[col], index=False).values[:500])
            if fp in col_fingerprints:
                profile_df.loc[profile_df["Column"] == col, "Duplicate Of"] = col_fingerprints[fp]
            else:
                col_fingerprints[fp] = col
        except Exception:
            pass

    # ── Export profile XLSX ─────────────────────────────────────────────────
    wb = Workbook()
    ws_info = wb.active
    ws_info.title = "Overview"

    hdr_fill  = PatternFill("solid", fgColor="1F3864")
    hdr_font  = Font(color="FFFFFF", bold=True, size=11)
    body_font = Font(size=10)
    center    = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin      = Side(style="thin", color="CCCCCC")
    border    = Border(left=thin, right=thin, top=thin, bottom=thin)

    overview = [
        ("Metric", "Value"),
        ("Total Rows",         f"{df.shape[0]:,}"),
        ("Total Columns",      df.shape[1]),
        ("Process Stages",     ", ".join(df["process_stage"].dropna().unique().tolist()) if "process_stage" in df.columns else "N/A"),
        ("Date Range Start",   str(df["normalized_date"].min().date()) if "normalized_date" in df.columns else "N/A"),
        ("Date Range End",     str(df["normalized_date"].max().date()) if "normalized_date" in df.columns else "N/A"),
        ("Null Columns (>90%)", int(profile_df["Is Sparse (>90%)"].sum())),
        ("Constant Columns",   int(profile_df["Is Constant"].sum())),
        ("Duplicate Columns",  int((profile_df["Duplicate Of"] != "").sum())),
        ("Generated On",       datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
    ]

    for r_idx, (k, v) in enumerate(overview, start=1):
        for c_idx, val in enumerate([k, v], start=1):
            cell = ws_info.cell(row=r_idx, column=c_idx, value=val)
            cell.font   = hdr_font if c_idx == 1 else body_font
            cell.fill   = hdr_fill if c_idx == 1 else PatternFill("solid", fgColor="EEF2FF")
            cell.border = border
            cell.alignment = center
    ws_info.column_dimensions["A"].width = 32
    ws_info.column_dimensions["B"].width = 55

    # Stage-wise breakdown sheet
    if "process_stage" in df.columns:
        ws_stage = wb.create_sheet("Stage Breakdown")
        stage_counts = df["process_stage"].value_counts().reset_index()
        stage_counts.columns = ["Process Stage", "Row Count"]
        stage_counts["% of Total"] = (stage_counts["Row Count"] / len(df) * 100).round(2)
        headers = list(stage_counts.columns)
        for c_i, h in enumerate(headers, 1):
            cell = ws_stage.cell(row=1, column=c_i, value=h)
            cell.fill, cell.font, cell.border, cell.alignment = (
                hdr_fill, hdr_font, border, center
            )
        for r_i, row in enumerate(dataframe_to_rows(stage_counts, index=False, header=False), 2):
            for c_i, val in enumerate(row, 1):
                cell = ws_stage.cell(row=r_i, column=c_i, value=val)
                cell.border = border
                cell.alignment = center
        for col_letter in ["A", "B", "C"]:
            ws_stage.column_dimensions[col_letter].width = 28

    # Full column profile sheet
    ws_prof = wb.create_sheet("Column Profile")
    headers = list(profile_df.columns)
    for c_i, h in enumerate(headers, 1):
        cell = ws_prof.cell(row=1, column=c_i, value=h)
        cell.fill, cell.font, cell.border, cell.alignment = (
            hdr_fill, hdr_font, border, center
        )
    for r_i, row in enumerate(dataframe_to_rows(profile_df, index=False, header=False), 2):
        for c_i, val in enumerate(row, 1):
            cell = ws_prof.cell(row=r_i, column=c_i, value=val)
            cell.border = border
            # Highlight sparse rows
            if headers[c_i - 1] == "Is Sparse (>90%)" and val:
                cell.fill = PatternFill("solid", fgColor="FFD7D7")
            elif headers[c_i - 1] == "Is Constant" and val:
                cell.fill = PatternFill("solid", fgColor="FFF3CD")

    col_widths = [30, 12, 14, 12, 10, 14, 14, 18, 20]
    for i, w in enumerate(col_widths, 1):
        ws_prof.column_dimensions[get_column_letter(i)].width = w

    wb.save(PROFILE_FILE)
    logger.info(f"Dataset profile saved → {PROFILE_FILE.name}")

    n_sparse   = int(profile_df["Is Sparse (>90%)"].sum())
    n_constant = int(profile_df["Is Constant"].sum())
    n_dup      = int((profile_df["Duplicate Of"] != "").sum())
    logger.info(f"Sparse columns (>90% null): {n_sparse}")
    logger.info(f"Constant columns           : {n_constant}")
    logger.info(f"Duplicate columns detected : {n_dup}")

    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP B — COLUMN CLASSIFICATION ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def classify_feature_tiers(df: pd.DataFrame) -> dict:
    """
    Classify all columns into 4 tiers and return a mapping dict:
    {column_name: tier_number}
    """
    logger.info("=" * 70)
    logger.info("STEP B — Column Classification into 4 Tiers")
    logger.info("=" * 70)

    all_cols = set(df.columns)

    tier1 = set(_safe_cols(df, TIER1_CORE_BUSINESS))
    tier2 = set(_safe_cols(df, TIER2_PROCESS_ANALYTICS)) - tier1
    tier3 = set(_safe_cols(df, TIER3_ML_FEATURES)) - tier1 - tier2
    tier4 = set(_safe_cols(df, TIER4_DEBUG)) - tier1 - tier2 - tier3

    # Unclassified columns → auto-assign based on naming patterns
    classified = tier1 | tier2 | tier3 | tier4
    unclassified = all_cols - classified

    for col in unclassified:
        if any(x in col for x in ["debug", "invalid", "impossible", "recomputed",
                                   "dominant_upstream_row_uid", "row_uid",
                                   "source_file", "source_sheet"]):
            tier4.add(col)
        elif any(x in col for x in ["_1d", "_3d", "_14d", "weight_",
                                     "fingerprint", "raw", "cleaned"]):
            tier3.add(col)
        elif any(x in col for x in ["chain_", "rolling_", "avg_", "variability",
                                     "season_mean"]):
            tier2.add(col)
        else:
            tier3.add(col)   # default to ML tier for unknowns

    tier_map = {}
    for col in tier1:   tier_map[col] = 1
    for col in tier2:   tier_map[col] = 2
    for col in tier3:   tier_map[col] = 3
    for col in tier4:   tier_map[col] = 4

    # Handle any remaining columns
    for col in all_cols:
        if col not in tier_map:
            tier_map[col] = 3

    logger.info(f"Tier 1 (Core Business)          : {len(tier1)} columns")
    logger.info(f"Tier 2 (Process Analytics)       : {len(tier2)} columns")
    logger.info(f"Tier 3 (ML Feature Engineering)  : {len(tier3)} columns")
    logger.info(f"Tier 4 (Engineering/Debug)        : {len(tier4)} columns")

    return tier_map


# ─────────────────────────────────────────────────────────────────────────────
# STEP J — SPARSITY REDUCTION ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def detect_sparse_columns(df: pd.DataFrame) -> dict:
    """
    Detect sparse (>90% null), near-constant, and columns with low cardinality.
    Returns a dict: {column: reason_string}
    """
    logger.info("=" * 70)
    logger.info("STEP J — Sparsity Detection Engine")
    logger.info("=" * 70)

    sparse_flags = {}
    n = len(df)

    for col in df.columns:
        null_pct = df[col].isna().mean() * 100
        if null_pct > 90:
            sparse_flags[col] = f"Sparse ({null_pct:.1f}% null)"
            continue

        non_null = df[col].dropna()
        if len(non_null) == 0:
            sparse_flags[col] = "Fully null"
            continue

        n_unique = non_null.nunique()
        if n_unique <= 1:
            sparse_flags[col] = "Constant (single unique value)"
        elif n_unique == 2 and null_pct > 50:
            sparse_flags[col] = "Near-constant (2 unique values + >50% null)"

    logger.info(f"Flagged columns for exclusion: {len(sparse_flags)}")
    for col, reason in list(sparse_flags.items())[:20]:
        logger.info(f"  ⚑ {col:<50} — {reason}")
    if len(sparse_flags) > 20:
        logger.info(f"  … and {len(sparse_flags) - 20} more")

    return sparse_flags


# ─────────────────────────────────────────────────────────────────────────────
# STEP C — PROCESS-STAGE DATASET SEPARATION
# ─────────────────────────────────────────────────────────────────────────────
def separate_process_stage_datasets(df: pd.DataFrame, sparse_flags: dict) -> dict:
    """
    Create separate, clean datasets for each process stage.
    Returns dict of {stage_name: dataframe_with_readable_names}
    """
    logger.info("=" * 70)
    logger.info("STEP C — Process-Stage Dataset Separation")
    logger.info("=" * 70)

    stage_dfs = {}

    for stage, config in STAGE_COLUMNS.items():
        stage_df = df[df["process_stage"] == stage].copy() if "process_stage" in df.columns else df.copy()

        # Select relevant columns (only those that exist)
        cols = _safe_cols(stage_df, config["columns"])

        # Drop columns that are completely null for THIS stage (not just globally sparse)
        valid_cols = []
        for col in cols:
            if col in sparse_flags and stage_df[col].isna().mean() > 0.95:
                logger.debug(f"  [{stage}] Dropped sparse column: {col}")
            else:
                valid_cols.append(col)

        stage_df = stage_df[valid_cols].reset_index(drop=True)
        stage_dfs[stage] = stage_df

        out_path = OUTPUT_DIR / config["filename"]
        stage_df.to_csv(out_path, index=False)

        logger.info(
            f"  {stage:<20} → {config['filename']:<42} "
            f"[{len(stage_df):>5,} rows × {len(valid_cols)} cols]"
        )

    return stage_dfs


# ─────────────────────────────────────────────────────────────────────────────
# STEP D — EXECUTIVE SUMMARY DATASET
# ─────────────────────────────────────────────────────────────────────────────
def build_executive_dataset(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("STEP D — Building Executive Summary Dataset")
    logger.info("=" * 70)

    EXEC_COLS = [
        "normalized_date", "process_stage", "season", "fiscal_year",
        "year", "month", "month_name", "quarter",
        "final_k2o_percent", "final_nacl_percent", "final_mgo_percent",
        "final_moisture_percent", "final_sulphate_percent",
        "rolling_potassium_recovery_index", "nacl_removal_efficiency",
        "k_recovery_efficiency", "batch_stability_score",
        "process_drift_score", "process_consistency_score",
        "process_influence_confidence_score",
        "fco_compliance_status",
        "chain_nacl_removal_efficiency", "chain_k_recovery_efficiency",
        "chain_completeness", "chain_overall_confidence",
        "monsoon_process_impact_pct", "seasonal_process_efficiency",
        "is_monsoon", "season_mean_rolling_potassium_recovery_index",
        "rainfall", "analytical_warning_flag",
    ]

    cols = _safe_cols(df, EXEC_COLS)
    exec_df = df[cols].copy()
    exec_df = exec_df.sort_values("normalized_date", ascending=True) if "normalized_date" in exec_df.columns else exec_df

    out_path = OUTPUT_DIR / "executive_summary_dataset.csv"
    exec_df.to_csv(out_path, index=False)

    logger.info(f"Executive dataset → executive_summary_dataset.csv  [{len(exec_df):,} rows × {len(exec_df.columns)} cols]")
    return exec_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP E — PROCESS ANALYTICS DATASET
# ─────────────────────────────────────────────────────────────────────────────
def build_process_analytics_dataset(df: pd.DataFrame, sparse_flags: dict) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("STEP E — Building Process Analytics Dataset")
    logger.info("=" * 70)

    # Tier 1 + Tier 2 = full process analytics
    all_analytic_cols = TIER1_CORE_BUSINESS + TIER2_PROCESS_ANALYTICS
    cols = _safe_cols(df, all_analytic_cols)

    # Remove highly sparse cols from this dataset
    cols = [c for c in cols if c not in sparse_flags or "Sparse" not in sparse_flags.get(c, "")]

    proc_df = df[cols].copy()
    proc_df = proc_df.sort_values("normalized_date") if "normalized_date" in proc_df.columns else proc_df

    out_path = OUTPUT_DIR / "process_analytics_dataset.csv"
    proc_df.to_csv(out_path, index=False)

    logger.info(f"Process analytics dataset → process_analytics_dataset.csv  [{len(proc_df):,} rows × {len(proc_df.columns)} cols]")
    return proc_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP F — ML FEATURE DATASET
# ─────────────────────────────────────────────────────────────────────────────
def build_ml_feature_dataset(df: pd.DataFrame, sparse_flags: dict) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("STEP F — Building ML Feature Dataset")
    logger.info("=" * 70)

    # All tiers except Tier 4 (debug)
    ml_cols_ordered = (
        TIER1_CORE_BUSINESS
        + TIER2_PROCESS_ANALYTICS
        + TIER3_ML_FEATURES
    )
    cols = _safe_cols(df, ml_cols_ordered)

    # Drop fully sparse (>95% null) columns
    cols = [c for c in cols if df[c].isna().mean() < 0.95]

    ml_df = df[cols].copy()
    ml_df = ml_df.sort_values("normalized_date") if "normalized_date" in ml_df.columns else ml_df

    out_path = OUTPUT_DIR / "ml_feature_dataset.csv"
    ml_df.to_csv(out_path, index=False)

    logger.info(f"ML feature dataset → ml_feature_dataset.csv  [{len(ml_df):,} rows × {len(ml_df.columns)} cols]")
    return ml_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP G — ROOT-CAUSE ANALYSIS DATASET
# ─────────────────────────────────────────────────────────────────────────────
def build_rootcause_dataset(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("=" * 70)
    logger.info("STEP G — Building Root-Cause Analysis Dataset")
    logger.info("=" * 70)

    RCA_COLS = [
        # Temporal / process context
        "normalized_date", "process_stage", "season", "fiscal_year",
        "year", "month", "month_name",
        # Final product
        "final_k2o_percent", "final_nacl_percent", "final_mgo_percent",
        "final_moisture_percent", "final_sulphate_percent",
        # Compliance
        "fco_compliance_status", "granule_quality_flag",
        # Upstream chemistry (anomaly drivers)
        "k_percent", "mg_percent", "nacl_percent", "cl_percent",
        "so4_percent", "moisture_percent",
        "mg_k_ratio", "so4_cl_ratio",
        # Instability metrics
        "process_drift_score", "rolling_process_stability",
        "impurity_variability_index", "batch_stability_score",
        "moisture_stability_index", "moisture_rolling_std_5",
        # Attribution confidence
        "process_influence_confidence_score",
        "chosen_attribution_window_days",
        "chain_overall_confidence", "chain_completeness",
        # Chain KPIs
        "chain_nacl_removal_efficiency", "chain_k_recovery_efficiency",
        "chain_mg_loss_to_ml", "chain_process_stability_index",
        # Rolling KPIs
        "rolling_potassium_recovery_index", "rolling_nacl_removal",
        "rolling_impurity_trend",
        "nacl_removal_efficiency", "k_recovery_efficiency",
        # Environmental
        "rainfall", "is_monsoon", "monsoon_process_impact_pct",
        # Process flags
        "analytical_warning_flag", "process_linkage_flag",
        # Linkage quality
        "linkage_confidence_score",
        "upstream_stage", "upstream_date",
        "downstream_stage", "downstream_date",
    ]

    cols = _safe_cols(df, RCA_COLS)
    rca_df = df[cols].copy()
    rca_df = rca_df.sort_values("normalized_date") if "normalized_date" in rca_df.columns else rca_df

    out_path = OUTPUT_DIR / "rootcause_analysis_dataset.csv"
    rca_df.to_csv(out_path, index=False)

    logger.info(f"Root-cause dataset → rootcause_analysis_dataset.csv  [{len(rca_df):,} rows × {len(rca_df.columns)} cols]")
    return rca_df


# ─────────────────────────────────────────────────────────────────────────────
# STEP H — HUMAN READABILITY ENGINE
# ─────────────────────────────────────────────────────────────────────────────
def transform_column_readability(datasets: dict) -> dict:
    """
    Apply human-readable column names to all datasets.
    Returns dict of {dataset_name: renamed_dataframe}
    """
    logger.info("=" * 70)
    logger.info("STEP H — Human Readability Transformation")
    logger.info("=" * 70)

    readable_datasets = {}
    for name, dframe in datasets.items():
        renamed = _apply_readable_names(dframe)
        readable_datasets[name] = renamed
        # Log transformations
        transformed = [c for c in dframe.columns if c in READABLE_NAME_MAP]
        logger.info(f"  {name:<35}: {len(transformed)} columns renamed")

    # Log some example transformations
    examples = [
        ("avg_mixsalt_k_7d",            "Avg Mix Salt K (7D)"),
        ("rolling_potassium_recovery_index", "Rolling Potassium Recovery (%)"),
        ("process_influence_confidence_score", "Process Influence Confidence"),
        ("nacl_removal_efficiency",     "NaCl Removal Efficiency (%)"),
        ("process_drift_score",         "Process Drift Score"),
        ("chain_yield_mix_to_ml",       "Chain Yield Mix→ML (%)"),
    ]
    logger.info("  Example column name transformations:")
    for old, new in examples:
        logger.info(f"    {old:<45} → {new}")

    return readable_datasets


# ─────────────────────────────────────────────────────────────────────────────
# STEP I — COLUMN PRIORITY MAPPING XLSX
# ─────────────────────────────────────────────────────────────────────────────
def export_column_priority_mapping(df: pd.DataFrame, tier_map: dict, sparse_flags: dict):
    logger.info("=" * 70)
    logger.info("STEP I — Generating Column Priority Mapping")
    logger.info("=" * 70)

    TIER_LABELS  = {1: "Critical", 2: "Important", 3: "Advanced", 4: "Debug"}
    TIER_COLORS  = {1: "C6EFCE", 2: "FFEB9C", 3: "BDD7EE", 4: "F4CCCC"}
    TIER_DESC    = {
        1: "Core business KPI — always visible in all dashboards and reports",
        2: "Process analytics — EDA, root-cause, process monitoring",
        3: "ML feature engineering — future model training only",
        4: "Engineering debug — internal diagnostics, exclude from business views",
    }

    rows = []
    for col in df.columns:
        tier = tier_map.get(col, 3)
        readable = READABLE_NAME_MAP.get(col, _auto_readable_name(col))
        rows.append({
            "Column (Technical)": col,
            "Column (Readable)":  readable,
            "Tier":               tier,
            "Priority":           TIER_LABELS[tier],
            "Description":        TIER_DESC[tier],
            "Dtype":              str(df[col].dtype),
            "Null %":             round(df[col].isna().mean() * 100, 2),
            "Sparse Flag":        sparse_flags.get(col, ""),
            "In Readable Map":    "Yes" if col in READABLE_NAME_MAP else "No",
        })

    priority_df = pd.DataFrame(rows).sort_values(["Tier", "Column (Technical)"])

    wb = Workbook()
    ws = wb.active
    ws.title = "Column Priority"

    hdr_fill = PatternFill("solid", fgColor="1F3864")
    hdr_font = Font(color="FFFFFF", bold=True, size=10)
    thin     = Side(style="thin", color="CCCCCC")
    border   = Border(left=thin, right=thin, top=thin, bottom=thin)
    center   = Alignment(horizontal="center", vertical="center", wrap_text=True)

    headers = list(priority_df.columns)
    for c_i, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c_i, value=h)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.border = border
        cell.alignment = center

    for r_i, row in enumerate(dataframe_to_rows(priority_df, index=False, header=False), 2):
        tier_val = row[2]
        fill_color = TIER_COLORS.get(tier_val, "FFFFFF")
        for c_i, val in enumerate(row, 1):
            cell = ws.cell(row=r_i, column=c_i, value=val)
            cell.border = border
            if headers[c_i - 1] == "Priority":
                cell.fill = PatternFill("solid", fgColor=fill_color)
                cell.font = Font(bold=True, size=10)
            cell.alignment = Alignment(vertical="center", wrap_text=True)

    col_widths = [40, 42, 8, 14, 60, 12, 10, 30, 18]
    for i, w in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    # Summary sheet by tier
    ws_sum = wb.create_sheet("Tier Summary")
    tier_summary = (
        priority_df.groupby(["Tier", "Priority"])
        .agg(Column_Count=("Column (Technical)", "count"))
        .reset_index()
    )
    for c_i, h in enumerate(tier_summary.columns, 1):
        cell = ws_sum.cell(row=1, column=c_i, value=h)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.border = border
        cell.alignment = center
    for r_i, row in enumerate(dataframe_to_rows(tier_summary, index=False, header=False), 2):
        tier_val = row[0]
        for c_i, val in enumerate(row, 1):
            cell = ws_sum.cell(row=r_i, column=c_i, value=val)
            cell.fill = PatternFill("solid", fgColor=TIER_COLORS.get(tier_val, "FFFFFF"))
            cell.border = border
            cell.alignment = center

    wb.save(PRIORITY_FILE)
    logger.info(f"Column priority mapping saved → {PRIORITY_FILE.name}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP K — REFINED DATASET SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
def generate_dataset_summary(
    source_df: pd.DataFrame,
    stage_dfs: dict,
    exec_df: pd.DataFrame,
    proc_df: pd.DataFrame,
    ml_df: pd.DataFrame,
    rca_df: pd.DataFrame,
):
    logger.info("=" * 70)
    logger.info("STEP K — Generating Refined Dataset Summary")
    logger.info("=" * 70)

    DATASET_META = {
        "SOURCE (temporal_process_dataset.csv)": {
            "df": source_df,
            "purpose": "Full engineering dataset — feature warehouse",
            "audience": "Data Engineers / ML Engineers",
        },
        "executive_summary_dataset.csv": {
            "df": exec_df,
            "purpose": "Top-level business KPIs for dashboards and management reporting",
            "audience": "Management / Business Analysts",
        },
        "process_analytics_dataset.csv": {
            "df": proc_df,
            "purpose": "Main EDA and process monitoring dataset",
            "audience": "Process Engineers / Industrial Analysts",
        },
        "ml_feature_dataset.csv": {
            "df": ml_df,
            "purpose": "ML-ready feature table with all rolling and attribution features",
            "audience": "Data Scientists / ML Engineers",
        },
        "rootcause_analysis_dataset.csv": {
            "df": rca_df,
            "purpose": "Focused anomaly and failure analysis dataset",
            "audience": "Process Engineers / QC Analysts",
        },
    }

    for stage, config in STAGE_COLUMNS.items():
        fname = config["filename"]
        if stage in stage_dfs:
            DATASET_META[fname] = {
                "df": stage_dfs[stage],
                "purpose": config["description"],
                "audience": "Process Engineers / Stage Analysts",
            }

    summary_rows = []
    for name, meta in DATASET_META.items():
        d = meta["df"]
        null_pct = round(d.isna().mean().mean() * 100, 2) if not d.empty else 0
        summary_rows.append({
            "Dataset":          name,
            "Rows":             f"{len(d):,}",
            "Columns":          len(d.columns),
            "Avg Null %":       f"{null_pct:.1f}%",
            "Purpose":          meta["purpose"],
            "Audience":         meta["audience"],
        })

    summary_df = pd.DataFrame(summary_rows)

    wb = Workbook()
    ws = wb.active
    ws.title = "Dataset Summary"

    hdr_fill = PatternFill("solid", fgColor="1F3864")
    hdr_font = Font(color="FFFFFF", bold=True, size=11)
    thin     = Side(style="thin", color="CCCCCC")
    border   = Border(left=thin, right=thin, top=thin, bottom=thin)
    center   = Alignment(vertical="center", wrap_text=True)

    headers = list(summary_df.columns)
    for c_i, h in enumerate(headers, 1):
        cell = ws.cell(row=1, column=c_i, value=h)
        cell.fill = hdr_fill
        cell.font = hdr_font
        cell.border = border
        cell.alignment = center

    alt_colors = ["EEF2FF", "FFFFFF"]
    for r_i, row in enumerate(dataframe_to_rows(summary_df, index=False, header=False), 2):
        fill_color = alt_colors[(r_i - 2) % 2]
        for c_i, val in enumerate(row, 1):
            cell = ws.cell(row=r_i, column=c_i, value=val)
            cell.fill = PatternFill("solid", fgColor=fill_color)
            cell.border = border
            cell.alignment = center

    col_widths = [50, 12, 12, 14, 65, 38]
    for i, w in enumerate(col_widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w

    wb.save(SUMMARY_FILE)
    logger.info(f"Refined dataset summary saved → {SUMMARY_FILE.name}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP L — HUMAN-READABLE README
# ─────────────────────────────────────────────────────────────────────────────
def generate_dataset_documentation(stage_dfs: dict):
    logger.info("=" * 70)
    logger.info("STEP L — Generating Human-Readable Dataset Guide")
    logger.info("=" * 70)

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    readme = f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         INDUSTRIAL ANALYTICS DATASET GUIDE                                 ║
║         Manthan Industrial KCl Analytics Platform                          ║
║         Generated: {now}                               ║
╚══════════════════════════════════════════════════════════════════════════════╝

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OVERVIEW
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

This refined analytics layer was built on top of the temporal_process_dataset.csv
feature warehouse.  The original engineering dataset has been transformed into
multiple targeted analytical datasets, each serving a specific audience and use
case within the KCl manufacturing analytics pipeline.

SOURCE DATASET (DO NOT MODIFY)
  File    : temporal_process_dataset.csv
  Rows    : ~7,826
  Columns : 225
  Purpose : Complete feature warehouse — all engineering, ML, and debug columns

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
REFINED ANALYTICS DATASETS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. EXECUTIVE SUMMARY DATASET
   File     : executive_summary_dataset.csv
   Audience : Management, Business Analysts, Dashboard Consumers
   Purpose  : High-level KPIs for management reporting and dashboards

   Key Columns:
     • Date, Process Stage, Season, Fiscal Year
     • Final K2O (%), Final NaCl (%), Final MgO (%)
     • Rolling Potassium Recovery (%)
     • NaCl Removal Efficiency (%)
     • Batch Stability Score
     • Process Drift Score
     • FCO Compliance Status
     • Chain NaCl Removal Efficiency (%), Chain K Recovery (%)
     • Monsoon Process Impact (%), Seasonal Process Efficiency

   Recommended Use:
     → Power BI / Tableau dashboards
     → Monthly management review presentations
     → KPI tracking boards
     → Fiscal year performance summaries

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

2. PROCESS ANALYTICS DATASET
   File     : process_analytics_dataset.csv
   Audience : Process Engineers, Industrial Analysts, QC Teams
   Purpose  : Main industrial EDA and process monitoring dataset

   Key Columns:
     • Full upstream chemistry (K%, Mg%, NaCl%, Cl%, SO4%, Moisture%)
     • Mother Liquor SG, K, Mg, NaCl concentrations
     • NaCl Stream chemistry and rejection rates
     • 7-day rolling averages for all key analytes
     • Impurity variability index, process drift score
     • Process influence confidence score
     • Chain yield KPIs (Mix Salt → ML → FCO → Granules)
     • Seasonal and monsoon impact metrics

   Recommended Use:
     → Daily/weekly process monitoring
     → Exploratory data analysis (EDA)
     → Process performance benchmarking
     → Seasonal trend analysis
     → Attribution analysis

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

3. ML FEATURE DATASET
   File     : ml_feature_dataset.csv
   Audience : Data Scientists, ML Engineers
   Purpose  : Fully-featured ML training table

   Key Columns:
     • All Tier 1 + Tier 2 features
     • 1D, 3D, 7D, 14D rolling window features for all analytes
     • Attribution influence weights (weight_1, weight_2, weight_3)
     • Chemical fingerprint window parameters
     • Rolling K recovery raw + cleaned variants
     • Seasonal mean KPIs
     • Linkage confidence scores
     • Extended chemistry vectors (KCl%, K2SO4%, CaSO4%, MgSO4%, MgCl2%)

   Recommended Use:
     → Predictive quality model training
     → Process anomaly detection
     → Yield forecasting feature engineering
     → Clustering and segmentation

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

4. ROOT-CAUSE ANALYSIS DATASET
   File     : rootcause_analysis_dataset.csv
   Audience : Process Engineers, QC Analysts, Plant Managers
   Purpose  : Investigation of failures, anomalies, and instability events

   Key Columns:
     • Process instability metrics (drift score, rolling stability, variability index)
     • FCO compliance status and granule quality flags
     • Upstream chemistry at time of failure
     • Attribution confidence and linkage quality
     • Chain KPIs at failure points
     • Environmental factors (rainfall, monsoon flag)

   Recommended Use:
     → Post-failure investigation
     → FCO non-compliance root cause analysis
     → Seasonal process degradation analysis
     → Upstream contamination tracing

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PROCESS-STAGE DATASETS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

5. MIX SALT ANALYTICS DATASET
   File     : mixsalt_analytics_dataset.csv
   Audience : Mix Salt process operators and analysts
   Purpose  : K/Mg/NaCl chemistry and upstream rolling KPIs

   Key KPIs  : K (%), Mg (%), NaCl (%), Mg/K Ratio, SO4/Cl Ratio,
               Avg Mix Salt K (7D), Process Drift Score

6. MOTHER LIQUOR ANALYTICS DATASET
   File     : motherliquor_analytics_dataset.csv
   Audience : Mother Liquor process operators and analysts
   Purpose  : Specific gravity, K/Mg/NaCl concentrations, ML variability

   Key KPIs  : ML SG, ML K (%), ML Mg (%), ML NaCl (%),
               ML Variability Index (7D), Chain Mg Loss To ML (%)

7. NaCl STREAM ANALYTICS DATASET
   File     : naclstream_analytics_dataset.csv
   Audience : NaCl Stream process operators and analysts
   Purpose  : NaCl rejection efficiency and stream chemistry

   Key KPIs  : NaCl Stream K (%), NaCl Stream Mg (%),
               NaCl Removal Efficiency (%), Avg NaCl Rejection (7D)

8. FCO DRY SOPM ANALYTICS DATASET
   File     : fco_analytics_dataset.csv
   Audience : FCO process operators, QC managers, compliance officers
   Purpose  : Final product compliance, chain yields, and FCO KPIs

   Key KPIs  : Final K2O (%), Final NaCl (%), Final MgO (%),
               FCO Compliance Status, Chain Yield ML→FCO (%),
               Rolling Potassium Recovery (%)

9. GRANULES ANALYTICS DATASET
   File     : granules_analytics_dataset.csv
   Audience : Granulation process operators and quality engineers
   Purpose  : Physical quality, bulk density, granule moisture

   Key KPIs  : Bulk Density (g/cc), Granule Moisture (%),
               Granule Quality Flag, Physical Stability Index,
               Final K2O (%), Final MgO (%)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SUPPORT FILES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  initial_dataset_profile.xlsx     — Full column-level profile of source data
  column_priority_mapping.xlsx     — Tier classification and priority for all 225 columns
  refined_dataset_summary.xlsx     — Row/column counts and metadata for all outputs
  analytics_refinement_log.txt     — Detailed processing log
  human_readable_dataset_guide.txt — This document

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
COLUMN TIER SYSTEM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  TIER 1 — CRITICAL (Core Business Features)
    Always visible. Human-readable industrial KPIs.
    Examples: Final K2O (%), Rolling K Recovery (%), FCO Compliance Status

  TIER 2 — IMPORTANT (Process Analytics Features)
    For EDA, process monitoring, and root-cause analysis.
    Examples: Process Drift Score, Impurity Variability Index, Avg ML SG (7D)

  TIER 3 — ADVANCED (ML Feature Engineering)
    For future ML model training only. Not for business dashboards.
    Examples: CV Mix Salt K (1D), Rolling K Recovery (Raw), Influence Weight 1

  TIER 4 — DEBUG (Engineering / Internal)
    Internal diagnostics. Never expose in business-facing datasets.
    Examples: row_uid, dominant_upstream_row_uid_3, recomputed_fiscal_year

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
IMPORTANT NOTES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  • The SOURCE dataset (temporal_process_dataset.csv) is NEVER modified.
  • All refined datasets are READ-ONLY views built on top of the source.
  • Sparse columns (>90% null) are excluded from analyst-facing datasets
    but retained in the ML feature dataset where appropriate.
  • Granules dataset contains fewer rows because granulation is a later-stage
    process with lower sampling frequency.
  • NaCl Stream has the highest row count as it is monitored continuously.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
END OF GUIDE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write(readme.lstrip())

    logger.info(f"Human-readable guide saved → {README_FILE.name}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP M — EXPORT READABLE DATASETS (with renamed columns)
# ─────────────────────────────────────────────────────────────────────────────
def export_refined_datasets(readable_datasets: dict):
    """
    Save readable (renamed) versions of each dataset as _readable.csv
    so analysts can open a fully labelled version alongside the raw CSVs.
    """
    logger.info("=" * 70)
    logger.info("STEP M — Exporting Human-Readable Named Datasets")
    logger.info("=" * 70)

    export_map = {
        "executive":   ("executive_summary_dataset_readable.csv",   "Executive Summary"),
        "process":     ("process_analytics_dataset_readable.csv",    "Process Analytics"),
        "ml":          ("ml_feature_dataset_readable.csv",           "ML Features"),
        "rootcause":   ("rootcause_analysis_dataset_readable.csv",   "Root-Cause"),
    }
    for stage in STAGE_COLUMNS:
        key = stage.lower().replace(" ", "_")
        fname_base = STAGE_COLUMNS[stage]["filename"].replace(".csv", "_readable.csv")
        export_map[key] = (fname_base, stage)

    for key, (fname, label) in export_map.items():
        if key in readable_datasets:
            d = readable_datasets[key]
            out_path = OUTPUT_DIR / fname
            d.to_csv(out_path, index=False)
            logger.info(f"  {label:<25} → {fname}  [{len(d):,} rows × {len(d.columns)} cols]")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────
def main():
    start_time = datetime.datetime.now()
    logger.info("=" * 70)
    logger.info("  ANALYTICS DATASET REFINER — START")
    logger.info(f"  {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # A — Load & Profile
    source_df = load_and_profile_dataset()

    # B — Classify feature tiers
    tier_map = classify_feature_tiers(source_df)

    # J — Detect sparse columns
    sparse_flags = detect_sparse_columns(source_df)

    # C — Process-stage datasets
    stage_dfs = separate_process_stage_datasets(source_df, sparse_flags)

    # D — Executive dataset
    exec_df = build_executive_dataset(source_df)

    # E — Process analytics dataset
    proc_df = build_process_analytics_dataset(source_df, sparse_flags)

    # F — ML feature dataset
    ml_df = build_ml_feature_dataset(source_df, sparse_flags)

    # G — Root-cause dataset
    rca_df = build_rootcause_dataset(source_df)

    # H — Apply readable names to all datasets
    all_datasets_raw = {
        "executive":        exec_df,
        "process":          proc_df,
        "ml":               ml_df,
        "rootcause":        rca_df,
    }
    for stage, sdf in stage_dfs.items():
        key = stage.lower().replace(" ", "_")
        all_datasets_raw[key] = sdf

    readable_datasets = transform_column_readability(all_datasets_raw)

    # I — Column priority mapping
    export_column_priority_mapping(source_df, tier_map, sparse_flags)

    # K — Dataset summary
    generate_dataset_summary(source_df, stage_dfs, exec_df, proc_df, ml_df, rca_df)

    # L — Human-readable README
    generate_dataset_documentation(stage_dfs)

    # M — Export readable CSV versions
    export_refined_datasets(readable_datasets)

    # ── Final log summary ───────────────────────────────────────────────────
    elapsed = (datetime.datetime.now() - start_time).total_seconds()

    output_files = list(OUTPUT_DIR.glob("*.csv")) + list(OUTPUT_DIR.glob("*.xlsx")) + list(OUTPUT_DIR.glob("*.txt"))

    logger.info("=" * 70)
    logger.info("  REFINEMENT COMPLETE")
    logger.info(f"  Elapsed time  : {elapsed:.1f} seconds")
    logger.info(f"  Output files  : {len(output_files)}")
    logger.info(f"  Output dir    : {OUTPUT_DIR}")
    logger.info("  Files generated:")
    for f in sorted(output_files):
        size_kb = f.stat().st_size / 1024
        logger.info(f"    ✓ {f.name:<55} ({size_kb:>7.1f} KB)")
    logger.info("=" * 70)

    print(f"\n{'='*60}")
    print(f"  Analytics Refinement Complete")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  Total files generated: {len(output_files)}")
    print(f"  Elapsed: {elapsed:.1f}s")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
