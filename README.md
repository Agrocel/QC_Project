# QC_Project — Salt QC Intelligence Platform

A deterministic, rule-based ETL pipeline + Streamlit dashboard for quality-control
analytics over salt-plant laboratory data. The pipeline ingests messy multi-sheet
Excel/ODS workbooks, classifies and standardises them by process stage, cleans and
validates the data, then powers a predictive early-warning dashboard.

---

## Repository structure

```
.
├── data/
│   └── raw/                        # Raw input workbooks + rainfall CSV (source of truth)
│       ├── LAB ANALYSIS DATA  2025-2026.xlsx
│       ├── LAB ANALYSIS DATA 2023-24.xlsx
│       ├── LAB ANALYSIS DATA 2022-23.xlsx
│       ├── Lab Analysis Data 2021-2022.ods
│       ├── Lab Analysis Data 2019-20.ods
│       ├── DH RAINFALL_.xls
│       ├── rainfall_parthiv.csv
│       └── TQM MIX SALT ANALYSIS AGENTIC WORKFLOW.docx
│
├── QC_Project/                     # All application code
│   ├── main.py                     # ETL pipeline orchestrator (Phases 1–10)
│   ├── extraction.py               # Geometry + table extraction
│   ├── classification.py           # Process classification
│   ├── schema_mapper.py            # Canonical schema standardisation
│   ├── consolidation.py            # Sheet-by-sheet consolidation
│   ├── cleaning.py                 # Cleaning + date normalisation
│   ├── validation.py               # Phase 9 validation
│   ├── exporter.py                 # Excel export
│   ├── finalize.py                 # Per-workbook finalisation CLI
│   ├── postprocess.py              # Post-processing utilities
│   │
│   ├── inference_system/           # Live inference engines
│   │   ├── data_loader.py
│   │   ├── feature_engineering.py
│   │   ├── prediction_engine.py
│   │   ├── early_warning_engine.py
│   │   ├── risk_engine.py
│   │   ├── rootcause_engine.py
│   │   ├── recommendation_engine.py
│   │   └── reporting_engine.py
│   ├── live_inference_pipeline.py  # End-to-end inference driver
│   │
│   ├── analytics_master_dataset.py # Build master analytics dataset
│   ├── analytics_dataset_refiner.py
│   ├── advanced_process_eda.py
│   ├── temporal_process_attribution.py
│   ├── process_linker.py
│   ├── predictive_process_intelligence.py
│   ├── rainfall_impact_analysis.py
│   ├── rainfall_impact_executive.py
│   ├── fco_classifier_optimized.py
│   ├── train_early_warning.py
│   ├── retrain_fco_safe.py
│   │
│   ├── dashboard/                  # Streamlit dashboard
│   │   ├── 🏭_Plant_Health_Overview.py
│   │   ├── pages/                  # Multi-page dashboard
│   │   ├── utils/                  # Shared dashboard utilities
│   │   ├── assets/                 # CSS / static assets
│   │   ├── tools/                  # Maintenance scripts
│   │   ├── docs/
│   │   ├── requirements.txt        # Dashboard-only dependencies
│   │   └── run_dashboard.bat
│   │
│   ├── reports/                    # Architecture / inventory markdown reports
│   └── archive_unused/             # Legacy / obsolete code kept for reference
│
├── requirements.txt                # Top-level consolidated dependencies
├── .gitignore
└── README.md
```

> Generated outputs (`QC_Project/output/`), virtual envs (`.venv/`), and
> `__pycache__/` directories are git-ignored.

---

## Quick start

### 1. Set up the environment

```bash
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the ETL pipeline

```bash
cd QC_Project
python main.py
```

This runs the full 10-phase pipeline:

| Phase | Stage                                  |
| ----- | -------------------------------------- |
| 1–3   | Geometry extraction + table detection  |
| 4     | Process classification                 |
| 5     | Schema standardisation                 |
| 6     | Process-wise consolidation             |
| 7–8   | Cleaning + date normalisation          |
| 9     | Validation                             |
| 10    | Export to `output/final_cleaned_qc_data.xlsx` |

### 3. Run the live inference pipeline

```bash
cd QC_Project
python live_inference_pipeline.py
```

### 4. Launch the dashboard

```bash
cd QC_Project/dashboard
pip install -r requirements.txt
streamlit run 🏭_Plant_Health_Overview.py
```

---

## Data conventions

- All raw input workbooks live under `data/raw/`.
- The pipeline writes intermediate + final artefacts under `QC_Project/output/`
  (gitignored).
- The dashboard reads from `QC_Project/output/inference/` and
  `QC_Project/output/analytics/`.

---

## Documentation

See `QC_Project/reports/` for in-repo architecture documentation:

- `project_inventory.md` — full file inventory
- `dependency_map.md` — module dependency graph
- `archive_report.md` — what was archived and why
- `safe_to_delete.md` — known disposable artefacts
- `unused_python_files.md` — dead-code report

---

## License

Private project. All rights reserved.
