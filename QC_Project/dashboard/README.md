# Agrocel Industrial AI QC Copilot

Self-validating, operator-first QC platform for Mahalaabh (FCO DRY SOPM) production.

## Principles

- **Minimal output, maximum trust** — no heavy Excel audit packs; the app validates itself at runtime.
- **If it cannot be verified, it is not shown** — KPIs, trends, and explanations are recomputed from source data before display.
- **Upload → Analyze → Explain → Recommend** — primary workflow starts on **Upload & Analyze**.

## Architecture

```
dashboard/
├── app.py                         ← Overview (4 KPIs + 1 trend + top risk cards)
├── pages/
│   ├── 1_Upload_and_Analyze.py    ← Primary entry: file upload + live pipeline
│   ├── 2_Risk_Monitor.py          ← HIGH/CRITICAL action cards
│   ├── 3_Recommendation_Center.py ← Validated chemistry playbooks
│   └── 4_Engineering_Advanced.py  ← Collapsed deep diagnostics (engineers)
├── utils/
│   ├── validation_engine.py       ← Runtime self-validation (6 checks)
│   ├── human_language.py          ← Plain-English drivers (no raw feature names)
│   ├── data_loader.py
│   ├── chart_builder.py
│   ├── risk_utils.py
│   └── ui.py                      ← Health bar, validated panels
└── assets/style.css
```

## Runtime validation (automatic)

On every page load and after every upload, the **ValidationEngine** checks:

| Check | What it does |
|-------|----------------|
| Date Integrity | `dayfirst=True` parsing, drops future/bad years, chronological sort |
| Prediction Consistency | Labels vs flags, probability bounds |
| Probability Calibration | Flags saturated >0.995 clusters |
| Root Cause Integrity | HIGH/CRITICAL must have real drivers |
| Trend Integrity | Enough points, sorted axis, safe to plot |
| Risk Score Integrity | Risk level monotone with probability |

Status appears in the **System Health** bar (VERIFIED / WARNING / FAILED). Failed panels are hidden, not shown with bad data.

## Inference outputs (minimal)

`live_inference_pipeline.py` writes only:

- `dashboard_inference_dataset.csv` — drives all pages
- `rootcause_summary.xlsx` — engineering driver detail
- `validation_summary.json` — last run self-check
- `executive_summary.txt` — one-page text overview

## Run

```powershell
cd "D:\manthan new\QC_Project\dashboard"
python -m streamlit run app.py
```

Or double-click `run_dashboard.bat`.

## Model

Leakage-safe calibrated CatBoost: `output/ml/fco_optimized/fco_classifier_v2.pkl`

- Retrain: `python retrain_fco_safe.py`
- Refresh data: `python live_inference_pipeline.py`
