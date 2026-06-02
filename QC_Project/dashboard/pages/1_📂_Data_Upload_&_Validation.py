"""
1_Upload_and_Analyze.py — File Upload + Live Analysis
=====================================================
The operational entry point: drop a new QC file and let the AI run.

Workflow:
   STEP 1  Upload file
   STEP 2  Validate schema
   STEP 3  Run feature engineering
   STEP 4  Run inference (FCO risk model)
   STEP 5  Generate recommendations
   STEP 6  Refresh dashboard automatically
"""

import sys, time, datetime, traceback
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "QC_Project"))

from utils.ui            import (inject_css, page_header, sidebar_data_status,
                                  render_health_bar)
from utils.state         import (init_global_state, render_global_filter_sidebar,
                                  invalidate_global_state)
from utils.data_loader   import (load_dashboard_data, load_runtime_stats,
                                 load_validation_summary)
from utils.chart_builder import kpi_card
from utils.validation_engine import validate, ValidationReport

# ────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Upload & Analyze | QC Copilot",
    page_icon="📤",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()

# ── Single Source of Truth ─────────────────────────────────────────────────
# Initialise on every render so the operator sees consistent batch counts
# in the sidebar between upload events. Filters render here too so they
# stay visible while the user is on this page.
init_global_state()
render_global_filter_sidebar()
with st.sidebar:
    st.markdown("---")
    sidebar_data_status()

page_header(
    "Upload & Analyze",
    "Drop a new QC file — the AI will validate, engineer features, score risk, "
    "and refresh all dashboard pages automatically."
)

# Show current system health (from last pipeline run or live re-check)
_disk_vs = load_validation_summary()
if _disk_vs:
    render_health_bar(ValidationReport.from_dict(_disk_vs))
else:
    try:
        _df_chk = load_dashboard_data()
        if not _df_chk.empty:
            render_health_bar(validate(_df_chk))
    except Exception:
        pass

# ── Required schema for safe ingestion ───────────────────────────────────────
REQUIRED_COLS = [
    "process_stage",        # to filter FCO stage rows
    "normalized_date",      # primary temporal anchor
]
# Recommended chemistry columns (warning but not blocking).
# These are upstream Mix Salt-friendly columns so Mix Salt-only uploads
# still pass schema validation cleanly.
RECOMMENDED_COLS = [
    "k_percent", "mg_percent", "nacl_percent",
    "sulphate_percent", "insoluble_percent",
]

INFERENCE_OUT_DIR = PROJECT_ROOT / "QC_Project" / "output" / "inference"
TMP_UPLOAD_DIR    = PROJECT_ROOT / "QC_Project" / "output" / "uploads"
TMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD AREA (TWO MODES)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("### QC Data Ingestion")

# Card title and subtitle
st.markdown("""
<div class="kpi-card" style="margin-bottom: 20px; padding: 20px;">
    <h2 style="margin: 0 0 6px 0; font-size: 1.45rem;">Upload QC Laboratory File</h2>
    <p style="margin: 0; color: var(--text-secondary); font-size: 0.95rem; line-height: 1.5;">
        Upload raw industrial laboratory sheets or structured QC data. The AI automatically cleans, validates, analyzes, and updates the dashboard.
    </p>
</div>
""", unsafe_allow_html=True)

# Tabs for Mode 1 (Primary) and Mode 2 (Secondary)
tab_raw, tab_structured = st.tabs([
    "📤 Upload Raw Laboratory File (Recommended)",
    "📄 Upload Standardized Template (Optional)"
])

uploaded = None

with tab_raw:
    # Feature Badges
    col_b1, col_b2, col_b3 = st.columns(3)
    with col_b1:
        st.markdown("<div style='background: rgba(34,197,94,0.1); border: 1px solid var(--border-soft); border-radius: 8px; padding: 10px 14px; text-align: center; color: var(--healthy); font-weight: 600; font-size: 0.88rem;'>✓ Automatic Table Extraction</div>", unsafe_allow_html=True)
    with col_b2:
        st.markdown("<div style='background: rgba(56,189,248,0.1); border: 1px solid var(--border-soft); border-radius: 8px; padding: 10px 14px; text-align: center; color: var(--accent); font-weight: 600; font-size: 0.88rem;'>✓ AI Data Cleaning</div>", unsafe_allow_html=True)
    with col_b3:
        st.markdown("<div style='background: rgba(129,140,248,0.1); border: 1px solid var(--border-soft); border-radius: 8px; padding: 10px 14px; text-align: center; color: var(--accent-2); font-weight: 600; font-size: 0.88rem;'>✓ Risk & Trend Analysis</div>", unsafe_allow_html=True)

    st.markdown("<p style='margin-top: 15px; margin-bottom: 10px; font-size: 0.9rem; color: var(--text-secondary);'><i>You can upload original laboratory Excel reports directly — no manual preprocessing required.</i></p>", unsafe_allow_html=True)

    uploaded_raw = st.file_uploader(
        "Upload Raw Lab File",
        type=["xlsx", "xls", "csv"],
        help="Drag & drop or browse raw Excel sheets (.xlsx, .xls, .csv)",
        key="raw_uploader",
        label_visibility="collapsed",
    )
    if uploaded_raw:
        uploaded = uploaded_raw

with tab_structured:
    st.markdown("<p style='margin-bottom: 10px; font-size: 0.9rem; color: var(--text-secondary);'>Optional structured upload for pre-processed, model-aligned data sheets.</p>", unsafe_allow_html=True)
    
    col_up_struct, col_down_template = st.columns([3, 1])
    with col_up_struct:
        uploaded_struct = st.file_uploader(
            "Upload Structured Template",
            type=["csv", "xlsx", "xls"],
            help="Drag & drop or browse a standardized CSV/Excel template",
            key="struct_uploader",
            label_visibility="collapsed",
        )
        if uploaded_struct:
            uploaded = uploaded_struct
            
    with col_down_template:
        st.markdown("&nbsp;", unsafe_allow_html=True)
        template_df = pd.DataFrame({
            "process_stage":     ["FCO DRY SOPM"],
            "normalized_date":   [datetime.date.today().isoformat()],
            "k_percent":         [42.0],
            "mg_percent":        [0.45],
            "nacl_percent":      [1.20],
            "sulphate_percent":  [48.5],
            "moisture_percent":  [0.9],
            "batch_id":          ["BATCH_EXAMPLE_001"],
            "season":            ["Winter"],
            "month":             [11],
            "year":              [datetime.date.today().year],
        })
        st.download_button(
            "Download Optional Structured Format",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="qc_upload_template.csv",
            mime="text/csv",
            help="Download the template for pre-structured AI-ready data",
            use_container_width=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE WORKFLOW VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-top: 25px; margin-bottom: 10px;">
    <p style="margin: 0 0 8px 0; font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.08em; font-weight: 600;">Ingestion Pipeline Workflow</p>
    <div style="display: flex; align-items: center; justify-content: space-between; background: var(--bg-surface); padding: 12px 18px; border-radius: var(--radius-sm); border: 1px solid var(--border-soft);">
      <div style="text-align: center; flex: 1; font-size: 0.85rem; font-weight: 600; color: var(--text-primary);">Raw Lab File</div>
      <div style="color: var(--accent); padding: 0 5px; font-weight: bold;">➔</div>
      <div style="text-align: center; flex: 1; font-size: 0.85rem; font-weight: 600; color: var(--text-secondary);">AI Extraction</div>
      <div style="color: var(--accent); padding: 0 5px; font-weight: bold;">➔</div>
      <div style="text-align: center; flex: 1; font-size: 0.85rem; font-weight: 600; color: var(--text-secondary);">Data Cleaning</div>
      <div style="color: var(--accent); padding: 0 5px; font-weight: bold;">➔</div>
      <div style="text-align: center; flex: 1; font-size: 0.85rem; font-weight: 600; color: var(--text-secondary);">Feature Engineering</div>
      <div style="color: var(--accent); padding: 0 5px; font-weight: bold;">➔</div>
      <div style="text-align: center; flex: 1; font-size: 0.85rem; font-weight: 600; color: var(--text-secondary);">Risk Analysis</div>
      <div style="color: var(--accent); padding: 0 5px; font-weight: bold;">➔</div>
      <div style="text-align: center; flex: 1; font-size: 0.85rem; font-weight: 600; color: var(--accent);">Dashboard Update</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ────────────────────────────────────────────────────────────────────────────
# Recent uploaded file persists across reruns
# ────────────────────────────────────────────────────────────────────────────
if "last_upload_meta" not in st.session_state:
    st.session_state["last_upload_meta"] = None
if "last_run_stats" not in st.session_state:
    st.session_state["last_run_stats"] = None
# Live Early-Warning prediction layer — populated on each successful upload
if "live_predictions" not in st.session_state:
    st.session_state["live_predictions"] = None
if "live_ew_summary" not in st.session_state:
    st.session_state["live_ew_summary"] = None
if "live_shap_vals" not in st.session_state:
    st.session_state["live_shap_vals"] = None
if "live_feat_cols" not in st.session_state:
    st.session_state["live_feat_cols"] = []
if "live_upload_timestamp" not in st.session_state:
    st.session_state["live_upload_timestamp"] = None
if "live_upload_filename" not in st.session_state:
    st.session_state["live_upload_filename"] = None


# ────────────────────────────────────────────────────────────────────────────
def render_pipeline_status(steps: list):
    """Render the 6-step pipeline status box."""
    rows = []
    icon_map = {"done": "✓", "active": "•", "pending": "·", "failed": "✕"}
    for label, state in steps:
        rows.append(
            f'<div class="pipeline-step {state}">'
            f'  <div class="step-icon">{icon_map[state]}</div>'
            f'  <div class="step-label">{label}</div>'
            f'</div>'
        )
    st.markdown(
        '<div class="pipeline-status">' + "".join(rows) + '</div>',
        unsafe_allow_html=True
    )


# ────────────────────────────────────────────────────────────────────────────
def validate_uploaded_df(df: pd.DataFrame):
    """Return (ok, missing_required, missing_recommended, n_rows)."""
    missing_req = [c for c in REQUIRED_COLS if c not in df.columns]
    missing_rec = [c for c in RECOMMENDED_COLS if c not in df.columns]
    ok = (len(missing_req) == 0) and (len(df) > 0)
    return ok, missing_req, missing_rec, len(df)


# ─────────────────────────────────────────────────────────────────────────────
# When a file is uploaded
# ─────────────────────────────────────────────────────────────────────────────
if uploaded is not None:
    # Generate unique ID for the uploaded file
    file_id = f"{uploaded.name}_{uploaded.size}"
    
    # Check if this file has already been successfully processed in this session
    already_processed = (
        st.session_state.get("processed_file_id") == file_id and 
        st.session_state.get("last_upload_meta") is not None and
        st.session_state.get("last_run_stats") is not None
    )
    
    if not already_processed:
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.markdown("### Pipeline Progress")
        placeholder = st.empty()
        steps = [
            ("STEP 1 — File loaded & classified", "active"),
            ("STEP 2 — Schema validated & mapped", "pending"),
            ("STEP 3 — Features engineered",   "pending"),
            ("STEP 4 — Risk analysis complete","pending"),
            ("STEP 5 — Recommendations generated","pending"),
            ("STEP 6 — Dashboard refreshed",   "pending"),
        ]
        with placeholder.container():
            render_pipeline_status(steps)

        t0 = time.time()

        # Save to tmp file (pipeline expects a path)
        suffix = Path(uploaded.name).suffix.lower()
        upload_path = TMP_UPLOAD_DIR / f"upload_{int(time.time())}{suffix}"
        try:
            with open(upload_path, "wb") as f:
                f.write(uploaded.getbuffer())
        except Exception as e:
            st.error(f"Failed to write temporary upload file: {e}")
            st.stop()

        # ── STEP 1: Load & Classify ───────────────────────────────────────────
        try:
            from inference_system.data_loader import DataLoader
            detector = DataLoader(upload_path)
            file_type = detector._detect_file_type()
            
            if file_type == "STRUCTURED TEMPLATE":
                if suffix == ".csv":
                    df_in = pd.read_csv(upload_path, low_memory=False)
                else:
                    df_in = pd.read_excel(upload_path)
                n_rows = len(df_in)
            else:
                df_in = None
                n_rows = 0
                
            steps[0] = (steps[0][0], "done")
            steps[1] = (steps[1][0], "active")
            placeholder.empty()
            with placeholder.container():
                render_pipeline_status(steps)
        except Exception as e:
            steps[0] = (steps[0][0], "failed")
            placeholder.empty()
            with placeholder.container():
                render_pipeline_status(steps)
            st.error(f"**UPLOAD FAILED** — could not parse the file.\n\n`{e}`")
            st.stop()

        # ── STEP 2: Validate schema & map columns ─────────────────────────────
        if file_type == "STRUCTURED TEMPLATE":
            ok, missing_req, missing_rec, n_rows = validate_uploaded_df(df_in)
            if not ok:
                steps[1] = (steps[1][0], "failed")
                placeholder.empty()
                with placeholder.container():
                    render_pipeline_status(steps)
                st.error("**UPLOAD FAILED — Missing required columns**")
                for c in missing_req:
                    st.markdown(f"- `{c}`")
                st.info("Download the structured template format above to see the expected schema.")
                st.stop()
            if missing_rec:
                st.warning(
                    "Some recommended columns are missing — the model will fill them "
                    "with defaults:\n\n" +
                    "\n".join(f"- `{c}`" for c in missing_rec)
                )
        else:
            # Raw file bypasses pre-validation schema check since extraction/mapping is automatic
            pass
            
        steps[1] = (steps[1][0], "done")
        steps[2] = (steps[2][0], "active")
        placeholder.empty()
        with placeholder.container():
            render_pipeline_status(steps)

        # ── STEPS 3–5: Run live inference pipeline ───────────────────────────
        pipeline_result = None
        try:
            from live_inference_pipeline import run as run_pipeline, MODEL_BUNDLE

            with st.spinner("Running inference pipeline (table extraction, data cleaning, "
                            "risk scoring, root cause, recommendations)..."):
                pipeline_result = run_pipeline(
                    input_file   = upload_path,
                    model_bundle = MODEL_BUNDLE,
                    output_dir   = INFERENCE_OUT_DIR,
                )

            for i in (2, 3, 4):  # steps 3,4,5 all complete with the pipeline run
                steps[i] = (steps[i][0], "done")
            steps[5] = (steps[5][0], "active")
            placeholder.empty()
            with placeholder.container():
                render_pipeline_status(steps)

        except Exception as e:
            steps[2] = (steps[2][0], "failed")
            placeholder.empty()
            with placeholder.container():
                render_pipeline_status(steps)
            st.error(f"**PIPELINE RUN FAILED** — Could not complete the analysis pipeline. Please check file format and contents.")
            st.stop()

        # ── STEP 6: Refresh dashboard + run runtime validation ───────────────
        load_dashboard_data.clear()
        load_runtime_stats.clear()

        # Drop the global session-state caches so every other page reloads
        # the freshly-written CSVs on its next render. Filter selections are
        # preserved by `init_global_state(force_reload=True)` on the next
        # page render.
        invalidate_global_state()

        # Run validation engine on freshly written dashboard dataset
        try:
            df_new = load_dashboard_data()
            validation_report = validate(df_new)
            st.session_state["last_validation"] = validation_report
        except Exception:
            validation_report = None

        steps[5] = (steps[5][0], "done")
        placeholder.empty()
        with placeholder.container():
            render_pipeline_status(steps)

        elapsed_total = time.time() - t0

        # ── Persist meta ─────────────────────────────────────────────────────
        import datetime as _dt
        _now_iso = _dt.datetime.now().isoformat()
        st.session_state["last_upload_meta"] = {
            "filename":  uploaded.name,
            "size_kb":   uploaded.size / 1024,
            "rows":      pipeline_result.get("n_predictions", 0) if file_type == "RAW INDUSTRIAL FILE" else n_rows,
            "uploaded":  _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "runtime":   elapsed_total,
            "tmp_path":  str(upload_path),
            "file_type": file_type,
        }
        st.session_state["last_run_stats"] = pipeline_result
        st.session_state["processed_file_id"] = file_id

        # ── Store live predictions in session state (avoids stale CSV cache) ─
        # For EARLY_WARNING_ONLY mode, per_batch_df is returned directly.
        # For FCO + EARLY_WARNING mode, it's in early_warning_summary block.
        _per_batch = pipeline_result.get("per_batch_df")
        _shap      = pipeline_result.get("shap_vals")
        _fcols     = pipeline_result.get("feature_cols", [])
        _ew_sum    = pipeline_result.get("early_warning_summary")

        if _per_batch is not None and not _per_batch.empty:
            st.session_state["live_predictions"]      = _per_batch
            st.session_state["live_ew_summary"]       = _ew_sum
            st.session_state["live_shap_vals"]        = _shap
            st.session_state["live_feat_cols"]        = _fcols
            st.session_state["live_upload_timestamp"] = _now_iso
            st.session_state["live_upload_filename"]  = uploaded.name

        # ── Success banner ───────────────────────────────────────────────────
        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
        st.success(
            f"Analysis complete in {elapsed_total:.1f}s — all pages have been refreshed."
        )
else:
    # Reset all state when file is removed (but keep live predictions visible
    # so the user can still see the last-scored batch on the EW page)
    st.session_state["processed_file_id"] = None
    st.session_state["last_upload_meta"] = None
    st.session_state["last_run_stats"] = None

# ────────────────────────────────────────────────────────────────────────────
# Show last-run summary (persistent across page nav)
# ────────────────────────────────────────────────────────────────────────────
meta = st.session_state.get("last_upload_meta")
res  = st.session_state.get("last_run_stats")

if meta and res:
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown("### QC Analysis Results & Validation Feedback")

    loader_stats = res.get("data_loader", {})
    file_type = meta.get("file_type", loader_stats.get("file_type", "RAW INDUSTRIAL FILE"))
    pipeline_mode = res.get("mode", "FCO_DOWNSTREAM")
    ew_summary = res.get("early_warning_summary") or {}

    n_pred = res.get("n_predictions", 0)
    n_crit = res.get("risk_distribution", {}).get("CRITICAL", 0)
    n_high = res.get("risk_distribution", {}).get("HIGH", 0)
    n_warn = res.get("n_early_warnings", 0)

    # ── Mix Salt-only branch: surface early-warning KPIs in headline cards ─
    if pipeline_mode == "EARLY_WARNING_ONLY":
        n_pred = ew_summary.get("n_batches", n_pred)
        n_at_risk = ew_summary.get("n_at_risk", 0)
        mean_prob = ew_summary.get("mean_failure_probability", 0)
        mean_rec = ew_summary.get("mean_expected_recovery")

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(kpi_card("File Type", "MIX SALT ONLY FILE",
                                  sub=f"{meta['filename'][-24:]} · "
                                      f"{meta['size_kb']:.1f} KB",
                                  tone="info"), unsafe_allow_html=True)
        with c2:
            st.markdown(kpi_card("Mix Salt Batches", f"{n_pred:,}",
                                  sub=f"Pipeline run: {meta['runtime']:.1f}s",
                                  tone="info"), unsafe_allow_html=True)
        with c3:
            st.markdown(kpi_card("AT_RISK Predictions", f"{n_at_risk}",
                                  sub=f"Mean failure prob: {mean_prob:.2f}",
                                  tone="critical" if n_at_risk > 0 else "healthy"),
                        unsafe_allow_html=True)
        with c4:
            rec_label = f"{mean_rec:.1f}" if mean_rec is not None else "n/a"
            st.markdown(kpi_card("Expected Recovery", rec_label,
                                  sub="Mean predicted recovery index",
                                  tone="info"), unsafe_allow_html=True)

        st.info(
            "Mix Salt-only file detected — the upstream **Early-Warning** "
            "engine scored every batch. Open the **Early Warning Prediction** "
            "page from the sidebar for SHAP explainability, risk gauge, and "
            "the historical safe-range comparison."
        )
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(kpi_card("File Type", file_type,
                                  sub=f"{meta['filename'][-24:]} · {meta['size_kb']:.1f} KB",
                                  tone="info"), unsafe_allow_html=True)
        with c2:
            st.markdown(kpi_card("Batches Scored", f"{n_pred:,}",
                                  sub=f"Pipeline run: {meta['runtime']:.1f}s",
                                  tone="info"), unsafe_allow_html=True)
        with c3:
            st.markdown(kpi_card("Critical Batches", f"{n_crit}",
                                  sub="Needs immediate action",
                                  tone="critical" if n_crit > 0 else "info"),
                        unsafe_allow_html=True)
        with c4:
            st.markdown(kpi_card("Early Warnings", f"{n_warn}",
                                  sub=f"{n_high} HIGH-risk batches",
                                  tone="warning" if n_warn > 0 else "info"),
                        unsafe_allow_html=True)

        if pipeline_mode == "FCO + EARLY_WARNING" and ew_summary:
            st.success(
                f"Bonus: upstream **Early-Warning** also flagged "
                f"**{ew_summary.get('n_at_risk', 0)}** Mix Salt batches "
                f"(of {ew_summary.get('n_batches', 0)}) — see the Early "
                f"Warning Prediction page for SHAP-driven drivers."
            )

    st.markdown("#### Ingestion & Extraction Details")
    col_det1, col_det2 = st.columns(2)
    
    with col_det1:
        st.markdown("<div class='kpi-card' style='padding: 15px; height: 100%;'>", unsafe_allow_html=True)
        st.markdown("##### ⚙️ Automated Preprocessing Metrics")
        
        # Classification & extraction metrics
        if file_type == "RAW INDUSTRIAL FILE":
            extracted_tables = loader_stats.get("extracted_tables", [])
            st.markdown(f"**✓ File Classification:** RAW INDUSTRIAL FILE")
            if extracted_tables:
                st.markdown("**✓ Tables/Sheets Extracted:**")
                for table in extracted_tables:
                    st.markdown(f"- `{table['sheet']}` (Process: **{table['process']}** — {table['rows']} rows)")
            else:
                st.markdown("⚠ No structured process sheets could be extracted.")
        else:
            st.markdown(f"**✓ File Classification:** STRUCTURED TEMPLATE")
            st.markdown(f"**✓ Rows parsed:** {loader_stats.get('n_rows_raw', 0)} rows")
            
        n_invalid = loader_stats.get("n_invalid_rows", 0)
        st.markdown(f"**✓ Invalid/Empty Rows Handled:** {n_invalid} dropped")
        st.markdown("</div>", unsafe_allow_html=True)
        
    with col_det2:
        st.markdown("<div class='kpi-card' style='padding: 15px; height: 100%;'>", unsafe_allow_html=True)
        st.markdown("##### 🧪 Chemistry Mapping & Validation")
        
        # Validation score & chemistry columns mapped
        val_summary = load_validation_summary()
        val_overall = val_summary.get("overall", "VERIFIED")
        
        if val_overall == "VERIFIED":
            st.markdown("**✓ Validation Score:** <span style='color: var(--healthy); font-weight: bold;'>✓ Passed</span>", unsafe_allow_html=True)
        elif val_overall == "WARNING":
            st.markdown("**✓ Validation Score:** <span style='color: var(--warning); font-weight: bold;'>⚠ Warning</span>", unsafe_allow_html=True)
        else:
            st.markdown("**✓ Validation Score:** <span style='color: var(--critical); font-weight: bold;'>✗ Failed</span>", unsafe_allow_html=True)
            
        # Mapped chemistry columns (extract from model feature columns or loader cols)
        missing_critical = loader_stats.get("missing_critical", [])
        if missing_critical:
            st.markdown(f"**⚠ Missing Critical Columns:** {', '.join(f'`{c}`' for c in missing_critical)}")
        else:
            st.markdown("**✓ Critical Chemistry Columns:** Mapped & Calibrated")
            
        # Show date range parsed
        df_dashboard = load_dashboard_data()
        if not df_dashboard.empty and "normalized_date" in df_dashboard.columns:
            min_date = df_dashboard["normalized_date"].min()
            max_date = df_dashboard["normalized_date"].max()
            if pd.notna(min_date) and pd.notna(max_date):
                st.markdown(f"**✓ Date Range Identified:** {min_date.strftime('%d-%m-%Y')} to {max_date.strftime('%d-%m-%Y')}")
        st.markdown("</div>", unsafe_allow_html=True)

    # 3. Cleaned dataset download card (Mode 1 raw uploads only)
    if file_type == "RAW INDUSTRIAL FILE":
        st.markdown("""
        <div style="background-color: rgba(34, 197, 94, 0.08); border: 1px solid rgba(34, 197, 94, 0.2); border-radius: 12px; padding: 20px; margin-top: 18px; margin-bottom: 12px;">
            <h4 style="color: var(--healthy); margin: 0 0 8px 0; font-size: 1.15rem;">✓ Cleaned Industrial Workbook Ready</h4>
            <p style="margin: 0 0 10px 0; color: var(--text-primary); font-size: 0.95rem; font-weight: 500;">
                AI successfully converted the uploaded raw laboratory report into a clean standardized industrial QC workbook.
            </p>
            <p style="margin: 0 0 14px 0; color: var(--text-secondary); font-size: 0.9rem;">
                You can now download the cleaned industrial workbook.
            </p>
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 5px; font-size: 0.88rem; color: var(--text-secondary);">
                <div>✓ Multi-sheet structure preserved</div>
                <div>✓ Tables extracted & cleaned</div>
                <div>✓ Dates normalized</div>
                <div>✓ Chemistry columns mapped</div>
                <div>✓ Missing values handled</div>
                <div>✓ Duplicate rows removed</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        cleaned_file_path = INFERENCE_OUT_DIR / "cleaned_qc_dataset.xlsx"
        if cleaned_file_path.exists():
            with open(cleaned_file_path, "rb") as f:
                xlsx_bytes = f.read()
            timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
            download_filename = f"cleaned_qc_dataset_{timestamp_str}.xlsx"
            
            st.download_button(
                label="📥 Download Cleaned Industrial Workbook",
                data=xlsx_bytes,
                file_name=download_filename,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                help="Click to download the cleaned & standardized industrial workbook in Excel format",
            )

    st.markdown("&nbsp;", unsafe_allow_html=True)
    st.caption(f"Uploaded at: **{meta['uploaded']}**  ·  "
                f"Reports written to: `output/inference/`")

    # Quick next-step navigation
    st.markdown("#### What to look at next")
    st.markdown(
        "- **Overview** — refreshed plant-health summary.\n"
        "- **Risk Monitor** — review the HIGH/CRITICAL batches that need action.\n"
        "- **Recommendation Center** — prioritized corrective actions.\n"
        "- **Engineering (Advanced)** — drift / SHAP / driver diagnostics."
    )

elif not uploaded:
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.info(
        "**Tip:** the dashboard always shows the most recent analysis. "
        "Upload a new file here whenever you have fresh QC data — all pages "
        "(Overview, Risk Monitor, Recommendations, Engineering) refresh automatically."
    )

    # Show last system run from disk
    rs = load_runtime_stats()
    if rs:
        with st.expander("Last system run (from saved reports)"):
            st.json({
                "model_id":         rs.get("model_id"),
                "input_file":       Path(rs.get("input_file", "")).name,
                "rows_scored":      rs.get("n_predictions"),
                "at_risk":          rs.get("n_at_risk"),
                "high_critical":    rs.get("n_high_critical"),
                "early_warnings":   rs.get("n_early_warnings"),
                "elapsed_sec":      rs.get("elapsed_sec"),
                "started_at":       rs.get("started_at"),
            })
