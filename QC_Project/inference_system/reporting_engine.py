"""
reporting_engine.py
===================
MINIMAL output mode.

The system is now self-validating at runtime — operators do not need
to manually inspect Excel files to verify correctness. We write only
the artefacts the dashboard actually consumes:

    - dashboard_inference_dataset.csv   (PRIMARY — drives every page)
    - rootcause_summary.xlsx            (driver frequency + per-batch detail)
    - executive_summary.txt             (1-page plain-text overview)
    - validation_summary.json           (runtime self-validation result)

The previous heavy report stack (batch_risk_report.xlsx,
high_risk_batch_report.xlsx, process_stability_summary.xlsx,
recommendations_summary.txt) is no longer produced — that information
is rendered live in the dashboard with full validation.
"""

import logging
import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from openpyxl import Workbook
from openpyxl.styles import PatternFill, Font, Alignment, Border, Side
from openpyxl.utils.dataframe import dataframe_to_rows
from openpyxl.utils import get_column_letter

logger = logging.getLogger("inference.reporting_engine")


RISK_COLORS = {
    "LOW":      "C6EFCE",
    "MEDIUM":   "FFEB9C",
    "HIGH":     "FFC000",
    "CRITICAL": "FF6B6B",
}
PRIORITY_COLORS = {
    "INFO":            "E7F3FF",
    "WARNING":         "FFEB9C",
    "HIGH ALERT":      "FFC000",
    "CRITICAL ALERT":  "FF6B6B",
}


class ReportingEngine:
    """Write all batch / summary / dashboard outputs."""

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_written = []

    # ─────────────────────────────────────────────────────────────────────
    def write_all(self,
                  df_full: pd.DataFrame,
                  df_rootcause: Optional[pd.DataFrame] = None,
                  metadata: Optional[dict] = None) -> dict:
        """
        Generate every report in one call.

        Args:
            df_full      : DataFrame with predictions+risk+recommendations
                           (one row per inference batch)
            df_rootcause : DataFrame indexed by row index with root-cause info
            metadata     : run metadata (filename, etc.)
        Returns:
            dict of {report_name: path}
        """
        outputs = {}
        # Minimal artefact set — the dashboard is the source of truth.
        outputs["dashboard_dataset"]  = self._write_dashboard(df_full, df_rootcause)
        outputs["rootcause_summary"]  = self._write_rootcause_summary(df_full, df_rootcause)
        outputs["executive_summary"]  = self._write_executive_summary(df_full, metadata)

        # Self-validation: run the runtime ValidationEngine against the freshly
        # written dashboard dataset and persist a compact JSON for audit.
        try:
            outputs["validation_summary"] = self._write_validation_summary(
                outputs["dashboard_dataset"])
        except Exception as e:
            logger.warning(f"  Validation summary not written: {e}")

        logger.info(f"  Wrote {len(outputs)} essential outputs to {self.output_dir}")
        return outputs

    # ─────────────────────────────────────────────────────────────────────
    # NEW: runtime self-validation summary
    # ─────────────────────────────────────────────────────────────────────
    def _write_validation_summary(self, dashboard_csv: Path) -> Path:
        """Run the runtime ValidationEngine and dump a compact JSON."""
        import json, sys
        # Make dashboard package importable from any context
        dash_dir = Path(__file__).resolve().parents[1] / "dashboard"
        if str(dash_dir) not in sys.path:
            sys.path.insert(0, str(dash_dir))
        from utils.validation_engine import ValidationEngine  # type: ignore

        df = pd.read_csv(dashboard_csv)
        if "normalized_date" in df.columns:
            df["normalized_date"] = pd.to_datetime(df["normalized_date"],
                                                     errors="coerce")
        report = ValidationEngine().run_all(df)
        out = {
            "overall": report.overall(),
            "checks": {
                name: {
                    "status":  c.status,
                    "message": c.message,
                    "details": c.details,
                } for name, c in report.checks.items()
            },
        }
        path = self.output_dir / "validation_summary.json"
        path.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        self.outputs_written.append(path)
        logger.info(f"    + validation_summary.json  (overall={report.overall()})")
        return path

    # ─────────────────────────────────────────────────────────────────────
    # 1. Batch risk report — every batch with prediction + risk
    # ─────────────────────────────────────────────────────────────────────
    def _write_batch_risk_report(self, df: pd.DataFrame,
                                   df_rc: Optional[pd.DataFrame]) -> Path:
        path = self.output_dir / "batch_risk_report.xlsx"
        # batch_id / sample_id come first so operators can scan and trace
        # any HIGH-risk row back to the lab sheet immediately.
        cols = self._select_cols(df, [
            "batch_id", "sample_id",
            "normalized_date", "year", "season", "process_stage",
            "failure_probability", "fco_predicted_label",
            "COMPOSITE_RISK_SCORE", "PROCESS_RISK_LEVEL",
            "ANOMALY_SEVERITY_SCORE", "WARNING_PRIORITY", "EARLY_WARNING_FLAG",
            "RECOMMENDATIONS",
        ])
        out = df[cols].copy()
        if df_rc is not None and not df_rc.empty:
            out = out.join(df_rc[["top_driver_str"]], how="left")

        # Add the same operator-facing clarifying columns as the master CSV
        # so any spreadsheet exported from this report is unambiguous about
        # "ML predicts risk" vs. "chemistry has actually failed".
        if "PROCESS_RISK_LEVEL" in out.columns:
            out["Predictive Risk Warning"] = out["PROCESS_RISK_LEVEL"]
        if "process_stage" in out.columns and {
            "moisture_percent", "nacl_percent", "mg_percent"
        }.issubset(df.columns):
            # Pull chemistry from the source frame (those cols aren't in `cols`).
            chem = df[["moisture_percent", "nacl_percent", "mg_percent"]].reindex(out.index)
            is_fco = out["process_stage"].astype(str).str.upper().eq("FCO DRY SOPM")
            breached = (
                (pd.to_numeric(chem["moisture_percent"], errors="coerce") > self.FCO_LIMIT_MOISTURE)
                | (pd.to_numeric(chem["nacl_percent"],     errors="coerce") > self.FCO_LIMIT_NACL)
                | (pd.to_numeric(chem["mg_percent"],       errors="coerce") > self.FCO_LIMIT_MG)
            )
            out["Process Failure Flag"] = np.where(is_fco, breached, np.nan)

        out = out.sort_values("COMPOSITE_RISK_SCORE", ascending=False)
        self._write_excel_with_coloring(path, "Batch Risk Report", out,
                                         risk_col="PROCESS_RISK_LEVEL")
        self.outputs_written.append(path)
        logger.info(f"    + batch_risk_report.xlsx ({len(out)} batches)")
        return path

    # ─────────────────────────────────────────────────────────────────────
    # 2. High-risk batch report — HIGH and CRITICAL only
    # ─────────────────────────────────────────────────────────────────────
    def _write_high_risk_report(self, df: pd.DataFrame,
                                  df_rc: Optional[pd.DataFrame]) -> Path:
        path = self.output_dir / "high_risk_batch_report.xlsx"
        hr = df[df["PROCESS_RISK_LEVEL"].isin(["HIGH", "CRITICAL"])].copy()
        if hr.empty:
            # Write a minimal "no high-risk" file so dashboards don't break
            wb = Workbook()
            ws = wb.active
            ws.title = "High Risk Batches"
            ws.cell(row=1, column=1, value="No HIGH or CRITICAL risk batches detected in this run")
            wb.save(path)
            self.outputs_written.append(path)
            logger.info("    + high_risk_batch_report.xlsx (0 high-risk batches)")
            return path

        cols = self._select_cols(hr, [
            "batch_id", "sample_id",
            "normalized_date", "year", "season", "process_stage",
            "failure_probability", "COMPOSITE_RISK_SCORE", "PROCESS_RISK_LEVEL",
            "ANOMALY_SEVERITY_SCORE", "WARNING_PRIORITY",
            "RECOMMENDATIONS",
        ])
        out = hr[cols].copy()
        if df_rc is not None and not df_rc.empty:
            out = out.join(df_rc[["top_driver_str", "explanation_sentence"]],
                           how="left")

        # Same operator-facing nomenclature as the master CSV: a renamed
        # alias for the predictive band, plus a hard chemistry-failure flag.
        if "PROCESS_RISK_LEVEL" in out.columns:
            out["Predictive Risk Warning"] = out["PROCESS_RISK_LEVEL"]
        if "process_stage" in out.columns and {
            "moisture_percent", "nacl_percent", "mg_percent"
        }.issubset(hr.columns):
            chem = hr[["moisture_percent", "nacl_percent", "mg_percent"]].reindex(out.index)
            is_fco = out["process_stage"].astype(str).str.upper().eq("FCO DRY SOPM")
            breached = (
                (pd.to_numeric(chem["moisture_percent"], errors="coerce") > self.FCO_LIMIT_MOISTURE)
                | (pd.to_numeric(chem["nacl_percent"],     errors="coerce") > self.FCO_LIMIT_NACL)
                | (pd.to_numeric(chem["mg_percent"],       errors="coerce") > self.FCO_LIMIT_MG)
            )
            out["Process Failure Flag"] = np.where(is_fco, breached, np.nan)

        out = out.sort_values("COMPOSITE_RISK_SCORE", ascending=False)
        self._write_excel_with_coloring(path, "High Risk Batches", out,
                                         risk_col="PROCESS_RISK_LEVEL")
        self.outputs_written.append(path)
        logger.info(f"    + high_risk_batch_report.xlsx ({len(out)} batches)")
        return path

    # ─────────────────────────────────────────────────────────────────────
    # 3. Root cause summary
    # ─────────────────────────────────────────────────────────────────────
    def _write_rootcause_summary(self, df: pd.DataFrame,
                                   df_rc: Optional[pd.DataFrame]) -> Path:
        path = self.output_dir / "rootcause_summary.xlsx"
        
        # Load existing Per-Batch Drivers if it exists
        detail_df = pd.DataFrame()
        if path.exists():
            try:
                detail_df = pd.read_excel(path, sheet_name="Per-Batch Drivers")
            except Exception:
                pass
                
        # Parse new drivers if available
        new_detail_rows = []
        if df_rc is not None and not df_rc.empty:
            for idx in df_rc.index:
                top = df_rc.loc[idx, "top_drivers"]
                for rank, d in enumerate(top, 1):
                    row = {
                        "Batch Index": idx,
                        "Date": df.loc[idx, "normalized_date"] if idx in df.index and "normalized_date" in df.columns else None,
                        "Risk Level": df.loc[idx, "PROCESS_RISK_LEVEL"] if idx in df.index else None,
                        "Rank": rank,
                        "Feature": d["feature"],
                        "Contribution": d["contribution"],
                        "Z-Score": d["z_score"],
                        "Direction": d["direction"],
                    }
                    new_detail_rows.append(row)
                    
        new_detail_df = pd.DataFrame(new_detail_rows)
        
        # Combine existing and new details
        if not new_detail_df.empty:
            if not detail_df.empty:
                detail_df = pd.concat([detail_df, new_detail_df], ignore_index=True)
            else:
                detail_df = new_detail_df
                
        # Clean of any invalid dates in root causes
        if not detail_df.empty and "Date" in detail_df.columns:
            detail_df = detail_df.dropna(subset=["Date"])
            detail_df = detail_df[detail_df["Date"].astype(str).str.strip() != ""]
            detail_df = detail_df[detail_df["Date"].astype(str).str.strip().str.lower() != "nan"]
            detail_df["Date"] = detail_df["Date"].astype(str)
            detail_df = detail_df.drop_duplicates(subset=["Date", "Rank", "Feature"], keep="last")

        if detail_df.empty:
            wb = Workbook()
            ws = wb.active
            ws.title = "Root Cause Summary"
            ws.cell(row=1, column=1,
                    value="No high-risk batches in this run — no root cause needed")
            wb.save(path)
            self.outputs_written.append(path)
            logger.info("    + rootcause_summary.xlsx (no high-risk)")
            return path

        # Frequency of drivers across all high-risk batches
        from collections import Counter
        ctr = Counter()
        # Count rank <= 3 features from detail_df
        rank3_df = detail_df[detail_df["Rank"] <= 3]
        for f in rank3_df["Feature"]:
            ctr[f] += 1

        n_unique_batches = detail_df["Date"].nunique() if "Date" in detail_df.columns else 1
        freq_df = pd.DataFrame(ctr.most_common(),
                                columns=["Driver Feature", "Times Implicated"])
        freq_df["% of HIGH/CRITICAL batches"] = (freq_df["Times Implicated"] /
                                                   max(n_unique_batches, 1) * 100).round(2)

        wb = Workbook()
        ws1 = wb.active
        ws1.title = "Driver Frequency"
        self._write_sheet(ws1, freq_df)

        ws2 = wb.create_sheet("Per-Batch Drivers")
        self._write_sheet(ws2, detail_df)

        wb.save(path)
        self.outputs_written.append(path)
        logger.info(f"    + rootcause_summary.xlsx ({len(freq_df)} drivers, "
                    f"{len(detail_df)} explanations)")
        return path

    # ─────────────────────────────────────────────────────────────────────
    # 4. Process stability summary
    # ─────────────────────────────────────────────────────────────────────
    def _write_stability_summary(self, df: pd.DataFrame) -> Path:
        path = self.output_dir / "process_stability_summary.xlsx"
        cols_pres = [c for c in
                      ["Stability_Composite", "batch_stability_score",
                       "rolling_process_stability", "drift_abs_roll7",
                       "process_drift_score", "impurity_variability_index",
                       "Impurity_Load", "ANOMALY_SEVERITY_SCORE"]
                      if c in df.columns]
        if not cols_pres:
            wb = Workbook(); ws = wb.active
            ws.cell(row=1, column=1, value="No stability columns available")
            wb.save(path)
            self.outputs_written.append(path)
            return path

        stats = df[cols_pres].describe().round(4).T.reset_index().rename(
            columns={"index": "Metric"}
        )

        wb = Workbook()
        ws = wb.active
        ws.title = "Stability Stats"
        self._write_sheet(ws, stats)

        # By risk level
        if "PROCESS_RISK_LEVEL" in df.columns:
            by_risk = df.groupby("PROCESS_RISK_LEVEL")[cols_pres].mean().round(4).reset_index()
            ws2 = wb.create_sheet("By Risk Level")
            self._write_sheet(ws2, by_risk)

        wb.save(path)
        self.outputs_written.append(path)
        logger.info("    + process_stability_summary.xlsx")
        return path

    # ─────────────────────────────────────────────────────────────────────
    # 5. Dashboard dataset
    # ─────────────────────────────────────────────────────────────────────
    # FCO DRY SOPM hard chemistry limits — anything above these on a final
    # FCO row is a real, measured chemical failure (not a prediction). The
    # dashboard uses the SAME thresholds for its pass-rate KPI, so the
    # "Process Failure Flag" column emitted here is mathematically reconciled
    # with the rest of the system.
    FCO_LIMIT_MOISTURE = 1.5
    FCO_LIMIT_NACL     = 1.5
    FCO_LIMIT_MG       = 6.63

    def _write_dashboard(self, df: pd.DataFrame,
                          df_rc: Optional[pd.DataFrame]) -> Path:
        """
        Write the master dashboard CSV (`dashboard_inference_dataset.csv`).

        Operator-facing column contract
        -------------------------------
        Two specific columns are added beyond the raw model output so the
        plant operators never confuse a predictive warning with a real
        chemical failure:

            • ``Predictive Risk Warning`` — verbatim copy of the model's
              ``PROCESS_RISK_LEVEL`` band (LOW / MEDIUM / HIGH / CRITICAL).
              This is an ML PREDICTION about the likelihood of failure,
              not an observation. Renamed from "Risk Level" so the CSV
              audience can't mistake it for a measurement.

            • ``Process Failure Flag`` — boolean. ``True`` only when the
              FCO DRY SOPM row's measured chemistry has actually crossed
              the hard FCO limits (moisture > 1.5%, NaCl > 1.5%, or
              Mg > 6.63%). For non-FCO stage rows it is left as ``NaN``
              because the limits do not apply.

        Operators can therefore sort by ``Predictive Risk Warning == HIGH``
        to see "what the model thinks is at risk", or by
        ``Process Failure Flag == True`` to see "what has already failed
        according to the lab numbers" — and these answers can legitimately
        disagree (a HIGH-prediction batch may not yet have exceeded any
        hard limit, and a Process Failure flag may fire on a batch the
        model didn't flag).

        ``PROCESS_RISK_LEVEL`` is preserved verbatim because the live
        dashboard reads it as the canonical risk column.
        """
        path = self.output_dir / "dashboard_inference_dataset.csv"

        # ── 1) Column projection (now includes batch_id / sample_id) ─────────
        # Forensic audit: previous version omitted `batch_id`, producing
        # NaN-Batch-ID rows in every export and breaking traceability for
        # HIGH-risk batches. Including it here is the traceability fix.
        cols = self._select_cols(df, [
            "batch_id", "sample_id",
            "normalized_date", "year", "month", "season", "process_stage",
            "process_type", "source_sheet", "Source_Sheet",
            "k_percent", "mg_percent", "nacl_percent", "moisture_percent",
            "mg_k_ratio", "Impurity_Load",
            "failure_probability", "fco_predicted_label", "fco_pass_flag",
            "COMPOSITE_RISK_SCORE", "PROCESS_RISK_LEVEL",
            "ANOMALY_SEVERITY_SCORE", "WARNING_PRIORITY", "EARLY_WARNING_FLAG",
            "RECOMMENDATIONS",
        ])
        out = df[cols].copy()

        # ── 2) Operator-facing aliases / derived columns ─────────────────────
        # Predictive Risk Warning — verbatim alias of PROCESS_RISK_LEVEL.
        # We KEEP PROCESS_RISK_LEVEL too because the live dashboard reads it
        # as the canonical column; this alias is for human consumers of the
        # CSV who will rightly expect the column name to disclose that the
        # value is a prediction, not a measurement.
        if "PROCESS_RISK_LEVEL" in out.columns:
            out["Predictive Risk Warning"] = out["PROCESS_RISK_LEVEL"]

        # Process Failure Flag — hard chemistry breach on FCO DRY SOPM rows.
        # For non-FCO rows we use NaN so the column never falsely declares
        # an upstream batch "passed" or "failed" against limits that do not
        # apply at that stage.
        if "process_stage" in out.columns and {
            "moisture_percent", "nacl_percent", "mg_percent"
        }.issubset(out.columns):
            is_fco = out["process_stage"].astype(str).str.upper().eq("FCO DRY SOPM")
            m_v = pd.to_numeric(out["moisture_percent"], errors="coerce")
            n_v = pd.to_numeric(out["nacl_percent"],     errors="coerce")
            g_v = pd.to_numeric(out["mg_percent"],       errors="coerce")
            breached = (
                (m_v > self.FCO_LIMIT_MOISTURE)
                | (n_v > self.FCO_LIMIT_NACL)
                | (g_v > self.FCO_LIMIT_MG)
            )
            # NaN for non-FCO; True/False on FCO rows.
            out["Process Failure Flag"] = np.where(is_fco, breached, np.nan)
        else:
            out["Process Failure Flag"] = np.nan

        # ── 3) Root-cause attachment (unchanged) ─────────────────────────────
        if df_rc is not None and not df_rc.empty:
            out = out.join(df_rc[["top_driver_str", "explanation_sentence"]],
                           how="left")

        # ── 4) Date hygiene (unchanged) ──────────────────────────────────────
        if "normalized_date" in out.columns:
            out = out.dropna(subset=["normalized_date"])
            out = out[out["normalized_date"].astype(str).str.strip() != ""]
            out = out[out["normalized_date"].astype(str).str.strip().str.lower() != "nan"]

        # ── 5) Merge with existing CSV (preserve previous runs) ──────────────
        if path.exists():
            try:
                existing_df = pd.read_csv(path)
                # Clean existing data of any previous corrupted NaN dates
                if "normalized_date" in existing_df.columns:
                    existing_df = existing_df.dropna(subset=["normalized_date"])
                    existing_df = existing_df[existing_df["normalized_date"].astype(str).str.strip() != ""]
                    existing_df = existing_df[existing_df["normalized_date"].astype(str).str.strip().str.lower() != "nan"]

                # Keep column alignment
                for c in out.columns:
                    if c not in existing_df.columns:
                        existing_df[c] = np.nan
                for c in existing_df.columns:
                    if c not in out.columns:
                        out[c] = np.nan
                out = pd.concat([existing_df, out], ignore_index=True)

                # Standardize normalized_date to string for robust duplication check
                if "normalized_date" in out.columns:
                    out["normalized_date"] = out["normalized_date"].astype(str)

                # Drop duplicate batches (matched on date, stage, and main chemistry features).
                # Including batch_id (when present) prevents collapsing two genuinely
                # different batches that happen to share a date and chemistry profile.
                dup_subset = ["batch_id", "normalized_date", "process_stage",
                              "k_percent", "mg_percent", "nacl_percent", "moisture_percent"]
                dup_subset = [c for c in dup_subset if c in out.columns]
                out = out.drop_duplicates(subset=dup_subset, keep="last")
            except Exception as e:
                logger.warning(f"  Could not merge with existing dashboard dataset: {e}")

        # ── 6) Final emit ────────────────────────────────────────────────────
        out.to_csv(path, index=False)
        self.outputs_written.append(path)
        n_traced = int(out["batch_id"].notna().sum()) if "batch_id" in out.columns else 0
        logger.info(
            f"    + dashboard_inference_dataset.csv ({len(out):,} rows, "
            f"{n_traced:,} with batch_id)"
        )
        return path

    # ─────────────────────────────────────────────────────────────────────
    # 6. Recommendations summary (text)
    # ─────────────────────────────────────────────────────────────────────
    def _write_recommendations_text(self, df: pd.DataFrame) -> Path:
        path = self.output_dir / "recommendations_summary.txt"
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            "=" * 80,
            "  AGROCEL INDUSTRIES — INDUSTRIAL AI CO-PILOT",
            "  Operational Recommendations Summary",
            f"  Generated: {now}",
            "=" * 80, "",
        ]

        # Aggregate top recommendations
        rec_counts = {}
        for recs in df["RECOMMENDATION_LIST"]:
            for r in recs:
                rec_counts[r] = rec_counts.get(r, 0) + 1
        rec_sorted = sorted(rec_counts.items(), key=lambda x: x[1], reverse=True)

        lines += ["TOP 10 SYSTEM-WIDE RECOMMENDATIONS (frequency-ranked):", ""]
        for i, (rec, count) in enumerate(rec_sorted[:10], 1):
            lines.append(f"  {i:>2}. [{count} batches] {rec}")
        lines.append("")

        # Per high-risk batch
        hr = df[df["PROCESS_RISK_LEVEL"].isin(["HIGH", "CRITICAL"])]
        if not hr.empty:
            lines += ["", "─" * 80,
                       "HIGH / CRITICAL BATCH-LEVEL RECOMMENDATIONS",
                       "─" * 80, ""]
            for idx, row in hr.iterrows():
                date = row.get("normalized_date", "")
                level = row.get("PROCESS_RISK_LEVEL", "")
                prob  = row.get("failure_probability", 0)
                recs  = row.get("RECOMMENDATION_LIST", [])
                lines.append(f"[{date}] {level} | P(fail)={prob:.3f}")
                for r in recs:
                    lines.append(f"    -> {r}")
                lines.append("")

        lines += ["=" * 80,
                   "  END OF RECOMMENDATIONS",
                   "=" * 80]

        path.write_text("\n".join(lines), encoding="utf-8")
        self.outputs_written.append(path)
        logger.info("    + recommendations_summary.txt")
        return path

    # ─────────────────────────────────────────────────────────────────────
    # 7. Executive summary
    # ─────────────────────────────────────────────────────────────────────
    def _write_executive_summary(self, df: pd.DataFrame,
                                   metadata: Optional[dict] = None) -> Path:
        path = self.output_dir / "executive_summary.txt"
        now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        meta = metadata or {}

        n_total    = len(df)
        n_at_risk  = int((df["fco_pass_flag"] == 0).sum())
        avg_prob   = df["failure_probability"].mean()
        risk_dist  = df["PROCESS_RISK_LEVEL"].value_counts().to_dict()
        warn_dist  = df["WARNING_PRIORITY"].value_counts().to_dict()
        ew_flag    = int(df["EARLY_WARNING_FLAG"].sum())

        date_range = ""
        if "normalized_date" in df.columns:
            valid_dates = df["normalized_date"].dropna()
            if len(valid_dates) > 0:
                date_range = f"{valid_dates.min().date()} -> {valid_dates.max().date()}"

        lines = [
            "=" * 80,
            "  AGROCEL INDUSTRIES — MAHALAABH FCO MANUFACTURING",
            "  INDUSTRIAL AI CO-PILOT — EXECUTIVE SUMMARY",
            "=" * 80,
            f"  Generated    : {now}",
            f"  Source file  : {meta.get('source_file', 'N/A')}",
            f"  Batches scored: {n_total:,}",
            f"  Date range   : {date_range}",
            "",
            "─" * 80,
            "1. OVERALL PROCESS HEALTH",
            "─" * 80,
            f"  Mean failure probability    : {avg_prob:.4f}",
            f"  Predicted AT_RISK batches   : {n_at_risk:,} "
            f"({n_at_risk/max(n_total,1)*100:.2f}%)",
            f"  Predicted PASS batches      : {n_total - n_at_risk:,}",
            f"  Early warning flags raised  : {ew_flag}",
            "",
            "─" * 80,
            "2. RISK LEVEL DISTRIBUTION",
            "─" * 80,
        ]
        for lvl in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]:
            n = risk_dist.get(lvl, 0)
            pct = n/max(n_total,1)*100
            lines.append(f"  {lvl:<10}: {n:>5} batches ({pct:5.2f}%)")

        lines += ["",
                   "─" * 80,
                   "3. WARNING PRIORITY DISTRIBUTION",
                   "─" * 80]
        for wp in ["INFO", "WARNING", "HIGH ALERT", "CRITICAL ALERT"]:
            n = warn_dist.get(wp, 0)
            lines.append(f"  {wp:<18}: {n:>5}")

        lines += ["",
                   "─" * 80,
                   "4. KEY ACTIONS",
                   "─" * 80]
        if risk_dist.get("CRITICAL", 0) > 0:
            lines.append(f"  CRITICAL — {risk_dist['CRITICAL']} batches require "
                          "immediate quality hold and full chemistry verification")
        if risk_dist.get("HIGH", 0) > 0:
            lines.append(f"  HIGH — {risk_dist['HIGH']} batches require shift "
                          "supervisor notification and increased sampling")
        if ew_flag > 0:
            lines.append(f"  EARLY WARNING — {ew_flag} batches flagged for "
                          "operator review before downstream release")
        if not any([risk_dist.get("CRITICAL", 0), risk_dist.get("HIGH", 0), ew_flag]):
            lines.append("  No immediate operator actions required — process within "
                         "normal operating envelope")

        lines += ["",
                   "=" * 80,
                   "  OUTPUT ARTEFACTS (minimal mode — dashboard is source of truth)",
                   "=" * 80,
                   "    dashboard_inference_dataset.csv   (drives every page)",
                   "    rootcause_summary.xlsx            (driver detail)",
                   "    validation_summary.json           (runtime self-validation)",
                   "    executive_summary.txt             (this file)",
                   "=" * 80]

        path.write_text("\n".join(lines), encoding="utf-8")
        self.outputs_written.append(path)
        logger.info("    + executive_summary.txt")
        return path

    # ─────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────
    @staticmethod
    def _select_cols(df: pd.DataFrame, wanted: list) -> list:
        return [c for c in wanted if c in df.columns]

    @staticmethod
    def _write_sheet(ws, df: pd.DataFrame):
        hdr_fill = PatternFill("solid", fgColor="1F3864")
        hdr_font = Font(color="FFFFFF", bold=True)
        thin     = Side(style="thin", color="CCCCCC")
        bdr      = Border(left=thin, right=thin, top=thin, bottom=thin)

        for ci, col in enumerate(df.columns, 1):
            c = ws.cell(row=1, column=ci, value=str(col))
            c.fill, c.font, c.border = hdr_fill, hdr_font, bdr
            c.alignment = Alignment(horizontal="center", vertical="center")

        for ri, row in enumerate(dataframe_to_rows(df, index=False, header=False), 2):
            for ci, val in enumerate(row, 1):
                if isinstance(val, float) and np.isnan(val):
                    val = ""
                if isinstance(val, list):
                    val = "; ".join(str(v) for v in val)
                c = ws.cell(row=ri, column=ci, value=val)
                c.border = bdr
                c.alignment = Alignment(vertical="center", wrap_text=True)

        for i in range(1, len(df.columns) + 1):
            ws.column_dimensions[get_column_letter(i)].width = 24

    @classmethod
    def _write_excel_with_coloring(cls, path: Path, sheet_name: str,
                                     df: pd.DataFrame, risk_col: str):
        wb = Workbook()
        ws = wb.active
        ws.title = sheet_name[:31]
        cls._write_sheet(ws, df)

        if risk_col in df.columns:
            risk_col_idx = list(df.columns).index(risk_col) + 1
            for ri in range(2, len(df) + 2):
                lvl = ws.cell(row=ri, column=risk_col_idx).value
                color = RISK_COLORS.get(lvl)
                if color:
                    fill = PatternFill("solid", fgColor=color)
                    for ci in range(1, len(df.columns) + 1):
                        ws.cell(row=ri, column=ci).fill = fill

        wb.save(path)
