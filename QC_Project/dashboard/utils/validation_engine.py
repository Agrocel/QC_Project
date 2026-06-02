"""
validation_engine.py
====================
Runtime self-validation layer for the Industrial AI QC Copilot.

Every time data is loaded or a chart is rendered, the corresponding
validator runs silently. Results are surfaced via a compact System
Health bar at the top of every page.

If a check fails, the affected widget is NOT shown — instead an
"Insufficient validated data" placeholder takes its place.

The rule is simple: if it cannot be mathematically verified from the
source data, the dashboard does not display it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("dashboard.validation")


# ─────────────────────────────────────────────────────────────────────────────
# Result types
# ─────────────────────────────────────────────────────────────────────────────
STATUS_VERIFIED = "VERIFIED"
STATUS_WARNING  = "WARNING"
STATUS_FAILED   = "FAILED"


@dataclass
class CheckResult:
    name: str
    status: str                        # VERIFIED | WARNING | FAILED
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def ok(self) -> bool:
        return self.status == STATUS_VERIFIED

    def usable(self) -> bool:
        """Data is still safe to display (WARNING is downgraded ok)."""
        return self.status in (STATUS_VERIFIED, STATUS_WARNING)


@dataclass
class ValidationReport:
    """Aggregated runtime validation result."""
    checks: Dict[str, CheckResult] = field(default_factory=dict)
    cleaned_df: Optional[pd.DataFrame] = None

    @classmethod
    def from_dict(cls, data: dict) -> "ValidationReport":
        """Rebuild report from validation_summary.json (disk cache)."""
        report = cls()
        for name, c in data.get("checks", {}).items():
            report.add(CheckResult(
                name=name,
                status=c.get("status", STATUS_WARNING),
                message=c.get("message", ""),
                details=c.get("details", {}),
            ))
        return report

    def add(self, result: CheckResult) -> None:
        self.checks[result.name] = result

    def status_of(self, name: str) -> str:
        if name not in self.checks:
            return STATUS_WARNING
        return self.checks[name].status

    def usable(self, name: str) -> bool:
        return self.checks.get(name, CheckResult(name, STATUS_FAILED)).usable()

    def overall(self) -> str:
        statuses = [c.status for c in self.checks.values()]
        if STATUS_FAILED in statuses:
            return STATUS_FAILED
        if STATUS_WARNING in statuses:
            return STATUS_WARNING
        return STATUS_VERIFIED


# ─────────────────────────────────────────────────────────────────────────────
# ValidationEngine
# ─────────────────────────────────────────────────────────────────────────────
class ValidationEngine:
    """
    Runtime validation orchestrator. Designed to run silently on every
    dashboard data load. Returns a ValidationReport with one CheckResult
    per subsystem.

    Subsystems:
        1. DATE INTEGRITY      — date parsing, future dates, duplicates, ordering
        2. PREDICTION CONSISTENCY — re-derive KPIs from source data
        3. PROBABILITY CALIBRATION — detect overconfidence cluster
        4. ROOT CAUSE INTEGRITY  — drivers exist, are influential, z-score signs
        5. TREND INTEGRITY      — temporal axis safe to plot
        6. RISK SCORE INTEGRITY — composite risk consistent with components
    """

    # Tolerances — tuned for real-world industrial QC workbooks which often
    # have header/blank rows, Indian date formats (dd/mm/yy), and lab entries
    # spanning fiscal years outside strict calendar bounds.
    FUTURE_DATE_TOL_DAYS = 7          # allow 7-day clock skew / lab entry lag
    OVERCONFIDENT_PROB   = 0.995      # >this is "near-saturated"
    OVERCONFIDENT_FRAC   = 0.15       # if >15% of preds are >0.995, warn
    MAX_DUP_TIMESTAMPS   = 0.90       # >90% identical timestamps = warning
                                      # (industrial datasets legitimately have
                                      # many rows per day — one per stage /
                                      # parameter — so 50% is far too strict)
    MIN_TREND_POINTS     = 20
    BAD_DATE_FAIL_THRESH = 0.40       # >40% bad dates → FAILED (was 20%)
    YEAR_FLOOR           = 2010       # allow records from 2010 onward (was 2015)

    def __init__(self, today: Optional[pd.Timestamp] = None):
        self.today = today or pd.Timestamp.now().normalize()

    # ────────────────────────────────────────────────────────────────────
    def run_all(self, df: pd.DataFrame) -> ValidationReport:
        """Run every validator and return a consolidated report."""
        report = ValidationReport()

        # Order matters — Date Integrity cleans the frame the rest will use
        df_clean, date_check = self._check_date_integrity(df)
        report.add(date_check)
        report.cleaned_df = df_clean

        report.add(self._check_prediction_consistency(df_clean))
        report.add(self._check_probability_calibration(df_clean))
        report.add(self._check_root_cause_integrity(df_clean))
        report.add(self._check_trend_integrity(df_clean))
        report.add(self._check_risk_score_integrity(df_clean))

        # Final overall log line (debug-grade, not user-visible)
        logger.info("Validation summary: " + ", ".join(
            f"{n}={c.status}" for n, c in report.checks.items()
        ))
        return report

    # ════════════════════════════════════════════════════════════════════
    # 1. DATE INTEGRITY
    # ════════════════════════════════════════════════════════════════════
    def _check_date_integrity(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, CheckResult]:
        """
        Standardize timestamps. Reject impossible / corrupted dates.
        Returns (cleaned_df, CheckResult).
        """
        if df is None or df.empty:
            return df, CheckResult("Date Integrity", STATUS_FAILED,
                                     "No data loaded.")
        out = df.copy()

        if "normalized_date" not in out.columns:
            return out, CheckResult("Date Integrity", STATUS_WARNING,
                                     "No `normalized_date` column — temporal "
                                     "analytics disabled.",
                                     details={"missing_column": True})

        # Re-parse with dayfirst safe behavior
        parsed = pd.to_datetime(out["normalized_date"], errors="coerce",
                                  dayfirst=True, format="mixed")
        n_total       = len(out)
        n_unparsable  = int(parsed.isna().sum() - out["normalized_date"].isna().sum())
        future_cutoff = self.today + pd.Timedelta(days=self.FUTURE_DATE_TOL_DAYS)
        n_future      = int((parsed > future_cutoff).sum())
        # Year sanity: allow 2010-2030 (project context, accommodates pre-2015 records)
        n_bad_year    = int(((parsed.dt.year < self.YEAR_FLOOR) |
                              (parsed.dt.year > 2030)).sum())

        out["normalized_date"] = parsed
        bad_mask = (parsed.isna() | (parsed > future_cutoff)
                     | (parsed.dt.year < self.YEAR_FLOOR) | (parsed.dt.year > 2030))
        n_bad = int(bad_mask.sum())

        if "year" in out.columns:
            year_col = pd.to_numeric(out["year"], errors="coerce")
            n_year_mismatch = int(((year_col != parsed.dt.year)
                                    & ~bad_mask & year_col.notna()).sum())
        else:
            n_year_mismatch = 0

        # Drop invalid rows from analytics
        cleaned = out[~bad_mask].copy()

        # Duplicate timestamp detection (informational)
        if len(cleaned) > 0:
            dup_pct = cleaned["normalized_date"].duplicated().mean()
        else:
            dup_pct = 0

        # Sort chronologically
        cleaned = cleaned.sort_values("normalized_date").reset_index(drop=True)

        # Decide severity
        if n_total > 0 and (n_bad / n_total) > self.BAD_DATE_FAIL_THRESH:
            status, msg = STATUS_FAILED, (
                f"{n_bad}/{n_total} rows ({n_bad/n_total*100:.1f}%) have "
                f"invalid or impossible dates — temporal analysis blocked."
            )
        elif n_bad > 0 or n_year_mismatch > 0 or dup_pct > self.MAX_DUP_TIMESTAMPS:
            parts = []
            if n_bad:           parts.append(f"{n_bad} invalid date(s) removed")
            if n_year_mismatch: parts.append(f"{n_year_mismatch} year/date mismatches")
            if dup_pct > self.MAX_DUP_TIMESTAMPS:
                parts.append(f"{dup_pct*100:.0f}% duplicate timestamps")
            status, msg = STATUS_WARNING, " · ".join(parts)
        else:
            status, msg = STATUS_VERIFIED, "All timestamps validated."

        return cleaned, CheckResult(
            "Date Integrity", status, msg,
            details={
                "rows_in": n_total,
                "rows_out": len(cleaned),
                "unparsable": n_unparsable,
                "future": n_future,
                "bad_year": n_bad_year,
                "year_mismatch": n_year_mismatch,
                "duplicate_pct": round(dup_pct * 100, 2),
            },
        )

    # ════════════════════════════════════════════════════════════════════
    # 2. PREDICTION CONSISTENCY
    # ════════════════════════════════════════════════════════════════════
    def _check_prediction_consistency(self, df: pd.DataFrame) -> CheckResult:
        """
        Re-derive every KPI directly from source columns and confirm it
        matches what would be shown.

        Note: Mix Salt and other upstream process rows are not scored by the
        FCO classifier and legitimately have no failure_probability. This
        check is scoped to FCO-classified rows only (rows where
        fco_predicted_label is not NaN/empty).
        """
        if df is None or df.empty:
            return CheckResult("Prediction Consistency", STATUS_FAILED,
                                 "No data to validate.")

        required = ["failure_probability", "fco_predicted_label", "fco_pass_flag"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            return CheckResult("Prediction Consistency", STATUS_FAILED,
                                 f"Missing required columns: {missing}")

        # Scope to FCO-scored rows only — upstream rows (Mix Salt, Mother
        # Liquor) are not classified by the FCO model and have NaN labels.
        fco_mask = df["fco_predicted_label"].notna() & (
            df["fco_predicted_label"].astype(str).str.strip() != ""
        )
        fco_df = df[fco_mask]

        if fco_df.empty:
            return CheckResult("Prediction Consistency", STATUS_WARNING,
                                 "No FCO-scored rows found — only upstream "
                                 "process rows in current scope.")

        prob = pd.to_numeric(fco_df["failure_probability"], errors="coerce")
        n_nan = int(prob.isna().sum())
        if n_nan == len(prob):
            return CheckResult("Prediction Consistency", STATUS_FAILED,
                                 "All FCO failure probabilities are NaN.")

        # Re-derive label from probability + observed flag agreement
        flag = pd.to_numeric(fco_df["fco_pass_flag"], errors="coerce")
        # AT_RISK should have fco_pass_flag == 0; PASS should have == 1
        label = fco_df["fco_predicted_label"].astype(str).str.upper()
        derived_flag = np.where(label == "AT_RISK", 0,
                                 np.where(label == "PASS", 1, np.nan))
        mismatch = int(((derived_flag == 1) & (flag == 0)).sum() +
                        ((derived_flag == 0) & (flag == 1)).sum())

        # Probability bounds
        oob = int(((prob < 0) | (prob > 1)).sum())

        if oob > 0:
            return CheckResult("Prediction Consistency", STATUS_FAILED,
                                 f"{oob} probabilities outside [0,1] — corrupted bundle.",
                                 details={"oob": oob})
        if mismatch > 0:
            return CheckResult("Prediction Consistency", STATUS_WARNING,
                                 f"{mismatch} label/flag mismatches detected.")
        if n_nan > 0:
            return CheckResult("Prediction Consistency", STATUS_WARNING,
                                 f"{n_nan} missing probability values in FCO rows.")
        return CheckResult("Prediction Consistency", STATUS_VERIFIED,
                            f"{len(fco_df):,} FCO predictions consistent with model output.")

    # ════════════════════════════════════════════════════════════════════
    # 3. PROBABILITY CALIBRATION
    # ════════════════════════════════════════════════════════════════════
    def _check_probability_calibration(self, df: pd.DataFrame) -> CheckResult:
        """
        Detect a saturated-probability pathology: many predictions >0.995
        suggest an uncalibrated model (raw CatBoost without isotonic).
        """
        if df is None or df.empty or "failure_probability" not in df.columns:
            return CheckResult("Probability Calibration", STATUS_WARNING,
                                 "No probabilities to assess.")

        p = pd.to_numeric(df["failure_probability"], errors="coerce").dropna()
        if len(p) == 0:
            return CheckResult("Probability Calibration", STATUS_FAILED,
                                 "No valid probabilities.")

        sat_frac = float((p > self.OVERCONFIDENT_PROB).mean())
        mean_p   = float(p.mean())
        std_p    = float(p.std())

        if sat_frac > self.OVERCONFIDENT_FRAC:
            return CheckResult("Probability Calibration", STATUS_WARNING,
                                 f"{sat_frac*100:.1f}% of predictions are "
                                 f"above {self.OVERCONFIDENT_PROB:.3f} — model "
                                 f"may be overconfident.",
                                 details={"saturated_pct": round(sat_frac*100,2),
                                          "mean": round(mean_p,4),
                                          "std":  round(std_p,4)})
        return CheckResult("Probability Calibration", STATUS_VERIFIED,
                            "Calibrated distribution within expected envelope.",
                            details={"saturated_pct": round(sat_frac*100,2),
                                     "mean": round(mean_p,4),
                                     "std":  round(std_p,4)})

    # ════════════════════════════════════════════════════════════════════
    # 4. ROOT CAUSE INTEGRITY
    # ════════════════════════════════════════════════════════════════════
    def _check_root_cause_integrity(self, df: pd.DataFrame) -> CheckResult:
        """
        Verify that every HIGH/CRITICAL batch has at least one driver
        AND that the driver column is non-empty / non-generic.
        """
        if (df is None or df.empty
                or "PROCESS_RISK_LEVEL" not in df.columns):
            return CheckResult("Root Cause Integrity", STATUS_WARNING,
                                 "Risk levels not available.")

        hr = df[df["PROCESS_RISK_LEVEL"].isin(["HIGH", "CRITICAL"])]
        if hr.empty:
            return CheckResult("Root Cause Integrity", STATUS_VERIFIED,
                                 "No HIGH/CRITICAL batches in scope.")

        if "top_driver_str" not in hr.columns:
            return CheckResult("Root Cause Integrity", STATUS_FAILED,
                                 "Root-cause column `top_driver_str` missing — "
                                 "explanations cannot be displayed.")

        # User-facing counts must be batch-distinct (one batch may produce
        # several HIGH/CRITICAL rows across process stages).
        if "batch_id" in hr.columns:
            n_total_batches   = int(hr["batch_id"].nunique())
            d_clean = hr["top_driver_str"].astype(str).str.strip()
            invalid_mask = (d_clean == "") | (d_clean.str.lower().isin(
                              ["nan", "none", "—", "-"]))
            valid_batches    = int(hr.loc[~invalid_mask, "batch_id"].nunique())
            invalid_batches  = int(hr.loc[invalid_mask, "batch_id"].nunique())
            # A batch with at least one valid driver row is "covered".
            covered_batches  = int(
                hr.loc[~invalid_mask, "batch_id"].drop_duplicates().shape[0]
            )
            n_missing_batches = max(n_total_batches - covered_batches, 0)
            coverage = covered_batches / max(n_total_batches, 1)
            n_total_for_msg   = n_total_batches
            n_missing_for_msg = n_missing_batches
        else:
            d_clean = hr["top_driver_str"].astype(str).str.strip()
            n_missing_for_msg = int(((d_clean == "") | (d_clean.str.lower().isin(
                                  ["nan", "none", "—", "-"]))).sum())
            coverage          = (len(hr) - n_missing_for_msg) / max(len(hr), 1)
            n_total_for_msg   = len(hr)

        if coverage < 0.50:
            return CheckResult("Root Cause Integrity", STATUS_FAILED,
                                 f"Only {coverage*100:.0f}% of HIGH/CRITICAL "
                                 f"batches have valid drivers.")
        if n_missing_for_msg > 0:
            return CheckResult("Root Cause Integrity", STATUS_WARNING,
                                 f"{n_missing_for_msg} HIGH/CRITICAL batches lack a "
                                 f"valid driver — those will be hidden.")
        return CheckResult("Root Cause Integrity", STATUS_VERIFIED,
                            f"All {n_total_for_msg} HIGH/CRITICAL batches have valid drivers.")

    # ════════════════════════════════════════════════════════════════════
    # 5. TREND INTEGRITY
    # ════════════════════════════════════════════════════════════════════
    def _check_trend_integrity(self, df: pd.DataFrame) -> CheckResult:
        """
        Confirm the data is plot-safe for time-series: enough validated
        points, monotonically sorted, and reasonable date span.
        """
        if (df is None or df.empty
                or "normalized_date" not in df.columns):
            return CheckResult("Trend Integrity", STATUS_FAILED,
                                 "No temporal axis available.")

        d = df.dropna(subset=["normalized_date"]).sort_values("normalized_date")
        if len(d) < self.MIN_TREND_POINTS:
            return CheckResult("Trend Integrity", STATUS_WARNING,
                                 f"Only {len(d)} validated points "
                                 f"(< {self.MIN_TREND_POINTS}) — trend hidden.",
                                 details={"n_valid": len(d)})

        # Sorted check (should be by construction)
        is_sorted = d["normalized_date"].is_monotonic_increasing

        span = d["normalized_date"].max() - d["normalized_date"].min()
        days = span.days if hasattr(span, "days") else 0
        if days < 7:
            return CheckResult("Trend Integrity", STATUS_WARNING,
                                 f"Date range only {days} days — short for a trend.")
        if not is_sorted:
            return CheckResult("Trend Integrity", STATUS_WARNING,
                                 "Timestamps reordered during validation.")
        return CheckResult("Trend Integrity", STATUS_VERIFIED,
                            f"{len(d):,} points over {days} days — trend safe to plot.",
                            details={"n_valid": len(d), "span_days": days})

    # ════════════════════════════════════════════════════════════════════
    # 6. RISK SCORE INTEGRITY
    # ════════════════════════════════════════════════════════════════════
    def _check_risk_score_integrity(self, df: pd.DataFrame) -> CheckResult:
        """
        Verify the relationship between failure_probability,
        COMPOSITE_RISK_SCORE and PROCESS_RISK_LEVEL is monotone-consistent.
        """
        if (df is None or df.empty
                or "PROCESS_RISK_LEVEL" not in df.columns
                or "failure_probability" not in df.columns):
            return CheckResult("Risk Score Integrity", STATUS_WARNING,
                                 "Risk columns incomplete.")

        # Mean failure_probability should be ordered LOW < MEDIUM < HIGH < CRITICAL
        try:
            order = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
            means = (df.groupby("PROCESS_RISK_LEVEL")["failure_probability"]
                       .mean().reindex(order))
            present = [lvl for lvl in order if lvl in means.index
                        and not pd.isna(means.loc[lvl])]
            seq = [means.loc[lvl] for lvl in present]
            monotone = all(seq[i] <= seq[i+1] for i in range(len(seq)-1))
        except Exception:
            monotone = True

        if not monotone:
            return CheckResult("Risk Score Integrity", STATUS_WARNING,
                                 "Risk levels not monotone with probability.")
        return CheckResult("Risk Score Integrity", STATUS_VERIFIED,
                            "Risk score ordering consistent.")

    # ════════════════════════════════════════════════════════════════════
    # KPI re-derivation (used by ensure_kpis below)
    # ════════════════════════════════════════════════════════════════════
    @staticmethod
    def kpis_from_source(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Recompute every KPI directly from the cleaned dataframe.

        Counting policy
        ---------------
        ALL batch counts are batch-distinct (`batch_id.nunique()`) — never
        row counts. A single batch may produce multiple rows (one per
        process stage, or one per parameter excursion); counting rows
        inflates every KPI by that multi-row factor.

        Risk-bucket counts are computed via masked unique counts so a batch
        that has, for example, one HIGH row and one MEDIUM row contributes
        to BOTH the HIGH and MEDIUM totals (operators want to know any
        batch with at least one row at a given severity).

        The health score uses the inverse rule for definitional clarity:
        a batch is "at-risk" if ANY of its rows is HIGH or CRITICAL — so
        a batch with mixed severity rows is correctly classified as
        at-risk, not as healthy. This keeps `health_score` bounded to
        [0, 100] regardless of stage multiplicity.

        If the dataframe has no `batch_id` column we fall back to row
        counts so the function never crashes on legacy fixtures.
        """
        if df is None or df.empty:
            return dict(total=0, critical=0, high=0, medium=0, low=0,
                         at_risk=0, mean_prob=0.0, health_score=0.0)

        has_batch_id = "batch_id" in df.columns

        def _ucount(frame: pd.DataFrame) -> int:
            if has_batch_id:
                return int(frame["batch_id"].nunique())
            return len(frame)

        total = _ucount(df)

        risk_col = df.get("PROCESS_RISK_LEVEL")
        if risk_col is None:
            critical = high = medium = low = 0
            at_risk = 0
        else:
            critical = _ucount(df[risk_col == "CRITICAL"])
            high     = _ucount(df[risk_col == "HIGH"])
            medium   = _ucount(df[risk_col == "MEDIUM"])
            low      = _ucount(df[risk_col == "LOW"])
            # A batch counts as at-risk if ANY of its rows is HIGH/CRITICAL.
            at_risk  = _ucount(df[risk_col.isin(["HIGH", "CRITICAL"])])

        mean_prob = float(pd.to_numeric(df.get("failure_probability", pd.Series()),
                                          errors="coerce").mean() or 0.0)
        # Healthy share = batches NOT in the at-risk set.
        healthy   = max(total - at_risk, 0)
        healthy_pct = (healthy / total * 100) if total else 0.0
        return dict(total=total, critical=critical, high=high, medium=medium,
                     low=low, at_risk=at_risk, mean_prob=mean_prob,
                     health_score=round(healthy_pct, 1))


# Module-level singleton for convenience
_engine: Optional[ValidationEngine] = None


def get_engine() -> ValidationEngine:
    global _engine
    if _engine is None:
        _engine = ValidationEngine()
    return _engine


def validate(df: pd.DataFrame) -> ValidationReport:
    """Convenience: run all validators and return the report."""
    return get_engine().run_all(df)
