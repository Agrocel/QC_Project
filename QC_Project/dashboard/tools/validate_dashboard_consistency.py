#!/usr/bin/env python3
"""
validate_dashboard_consistency.py
=================================
Offline parity test: for every year subset, KPI totals from the canonical
metrics module must reconcile across filter scopes.

Run from the dashboard directory::

    python tools/validate_dashboard_consistency.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.data_loader import load_dashboard_data, load_temporal_dataset
from utils.dashboard_validation import get_filtered_master_df, validate_dashboard
from utils.metrics import compute_dashboard_metrics, batch_count


def main() -> int:
    master = load_dashboard_data()
    if master.empty:
        print("FAIL: master dataset empty")
        return 1

    temporal = load_temporal_dataset()
    years = sorted(master["year"].dropna().unique().astype(int).tolist()) if "year" in master.columns else []

    failures = 0
    scopes = [("ALL", None)] + [(str(y), [y]) for y in years]

    for label, year_list in scopes:
        filtered = get_filtered_master_df(master, years=year_list)
        metrics = compute_dashboard_metrics(filtered, temporal)
        filt_scope = {"years": year_list} if year_list else {}
        report = validate_dashboard(master, filtered, temporal, filters=filt_scope)

        total = metrics["total_batches"]
        bc = batch_count(filtered)
        if total != bc:
            print(f"FAIL [{label}] total_batches {total} != batch_count {bc}")
            failures += 1
            continue

        if report["overall"] == "FAIL":
            print(f"FAIL [{label}] consistency report FAILED:")
            for issue in report.get("issues", []):
                print(f"  - {issue['check']}: {issue['message']}")
            failures += 1
        else:
            print(f"PASS [{label}] batches={total} at_risk={metrics['at_risk_batches']} "
                  f"overall={report['overall']}")

    print(f"\n{len(scopes) - failures}/{len(scopes)} scopes passed.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
