"""
backfill_batch_ids.py
=====================
One-shot maintenance utility.

Older runs of `live_inference_pipeline.py` produced a
`dashboard_inference_dataset.csv` that did not carry the raw `batch_id`
column. That meant every row landed in the synthetic-hash fallback in
`utils/master_schema._synthetic_batch_id`, so the dashboard displayed
identifiers like `BATCH_d930aaa3790a` instead of the real plant batch
numbers (e.g. `001/19/04`).

This script repairs the existing CSV in place by joining the historical
baseline `output/analytics/temporal_process_dataset.csv` (which carries
the real raw `batch_id`) onto the dashboard dataset on
(normalized_date, process_stage, mg_percent, nacl_percent,
moisture_percent). Rounding the chemistry to 4 decimals absorbs CSV
serialization drift while still uniquely identifying a row in 99%+ of
cases.

Usage
-----
    python dashboard/tools/backfill_batch_ids.py
    # or
    python dashboard/tools/backfill_batch_ids.py --dry-run

A backup of the CSV is written next to it as
``dashboard_inference_dataset.csv.bak`` before the file is rewritten.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[2]
DASHBOARD_CSV = PROJECT_DIR / "output" / "inference" / "dashboard_inference_dataset.csv"
HISTORICAL_CSV = PROJECT_DIR / "output" / "analytics" / "temporal_process_dataset.csv"

JOIN_KEYS = [
    "normalized_date",
    "process_stage",
    "mg_percent",
    "nacl_percent",
    "moisture_percent",
]


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce join columns to the same dtype/precision so a merge works."""
    out = df.copy()
    if "normalized_date" in out.columns:
        out["normalized_date"] = pd.to_datetime(
            out["normalized_date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")
    if "process_stage" in out.columns:
        out["process_stage"] = out["process_stage"].astype(str).str.strip().str.upper()
    for c in ("mg_percent", "nacl_percent", "moisture_percent"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").round(4)
    return out


def backfill(dashboard_csv: Path, historical_csv: Path,
             *, dry_run: bool = False) -> dict:
    if not dashboard_csv.exists():
        raise FileNotFoundError(f"Dashboard CSV missing: {dashboard_csv}")
    if not historical_csv.exists():
        raise FileNotFoundError(f"Historical CSV missing: {historical_csv}")

    dash = pd.read_csv(dashboard_csv, low_memory=False)
    hist = pd.read_csv(historical_csv, low_memory=False)

    n_rows = len(dash)
    had_col = "batch_id" in dash.columns
    n_filled_before = int(dash["batch_id"].notna().sum()) if had_col else 0

    keep_hist_cols = [c for c in JOIN_KEYS if c in hist.columns]
    if "batch_id" not in hist.columns:
        raise RuntimeError("Historical baseline has no batch_id column.")
    hist_lookup = hist[keep_hist_cols + ["batch_id"]].dropna(subset=["batch_id"]).copy()

    # Collapse historical duplicates on join keys to first batch_id seen.
    hist_lookup = (
        _normalize(hist_lookup)
        .drop_duplicates(subset=keep_hist_cols, keep="first")
    )

    dash_norm = _normalize(dash)
    available_keys = [c for c in keep_hist_cols if c in dash_norm.columns]

    merged = dash_norm.merge(
        hist_lookup[available_keys + ["batch_id"]],
        on=available_keys, how="left",
        suffixes=("", "__hist"),
    )

    # Use the historical batch_id wherever we have one. Fall back to any
    # existing batch_id already in the CSV (won't happen for the broken
    # case but keeps this idempotent for future runs).
    if "batch_id" in dash.columns:
        new_batch_ids = merged["batch_id__hist"].combine_first(dash["batch_id"])
    else:
        new_batch_ids = merged["batch_id"]

    out = dash.copy()
    out["batch_id"] = new_batch_ids.values
    n_filled_after = int(out["batch_id"].notna().sum())

    summary = {
        "rows_total":         n_rows,
        "had_batch_id_col":   had_col,
        "filled_before":      n_filled_before,
        "filled_after":       n_filled_after,
        "newly_recovered":    n_filled_after - n_filled_before,
        "still_missing":      n_rows - n_filled_after,
        "join_keys_used":     available_keys,
        "sample_recovered":   out["batch_id"].dropna().head(8).tolist(),
    }

    if dry_run:
        return summary

    backup = dashboard_csv.with_suffix(dashboard_csv.suffix + ".bak")
    shutil.copy2(dashboard_csv, backup)
    summary["backup"] = str(backup)

    # Reorder so batch_id sits after normalized_date for readability.
    cols = list(out.columns)
    cols.remove("batch_id")
    insert_at = cols.index("normalized_date") + 1 if "normalized_date" in cols else 0
    cols.insert(insert_at, "batch_id")
    out = out[cols]

    out.to_csv(dashboard_csv, index=False)
    summary["wrote"] = str(dashboard_csv)
    return summary


def _main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dashboard-csv", default=str(DASHBOARD_CSV))
    p.add_argument("--historical-csv", default=str(HISTORICAL_CSV))
    p.add_argument("--dry-run", action="store_true",
                   help="Report what would be filled without writing the CSV.")
    args = p.parse_args()

    summary = backfill(
        Path(args.dashboard_csv), Path(args.historical_csv),
        dry_run=args.dry_run,
    )

    print("─" * 70)
    print("dashboard_inference_dataset.csv  batch_id backfill")
    print("─" * 70)
    for k, v in summary.items():
        print(f"  {k:<20} {v}")
    print("─" * 70)
    if summary["still_missing"] > 0:
        print(f"  NOTE: {summary['still_missing']} row(s) still have no batch_id "
              f"(no chemistry-matched row in historical baseline). The dashboard "
              f"will fall back to a deterministic synthetic id for those rows.")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
