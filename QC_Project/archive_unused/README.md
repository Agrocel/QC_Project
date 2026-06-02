# archive_unused/

This directory holds files that were quarantined during the
**2026-05-29 Project Cleanup audit** but **not deleted**.

Everything inside this tree was either:

- a Python script that no other module imports and whose outputs are
  not consumed by the dashboard / live inference,
- a duplicate of an active artefact (different format or "_readable"
  header rename),
- a test or developer-upload artefact, or
- a one-time exploratory output (PNG plot, audit log, profile report)
  that the production dashboard does not read.

The full audit trail and the list of files inside this directory is
in `../reports/`:

| File | Purpose |
|---|---|
| `../reports/project_inventory.md` | Every file in the project + size + last-modified + Used By |
| `../reports/dependency_map.md` | Per-file consumers / per-module importers |
| `../reports/unused_python_files.md` | Python files with no caller |
| `../reports/archive_report.md` | What was moved into this directory and why |
| `../reports/safe_to_delete.md` | What in here is now confirmed safe to permanently `rm` |

## Layout

The internal tree mirrors the original source layout so the reverse
move (restore) is unambiguous.

```text
archive_unused/
├── README.md                     ← this file
├── obsolete_python/              ← .py with no callers anywhere
├── test_artefacts/               ← uploads, screenshots, _test.xlsx
├── duplicate_datasets/           ← format-only / readable duplicates
└── legacy_outputs/               ← outputs whose pipelines have no consumer
    ├── etl/
    ├── advanced_eda/
    ├── analytics_reports/
    ├── refined_analytics/
    ├── ml/
    ├── inference/
    ├── rainfall_analysis/
    └── rainfall_analysis_executive/
```

## Restoring a file

```bash
cd "/Users/manthanvarma/Downloads/testing 2/testing/QC_Project"
mv archive_unused/legacy_outputs/ml/recovery_model.pkl output/ml/
```

## Permanent deletion

After observing one or two production cycles with the active tree
intact, the user may delete this entire directory:

```bash
rm -rf "/Users/manthanvarma/Downloads/testing 2/testing/QC_Project/archive_unused"
```
