"""
temporal_process_attribution.py
================================

Probabilistic Temporal Process Attribution Engine for the Mahalaabh
Potassium Schoenite (SOPM) semi-continuous manufacturing process.

This module is the **post-linkage** stage of the analytics pipeline.
It consumes the already-built ``linked_process_dataset.csv`` and
models how upstream process conditions (Mix Salt, Mother Liquor, NaCl
Stream) MOST LIKELY influenced each downstream FCO DRY SOPM record
*over time*, rather than attempting strict row-to-row genealogy.

Industrial reality modelled here
--------------------------------

* The factory is **semi-continuous**: holding tanks, crystallizers
  and overlapping process streams mean one FCO batch is influenced
  by **multiple** upstream batches over a temporal window.
* Therefore the engine produces **probabilistic, multi-source
  attribution** with the top-3 dominant upstream contributors and
  their normalized influence weights.
* Mass-balance KPIs (potassium recovery, NaCl removal) are computed
  over **rolling 7-day windows** and only flagged as suspicious when
  values exceed industrially-implausible thresholds (>150 % K
  recovery), because moisture removal and K↔K2O conversion routinely
  inflate the literal-formula values into the 200–300 % band.

The module is intentionally self-contained: no ML training, no
dashboards, no clustering, no forecasting, no recommendations.
"""

from __future__ import annotations

import logging
import warnings
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"Degrees of freedom <= 0")
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"invalid value encountered")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning,
                        message=r"Parsing dates")

# ──────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent
DEFAULT_INPUT = (SCRIPT_DIR / "output" / "analytics"
                 / "linked_process_dataset.csv")
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output" / "analytics"

#: Industrial process stage roles.
UPSTREAM_STAGES: tuple[str, ...] = ("Mix Salt", "Mother Liquor", "NaCl Stream")
TARGET_STAGE: str = "FCO DRY SOPM"
PHYSICAL_FORM_STAGE: str = "Granules"  # inherits FCO context; not a separate chemistry stream

#: Stage → short prefix used in derived feature column names.
STAGE_SHORT: dict[str, str] = {
    "Mix Salt": "mixsalt",
    "Mother Liquor": "ml",
    "NaCl Stream": "nacl",
    "FCO DRY SOPM": "fco",
    "Granules": "gran",
}

#: Allowed processing-year range.  Anything outside is flagged as an
#: invalid date and ``normalized_date`` is set to NaT.
VALID_YEAR_MIN: int = 2019
VALID_YEAR_MAX: int = 2026

#: Industrial season mapping (per spec).
#:    Monsoon: June – September
#:    Winter : October – January
#:    Summer : February – May
SEASON_MAP: dict[int, str] = {
    1: "Winter",
    2: "Summer", 3: "Summer", 4: "Summer", 5: "Summer",
    6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Winter", 11: "Winter", 12: "Winter",
}

#: Primary attribution windows (days, looking backward from FCO date).
PRIMARY_WINDOWS_DAYS: tuple[int, ...] = (1, 3, 7)
#: Fallback window used only when no primary window has coverage.
FALLBACK_WINDOW_DAYS: int = 14

#: Chemistry feature set used for similarity fingerprinting.
CHEM_FINGERPRINT_FEATURES: tuple[str, ...] = (
    "k_percent", "mg_percent", "nacl_percent",
    "so4_percent", "moisture_percent",
)

#: Primary chemistry-fingerprint window (3 days, per spec).
CHEM_FINGERPRINT_WINDOW_DAYS: int = 3
#: Progressive fallback chemistry windows for FCO rows whose 3d window
#: is empty.  Bumps confidence reporting only — same algorithm.
CHEM_FINGERPRINT_FALLBACK_WINDOWS_DAYS: tuple[int, ...] = (7, 14)

#: Number of dominant upstream contributors to attribute per FCO row.
TOP_K_INFLUENCERS: int = 3

#: Suspicious-recovery threshold (%).  Per spec, recovery >100 % is NOT
#: automatically impossible (concentration effects, moisture removal,
#: K↔K2O conversion, rolling averaging can all inflate it).  Only
#: values strictly above 150 % are flagged as physically suspicious.
SUSPICIOUS_K_RECOVERY_THRESHOLD: float = 150.0

#: Inverse-distance epsilon to avoid div-by-zero in influence weights.
INFLUENCE_DISTANCE_EPS: float = 0.05

#: Maximum rows in the .xlsx export sister of the dataset (spec).
EXCEL_DATASET_ROW_CAP: int = 2000

LOGGER_NAME: str = "temporal_process_attribution"


# ──────────────────────────────────────────────────────────────────────
#  LOGGING
# ──────────────────────────────────────────────────────────────────────


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


# ──────────────────────────────────────────────────────────────────────
#  STEP A — ADVANCED DATE NORMALIZATION
# ──────────────────────────────────────────────────────────────────────


def _parse_one_date(value, batch_hint: str | None) -> pd.Timestamp:
    """Parse a single date cell across heterogeneous source formats.

    Handles:
        * pandas/datetime objects (already parsed)
        * ISO  ``YYYY-MM-DD``
        * European ``DD/MM/YYYY`` and ``DD-MM-YYYY``
        * US ``MM/DD/YYYY``
        * Excel serial numbers (1900-based)
        * Numeric strings, mixed separators, padding

    Resolves the day-first / month-first ambiguity using the batch_id's
    encoded month (``NNN/YY/MM``) as a tiebreaker whenever available.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return pd.NaT
    if isinstance(value, (pd.Timestamp, datetime, np.datetime64)):
        return pd.Timestamp(value)

    s = str(value).strip()
    if not s or s.lower() in ("nan", "nat", "none", "null", "-", "--", "—"):
        return pd.NaT

    # Excel serial number (numeric, 1900-based)
    try:
        as_float = float(s)
        # Reasonable Excel-serial range for 1992-01-01 … 2065-12-31
        if 33500 <= as_float <= 60500:
            return pd.Timestamp("1899-12-30") + pd.Timedelta(days=as_float)
    except (ValueError, TypeError):
        pass

    # Extract batch-encoded month for tiebreak
    batch_month: int | None = None
    batch_year: int | None = None
    if batch_hint:
        bh = str(batch_hint)
        import re
        m = re.match(r"^\s*(\d{3})\s*/\s*(\d{2})\s*/\s*(\d{2})\s*$", bh)
        if m:
            yy, mm = int(m.group(2)), int(m.group(3))
            if 1 <= mm <= 12:
                batch_month = mm
                batch_year = 2000 + yy if yy < 80 else 1900 + yy

    # Try day-first and month-first parses; score against batch hint.
    candidates: list[tuple[int, pd.Timestamp]] = []
    for dayfirst in (True, False):
        d = pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)
        if pd.isna(d):
            continue
        score = 1  # baseline
        if batch_month and d.month == batch_month:
            score += 10
        if batch_year and d.year == batch_year:
            score += 5
        if 1990 < d.year < 2100:
            score += 1
        candidates.append((score, d))

    if not candidates:
        return pd.NaT
    candidates.sort(key=lambda x: -x[0])
    return candidates[0][1]


def normalize_dates(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Build the ``normalized_date`` column and date-validation flags.

    Adds:
        * ``normalized_date`` (datetime64 or NaT)
        * ``invalid_date_flag``       (1 if year ∉ [VALID_YEAR_MIN, MAX])
        * ``future_date_flag``        (1 if date > today)
        * ``date_normalization_method`` (audit trail)
    """
    df = df.copy()

    # Source: the master ``date`` column.  We re-parse anyway so this
    # module is self-sufficient if the input ever changes format.
    raw_date = df.get("date", pd.Series(pd.NaT, index=df.index))
    batch = df.get("batch_id", pd.Series([None] * len(df), index=df.index))

    # First, try a fast vectorized parse (covers ~all clean rows).
    fast = pd.to_datetime(raw_date, errors="coerce", dayfirst=True)
    method = pd.Series(
        np.where(fast.notna(), "vectorized_dayfirst", "needs_repair"),
        index=df.index, dtype="string",
    )

    # Per-row repair only for the misses (cheap on ~7826 rows).
    needs_repair_mask = fast.isna()
    repaired = fast.copy()
    for idx in df.index[needs_repair_mask]:
        v = raw_date.iat[df.index.get_loc(idx)] if False else df.at[idx, "date"]
        b = df.at[idx, "batch_id"] if "batch_id" in df.columns else None
        parsed = _parse_one_date(v, b)
        if pd.notna(parsed):
            repaired.at[idx] = parsed
            method.at[idx] = "repaired"

    repaired = pd.to_datetime(repaired, errors="coerce")

    # Year-range validation
    year = repaired.dt.year
    year_ok = (year >= VALID_YEAR_MIN) & (year <= VALID_YEAR_MAX)

    df["normalized_date"] = repaired.where(year_ok.fillna(False), pd.NaT)
    df["invalid_date_flag"] = (
        (~year_ok.fillna(False)) | repaired.isna()
    ).fillna(True).astype(bool).astype(int)
    method = method.where(year_ok.fillna(False), "invalid_year")
    df["date_normalization_method"] = method

    # Future-date check (purely defensive — none expected in the data)
    today = pd.Timestamp.today().normalize()
    df["future_date_flag"] = (
        df["normalized_date"].notna()
        & (df["normalized_date"] > today)
    ).astype(int)

    n_valid = int(df["normalized_date"].notna().sum())
    n_invalid = int((df["invalid_date_flag"] == 1).sum())
    n_future = int(df["future_date_flag"].sum())
    n_repaired = int((method == "repaired").sum())
    logger.info("  Date normalization — valid: %d  invalid: %d  "
                "future: %d  repaired-per-row: %d",
                n_valid, n_invalid, n_future, n_repaired)
    return df


# ──────────────────────────────────────────────────────────────────────
#  STEP A (cont.) — TEMPORAL FEATURE RECOMPUTATION
# ──────────────────────────────────────────────────────────────────────


def recompute_temporal_features(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Build ``recomputed_*`` time features from ``normalized_date``.

    Adds:
        * ``recomputed_year`` / ``recomputed_month`` / ``recomputed_quarter``
        * ``recomputed_week_of_year``
        * ``recomputed_fiscal_year``  ("YYYY-YYYY", Apr–Mar)
        * ``recomputed_season``       (Summer / Monsoon / Winter, per spec)
        * ``fiscal_year_mismatch_flag`` (vs master ``fiscal_year``)
    """
    df = df.copy()
    nd = df["normalized_date"]

    df["recomputed_year"] = nd.dt.year.astype("Int64")
    df["recomputed_month"] = nd.dt.month.astype("Int64")
    df["recomputed_quarter"] = nd.dt.quarter.astype("Int64")
    df["recomputed_week_of_year"] = nd.dt.isocalendar().week.astype("Int64")

    # Indian fiscal year: starts April
    months = df["recomputed_month"]
    years = df["recomputed_year"]
    fy_start = years.where(months >= 4, years - 1)
    df["recomputed_fiscal_year"] = pd.Series(
        [
            f"{int(s)}-{int(s) + 1}" if pd.notna(s) else pd.NA
            for s in fy_start
        ],
        index=df.index, dtype="string",
    )
    df["recomputed_season"] = (
        df["recomputed_month"].map(SEASON_MAP).astype("string")
    )

    # Compare with master fiscal_year column (if present)
    if "fiscal_year" in df.columns:
        master_fy = df["fiscal_year"].astype("string")
        recomp_fy = df["recomputed_fiscal_year"]
        df["fiscal_year_mismatch_flag"] = (
            master_fy.notna()
            & recomp_fy.notna()
            & (master_fy != recomp_fy)
        ).fillna(False).astype(bool).astype(int)
    else:
        df["fiscal_year_mismatch_flag"] = 0

    n_seasons = df["recomputed_season"].value_counts(dropna=False).to_dict()
    n_mismatch = int(df["fiscal_year_mismatch_flag"].sum())
    logger.info("  Recomputed seasons: %s", n_seasons)
    logger.info("  Fiscal-year mismatch rows: %d", n_mismatch)
    return df


# ──────────────────────────────────────────────────────────────────────
#  STEP D — ENVIRONMENTAL INTEGRATION
# ──────────────────────────────────────────────────────────────────────


def integrate_environmental(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Preserve rainfall as NaN and add ``rainfall_missing_flag``.

    Missing rainfall is NOT treated as zero — that would bias every
    monsoon-impact metric.  The flag is the proper representation.
    Seasonal indicator (one-hot-style) added for downstream KPI work.
    """
    df = df.copy()
    if "rainfall" not in df.columns:
        df["rainfall"] = np.nan
    df["rainfall_missing_flag"] = df["rainfall"].isna().astype(int)

    # Seasonal indicators (1/0) — derived from recomputed season.
    # Cast through a plain bool series to avoid masked-array NA->int issues.
    season = df.get("recomputed_season", pd.Series(pd.NA, index=df.index))
    df["is_monsoon"] = (season == "Monsoon").fillna(False).astype(bool).astype(int)
    df["is_summer"] = (season == "Summer").fillna(False).astype(bool).astype(int)
    df["is_winter"] = (season == "Winter").fillna(False).astype(bool).astype(int)

    n_miss = int(df["rainfall_missing_flag"].sum())
    logger.info("  Environmental — rainfall_missing: %d / %d rows",
                n_miss, len(df))
    return df


# ──────────────────────────────────────────────────────────────────────
#  WINDOW SLICING HELPERS
# ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _StagePool:
    """Per-stage upstream pool, pre-sorted by ``normalized_date``."""
    stage: str
    frame: pd.DataFrame
    dates_np: np.ndarray  # numpy datetime64[ns]


def _build_stage_pools(
    df: pd.DataFrame,
) -> dict[str, _StagePool]:
    """Build the per-upstream-stage sorted pools (date-only rows)."""
    pools: dict[str, _StagePool] = {}
    for stage in UPSTREAM_STAGES:
        sub = df[(df["process_stage"] == stage)
                 & df["normalized_date"].notna()].copy()
        sub = sub.sort_values("normalized_date").reset_index(drop=True)
        pools[stage] = _StagePool(
            stage=stage,
            frame=sub,
            dates_np=sub["normalized_date"].values.astype("datetime64[ns]"),
        )
    return pools


def _window_slice(pool: _StagePool, fco_date: pd.Timestamp,
                  window_days: int) -> pd.DataFrame:
    """Return rows in ``pool`` whose date ∈ [fco_date - W, fco_date)."""
    if pd.isna(fco_date):
        return pool.frame.iloc[0:0]
    end = np.datetime64(fco_date)
    start = end - np.timedelta64(window_days, "D")
    lo = int(np.searchsorted(pool.dates_np, start, side="left"))
    hi = int(np.searchsorted(pool.dates_np, end, side="left"))
    return pool.frame.iloc[lo:hi]


# ──────────────────────────────────────────────────────────────────────
#  STEP C — AGGREGATED PROCESS FEATURES (per upstream window)
# ──────────────────────────────────────────────────────────────────────


def _safe_stat(series: pd.Series, fn: str) -> float:
    """Numeric-safe stat over a series, returning NaN on empty input."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if s.empty:
        return float("nan")
    if fn == "mean":
        return float(s.mean())
    if fn == "std":
        return float(s.std(ddof=0))
    if fn == "max":
        return float(s.max())
    if fn == "min":
        return float(s.min())
    if fn == "count":
        return float(len(s))
    if fn == "cv":
        mu = float(s.mean())
        return float(s.std(ddof=0)) / mu if mu != 0 else float("nan")
    raise ValueError(f"unknown stat {fn}")


def aggregate_window_features(
    fco_date: pd.Timestamp,
    stage_pools: dict[str, _StagePool],
    window_days: int,
) -> dict[str, float]:
    """Build the spec-required per-window aggregated upstream features.

    Returned keys carry the window suffix so the same call signature
    works for 1d / 3d / 7d / 14d.  Empty windows yield NaN values (per
    spec: never inject artificial zeros).
    """
    suffix = f"{window_days}d"
    out: dict[str, float] = {}

    # ── Mix Salt ────────────────────────────────────────────────────
    mix_slice = _window_slice(stage_pools["Mix Salt"], fco_date, window_days)
    out[f"n_mixsalt_{suffix}"] = float(len(mix_slice))
    out[f"avg_mixsalt_k_{suffix}"] = _safe_stat(mix_slice.get("k_percent"), "mean")
    out[f"avg_mixsalt_mg_{suffix}"] = _safe_stat(mix_slice.get("mg_percent"), "mean")
    out[f"avg_mixsalt_nacl_{suffix}"] = _safe_stat(mix_slice.get("nacl_percent"), "mean")
    out[f"avg_mixsalt_cl_{suffix}"] = _safe_stat(mix_slice.get("cl_percent"), "mean")
    out[f"avg_mixsalt_so4_{suffix}"] = _safe_stat(mix_slice.get("so4_percent"), "mean")
    out[f"std_mixsalt_nacl_{suffix}"] = _safe_stat(mix_slice.get("nacl_percent"), "std")
    out[f"max_mixsalt_cl_{suffix}"] = _safe_stat(mix_slice.get("cl_percent"), "max")
    out[f"cv_mixsalt_k_{suffix}"] = _safe_stat(mix_slice.get("k_percent"), "cv")

    # ── Mother Liquor ───────────────────────────────────────────────
    ml_slice = _window_slice(stage_pools["Mother Liquor"], fco_date, window_days)
    out[f"n_ml_{suffix}"] = float(len(ml_slice))
    out[f"avg_ml_specific_gravity_{suffix}"] = _safe_stat(
        ml_slice.get("specific_gravity"), "mean")
    out[f"avg_ml_k_{suffix}"] = _safe_stat(ml_slice.get("k_percent"), "mean")
    out[f"avg_ml_mg_{suffix}"] = _safe_stat(ml_slice.get("mg_percent"), "mean")
    out[f"avg_ml_nacl_{suffix}"] = _safe_stat(ml_slice.get("nacl_percent"), "mean")
    out[f"ml_variability_index_{suffix}"] = _safe_stat(
        ml_slice.get("k_percent"), "cv")

    # ── NaCl Stream ─────────────────────────────────────────────────
    na_slice = _window_slice(stage_pools["NaCl Stream"], fco_date, window_days)
    out[f"n_nacl_{suffix}"] = float(len(na_slice))
    out[f"avg_nacl_rejection_{suffix}"] = _safe_stat(
        na_slice.get("nacl_percent"), "mean")
    out[f"nacl_process_variability_{suffix}"] = _safe_stat(
        na_slice.get("nacl_percent"), "cv")

    return out


def _select_window_for_attribution(
    fco_date: pd.Timestamp,
    stage_pools: dict[str, _StagePool],
) -> tuple[int, int]:
    """Pick the *smallest* window that yields any upstream coverage.

    Searches 1d → 3d → 7d primaries, then 14d fallback.  Returns
    ``(chosen_window_days, total_upstream_rows_in_window)``.  When no
    window has any coverage, returns ``(0, 0)``.
    """
    if pd.isna(fco_date):
        return 0, 0
    for w in PRIMARY_WINDOWS_DAYS:
        n = sum(len(_window_slice(p, fco_date, w)) for p in stage_pools.values())
        if n > 0:
            return w, n
    n14 = sum(
        len(_window_slice(p, fco_date, FALLBACK_WINDOW_DAYS))
        for p in stage_pools.values()
    )
    if n14 > 0:
        return FALLBACK_WINDOW_DAYS, n14
    return 0, 0


# ──────────────────────────────────────────────────────────────────────
#  PROCESS STABILITY / DRIFT FEATURES
# ──────────────────────────────────────────────────────────────────────


def _compute_stability_features(
    fco_date: pd.Timestamp,
    stage_pools: dict[str, _StagePool],
) -> dict[str, float]:
    """Per-FCO process-stability / impurity-variability / drift scores.

    All computed inside the rolling 7-day upstream window:

        * ``rolling_process_stability``  =  1 / (1 + mean CV of K across
                                              Mix Salt + ML + NaCl)
        * ``impurity_variability_index``  =  mean CV of NaCl% +
                                              insoluble% across Mix Salt
        * ``process_drift_score``         =  signed slope of Mix Salt K
                                              over the 7-day window
                                              normalized by mean K
    """
    out: dict[str, float] = {
        "rolling_process_stability": float("nan"),
        "impurity_variability_index": float("nan"),
        "process_drift_score": float("nan"),
    }
    if pd.isna(fco_date):
        return out

    cvs_k: list[float] = []
    for stage in UPSTREAM_STAGES:
        sl = _window_slice(stage_pools[stage], fco_date, 7)
        cv = _safe_stat(sl.get("k_percent"), "cv")
        if not np.isnan(cv):
            cvs_k.append(cv)
    if cvs_k:
        out["rolling_process_stability"] = round(
            1.0 / (1.0 + float(np.mean(np.abs(cvs_k)))), 4,
        )

    mix = _window_slice(stage_pools["Mix Salt"], fco_date, 7)
    cv_nacl = _safe_stat(mix.get("nacl_percent"), "cv")
    cv_insol = _safe_stat(mix.get("insoluble_percent"), "cv")
    impurity_cvs = [v for v in (cv_nacl, cv_insol) if not np.isnan(v)]
    if impurity_cvs:
        out["impurity_variability_index"] = round(
            float(np.mean(np.abs(impurity_cvs))), 4,
        )

    # Drift: linear-fit slope of Mix Salt K over 7d, normalized by mean
    if len(mix) >= 3 and "k_percent" in mix.columns:
        x = (pd.to_datetime(mix["normalized_date"]) - fco_date).dt.days.values
        y = pd.to_numeric(mix["k_percent"], errors="coerce").values
        mask = ~np.isnan(y) & ~np.isnan(x)
        if mask.sum() >= 2:
            xv, yv = x[mask].astype(float), y[mask]
            if np.std(xv) > 0:
                slope, _ = np.polyfit(xv, yv, 1)
                mu = float(np.mean(yv))
                if mu != 0:
                    out["process_drift_score"] = round(slope / mu, 5)
    return out


# ──────────────────────────────────────────────────────────────────────
#  STEP E — CHEMICAL FINGERPRINT ATTRIBUTION
# ──────────────────────────────────────────────────────────────────────


def _fit_global_chem_scaler(
    df: pd.DataFrame,
) -> tuple[StandardScaler, pd.Series, np.ndarray]:
    """Fit a single ``StandardScaler`` on all upstream chemistry rows.

    Returns
    -------
    (scaler, col_means, identity_z)
        ``scaler`` is fit on the upstream chemistry block (with NaN
        replaced by column means).  ``col_means`` is the per-feature
        mean used as the NaN substitute (preserved for re-use when
        transforming individual FCO rows).  ``identity_z`` is the
        z-vector of the all-means row (used as a graceful fallback for
        completely-NaN inputs).
    """
    up = df[df["process_stage"].isin(UPSTREAM_STAGES)]
    chem = up[list(CHEM_FINGERPRINT_FEATURES)].apply(
        pd.to_numeric, errors="coerce",
    )
    col_means = chem.mean()
    chem_filled = chem.fillna(col_means).fillna(0.0)
    scaler = StandardScaler()
    scaler.fit(chem_filled.values)
    identity_z = scaler.transform(col_means.fillna(0.0).values.reshape(1, -1))[0]
    return scaler, col_means, identity_z


def _transform_chem(
    frame: pd.DataFrame,
    scaler: StandardScaler,
    col_means: pd.Series,
) -> np.ndarray:
    """Project a frame's chemistry columns into the global z-space."""
    chem = frame[list(CHEM_FINGERPRINT_FEATURES)].apply(
        pd.to_numeric, errors="coerce",
    )
    chem_filled = chem.fillna(col_means).fillna(0.0)
    return scaler.transform(chem_filled.values)


def compute_chemical_fingerprint_similarity(
    fco_row: pd.Series,
    upstream_pool: pd.DataFrame,
    scaler: StandardScaler,
    col_means: pd.Series,
) -> pd.DataFrame:
    """Return ``upstream_pool`` ranked by Euclidean distance in z-space.

    The returned frame has the original columns plus a new
    ``chem_distance`` column, sorted ascending.  Returns an empty
    DataFrame if ``upstream_pool`` is empty.
    """
    if upstream_pool.empty:
        return upstream_pool.iloc[0:0].assign(chem_distance=[])

    fco_z = _transform_chem(fco_row.to_frame().T, scaler, col_means)  # (1, F)
    up_z = _transform_chem(upstream_pool, scaler, col_means)          # (N, F)
    dists = cdist(fco_z, up_z, metric="euclidean")[0]
    out = upstream_pool.copy()
    out["chem_distance"] = dists
    return out.sort_values("chem_distance", kind="stable")


# ──────────────────────────────────────────────────────────────────────
#  STEP B — MAIN ATTRIBUTION ENGINE
# ──────────────────────────────────────────────────────────────────────


def build_temporal_attribution_engine(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build per-FCO temporal attribution features.

    Returns
    -------
    (df_enriched, attribution_features)
        ``df_enriched`` is the input frame with the attribution
        columns merged onto every FCO row (and Granules rows inheriting
        FCO context — see spec).  ``attribution_features`` is the
        per-FCO-only frame used to build the reports.
    """
    df = df.copy()
    stage_pools = _build_stage_pools(df)
    scaler, col_means, _ = _fit_global_chem_scaler(df)

    fco_mask = df["process_stage"] == TARGET_STAGE
    fco = df[fco_mask].copy()
    logger.info("  Attribution targets: %d FCO DRY SOPM rows", len(fco))

    records: list[dict] = []
    for idx, row in fco.iterrows():
        fco_date = row["normalized_date"]
        rec: dict = {
            "row_uid": row["row_uid"],
            "normalized_date": fco_date,
        }

        # ── Window aggregations (1d / 3d / 7d / 14d fallback) ────────
        for w in PRIMARY_WINDOWS_DAYS:
            rec.update(aggregate_window_features(fco_date, stage_pools, w))
        rec.update(aggregate_window_features(
            fco_date, stage_pools, FALLBACK_WINDOW_DAYS,
        ))

        # ── Chosen window (smallest with coverage) ──────────────────
        chosen_w, _n_in_window = _select_window_for_attribution(
            fco_date, stage_pools,
        )
        rec["chosen_attribution_window_days"] = chosen_w
        rec["chosen_attribution_window_used_fallback"] = int(
            chosen_w == FALLBACK_WINDOW_DAYS
        )
        rec["invalid_attribution_window_flag"] = int(chosen_w == 0)

        # ── Stability / drift (always 7-day reference) ──────────────
        rec.update(_compute_stability_features(fco_date, stage_pools))

        # ── Chemical fingerprint attribution ────────────────────────
        chem_window_used = 0
        ranked = pd.DataFrame()
        if pd.notna(fco_date):
            for w in (CHEM_FINGERPRINT_WINDOW_DAYS,
                      *CHEM_FINGERPRINT_FALLBACK_WINDOWS_DAYS):
                combined = pd.concat(
                    [_window_slice(p, fco_date, w) for p in stage_pools.values()],
                    ignore_index=True,
                )
                if not combined.empty:
                    ranked = compute_chemical_fingerprint_similarity(
                        row, combined, scaler, col_means,
                    )
                    chem_window_used = w
                    break

        rec["chem_fingerprint_window_days"] = chem_window_used
        rec["chem_fingerprint_pool_size"] = int(len(ranked))

        # Top-K with normalized inverse-distance weights
        top_dists: list[float] = []
        for k in range(1, TOP_K_INFLUENCERS + 1):
            if k <= len(ranked):
                hit = ranked.iloc[k - 1]
                rec[f"dominant_upstream_batch_{k}"] = (
                    None if pd.isna(hit.get("batch_id"))
                    else str(hit.get("batch_id"))
                )
                rec[f"dominant_upstream_stage_{k}"] = str(hit.get("process_stage"))
                rec[f"dominant_upstream_row_uid_{k}"] = str(hit.get("row_uid"))
                rec[f"dominant_upstream_date_{k}"] = hit.get("normalized_date")
                rec[f"dominant_upstream_distance_{k}"] = float(hit["chem_distance"])
                top_dists.append(float(hit["chem_distance"]))
            else:
                rec[f"dominant_upstream_batch_{k}"] = None
                rec[f"dominant_upstream_stage_{k}"] = None
                rec[f"dominant_upstream_row_uid_{k}"] = None
                rec[f"dominant_upstream_date_{k}"] = pd.NaT
                rec[f"dominant_upstream_distance_{k}"] = np.nan

        # Normalized inverse-distance influence weights
        if top_dists:
            inv = np.array([1.0 / (d + INFLUENCE_DISTANCE_EPS) for d in top_dists])
            weights = inv / inv.sum()
            for k in range(1, TOP_K_INFLUENCERS + 1):
                if k <= len(weights):
                    rec[f"influence_weight_{k}"] = round(float(weights[k - 1]), 4)
                else:
                    rec[f"influence_weight_{k}"] = np.nan
            mean_d = float(np.mean(top_dists))
            rec["process_influence_confidence_score"] = round(
                1.0 / (1.0 + mean_d), 4,
            )
        else:
            for k in range(1, TOP_K_INFLUENCERS + 1):
                rec[f"influence_weight_{k}"] = np.nan
            rec["process_influence_confidence_score"] = np.nan

        records.append(rec)

    attribution = pd.DataFrame(records)

    # Merge attribution onto the master frame.  FCO rows get their own
    # attribution rows; Granules rows inherit the temporally-nearest
    # FCO attribution within ±7 days (per spec: Granules inherits FCO
    # influence context but does not dominate attribution logic).
    df_out = df.merge(attribution, on=["row_uid", "normalized_date"],
                      how="left")

    df_out = _inherit_fco_attribution_for_granules(df_out, attribution, logger)

    n_with_attr = int(df_out.loc[df_out["process_stage"] == TARGET_STAGE,
                                  "process_influence_confidence_score"].notna().sum())
    logger.info("  FCO rows with chemical-fingerprint attribution: %d / %d",
                n_with_attr, int(fco_mask.sum()))
    return df_out, attribution


def _inherit_fco_attribution_for_granules(
    df: pd.DataFrame,
    attribution: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Copy the nearest FCO attribution onto Granules rows (within ±7d)."""
    df = df.copy()
    gran = df[df["process_stage"] == PHYSICAL_FORM_STAGE].copy()
    if gran.empty or attribution.empty:
        return df

    fco_attr = (
        attribution.dropna(subset=["normalized_date"])
        .sort_values("normalized_date")
        .reset_index(drop=True)
    )
    fco_dates = fco_attr["normalized_date"].values.astype("datetime64[ns]")
    if len(fco_dates) == 0:
        return df

    attr_cols = [c for c in attribution.columns
                 if c not in ("row_uid", "normalized_date")]

    n_inherited = 0
    for idx, row in gran.iterrows():
        d = row["normalized_date"]
        if pd.isna(d):
            continue
        pos = int(np.searchsorted(fco_dates, np.datetime64(d), side="left"))
        candidates = []
        if pos > 0:
            candidates.append(pos - 1)
        if pos < len(fco_dates):
            candidates.append(pos)
        if not candidates:
            continue
        best_i = min(
            candidates,
            key=lambda i: abs((fco_attr.iloc[i]["normalized_date"] - d).days),
        )
        gap = abs((fco_attr.iloc[best_i]["normalized_date"] - d).days)
        if gap > 7:
            continue
        for c in attr_cols:
            df.at[idx, c] = fco_attr.iloc[best_i][c]
        n_inherited += 1

    logger.info("  Granules rows inherited FCO attribution context: %d",
                n_inherited)
    return df


# ──────────────────────────────────────────────────────────────────────
#  STEP F + G — MASS BALANCE & TEMPORAL KPIs
# ──────────────────────────────────────────────────────────────────────


def _safe_div(num, den):
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    out = num / den.where((den != 0) & den.notna() & np.isfinite(den), other=np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


#: K → K2O molar conversion (K mass fraction within K2O ≈ 0.8302).
#: Used to compute a *mass-equivalent* interpretation of the recovery
#: KPI alongside the literal spec formula.
K2O_TO_K_MASS_FRACTION: float = (2 * 39.098) / 94.195  # ≈ 0.8302


def validate_mass_balance_and_kpis(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Compute rolling mass-balance KPIs and the suspicious-recovery flag.

    The KPIs are populated on every FCO (and inherited Granules) row.

    Per spec, recovery >150 % is flagged via
    ``impossible_temporal_order_flag`` and a *cleaned* KPI variant is
    stored alongside the *raw* value.  We additionally expose a
    K-mass-equivalent variant (FCO K mass / Mix-Salt K mass) for
    downstream physical interpretation, since the literal formula
    structurally inflates values into the 200-300 % band even after
    proper K↔K2O accounting (purification concentrates K).
    """
    df = df.copy()

    # Rolling potassium recovery: (FCO K2O / 7d-avg Mix Salt K) × 100
    # (literal spec formula — concentration-ratio interpretation).
    df["rolling_potassium_recovery_index"] = _safe_div(
        df.get("k2o_percent"), df.get("avg_mixsalt_k_7d"),
    ) * 100.0
    df["rolling_potassium_recovery_index"] = (
        df["rolling_potassium_recovery_index"].round(3)
    )

    # Mass-equivalent variant: convert FCO K2O → K mass before dividing
    # by raw Mix-Salt K.  This is a more physically meaningful number
    # but still a *concentration ratio* (no per-batch tonnage available).
    df["rolling_potassium_recovery_k_equivalent_pct"] = (
        _safe_div(
            df.get("k2o_percent") * K2O_TO_K_MASS_FRACTION,
            df.get("avg_mixsalt_k_7d"),
        ) * 100.0
    ).round(3)

    # Rolling NaCl removal: ((7d-avg mix NaCl − FCO NaCl) / 7d-avg mix NaCl) × 100
    df["rolling_nacl_removal"] = _safe_div(
        df.get("avg_mixsalt_nacl_7d") - df.get("nacl_percent"),
        df.get("avg_mixsalt_nacl_7d"),
    ) * 100.0
    df["rolling_nacl_removal"] = df["rolling_nacl_removal"].round(3)

    # Rolling impurity trend: 7d-avg of Mix Salt insoluble + chloride
    df["rolling_impurity_trend"] = pd.concat(
        [pd.to_numeric(df.get("avg_mixsalt_cl_7d"), errors="coerce"),
         pd.to_numeric(df.get("std_mixsalt_nacl_7d"), errors="coerce")],
        axis=1,
    ).mean(axis=1).round(4)

    # Process consistency: 1 − std(rolling_process_stability subset)
    df["process_consistency_score"] = df["rolling_process_stability"]

    # ── Suspicious-recovery flag (>150% per spec) ────────────────────
    suspicious = df["rolling_potassium_recovery_index"] > SUSPICIOUS_K_RECOVERY_THRESHOLD
    df["impossible_temporal_order_flag"] = suspicious.fillna(False).astype(int)

    # Preserve raw + add cleaned variant
    df["rolling_potassium_recovery_index_raw"] = df["rolling_potassium_recovery_index"]
    df["rolling_potassium_recovery_index_cleaned"] = (
        df["rolling_potassium_recovery_index"].where(~suspicious, np.nan)
    )

    # Sanitize chemistry ratios that may have come along from earlier stages
    for c in ("mg_k_ratio", "so4_cl_ratio",
              "rolling_potassium_recovery_index", "rolling_nacl_removal"):
        if c in df.columns:
            df[c] = df[c].replace([np.inf, -np.inf], np.nan)

    n_susp = int(df["impossible_temporal_order_flag"].sum())
    n_recov = int(df["rolling_potassium_recovery_index"].notna().sum())
    n_nacl = int(df["rolling_nacl_removal"].notna().sum())
    logger.info("  Mass-balance KPIs — recovery rows: %d, "
                "nacl-removal rows: %d, suspicious-recovery flags: %d",
                n_recov, n_nacl, n_susp)
    return df


def attach_seasonal_kpis(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Broadcast per-season aggregates of the rolling KPIs onto each row.

    Seasonal aggregations intentionally use the *raw* recovery value
    (and the K-equivalent variant) because the cleaned column drops
    nearly all rows above the 150 % spec threshold — which would wipe
    out the very seasonal pattern we are trying to characterise.
    Downstream consumers who need mass-balance-clean KPIs can still
    use the ``*_cleaned`` columns directly.
    """
    df = df.copy()
    metric_cols = (
        "rolling_potassium_recovery_index",
        "rolling_potassium_recovery_k_equivalent_pct",
        "rolling_potassium_recovery_index_cleaned",
        "rolling_nacl_removal",
        "process_influence_confidence_score",
    )
    season_col = "recomputed_season"

    if season_col not in df.columns:
        return df

    grp = df.groupby(season_col, dropna=False)
    avail = [c for c in metric_cols if c in df.columns]
    season_means = grp[avail].mean().round(4).reset_index()
    season_means = season_means.rename(columns={
        c: f"season_mean_{c}" for c in avail
    })
    df = df.merge(season_means, on=season_col, how="left")

    # Monsoon-impact = relative deviation of monsoon recovery vs annual
    # (uses RAW recovery so the metric is populated across all seasons).
    overall_recov = pd.to_numeric(
        df["rolling_potassium_recovery_index"], errors="coerce",
    ).mean()
    monsoon_recov = pd.to_numeric(
        df.loc[df[season_col] == "Monsoon",
               "rolling_potassium_recovery_index"], errors="coerce",
    ).mean()
    if pd.notna(overall_recov) and overall_recov != 0:
        impact = (monsoon_recov - overall_recov) / overall_recov
        df["monsoon_process_impact_pct"] = round(float(impact) * 100.0, 3)
    else:
        df["monsoon_process_impact_pct"] = np.nan

    # Seasonal process efficiency = per-row broadcast of the season's
    # mean raw K recovery (concentration-ratio interpretation).
    df["seasonal_process_efficiency"] = (
        df["season_mean_rolling_potassium_recovery_index"]
    )

    monsoon_val = df["monsoon_process_impact_pct"].iloc[0] \
        if "monsoon_process_impact_pct" in df.columns else "n/a"
    logger.info("  Seasonal KPIs broadcast.  "
                "Monsoon impact vs overall: %s %%", monsoon_val)
    return df


# ──────────────────────────────────────────────────────────────────────
#  STEP H — STRUCTURAL VALIDATION
# ──────────────────────────────────────────────────────────────────────


def validate_temporal_engine(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> dict[str, int]:
    """Validate temporal attribution structure; return issue counts.

    The engine's design rules out most failure modes by construction
    (windows are strictly backward-looking, FCO/Granules are excluded
    from the upstream pool, etc.) but we still check defensively.
    """
    issues = {
        "invalid_dates": int(df["invalid_date_flag"].sum()),
        "future_dates": int(df["future_date_flag"].sum()),
        "future_to_past_attribution": 0,
        "circular_influence": 0,
        "invalid_rolling_windows": int(
            df.get("invalid_attribution_window_flag", pd.Series(0)).fillna(0).sum()
        ),
        "impossible_recoveries": int(df["impossible_temporal_order_flag"].sum()),
        "invalid_chemistry_ratios": 0,
    }

    # Future-to-past: any dominant_upstream_date_k > normalized_date
    for k in range(1, TOP_K_INFLUENCERS + 1):
        col = f"dominant_upstream_date_{k}"
        if col not in df.columns:
            continue
        ddates = pd.to_datetime(df[col], errors="coerce")
        ndates = pd.to_datetime(df["normalized_date"], errors="coerce")
        bad = (ddates.notna() & ndates.notna() & (ddates >= ndates))
        issues["future_to_past_attribution"] += int(bad.sum())

    # Circular: any dominant_upstream_row_uid_k == row_uid
    for k in range(1, TOP_K_INFLUENCERS + 1):
        col = f"dominant_upstream_row_uid_{k}"
        if col not in df.columns:
            continue
        same = (df[col].astype("string") == df["row_uid"].astype("string"))
        issues["circular_influence"] += int(same.fillna(False).sum())

    # Invalid chemistry ratios = any of these out of plausible range
    for col, lo, hi in (
        ("mg_k_ratio", 0.0, 50.0),
        ("so4_cl_ratio", 0.0, 1000.0),
        ("rolling_nacl_removal", -5.0, 105.0),
    ):
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        bad = (s < lo) | (s > hi)
        issues["invalid_chemistry_ratios"] += int(bad.fillna(False).sum())

    logger.info("  Validation issues: %s", issues)
    return issues


# ──────────────────────────────────────────────────────────────────────
#  STEP I — REPORT BUILDERS
# ──────────────────────────────────────────────────────────────────────


def _build_influence_summary(
    df: pd.DataFrame,
    attribution: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Multi-sheet content for ``process_influence_summary.xlsx``."""
    fco = df[df["process_stage"] == TARGET_STAGE]

    n_rows = len(df)
    n_fco = len(fco)
    n_attr = int(fco["process_influence_confidence_score"].notna().sum())
    n_invalid_date = int(df["invalid_date_flag"].sum())
    n_susp = int(df["impossible_temporal_order_flag"].sum())

    overview = pd.DataFrame([
        {"metric": "total_rows_processed", "value": n_rows},
        {"metric": "total_fco_rows", "value": n_fco},
        {"metric": "fco_rows_with_attribution", "value": n_attr},
        {"metric": "attribution_coverage_pct",
         "value": round(100.0 * n_attr / n_fco, 2) if n_fco else None},
        {"metric": "mean_influence_confidence",
         "value": round(float(
             fco["process_influence_confidence_score"].mean()), 4)},
        {"metric": "median_influence_confidence",
         "value": round(float(
             fco["process_influence_confidence_score"].median()), 4)},
        {"metric": "invalid_dates_count", "value": n_invalid_date},
        {"metric": "suspicious_recovery_count", "value": n_susp},
        {"metric": "mean_rolling_potassium_recovery_raw",
         "value": round(float(
             pd.to_numeric(fco["rolling_potassium_recovery_index"],
                           errors="coerce").mean()), 3)},
        {"metric": "mean_rolling_potassium_recovery_k_equivalent",
         "value": round(float(
             pd.to_numeric(fco["rolling_potassium_recovery_k_equivalent_pct"],
                           errors="coerce").mean()), 3)},
        {"metric": "mean_rolling_potassium_recovery_cleaned",
         "value": round(float(
             pd.to_numeric(fco["rolling_potassium_recovery_index_cleaned"],
                           errors="coerce").mean()), 3)},
        {"metric": "mean_rolling_nacl_removal",
         "value": round(float(fco["rolling_nacl_removal"].mean()), 3)},
    ])

    # Seasonal distribution
    if "recomputed_season" in df.columns:
        season_dist = (
            df["recomputed_season"].value_counts(dropna=False)
            .rename_axis("season").reset_index(name="rows")
        )
        season_kpi = (
            fco.groupby("recomputed_season", dropna=False).agg(
                fco_rows=("row_uid", "count"),
                mean_recovery_raw=("rolling_potassium_recovery_index", "mean"),
                mean_recovery_k_equiv=(
                    "rolling_potassium_recovery_k_equivalent_pct", "mean"),
                mean_nacl_removal=("rolling_nacl_removal", "mean"),
                mean_influence_confidence=("process_influence_confidence_score",
                                            "mean"),
            ).round(4).reset_index()
        )
    else:
        season_dist = pd.DataFrame()
        season_kpi = pd.DataFrame()

    # Top-1 dominant-stage distribution
    if "dominant_upstream_stage_1" in fco.columns:
        top_stage = (
            fco["dominant_upstream_stage_1"].value_counts(dropna=False)
            .rename_axis("top1_stage").reset_index(name="rows")
        )
    else:
        top_stage = pd.DataFrame()

    # Confidence-score binned distribution
    bins = [-0.01, 0.20, 0.40, 0.60, 0.80, 1.01]
    labels = ["[0,0.2)", "[0.2,0.4)", "[0.4,0.6)", "[0.6,0.8)", "[0.8,1.0]"]
    conf_binned = pd.cut(fco["process_influence_confidence_score"],
                          bins=bins, labels=labels)
    conf_dist = (
        conf_binned.value_counts(dropna=False).rename_axis("confidence_bin")
        .reset_index(name="rows")
    )

    return {
        "overview": overview,
        "seasonal_distribution": season_dist,
        "seasonal_kpi": season_kpi,
        "top1_stage_distribution": top_stage,
        "confidence_distribution": conf_dist,
    }


def _build_window_report(
    attribution: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Multi-sheet content for ``attribution_window_report.xlsx``."""
    sheets: dict[str, pd.DataFrame] = {}

    for w_days in (*PRIMARY_WINDOWS_DAYS, FALLBACK_WINDOW_DAYS):
        suffix = f"{w_days}d"
        cols = [c for c in attribution.columns if c.endswith(f"_{suffix}")]
        if not cols:
            continue
        desc = (
            attribution[cols].apply(pd.to_numeric, errors="coerce")
            .describe(percentiles=[0.05, 0.25, 0.50, 0.75, 0.95]).T
            .reset_index().rename(columns={"index": "feature"})
        )
        sheets[f"window_{suffix}"] = desc

    # Chosen-window distribution + chem-fingerprint window distribution
    chosen = (
        attribution["chosen_attribution_window_days"]
        .value_counts(dropna=False).rename_axis("window_days")
        .reset_index(name="rows")
    )
    sheets["chosen_window_distribution"] = chosen

    chem = (
        attribution["chem_fingerprint_window_days"]
        .value_counts(dropna=False).rename_axis("window_days")
        .reset_index(name="rows")
    )
    sheets["chem_fingerprint_window"] = chem

    return sheets


# ──────────────────────────────────────────────────────────────────────
#  EXPORT
# ──────────────────────────────────────────────────────────────────────


def export_outputs(
    df: pd.DataFrame,
    attribution: pd.DataFrame,
    output_dir: Path,
    logger: logging.Logger,
) -> dict[str, Path]:
    """Write the five required artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. temporal_process_dataset.csv (FULL)
    csv_path = output_dir / "temporal_process_dataset.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    paths["csv"] = csv_path
    logger.info("  Wrote %s  (%d rows × %d cols)",
                csv_path.name, len(df), len(df.columns))

    # 2. temporal_process_dataset.xlsx (capped — Excel safety)
    xlsx_path = output_dir / "temporal_process_dataset.xlsx"
    cap = min(len(df), EXCEL_DATASET_ROW_CAP)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
        df.head(cap).to_excel(xw, sheet_name="temporal_dataset", index=False)
        info = pd.DataFrame([
            {"info": "row_cap_applied", "value": cap},
            {"info": "full_csv_path", "value": str(paths["csv"])},
            {"info": "total_rows_in_csv", "value": len(df)},
            {"info": "total_cols", "value": len(df.columns)},
        ])
        info.to_excel(xw, sheet_name="readme", index=False)
    paths["xlsx"] = xlsx_path
    logger.info("  Wrote %s  (capped at %d rows)", xlsx_path.name, cap)

    # 3. process_influence_summary.xlsx
    infl = _build_influence_summary(df, attribution)
    inf_path = output_dir / "process_influence_summary.xlsx"
    with pd.ExcelWriter(inf_path, engine="openpyxl") as xw:
        for sheet, frame in infl.items():
            frame.to_excel(xw, sheet_name=sheet[:31], index=False)
    paths["influence"] = inf_path
    logger.info("  Wrote %s", inf_path.name)

    # 4. attribution_window_report.xlsx
    win = _build_window_report(attribution)
    win_path = output_dir / "attribution_window_report.xlsx"
    with pd.ExcelWriter(win_path, engine="openpyxl") as xw:
        for sheet, frame in win.items():
            frame.to_excel(xw, sheet_name=sheet[:31], index=False)
    paths["window_report"] = win_path
    logger.info("  Wrote %s", win_path.name)

    return paths


# ──────────────────────────────────────────────────────────────────────
#  ORCHESTRATION
# ──────────────────────────────────────────────────────────────────────


def main(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Run the temporal-process-attribution pipeline end-to-end."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "temporal_process_log.txt"
    logger = _setup_logger(log_path)
    t0 = datetime.now()

    logger.info("=" * 72)
    logger.info("TEMPORAL PROCESS ATTRIBUTION ENGINE — %s",
                t0.strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("Input  : %s", input_path)
    logger.info("Output : %s", output_dir)
    logger.info("=" * 72)

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    logger.info("STEP A — Loading linked process dataset")
    df = pd.read_csv(input_path, low_memory=False)
    logger.info("  Loaded %d rows × %d columns", len(df), len(df.columns))

    logger.info("STEP A — Advanced date normalization")
    df = normalize_dates(df, logger)

    logger.info("STEP A — Recomputing temporal features")
    df = recompute_temporal_features(df, logger)

    logger.info("STEP D — Environmental integration")
    df = integrate_environmental(df, logger)

    logger.info("STEP B/C/E — Temporal attribution engine")
    df, attribution = build_temporal_attribution_engine(df, logger)

    logger.info("STEP F/G — Mass-balance KPIs + temporal KPIs")
    df = validate_mass_balance_and_kpis(df, logger)

    logger.info("STEP G — Seasonal KPIs broadcast")
    df = attach_seasonal_kpis(df, logger)

    logger.info("STEP H — Structural validation")
    issues = validate_temporal_engine(df, logger)

    logger.info("STEP I — Writing artifacts")
    paths = export_outputs(df, attribution, output_dir, logger)

    # ── Step J — final summary log ───────────────────────────────────
    logger.info("STEP J — Summary")
    n_invalid_year = int((df["invalid_date_flag"] == 1).sum())
    n_fy_mismatch = int(df["fiscal_year_mismatch_flag"].sum())
    n_repaired = int((df["date_normalization_method"] == "repaired").sum())
    logger.info("  Dates — invalid years removed : %d", n_invalid_year)
    logger.info("  Dates — repaired-per-row      : %d", n_repaired)
    logger.info("  Fiscal-year corrections       : %d", n_fy_mismatch)

    fco = df[df["process_stage"] == TARGET_STAGE]
    n_fco = len(fco)
    n_attr = int(fco["process_influence_confidence_score"].notna().sum())
    logger.info("  Attribution coverage          : %d / %d FCO rows (%.1f%%)",
                n_attr, n_fco, 100.0 * n_attr / n_fco if n_fco else 0.0)
    logger.info("  Mean influence confidence     : %.4f",
                float(fco["process_influence_confidence_score"].mean()))

    win_dist = Counter(attribution["chosen_attribution_window_days"].fillna(0).astype(int).tolist())
    logger.info("  Chosen-window distribution    : %s", dict(win_dist))
    chem_dist = Counter(attribution["chem_fingerprint_window_days"].fillna(0).astype(int).tolist())
    logger.info("  Chem-fingerprint window dist  : %s", dict(chem_dist))

    n_susp = int(df["impossible_temporal_order_flag"].sum())
    logger.info("  Suspicious K-recovery rows    : %d", n_susp)
    logger.info("  Validation issues             : %s", issues)

    # Linkage warning roll-up
    if "weak_linkage_flag" in df.columns:
        logger.info("  (inherited) weak_linkage_flag rows: %d",
                    int(df["weak_linkage_flag"].sum()))
    if "timestamp_conflict_flag" in df.columns:
        logger.info("  (inherited) timestamp_conflict_flag rows: %d",
                    int(df["timestamp_conflict_flag"].sum()))

    elapsed = (datetime.now() - t0).total_seconds()
    logger.info("=" * 72)
    logger.info("DONE in %.2fs — artifacts:", elapsed)
    for k, p in paths.items():
        logger.info("    %-15s → %s", k, p)
    logger.info("    log              → %s", log_path)
    logger.info("=" * 72)

    return {**paths, "log": log_path}


if __name__ == "__main__":
    main()
