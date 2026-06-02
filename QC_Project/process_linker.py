"""
process_linker.py
=================

Industrial Process Linkage Engine for the Mahalaabh Potassium Schoenite
(SOPM) manufacturing pipeline.

This module is a **post-analytics** stage: it consumes the already-built
`master_analytics_dataset.csv` and reconstructs true batch-level process
continuity across the five process stages

    Mix Salt → NaCl Stream → Mother Liquor → FCO DRY SOPM → Granules

so that every row carries:

    * a stable ``process_chain_id``
    * its in-chain ``upstream_*`` / ``downstream_*`` pointers
    * a per-link ``linkage_confidence_score`` in [0, 1]
    * chain-level industrial KPIs (NaCl removal, K recovery, Mg loss to
      ML, stage-to-stage yield, process stability)
    * the four linkage-failure flags requested by the spec

Linkage layers, in priority order
---------------------------------

1. **Exact chain match** — rows sharing ``(source_year_tag, batch_id)``
   are members of the same chain.  Within a chain, every row links to
   the nearest *present* upstream/downstream stage (skipping absent
   stages but tracking the skip count). Confidence = 1.0.
2. **Cross-chain temporal match** — for rows whose chain has no
   matching upstream/downstream stage at all (orphan FCO, lone Mix
   Salt, etc.), the engine searches within the same ``source_year_tag``
   for the nearest temporally-adjacent row of the expected stage,
   inside progressively wider windows (±1d / ±3d / ±7d / ±30d).
3. **Cross-chain chemical-similarity match** — last resort.  When
   neither exact nor temporal matches succeed, the engine z-scores
   each stage's chemistry independently and uses the cross-stage
   correspondence map (e.g. Mix-Salt K ↔ FCO K2O) to pick the
   closest-profile candidate.

The module also computes the four required failure flags
(``missing_upstream_link``, ``missing_downstream_link``,
``weak_linkage_flag``, ``impossible_process_transition``,
``timestamp_conflict_flag``) and writes a five-artifact deliverable
set.

The module is intentionally self-contained: no ML training, no
dashboards, no forecasting, no clustering, no recommendation engine —
only deterministic, rule-based process-linkage reconstruction.
"""

from __future__ import annotations

import logging
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"Degrees of freedom <= 0")
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message=r"invalid value encountered")

# ──────────────────────────────────────────────────────────────────────
#  CONFIGURATION
# ──────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent
DEFAULT_INPUT = (SCRIPT_DIR / "output" / "analytics"
                 / "master_analytics_dataset.csv")
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "output" / "analytics"

#: Canonical industrial process stage order (linear, per spec).
STAGES: list[str] = [
    "Mix Salt",
    "NaCl Stream",
    "Mother Liquor",
    "FCO DRY SOPM",
    "Granules",
]
STAGE_INDEX: dict[str, int] = {s: i for i, s in enumerate(STAGES)}
STAGE_SHORT: dict[str, str] = {
    "Mix Salt": "mix",
    "NaCl Stream": "nacl",
    "Mother Liquor": "ml",
    "FCO DRY SOPM": "fco",
    "Granules": "gran",
}

#: Stage-native chemistry feature set (used for z-scoring inside a stage).
STAGE_CHEM_FEATURES: dict[str, list[str]] = {
    "Mix Salt": ["k_percent", "mg_percent", "nacl_percent", "so4_percent"],
    "NaCl Stream": ["k_percent", "mg_percent", "nacl_percent", "so4_percent"],
    "Mother Liquor": ["k_percent", "mg_percent", "nacl_percent",
                      "specific_gravity"],
    "FCO DRY SOPM": ["k2o_percent", "mgo_percent", "moisture_percent",
                     "nacl_percent"],
    "Granules": ["k2o_percent", "mgo_percent", "moisture_percent",
                 "bulk_density"],
}

#: Cross-stage chemistry correspondence used for similarity scoring.
#: ``(from_stage, to_stage) -> [(from_feature, to_feature), ...]``.
#: Intuition: a Mix-Salt batch with high elemental K should produce an
#: FCO/Granules batch with high K2O.  We compare z-scores in each
#: stage's own normalization space (rank-style cross-stage matching).
STAGE_CHEM_CORRESPONDENCE: dict[tuple[str, str], list[tuple[str, str]]] = {
    ("Mix Salt", "NaCl Stream"): [
        ("k_percent", "k_percent"),
        ("mg_percent", "mg_percent"),
        ("nacl_percent", "nacl_percent"),
        ("so4_percent", "so4_percent"),
    ],
    ("Mix Salt", "Mother Liquor"): [
        ("k_percent", "k_percent"),
        ("mg_percent", "mg_percent"),
        ("nacl_percent", "nacl_percent"),
    ],
    ("Mix Salt", "FCO DRY SOPM"): [
        ("k_percent", "k2o_percent"),
        ("mg_percent", "mgo_percent"),
    ],
    ("Mix Salt", "Granules"): [
        ("k_percent", "k2o_percent"),
        ("mg_percent", "mgo_percent"),
    ],
    ("NaCl Stream", "Mother Liquor"): [
        ("k_percent", "k_percent"),
        ("mg_percent", "mg_percent"),
    ],
    ("NaCl Stream", "FCO DRY SOPM"): [
        ("k_percent", "k2o_percent"),
        ("mg_percent", "mgo_percent"),
    ],
    ("NaCl Stream", "Granules"): [
        ("k_percent", "k2o_percent"),
        ("mg_percent", "mgo_percent"),
    ],
    ("Mother Liquor", "FCO DRY SOPM"): [
        ("k_percent", "k2o_percent"),
        ("mg_percent", "mgo_percent"),
    ],
    ("Mother Liquor", "Granules"): [
        ("k_percent", "k2o_percent"),
        ("mg_percent", "mgo_percent"),
    ],
    ("FCO DRY SOPM", "Granules"): [
        ("k2o_percent", "k2o_percent"),
        ("mgo_percent", "mgo_percent"),
        ("moisture_percent", "moisture_percent"),
    ],
}

#: Temporal-fallback windows.  Each tuple is
#: ``(max_days, base_confidence, day0_confidence)`` — confidence decays
#: linearly from ``day0_confidence`` at distance 0 to a floor of
#: ``base_confidence - 0.10`` at the window edge.
TEMPORAL_WINDOWS: list[tuple[int, float, float]] = [
    (1, 0.85, 0.90),
    (3, 0.70, 0.80),
    (7, 0.55, 0.65),
    (30, 0.30, 0.45),
]

#: Confidence below this counts as "weak linkage".
WEAK_LINKAGE_THRESHOLD: float = 0.50

#: Chemical-only fallback floor (no temporal info).
CHEMICAL_BASE_CONFIDENCE: float = 0.30
CHEMICAL_MAX_CONFIDENCE: float = 0.45

#: Tolerance for backward timestamps (downstream earlier than upstream).
#: Cleaned dates can wobble by a few days due to sample-vs-report drift;
#: anything beyond is flagged as ``timestamp_conflict_flag``.
TIMESTAMP_BACKWARD_TOLERANCE_DAYS: int = 5

#: Impossible-transition guards — chemistry deltas that cannot
#: physically occur between consecutive stages.
IMPOSSIBLE_TRANSITION_RULES = [
    # If Mix Salt K is high but FCO/Granules K2O is essentially zero
    # the pairing is chemically impossible.
    ("Mix Salt", "FCO DRY SOPM", "k_percent_gt", 5.0,
     "k2o_percent_lt", 1.0),
    ("Mix Salt", "Granules", "k_percent_gt", 5.0,
     "k2o_percent_lt", 1.0),
    # Final NaCl exceeding feed NaCl by a wide margin is impossible
    # (separation cannot CREATE NaCl).
    ("Mix Salt", "FCO DRY SOPM", "nacl_percent_lt", 5.0,
     "nacl_percent_gt", 30.0),
]

LOGGER_NAME = "process_linker"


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
#  STEP A — LOAD MASTER DATASET
# ──────────────────────────────────────────────────────────────────────


def load_master_dataset(
    input_path: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Read the master analytical dataset and harden its key dtypes."""
    if not input_path.exists():
        raise FileNotFoundError(f"Master dataset not found: {input_path}")
    logger.info("Loading master dataset: %s", input_path)
    df = pd.read_csv(input_path, low_memory=False)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in ("batch_id", "source_year_tag", "process_stage",
              "process_type", "source_file", "source_sheet",
              "row_uid", "global_batch_id"):
        if c in df.columns:
            df[c] = df[c].astype("string")
    logger.info("  Master shape: %d rows × %d columns",
                len(df), len(df.columns))
    return df


# ──────────────────────────────────────────────────────────────────────
#  STEP B — IDENTIFY PROCESS STAGES
# ──────────────────────────────────────────────────────────────────────


def identify_process_stages(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> dict[str, int]:
    """Validate that the expected stages are present and log their sizes."""
    counts = df["process_stage"].value_counts(dropna=False).to_dict()
    logger.info("Process stage row counts:")
    for s in STAGES:
        logger.info("  %-15s : %d", s, int(counts.get(s, 0)))
    unexpected = (set(counts) - set(STAGES)) - {None, np.nan, pd.NA}
    if unexpected:
        logger.warning("  Unexpected stages present: %s", sorted(unexpected))
    return {s: int(counts.get(s, 0)) for s in STAGES}


# ──────────────────────────────────────────────────────────────────────
#  STAGE Z-SCORE BUILDER (used by chemical similarity)
# ──────────────────────────────────────────────────────────────────────


def _build_stage_zscores(
    df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """For every stage, return a DataFrame of z-scored chemistry features.

    Output frames are indexed by row_uid and only carry the stage's
    native features (z-scored, NaNs filled with 0.0 after scaling).
    """
    out: dict[str, pd.DataFrame] = {}
    for stage, feats in STAGE_CHEM_FEATURES.items():
        sub = df[df["process_stage"] == stage]
        if sub.empty:
            out[stage] = pd.DataFrame(columns=feats)
            continue
        usable_feats = [f for f in feats if f in sub.columns]
        X = sub[usable_feats].apply(pd.to_numeric, errors="coerce")
        if X.empty or X.notna().sum().sum() == 0:
            out[stage] = pd.DataFrame(index=sub["row_uid"].values,
                                      columns=usable_feats)
            continue
        scaler = StandardScaler()
        # Fill NaN with column means before scaling to keep dimensionality
        col_means = X.mean(numeric_only=True)
        X_filled = X.fillna(col_means).fillna(0.0)
        Z = scaler.fit_transform(X_filled)
        out[stage] = pd.DataFrame(
            Z, columns=usable_feats, index=sub["row_uid"].values,
        )
    return out


# ──────────────────────────────────────────────────────────────────────
#  CHAIN ASSIGNMENT (primary linkage by year_tag + batch_id)
# ──────────────────────────────────────────────────────────────────────


def assign_process_chains(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Assign every row a stable ``process_chain_id``.

    Default chain key is ``(source_year_tag, batch_id)``.  Rows with a
    missing batch_id receive a singleton chain anchored on their
    ``row_uid`` so they remain individually traceable.
    """
    df = df.copy()
    yt = df["source_year_tag"].fillna("UNKNOWN_YR")
    bid = df["batch_id"].fillna("UNKNOWN")
    df["process_chain_id"] = ("CHN::" + yt + "::" + bid).astype("string")

    missing = df["batch_id"].isna()
    if missing.any():
        df.loc[missing, "process_chain_id"] = (
            "CHN::" + yt[missing] + "::UNK::"
            + df.loc[missing, "row_uid"].astype("string")
        )

    df["chain_position"] = df["process_stage"].map(STAGE_INDEX).astype("Int64") + 1

    n_chains = int(df["process_chain_id"].nunique())
    n_singleton = int((df.groupby("process_chain_id").size() == 1).sum())
    logger.info("Chains identified: %d (singleton: %d)", n_chains, n_singleton)
    return df


# ──────────────────────────────────────────────────────────────────────
#  STEP C — PRIMARY LINKAGE (CHAIN-WALK)
# ──────────────────────────────────────────────────────────────────────


@dataclass
class _StageRep:
    """One representative row per (chain, stage)."""
    row_uid: str
    batch_id: str | None
    date: pd.Timestamp | None
    stage: str
    n_samples: int


def _build_chain_stage_index(
    df: pd.DataFrame,
) -> dict[str, dict[int, _StageRep]]:
    """{chain_id: {stage_idx: representative}} — first sample per stage."""
    out: dict[str, dict[int, _StageRep]] = defaultdict(dict)
    grouped = df.groupby(["process_chain_id", "process_stage"], dropna=False)
    for (chain_id, stage), g in grouped:
        idx = STAGE_INDEX.get(stage)
        if idx is None:
            continue
        # Representative = earliest dated sample (most likely the
        # production date); fall back to first row if no dates exist.
        if g["date"].notna().any():
            rep_row = g.loc[g["date"].idxmin()]
        else:
            rep_row = g.iloc[0]
        out[chain_id][idx] = _StageRep(
            row_uid=str(rep_row["row_uid"]),
            batch_id=(None if pd.isna(rep_row["batch_id"])
                      else str(rep_row["batch_id"])),
            date=(None if pd.isna(rep_row["date"]) else rep_row["date"]),
            stage=str(stage),
            n_samples=int(len(g)),
        )
    return out


def build_chain_walk_links(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Populate ``upstream_*`` / ``downstream_*`` via in-chain walk."""
    df = df.copy()

    new_cols = {
        "upstream_row_uid": pd.NA,
        "upstream_stage": pd.NA,
        "upstream_batch_id": pd.NA,
        "upstream_date": pd.NaT,
        "upstream_linkage_method": pd.NA,
        "upstream_linkage_confidence": np.nan,
        "downstream_row_uid": pd.NA,
        "downstream_stage": pd.NA,
        "downstream_batch_id": pd.NA,
        "downstream_date": pd.NaT,
        "downstream_linkage_method": pd.NA,
        "downstream_linkage_confidence": np.nan,
        "stages_skipped_to_upstream": pd.NA,
        "stages_skipped_to_downstream": pd.NA,
    }
    for c, default in new_cols.items():
        df[c] = default

    df["upstream_date"] = pd.to_datetime(df["upstream_date"])
    df["downstream_date"] = pd.to_datetime(df["downstream_date"])

    chain_index = _build_chain_stage_index(df)

    # Vectorize-light: walk per chain (avg 5 stages) → cheap
    n_exact_up = 0
    n_exact_dn = 0
    for chain_id, stages in chain_index.items():
        if len(stages) < 2:
            continue
        sorted_idxs = sorted(stages.keys())
        for cur_idx, rep in stages.items():
            # Upstream
            ups = [s for s in sorted_idxs if s < cur_idx]
            if ups:
                up_idx = max(ups)
                up_rep = stages[up_idx]
                # Locate every row of this (chain, stage) — apply to all
                # rows since they share the same stage representative.
                mask = ((df["process_chain_id"] == chain_id)
                        & (df["process_stage"] == STAGES[cur_idx]))
                df.loc[mask, "upstream_row_uid"] = up_rep.row_uid
                df.loc[mask, "upstream_stage"] = up_rep.stage
                df.loc[mask, "upstream_batch_id"] = up_rep.batch_id
                df.loc[mask, "upstream_date"] = up_rep.date
                df.loc[mask, "upstream_linkage_method"] = "exact_chain"
                df.loc[mask, "upstream_linkage_confidence"] = 1.0
                df.loc[mask, "stages_skipped_to_upstream"] = cur_idx - up_idx - 1
                n_exact_up += int(mask.sum())
            # Downstream
            dns = [s for s in sorted_idxs if s > cur_idx]
            if dns:
                dn_idx = min(dns)
                dn_rep = stages[dn_idx]
                mask = ((df["process_chain_id"] == chain_id)
                        & (df["process_stage"] == STAGES[cur_idx]))
                df.loc[mask, "downstream_row_uid"] = dn_rep.row_uid
                df.loc[mask, "downstream_stage"] = dn_rep.stage
                df.loc[mask, "downstream_batch_id"] = dn_rep.batch_id
                df.loc[mask, "downstream_date"] = dn_rep.date
                df.loc[mask, "downstream_linkage_method"] = "exact_chain"
                df.loc[mask, "downstream_linkage_confidence"] = 1.0
                df.loc[mask, "stages_skipped_to_downstream"] = dn_idx - cur_idx - 1
                n_exact_dn += int(mask.sum())

    logger.info("  Chain-walk links — upstream: %d rows, downstream: %d rows",
                n_exact_up, n_exact_dn)
    return df


# ──────────────────────────────────────────────────────────────────────
#  STEP D/E — CROSS-CHAIN TEMPORAL + CHEMICAL FALLBACK
# ──────────────────────────────────────────────────────────────────────


def _temporal_confidence(distance_days: float, max_days: int,
                          base: float, day0: float) -> float:
    """Linear decay from ``day0`` (at dist 0) to ``base - 0.10`` at window edge."""
    if pd.isna(distance_days) or distance_days < 0:
        return base
    if max_days <= 0:
        return day0
    floor = max(0.05, base - 0.10)
    span = day0 - floor
    frac = min(1.0, max(0.0, distance_days / max_days))
    return round(day0 - span * frac, 3)


def _stage_chem_vector(
    row_uid: str,
    stage: str,
    z_index: dict[str, pd.DataFrame],
) -> np.ndarray | None:
    """Return z-scored feature vector for ``row_uid`` in given stage."""
    Z = z_index.get(stage)
    if Z is None or Z.empty:
        return None
    if row_uid not in Z.index:
        return None
    v = Z.loc[row_uid].values
    if np.any(np.isnan(v)):
        v = np.nan_to_num(v, nan=0.0)
    return v


def _cross_stage_similarity(
    *, from_stage: str, from_uid: str,
    to_stage: str, to_uids: list[str],
    z_index: dict[str, pd.DataFrame],
) -> dict[str, float]:
    """Compute Euclidean distance in z-space using the cross-stage map.

    Returns ``{to_uid: distance}`` (lower is better).  Missing rows or
    no correspondence map → empty dict.
    """
    pairs = STAGE_CHEM_CORRESPONDENCE.get((from_stage, to_stage))
    if not pairs:
        return {}

    Z_from = z_index.get(from_stage)
    Z_to = z_index.get(to_stage)
    if Z_from is None or Z_to is None or from_uid not in Z_from.index:
        return {}

    out: dict[str, float] = {}
    from_row = Z_from.loc[from_uid]
    for to_uid in to_uids:
        if to_uid not in Z_to.index:
            continue
        to_row = Z_to.loc[to_uid]
        diffs = []
        for ff, tf in pairs:
            if ff in from_row.index and tf in to_row.index:
                diffs.append(float(from_row[ff]) - float(to_row[tf]))
        if not diffs:
            continue
        out[to_uid] = float(np.sqrt(np.mean(np.square(diffs))))
    return out


def _chem_confidence(distance: float) -> float:
    """Map z-distance to confidence in ``[CHEMICAL_BASE, CHEMICAL_MAX]``."""
    if pd.isna(distance):
        return CHEMICAL_BASE_CONFIDENCE
    # 0 distance → max conf, 3+ stddev distance → base conf
    return round(max(
        CHEMICAL_BASE_CONFIDENCE,
        CHEMICAL_MAX_CONFIDENCE - 0.05 * float(distance),
    ), 3)


def _candidate_pool(
    df: pd.DataFrame,
    target_stage: str,
    source_year_tag: str,
) -> pd.DataFrame:
    """Rows of the target stage within the same source_year_tag."""
    return df[(df["process_stage"] == target_stage)
              & (df["source_year_tag"] == source_year_tag)]


def _expected_prev_stage(stage: str) -> str | None:
    idx = STAGE_INDEX.get(stage)
    if idx is None or idx == 0:
        return None
    return STAGES[idx - 1]


def _expected_next_stage(stage: str) -> str | None:
    idx = STAGE_INDEX.get(stage)
    if idx is None or idx == len(STAGES) - 1:
        return None
    return STAGES[idx + 1]


def _apply_cross_chain_match(
    df: pd.DataFrame,
    *, direction: str, target_uid: str, target_stage: str,
    target_year_tag: str, target_date,
    candidates: pd.DataFrame,
    z_index: dict[str, pd.DataFrame],
) -> dict | None:
    """Find best cross-chain match for ``target_uid`` in given direction.

    ``direction`` ∈ {"upstream", "downstream"} controls only logging.
    Returns a dict with match metadata or ``None`` if no match found.
    """
    if candidates is None or candidates.empty:
        return None

    # Tier 1: temporal proximity within widening windows
    if pd.notna(target_date):
        cand = candidates.dropna(subset=["date"]).copy()
        if not cand.empty:
            cand["_dist"] = (cand["date"] - target_date).abs().dt.days
            for max_days, base, day0 in TEMPORAL_WINDOWS:
                sub = cand[cand["_dist"] <= max_days]
                if not sub.empty:
                    # Date proximity primary, chemical similarity tiebreak
                    sub = sub.sort_values("_dist")
                    closest_dist = float(sub.iloc[0]["_dist"])
                    near = sub[sub["_dist"] <= closest_dist]
                    if len(near) > 1:
                        sims = _cross_stage_similarity(
                            from_stage=target_stage,
                            from_uid=target_uid,
                            to_stage=str(near.iloc[0]["process_stage"]),
                            to_uids=near["row_uid"].astype(str).tolist(),
                            z_index=z_index,
                        )
                        if sims:
                            best_uid = min(sims, key=sims.get)
                            best = near[near["row_uid"] == best_uid].iloc[0]
                        else:
                            best = near.iloc[0]
                    else:
                        best = near.iloc[0]
                    conf = _temporal_confidence(
                        float(best["_dist"]), max_days, base, day0,
                    )
                    return {
                        "row_uid": str(best["row_uid"]),
                        "batch_id": (None if pd.isna(best["batch_id"])
                                     else str(best["batch_id"])),
                        "stage": str(best["process_stage"]),
                        "date": best["date"],
                        "method": f"temporal_{max_days}d",
                        "confidence": conf,
                        "date_distance_days": float(best["_dist"]),
                    }

    # Tier 2: pure chemical similarity (date-less)
    cand_uids = candidates["row_uid"].astype(str).tolist()
    sims = _cross_stage_similarity(
        from_stage=target_stage,
        from_uid=target_uid,
        to_stage=str(candidates.iloc[0]["process_stage"]),
        to_uids=cand_uids,
        z_index=z_index,
    )
    if sims:
        best_uid = min(sims, key=sims.get)
        best = candidates[candidates["row_uid"] == best_uid].iloc[0]
        return {
            "row_uid": best_uid,
            "batch_id": (None if pd.isna(best["batch_id"])
                         else str(best["batch_id"])),
            "stage": str(best["process_stage"]),
            "date": best["date"],
            "method": "chemical",
            "confidence": _chem_confidence(sims[best_uid]),
            "chem_distance": float(sims[best_uid]),
        }

    return None


def build_temporal_and_chemical_links(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Fill ``upstream_*`` / ``downstream_*`` for rows still missing them.

    Searches inside the row's own ``source_year_tag`` for the expected
    previous/next stage using temporal proximity (preferred) then
    chemical similarity (fallback).
    """
    df = df.copy()
    z_index = _build_stage_zscores(df)

    n_temporal_up = n_chemical_up = 0
    n_temporal_dn = n_chemical_dn = 0

    # UPSTREAM — for rows missing it but expected to have one
    miss_up = df["upstream_row_uid"].isna() & df["process_stage"].isin(STAGES[1:])
    for idx in df.index[miss_up]:
        row = df.loc[idx]
        prev_stage = _expected_prev_stage(str(row["process_stage"]))
        if prev_stage is None:
            continue
        pool = _candidate_pool(df, prev_stage, str(row["source_year_tag"]))
        if pool.empty:
            continue
        match = _apply_cross_chain_match(
            df, direction="upstream",
            target_uid=str(row["row_uid"]),
            target_stage=str(row["process_stage"]),
            target_year_tag=str(row["source_year_tag"]),
            target_date=row["date"],
            candidates=pool,
            z_index=z_index,
        )
        if match is None:
            continue
        df.at[idx, "upstream_row_uid"] = match["row_uid"]
        df.at[idx, "upstream_stage"] = match["stage"]
        df.at[idx, "upstream_batch_id"] = match["batch_id"]
        df.at[idx, "upstream_date"] = match["date"]
        df.at[idx, "upstream_linkage_method"] = match["method"]
        df.at[idx, "upstream_linkage_confidence"] = match["confidence"]
        df.at[idx, "stages_skipped_to_upstream"] = 0
        if match["method"].startswith("temporal"):
            n_temporal_up += 1
        else:
            n_chemical_up += 1

    # DOWNSTREAM — for rows missing it but expected to have one
    miss_dn = df["downstream_row_uid"].isna() & df["process_stage"].isin(STAGES[:-1])
    for idx in df.index[miss_dn]:
        row = df.loc[idx]
        next_stage = _expected_next_stage(str(row["process_stage"]))
        if next_stage is None:
            continue
        pool = _candidate_pool(df, next_stage, str(row["source_year_tag"]))
        if pool.empty:
            continue
        match = _apply_cross_chain_match(
            df, direction="downstream",
            target_uid=str(row["row_uid"]),
            target_stage=str(row["process_stage"]),
            target_year_tag=str(row["source_year_tag"]),
            target_date=row["date"],
            candidates=pool,
            z_index=z_index,
        )
        if match is None:
            continue
        df.at[idx, "downstream_row_uid"] = match["row_uid"]
        df.at[idx, "downstream_stage"] = match["stage"]
        df.at[idx, "downstream_batch_id"] = match["batch_id"]
        df.at[idx, "downstream_date"] = match["date"]
        df.at[idx, "downstream_linkage_method"] = match["method"]
        df.at[idx, "downstream_linkage_confidence"] = match["confidence"]
        df.at[idx, "stages_skipped_to_downstream"] = 0
        if match["method"].startswith("temporal"):
            n_temporal_dn += 1
        else:
            n_chemical_dn += 1

    logger.info("  Temporal fallback   — upstream: %d, downstream: %d",
                n_temporal_up, n_temporal_dn)
    logger.info("  Chemical fallback   — upstream: %d, downstream: %d",
                n_chemical_up, n_chemical_dn)
    return df


# ──────────────────────────────────────────────────────────────────────
#  COMBINED LINKAGE CONFIDENCE
# ──────────────────────────────────────────────────────────────────────


def compute_linkage_confidence(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Compute per-row composite ``linkage_confidence_score`` ∈ [0, 1]."""
    df = df.copy()
    up = pd.to_numeric(df["upstream_linkage_confidence"], errors="coerce")
    dn = pd.to_numeric(df["downstream_linkage_confidence"], errors="coerce")

    # First/last stages don't need both — average over present neighbours.
    has_up = up.notna()
    has_dn = dn.notna()
    n = has_up.astype(int) + has_dn.astype(int)
    sum_ = up.fillna(0.0) + dn.fillna(0.0)
    score = np.where(n > 0, sum_ / n, np.nan)
    # Rows at edge stages get whichever neighbour they have
    df["linkage_confidence_score"] = np.round(score.astype(float), 3)

    weak = (df["linkage_confidence_score"] < WEAK_LINKAGE_THRESHOLD)
    logger.info("  Linkage confidence — mean=%.3f, weak (<%.2f) rows=%d",
                float(np.nanmean(df["linkage_confidence_score"])),
                WEAK_LINKAGE_THRESHOLD, int(weak.sum()))
    return df


# ──────────────────────────────────────────────────────────────────────
#  STEP G — INDUSTRIAL PROCESS KPIs (per chain)
# ──────────────────────────────────────────────────────────────────────


def _chain_stage_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (chain, stage): mean of relevant numeric columns."""
    num_cols = [
        "k_percent", "mg_percent", "nacl_percent", "cl_percent",
        "so4_percent", "moisture_percent", "k2o_percent", "mgo_percent",
        "specific_gravity", "bulk_density", "insoluble_percent",
        "caso4_percent", "mgso4_percent", "k2so4_percent",
    ]
    available = [c for c in num_cols if c in df.columns]
    for c in available:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    agg = df.groupby(["process_chain_id", "process_stage"], dropna=False).agg(
        n_samples=("row_uid", "count"),
        first_date=("date", "min"),
        last_date=("date", "max"),
        **{c: (c, "mean") for c in available},
    ).reset_index()
    return agg


def _pivot_chain_aggregates(agg: pd.DataFrame) -> pd.DataFrame:
    """Wide pivot: one row per chain, columns = stage_short × feature."""
    rows: dict[str, dict] = {}
    for chain_id, g in agg.groupby("process_chain_id", dropna=False):
        rec: dict = {"process_chain_id": chain_id}
        for _, r in g.iterrows():
            stage = str(r["process_stage"])
            short = STAGE_SHORT.get(stage)
            if short is None:
                continue
            rec[f"{short}_n_samples"] = int(r["n_samples"])
            rec[f"{short}_first_date"] = r["first_date"]
            rec[f"{short}_last_date"] = r["last_date"]
            for c in agg.columns:
                if c in ("process_chain_id", "process_stage", "n_samples",
                         "first_date", "last_date"):
                    continue
                rec[f"{short}_{c}"] = r[c]
        rows[chain_id] = rec
    return pd.DataFrame(rows.values())


def _safe_div(num, den):
    num = pd.to_numeric(num, errors="coerce")
    den = pd.to_numeric(den, errors="coerce")
    out = num / den.where((den != 0) & den.notna() & np.isfinite(den), other=np.nan)
    return out.replace([np.inf, -np.inf], np.nan)


def compute_process_kpis(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute chain-level KPIs and broadcast back to every row.

    Returns
    -------
    (df_enriched, chain_kpis)
        ``df_enriched`` is the row-level frame with chain-KPI columns
        appended.  ``chain_kpis`` is the wide chain-level frame used
        for the batch_relationship_map artifact.
    """
    df = df.copy()
    agg = _chain_stage_aggregates(df)
    wide = _pivot_chain_aggregates(agg)

    # Use Granules chemistry as final if FCO is absent (2025_2026 case).
    final_k2o = wide.get("fco_k2o_percent", pd.Series(np.nan, index=wide.index))
    final_k2o = final_k2o.combine_first(
        wide.get("gran_k2o_percent", pd.Series(np.nan, index=wide.index)))
    final_mgo = wide.get("fco_mgo_percent", pd.Series(np.nan, index=wide.index))
    final_mgo = final_mgo.combine_first(
        wide.get("gran_mgo_percent", pd.Series(np.nan, index=wide.index)))
    final_nacl = wide.get("fco_nacl_percent", pd.Series(np.nan, index=wide.index))
    final_nacl = final_nacl.combine_first(
        wide.get("gran_nacl_percent", pd.Series(np.nan, index=wide.index)))
    final_moisture = wide.get("fco_moisture_percent",
                              pd.Series(np.nan, index=wide.index))
    final_moisture = final_moisture.combine_first(
        wide.get("gran_moisture_percent", pd.Series(np.nan, index=wide.index)))

    mix_k = wide.get("mix_k_percent", pd.Series(np.nan, index=wide.index))
    mix_mg = wide.get("mix_mg_percent", pd.Series(np.nan, index=wide.index))
    mix_nacl = wide.get("mix_nacl_percent", pd.Series(np.nan, index=wide.index))
    ml_k = wide.get("ml_k_percent", pd.Series(np.nan, index=wide.index))
    ml_mg = wide.get("ml_mg_percent", pd.Series(np.nan, index=wide.index))
    ml_nacl = wide.get("ml_nacl_percent", pd.Series(np.nan, index=wide.index))
    fco_k2o = wide.get("fco_k2o_percent", pd.Series(np.nan, index=wide.index))
    gran_k2o = wide.get("gran_k2o_percent", pd.Series(np.nan, index=wide.index))

    # ── Spec KPIs ────────────────────────────────────────────────────
    wide["chain_nacl_removal_efficiency"] = _safe_div(
        mix_nacl - final_nacl, mix_nacl,
    ) * 100.0
    wide["chain_k_recovery_efficiency"] = _safe_div(final_k2o, mix_k) * 100.0
    wide["chain_mg_loss_to_ml"] = _safe_div(ml_mg, mix_mg) * 100.0

    # Stage-to-stage yield (concentration-ratio interpretation)
    wide["chain_yield_mix_to_ml"] = _safe_div(ml_k, mix_k) * 100.0
    wide["chain_yield_ml_to_fco"] = _safe_div(fco_k2o, ml_k) * 100.0
    wide["chain_yield_fco_to_gran"] = _safe_div(gran_k2o, fco_k2o) * 100.0

    # ── Process Stability Index ──────────────────────────────────────
    # CV across the chain's chemistry values (K, Mg, NaCl, Moisture)
    # collected across whichever stages exist.  Lower CV → higher
    # stability index in (0, 1].
    stability_pieces = []
    for feat in ("k", "mg", "nacl", "moisture"):
        cols = []
        if feat == "k":
            cols = ["mix_k_percent", "nacl_k_percent", "ml_k_percent",
                    "fco_k2o_percent", "gran_k2o_percent"]
        elif feat == "mg":
            cols = ["mix_mg_percent", "nacl_mg_percent", "ml_mg_percent",
                    "fco_mgo_percent", "gran_mgo_percent"]
        elif feat == "nacl":
            cols = ["mix_nacl_percent", "nacl_nacl_percent",
                    "ml_nacl_percent", "fco_nacl_percent",
                    "gran_nacl_percent"]
        else:  # moisture
            cols = ["fco_moisture_percent", "gran_moisture_percent"]
        present = [c for c in cols if c in wide.columns]
        if not present:
            continue
        sub = wide[present].apply(pd.to_numeric, errors="coerce")
        mu = sub.mean(axis=1)
        sd = sub.std(axis=1)
        cv = _safe_div(sd, mu).abs()
        stability_pieces.append(cv)
    if stability_pieces:
        cv_mean = pd.concat(stability_pieces, axis=1).mean(axis=1)
        wide["chain_process_stability_index"] = (1.0 / (1.0 + cv_mean)).round(3)
    else:
        wide["chain_process_stability_index"] = np.nan

    # Stages present + chain completeness + overall confidence
    stage_present_cols = {}
    for s, short in STAGE_SHORT.items():
        col = f"{short}_n_samples"
        stage_present_cols[s] = (wide[col].fillna(0) > 0) if col in wide.columns \
            else pd.Series(False, index=wide.index)
    stages_present_df = pd.DataFrame(stage_present_cols)
    wide["chain_stages_present"] = stages_present_df.sum(axis=1).astype(int)
    wide["chain_completeness"] = (wide["chain_stages_present"] / 5.0).round(3)
    for s in STAGES:
        wide[f"has_{STAGE_SHORT[s]}"] = stages_present_df[s].astype(bool)

    # Per-chain confidence: mean of per-row linkage_confidence_score
    conf_per_chain = df.groupby("process_chain_id")["linkage_confidence_score"] \
        .mean().reset_index().rename(
            columns={"linkage_confidence_score": "chain_overall_confidence"})
    wide = wide.merge(conf_per_chain, on="process_chain_id", how="left")
    wide["chain_overall_confidence"] = wide["chain_overall_confidence"].round(3)

    # Broadcast KPIs back to row level
    kpi_cols = [c for c in wide.columns if c.startswith("chain_")]
    df = df.merge(
        wide[["process_chain_id"] + kpi_cols],
        on="process_chain_id", how="left",
    )

    n_nacl = int(wide["chain_nacl_removal_efficiency"].notna().sum())
    n_krec = int(wide["chain_k_recovery_efficiency"].notna().sum())
    n_mgloss = int(wide["chain_mg_loss_to_ml"].notna().sum())
    n_stab = int(wide["chain_process_stability_index"].notna().sum())
    logger.info("  Chain KPIs computed — "
                "nacl_removal: %d  k_recovery: %d  mg_loss_ml: %d  stability: %d",
                n_nacl, n_krec, n_mgloss, n_stab)
    return df, wide


# ──────────────────────────────────────────────────────────────────────
#  STEP H — LINKAGE FAILURE FLAGS
# ──────────────────────────────────────────────────────────────────────


def _eval_rule(value: float, op: str, threshold: float) -> bool:
    if pd.isna(value):
        return False
    if op == "gt":
        return value > threshold
    if op == "lt":
        return value < threshold
    return False


def detect_linkage_failures(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> pd.DataFrame:
    """Populate ``missing_*`` / ``weak_linkage_flag`` / ``timestamp_conflict_flag``
    / ``impossible_process_transition`` per row."""
    df = df.copy()

    # missing_upstream_link / missing_downstream_link
    # A non-edge stage is expected to have neighbours; if its
    # corresponding ``*_row_uid`` is NaN after both linkage passes,
    # we declare the link missing.
    df["missing_upstream_link"] = (
        df["process_stage"].isin(STAGES[1:])
        & df["upstream_row_uid"].isna()
    )
    df["missing_downstream_link"] = (
        df["process_stage"].isin(STAGES[:-1])
        & df["downstream_row_uid"].isna()
    )

    # weak_linkage_flag
    df["weak_linkage_flag"] = (
        df["linkage_confidence_score"].notna()
        & (df["linkage_confidence_score"] < WEAK_LINKAGE_THRESHOLD)
    )

    # timestamp_conflict_flag — downstream date earlier than upstream's
    df["timestamp_conflict_flag"] = False
    have_pair = df["upstream_date"].notna() & df["date"].notna()
    df.loc[have_pair, "timestamp_conflict_flag"] = (
        (df.loc[have_pair, "date"]
         - df.loc[have_pair, "upstream_date"]).dt.days
        < -TIMESTAMP_BACKWARD_TOLERANCE_DAYS
    )
    have_pair_dn = df["downstream_date"].notna() & df["date"].notna()
    df.loc[have_pair_dn, "timestamp_conflict_flag"] = (
        df.loc[have_pair_dn, "timestamp_conflict_flag"]
        | ((df.loc[have_pair_dn, "downstream_date"]
            - df.loc[have_pair_dn, "date"]).dt.days
           < -TIMESTAMP_BACKWARD_TOLERANCE_DAYS)
    )

    # impossible_process_transition — chemistry-based rule check
    df["impossible_process_transition"] = False
    df["impossible_transition_reason"] = pd.Series(pd.NA, index=df.index, dtype="string")
    # Index chain → stage → row info (use first row per (chain, stage))
    chain_stage_chem: dict[tuple[str, str], dict] = {}
    grp = df.groupby(["process_chain_id", "process_stage"], dropna=False)
    for (cid, stg), g in grp:
        rep = g.iloc[0]
        chain_stage_chem[(cid, str(stg))] = {
            "k_percent": pd.to_numeric(rep.get("k_percent"), errors="coerce"),
            "mg_percent": pd.to_numeric(rep.get("mg_percent"), errors="coerce"),
            "nacl_percent": pd.to_numeric(rep.get("nacl_percent"), errors="coerce"),
            "k2o_percent": pd.to_numeric(rep.get("k2o_percent"), errors="coerce"),
            "mgo_percent": pd.to_numeric(rep.get("mgo_percent"), errors="coerce"),
        }
    for idx, row in df.iterrows():
        cid = row["process_chain_id"]
        for rule in IMPOSSIBLE_TRANSITION_RULES:
            from_stage, to_stage, from_check, from_thr, to_check, to_thr = rule
            up_chem = chain_stage_chem.get((cid, from_stage))
            dn_chem = chain_stage_chem.get((cid, to_stage))
            if not up_chem or not dn_chem:
                continue
            from_feat, from_op = from_check.rsplit("_", 1)
            to_feat, to_op = to_check.rsplit("_", 1)
            if (_eval_rule(up_chem.get(from_feat), from_op, from_thr)
                    and _eval_rule(dn_chem.get(to_feat), to_op, to_thr)):
                df.at[idx, "impossible_process_transition"] = True
                df.at[idx, "impossible_transition_reason"] = (
                    f"{from_stage}.{from_feat}{from_op}{from_thr}"
                    f"_vs_{to_stage}.{to_feat}{to_op}{to_thr}"
                )

    n_miss_up = int(df["missing_upstream_link"].sum())
    n_miss_dn = int(df["missing_downstream_link"].sum())
    n_weak = int(df["weak_linkage_flag"].sum())
    n_ts = int(df["timestamp_conflict_flag"].sum())
    n_imp = int(df["impossible_process_transition"].sum())
    logger.info("  Failure flags — missing_up=%d  missing_down=%d  "
                "weak=%d  ts_conflict=%d  impossible_trans=%d",
                n_miss_up, n_miss_dn, n_weak, n_ts, n_imp)
    return df


# ──────────────────────────────────────────────────────────────────────
#  STEP J — VALIDATION
# ──────────────────────────────────────────────────────────────────────


def validate_process_links(
    df: pd.DataFrame,
    logger: logging.Logger,
) -> dict[str, int]:
    """Run global structural validation; return summary counts."""
    issues = {
        "circular_links": 0,
        "self_links_up": 0,
        "self_links_dn": 0,
        "stage_inversions": 0,
    }

    issues["self_links_up"] = int(
        (df["upstream_row_uid"].astype("string")
         == df["row_uid"].astype("string")).sum()
    )
    issues["self_links_dn"] = int(
        (df["downstream_row_uid"].astype("string")
         == df["row_uid"].astype("string")).sum()
    )

    # Circular link = row A's downstream is row B AND row B's downstream is row A
    edges = df[["row_uid", "downstream_row_uid"]].dropna()
    edge_set = set(zip(edges["row_uid"].astype("string"),
                       edges["downstream_row_uid"].astype("string")))
    circular = sum(1 for a, b in edge_set if (b, a) in edge_set and a != b)
    issues["circular_links"] = circular

    # Stage inversion = upstream_stage's index >= current stage's index
    have_up = df["upstream_stage"].notna()
    up_idx = df.loc[have_up, "upstream_stage"].map(STAGE_INDEX)
    cur_idx = df.loc[have_up, "process_stage"].map(STAGE_INDEX)
    issues["stage_inversions"] = int((up_idx >= cur_idx).fillna(False).sum())

    logger.info("  Validation — self_up=%d  self_dn=%d  circular=%d  "
                "stage_inversions=%d",
                issues["self_links_up"], issues["self_links_dn"],
                issues["circular_links"], issues["stage_inversions"])
    return issues


# ──────────────────────────────────────────────────────────────────────
#  STEP I/K — BATCH RELATIONSHIP MAP + REPORTS
# ──────────────────────────────────────────────────────────────────────


def _build_linkage_report(
    df: pd.DataFrame,
    chain_wide: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Assemble the multi-sheet process_linkage_report."""
    # overview
    n_rows = len(df)
    n_chains = int(df["process_chain_id"].nunique())
    cov_up = df["upstream_row_uid"].notna().sum()
    cov_dn = df["downstream_row_uid"].notna().sum()
    needs_up = df["process_stage"].isin(STAGES[1:]).sum()
    needs_dn = df["process_stage"].isin(STAGES[:-1]).sum()
    overview = pd.DataFrame([
        {"metric": "total_rows", "value": n_rows},
        {"metric": "total_chains", "value": n_chains},
        {"metric": "rows_needing_upstream", "value": int(needs_up)},
        {"metric": "rows_with_upstream", "value": int(cov_up)},
        {"metric": "upstream_coverage_pct",
         "value": round(100.0 * cov_up / needs_up, 2) if needs_up else None},
        {"metric": "rows_needing_downstream", "value": int(needs_dn)},
        {"metric": "rows_with_downstream", "value": int(cov_dn)},
        {"metric": "downstream_coverage_pct",
         "value": round(100.0 * cov_dn / needs_dn, 2) if needs_dn else None},
        {"metric": "mean_linkage_confidence",
         "value": round(float(df["linkage_confidence_score"].mean()), 3)},
        {"metric": "weak_link_rows",
         "value": int(df["weak_linkage_flag"].sum())},
        {"metric": "missing_upstream_rows",
         "value": int(df["missing_upstream_link"].sum())},
        {"metric": "missing_downstream_rows",
         "value": int(df["missing_downstream_link"].sum())},
        {"metric": "timestamp_conflict_rows",
         "value": int(df["timestamp_conflict_flag"].sum())},
        {"metric": "impossible_transition_rows",
         "value": int(df["impossible_process_transition"].sum())},
    ])

    # Stage-pair coverage matrix
    pair_rows = []
    for s_from, s_to in zip(STAGES[:-1], STAGES[1:]):
        from_pool = df[df["process_stage"] == s_from]
        from_n = len(from_pool)
        with_dn = from_pool["downstream_row_uid"].notna().sum()
        with_dn_to_expected = (
            (from_pool["downstream_stage"] == s_to).sum()
        )
        pair_rows.append({
            "from_stage": s_from,
            "to_stage": s_to,
            "from_rows": int(from_n),
            "rows_with_downstream": int(with_dn),
            "rows_linked_to_expected_next": int(with_dn_to_expected),
            "expected_next_coverage_pct":
                round(100.0 * with_dn_to_expected / from_n, 2) if from_n else None,
        })
    pair_cov = pd.DataFrame(pair_rows)

    # Confidence distribution (binned)
    bins = [-0.01, 0.25, 0.50, 0.75, 0.90, 1.01]
    labels = ["[0,0.25)", "[0.25,0.50)", "[0.50,0.75)", "[0.75,0.90)", "[0.90,1.0]"]
    conf_dist = pd.cut(df["linkage_confidence_score"], bins=bins, labels=labels)
    conf_table = conf_dist.value_counts(dropna=False).rename_axis("confidence_bin") \
        .reset_index(name="row_count")

    # Linkage method usage
    method_up = df["upstream_linkage_method"].value_counts(dropna=False) \
        .rename_axis("method").reset_index(name="rows_upstream")
    method_dn = df["downstream_linkage_method"].value_counts(dropna=False) \
        .rename_axis("method").reset_index(name="rows_downstream")
    method_usage = method_up.merge(method_dn, on="method", how="outer") \
        .fillna(0)

    # Unresolved batches: rows missing BOTH up & down (and expected to have at least one)
    unresolved = df[(df["missing_upstream_link"] | (df["process_stage"] == STAGES[0]))
                    & (df["missing_downstream_link"] | (df["process_stage"] == STAGES[-1]))
                    & ~((df["process_stage"] == STAGES[0])
                        & (df["process_stage"] == STAGES[-1]))]
    # Simpler interpretation: row has no neighbour at all
    unresolved = df[df["upstream_row_uid"].isna()
                    & df["downstream_row_uid"].isna()]
    unresolved_view = unresolved[[
        "row_uid", "source_file", "source_sheet", "source_year_tag",
        "batch_id", "process_stage", "date", "process_chain_id",
    ]].copy()

    # Weak-link rows
    weak_view = df[df["weak_linkage_flag"]][[
        "row_uid", "source_year_tag", "batch_id", "process_stage", "date",
        "process_chain_id", "upstream_stage", "upstream_linkage_method",
        "upstream_linkage_confidence", "downstream_stage",
        "downstream_linkage_method", "downstream_linkage_confidence",
        "linkage_confidence_score",
    ]].copy()

    # KPI coverage per year/stage
    kpi_cols = [c for c in chain_wide.columns if c.startswith("chain_")
                and chain_wide[c].dtype.kind in "fc"]
    kpi_cov_rows = []
    for c in kpi_cols:
        v = pd.to_numeric(chain_wide[c], errors="coerce")
        kpi_cov_rows.append({
            "kpi": c,
            "chains_with_value": int(v.notna().sum()),
            "total_chains": len(chain_wide),
            "coverage_pct": round(100.0 * v.notna().sum() / len(chain_wide), 2)
                            if len(chain_wide) else None,
            "min": v.min(skipna=True),
            "mean": v.mean(skipna=True),
            "median": v.median(skipna=True),
            "max": v.max(skipna=True),
        })
    kpi_cov = pd.DataFrame(kpi_cov_rows)

    return {
        "overview": overview,
        "stage_pair_coverage": pair_cov,
        "confidence_distribution": conf_table,
        "linkage_method_usage": method_usage,
        "unresolved_batches": unresolved_view,
        "weak_linkage_rows": weak_view,
        "kpi_coverage": kpi_cov,
    }


def _finalize_batch_map(chain_wide: pd.DataFrame) -> pd.DataFrame:
    """Reorder columns for the batch_relationship_map artifact."""
    df = chain_wide.copy()
    # Pull (year_tag, batch_id) out of chain_id for convenience
    parts = df["process_chain_id"].astype("string").str.split("::", expand=True)
    df["source_year_tag"] = parts[1] if parts.shape[1] > 1 else pd.NA
    df["batch_id"] = parts[2] if parts.shape[1] > 2 else pd.NA

    front = [
        "process_chain_id", "source_year_tag", "batch_id",
        "chain_stages_present", "chain_completeness",
        "chain_overall_confidence",
        "has_mix", "has_nacl", "has_ml", "has_fco", "has_gran",
    ]
    stage_cols: list[str] = []
    for short in ("mix", "nacl", "ml", "fco", "gran"):
        stage_cols += sorted(
            [c for c in df.columns
             if c.startswith(f"{short}_") and c not in front],
        )
    kpi_cols = sorted(
        [c for c in df.columns
         if c.startswith("chain_") and c not in front],
    )
    ordered = [c for c in (front + stage_cols + kpi_cols) if c in df.columns]
    leftover = [c for c in df.columns if c not in ordered]
    return df[ordered + leftover]


# ──────────────────────────────────────────────────────────────────────
#  EXPORT
# ──────────────────────────────────────────────────────────────────────


def export_outputs(
    df: pd.DataFrame,
    chain_wide: pd.DataFrame,
    output_dir: Path,
    logger: logging.Logger,
) -> dict[str, Path]:
    """Write the five required artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # 1. linked_process_dataset.csv
    csv_path = output_dir / "linked_process_dataset.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    paths["csv"] = csv_path
    logger.info("  Wrote %s  (%d rows × %d cols)",
                csv_path.name, len(df), len(df.columns))

    # 2. linked_process_dataset.xlsx
    xlsx_path = output_dir / "linked_process_dataset.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="linked", index=False)
    paths["xlsx"] = xlsx_path
    logger.info("  Wrote %s", xlsx_path.name)

    # 3. process_linkage_report.xlsx
    report = _build_linkage_report(df, chain_wide)
    rpt_path = output_dir / "process_linkage_report.xlsx"
    with pd.ExcelWriter(rpt_path, engine="openpyxl") as xw:
        for sheet, frame in report.items():
            frame.to_excel(xw, sheet_name=sheet[:31], index=False)
    paths["report"] = rpt_path
    logger.info("  Wrote %s", rpt_path.name)

    # 4. batch_relationship_map.xlsx
    map_path = output_dir / "batch_relationship_map.xlsx"
    chain_map = _finalize_batch_map(chain_wide)
    with pd.ExcelWriter(map_path, engine="openpyxl") as xw:
        chain_map.to_excel(xw, sheet_name="chains", index=False)
    paths["map"] = map_path
    logger.info("  Wrote %s  (%d chains × %d cols)",
                map_path.name, len(chain_map), len(chain_map.columns))

    return paths


# ──────────────────────────────────────────────────────────────────────
#  ORCHESTRATION
# ──────────────────────────────────────────────────────────────────────


def link_processes(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Path]:
    """Run the full linkage pipeline end-to-end."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "process_linkage_log.txt"
    logger = _setup_logger(log_path)
    t0 = datetime.now()

    logger.info("=" * 72)
    logger.info("PROCESS LINKAGE ENGINE — %s", t0.strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("Input  : %s", input_path)
    logger.info("Output : %s", output_dir)
    logger.info("=" * 72)

    logger.info("STEP A — Loading master analytical dataset")
    df = load_master_dataset(input_path, logger)

    logger.info("STEP B — Identifying process stages")
    identify_process_stages(df, logger)

    logger.info("STEP B/F — Assigning process chains")
    df = assign_process_chains(df, logger)

    logger.info("STEP C — Building primary chain-walk links")
    df = build_chain_walk_links(df, logger)

    logger.info("STEP D/E — Filling gaps via temporal + chemical similarity")
    df = build_temporal_and_chemical_links(df, logger)

    logger.info("STEP F — Computing composite linkage confidence")
    df = compute_linkage_confidence(df, logger)

    logger.info("STEP G — Computing industrial process KPIs (per chain)")
    df, chain_wide = compute_process_kpis(df, logger)

    logger.info("STEP H — Detecting linkage failures")
    df = detect_linkage_failures(df, logger)

    logger.info("STEP J — Validating linkage structure")
    issues = validate_process_links(df, logger)

    logger.info("STEP I/K — Writing artifacts")
    paths = export_outputs(df, chain_wide, output_dir, logger)

    # ── Summary (Step L logging) ─────────────────────────────────────
    logger.info("STEP L — Summary")
    n_rows = len(df)
    n_chains = int(df["process_chain_id"].nunique())
    n_complete = int((chain_wide["chain_completeness"] >= 0.8).sum())
    n_partial = int(((chain_wide["chain_completeness"] >= 0.4)
                     & (chain_wide["chain_completeness"] < 0.8)).sum())
    n_isolated = int((chain_wide["chain_stages_present"] == 1).sum())
    logger.info("  Total linked rows         : %d", n_rows)
    logger.info("  Total chains              : %d", n_chains)
    logger.info("  Chains complete (≥4/5)    : %d", n_complete)
    logger.info("  Chains partial (2-3/5)    : %d", n_partial)
    logger.info("  Chains isolated (1/5)     : %d", n_isolated)
    logger.info("  Mean linkage confidence   : %.3f",
                float(df["linkage_confidence_score"].mean()))

    # Per-method breakdown
    method_counts_up = df["upstream_linkage_method"].value_counts(dropna=False)
    method_counts_dn = df["downstream_linkage_method"].value_counts(dropna=False)
    logger.info("  Upstream linkage methods:")
    for m, n in method_counts_up.items():
        logger.info("    %-22s : %d", str(m), int(n))
    logger.info("  Downstream linkage methods:")
    for m, n in method_counts_dn.items():
        logger.info("    %-22s : %d", str(m), int(n))

    logger.info("  KPI coverage (chain-level):")
    for kpi in ("chain_nacl_removal_efficiency",
                "chain_k_recovery_efficiency",
                "chain_mg_loss_to_ml",
                "chain_yield_mix_to_ml",
                "chain_yield_ml_to_fco",
                "chain_yield_fco_to_gran",
                "chain_process_stability_index"):
        n_ok = int(chain_wide[kpi].notna().sum())
        logger.info("    %-36s : %d / %d chains", kpi, n_ok, n_chains)

    logger.info("  Validation issues: %s", issues)

    elapsed = (datetime.now() - t0).total_seconds()
    logger.info("=" * 72)
    logger.info("DONE in %.2fs — artifacts:", elapsed)
    for k, p in paths.items():
        logger.info("    %-12s → %s", k, p)
    logger.info("    log          → %s", log_path)
    logger.info("=" * 72)

    return {**paths, "log": log_path}


def main() -> None:
    link_processes()


if __name__ == "__main__":
    main()
