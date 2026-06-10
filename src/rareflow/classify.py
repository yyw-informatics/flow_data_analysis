"""Positivity, LLOQ, and the four-way classification.

For each result we decide, under a given set of thresholds, which bucket it falls in:

    Not Evaluable          fails pre-threshold QC (see qc.py)
    Not Detected           passes QC but the raw probe signal is not above background
    Detected below LLOQ    above background, but the antigen-specific count N is too small to trust
    Quantifiable           above background AND N >= the count minimum  (used in the primary comparison)

Two ingredients:

* a **background threshold** per (antigen, subset[, panel]) stratum, estimated from
  the matched SA-only control frequencies using one of four methods
  (p95 / p99 / median+3·MAD / mean+3·SD); panel-stratified for the bright antigens.
* a **count minimum N** (swept), with an informational parent-count depth
  ``X = ceil(N / f_LLOQ)`` reported as a denominator-adequacy diagnostic only —
  quantifiability is N-only (a high responder with enough N but a small parent
  gate stays Quantifiable).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from . import config as cfg
from . import qc as qc_mod

CLASSES = ["Not Evaluable", "Not Detected", "Detected below LLOQ", "Quantifiable"]
_PANEL_POOLED = "_pooled_"


# --------------------------------------------------------------------------- #
# Background thresholds
# --------------------------------------------------------------------------- #
def _add_background_panel(config: dict[str, Any], frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Panel-stratify the background only for the configured bright antigens.

    Adds ``background_panel`` = real panel for those antigens, pooled sentinel for the
    rest, so a single [antigen, subset, background_panel] grouping yields per-panel
    thresholds where they matter and one pooled threshold elsewhere.
    """
    panel_antigens = set(config["background_threshold"].get("panel_stratified_antigens", []))
    if not panel_antigens:
        return frame, []
    out = frame.copy()
    out["background_panel"] = np.where(
        out["antigen"].isin(panel_antigens), out["panel_id"].astype(str), _PANEL_POOLED
    )
    return out, ["background_panel"]


def _threshold_value(values: np.ndarray, method: str, mad_scale: float) -> float:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    if method == "p95":
        return float(np.quantile(values, 0.95))
    if method == "p99":
        return float(np.quantile(values, 0.99))
    if method == "median_3mad":
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        return median + 3.0 * mad_scale * mad
    if method == "mean_3sd":
        sd = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        return float(np.mean(values) + 3.0 * sd)
    raise ValueError(f"Unsupported positivity method: {method}")


def estimate_background_thresholds(config: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """One threshold per (stratum × method), with a small-sample fallback chain."""
    bg_cfg = config["background_threshold"]
    value_col = bg_cfg["value_column"]
    mad_scale = float(bg_cfg.get("median_3mad_mad_scale", 1.0))
    min_controls = int(bg_cfg.get("min_background_controls_per_stratum", 0))
    zero_mad_floor = bg_cfg.get("zero_mad_threshold_floor")
    eligible = set(bg_cfg.get("qc_eligible_statuses", [qc_mod.PASS]))
    methods = config["thresholds"]["positivity_methods"]

    frame, panel_extra = _add_background_panel(config, frame)
    strata_cols = list(bg_cfg.get("strata", ["antigen", "subset"])) + panel_extra

    pool = frame[frame["qc_status"].isin(eligible)] if "qc_status" in frame else frame
    # fallback levels: full stratum -> drop panel -> subset only -> global,
    # de-duplicated while preserving order.
    candidate_levels = [strata_cols, ["antigen", "subset"], ["subset"], []]
    fallback_levels: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()
    for lvl in candidate_levels:
        if tuple(lvl) not in seen:
            seen.add(tuple(lvl))
            fallback_levels.append(lvl)

    rows: list[dict[str, Any]] = []
    for key, group in pool.groupby(strata_cols, dropna=False):
        stratum = dict(zip(strata_cols, key if isinstance(key, tuple) else (key,)))
        values = pd.to_numeric(group[value_col], errors="coerce").dropna()
        selected, level, fallback = values, strata_cols, False
        if min_controls and len(values) < min_controls:
            for lvl in fallback_levels[1:]:
                candidate = _pool_values(pool, value_col, stratum, lvl)
                if len(candidate) >= min_controls:
                    selected, level, fallback = candidate, lvl, True
                    break
            else:  # never reached the minimum; take the widest pool available
                selected, level, fallback = _pool_values(pool, value_col, stratum, []), [], True
        for method in methods:
            arr = selected.to_numpy(dtype=float)
            raw = _threshold_value(arr, method, mad_scale)
            mad = float(np.median(np.abs(arr - np.median(arr)))) if arr.size else np.nan
            zero_mad = method == "median_3mad" and arr.size > 0 and mad == 0
            floored = bool(zero_mad and zero_mad_floor is not None and (pd.isna(raw) or raw < zero_mad_floor))
            rows.append(
                {
                    **stratum,
                    "background_method": method,
                    "background_threshold": zero_mad_floor if floored else raw,
                    "n_background_controls": int(selected.shape[0]),
                    "n_requested_controls": int(values.shape[0]),
                    "background_underpowered": bool(min_controls and selected.shape[0] < min_controls),
                    "background_fallback_applied": fallback,
                    "background_fallback_level": ";".join(level) if level else "global",
                    "background_zero_mad_floor_applied": floored,
                }
            )
    return pd.DataFrame(rows)


def _pool_values(frame: pd.DataFrame, value_col: str, stratum: dict[str, Any], level: list[str]) -> pd.Series:
    subset = frame
    for column in level:
        if column in stratum and column in subset.columns:
            subset = subset[subset[column].eq(stratum[column])]
    return pd.to_numeric(subset[value_col], errors="coerce").dropna()


# --------------------------------------------------------------------------- #
# Threshold grid + classification
# --------------------------------------------------------------------------- #
def threshold_grid(config: dict[str, Any]) -> pd.DataFrame:
    """The (method × N × f_LLOQ) grid; X = ceil(N / f) is a diagnostic depth."""
    rows: list[dict[str, Any]] = []
    for method in config["thresholds"]["positivity_methods"]:
        for n in config["thresholds"]["candidate_N"]:
            n = int(n)
            for f_spec in config["thresholds"]["candidate_f_LLOQ"]:
                raw_f = f_spec.get("value")
                if raw_f is None:
                    f_value, x = float("nan"), 0
                else:
                    f_value = float(raw_f)
                    if f_value <= 0:
                        continue
                    x = int(math.ceil(n / f_value))
                rows.append(
                    {
                        "threshold_set_id": f"{method}_N{n}_f{f_spec['label']}".replace("%", "pct"),
                        "background_method": method,
                        "N": n,
                        "f_LLOQ_label": str(f_spec["label"]),
                        "f_LLOQ": f_value,
                        "X": x,
                    }
                )
    return pd.DataFrame(rows)


def classify(
    config: dict[str, Any],
    frame: pd.DataFrame,
    background_thresholds: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Classify every result under every point of the threshold grid.

    ``frame`` must already carry ``qc_status`` (run :func:`rareflow.qc.apply_qc`
    and drop reference rows first).
    """
    if background_thresholds is None:
        background_thresholds = estimate_background_thresholds(config, frame)
    grid = threshold_grid(config)

    frame, panel_extra = _add_background_panel(config, frame)
    strata_cols = list(config["background_threshold"].get("strata", ["antigen", "subset"])) + panel_extra
    positivity_col = config["positivity"]["value_column"]
    apply_x_gate = bool(config["quantifiability"].get("apply_parent_count_X_gate", False))

    # cross-join results × grid (cheap: a few thousand × 24).
    base = frame.assign(_k=1).merge(grid.assign(_k=1), on="_k").drop(columns="_k")
    bg = background_thresholds[[*strata_cols, "background_method", "background_threshold"]]
    base = base.merge(bg, on=["background_method", *strata_cols], how="left")

    positivity_value = pd.to_numeric(base[positivity_col], errors="coerce")
    base["value_complete"] = (
        base["parent_count"].notna()
        & base["ag_specific_count"].notna()
        & base["ag_specific_frequency"].notna()
        & positivity_value.notna()
        & base["background_threshold"].notna()
    )
    base["above_background"] = base["value_complete"] & positivity_value.gt(base["background_threshold"])
    base["count_pass"] = base["ag_specific_count"].ge(base["N"])
    base["parent_count_pass"] = base["parent_count"].ge(base["X"])  # diagnostic unless X gate on

    # Two analysis branches differing only in which QC statuses are eligible (mirrors the real
    # pipeline): the primary branch keeps clean QC passes; the sensitivity branch also admits
    # review-required rows. The dashboard frames these as the ">=75%" vs ">=70% + review" levels.
    frames: list[pd.DataFrame] = []
    for branch_id, label, eligible in _branches():
        b = base.copy()
        b["analysis_branch"] = branch_id
        b["branch_label"] = label
        b["qc_eligible"] = b["qc_status"].isin(eligible)
        quantifiable = b["qc_eligible"] & b["value_complete"] & b["above_background"] & b["count_pass"]
        if apply_x_gate:
            quantifiable = quantifiable & b["parent_count_pass"]
        b["quantifiable"] = quantifiable
        eligible_complete = b["qc_eligible"] & b["value_complete"]
        b["classification"] = np.where(
            ~eligible_complete,
            "Not Evaluable",
            np.where(
                ~b["above_background"],
                "Not Detected",
                np.where(b["quantifiable"], "Quantifiable", "Detected below LLOQ"),
            ),
        )
        frames.append(b)
    return pd.concat(frames, ignore_index=True)


def _branches() -> list[tuple[str, str, set]]:
    """The two QC-eligibility branches, primary first."""
    return [
        ("primary_qc_pass_only", "Primary (clean QC pass only)", {qc_mod.PASS}),
        ("sensitivity_include_review_required", "Sensitivity (also admits review-required)", {qc_mod.PASS, qc_mod.REVIEW}),
    ]


def classification_summary(classified: pd.DataFrame) -> pd.DataFrame:
    """Counts and percentages per (threshold set, subset, class)."""
    if classified.empty:
        return pd.DataFrame()
    group_cols = ["analysis_branch", "threshold_set_id", "background_method", "N", "f_LLOQ_label", "X", "subset", "classification"]
    group_cols = [c for c in group_cols if c in classified.columns]
    summary = classified.groupby(group_cols, dropna=False).size().reset_index(name="n_results")
    totals = summary.groupby([c for c in group_cols if c != "classification"])["n_results"].transform("sum")
    summary["percent_results"] = (summary["n_results"] / totals * 100).round(2)
    summary["classification"] = pd.Categorical(summary["classification"], CLASSES, ordered=True)
    return summary.sort_values(group_cols).reset_index(drop=True)


def run(config: dict[str, Any], analysis_ready: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Convenience: QC -> drop references -> background thresholds -> classify."""
    flagged = qc_mod.apply_qc(config, analysis_ready)
    frame = qc_mod.analysis_frame(config, flagged)
    backgrounds = estimate_background_thresholds(config, frame)
    classified = classify(config, frame, backgrounds)
    return {
        "qc_flagged": flagged,
        "analysis_frame": frame,
        "background_thresholds": backgrounds,
        "threshold_grid": threshold_grid(config),
        "classified": classified,
        "classification_summary": classification_summary(classified),
    }


if __name__ == "__main__":
    conf = cfg.load_config()
    ar = pd.read_csv(cfg.outputs_dir(conf) / "analysis_ready_results.csv")
    result = run(conf, ar)
    print(result["classification_summary"].head(20).to_string())
