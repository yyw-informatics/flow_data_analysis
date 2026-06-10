"""Schedule-aware fold change (baseline -> peak), with a labeled baseline floor.

Because Treatment 1 is given at a different visit depending on the schedule, the
peak visit and the baseline differ by group:

    Simultaneous / Treatment-1-first :  V2 / V1
    Treatment-2-first                :  V3 / V1  AND  V3 / V2   (dual baseline)

Fold change = followup antigen-specific frequency / baseline antigen-specific
frequency, computed only where the *followup* is Quantifiable.

**Baseline floor.** When a baseline result is too low to trust (its antigen-specific
count is below a trigger), a Day-0/Day-180 baseline (V1/V4) is replaced by a small
labeled floor (0.02%) so the ratio is not divided by noise; a V2/V3 baseline below
the trigger instead yields N/A. Floored pairs are flagged as imputed and reported
separately from observed pairs. The count trigger is swept ({3, 5}).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import config as cfg

SUMMARY_COLUMNS = [
    "threshold_set_id", "background_method", "N", "f_LLOQ_label",
    "count_trigger", "comparison_name", "schedule", "antigen", "subset",
    "n_candidate_pairs", "n_computed_pairs", "n_floored_pairs", "n_observed_pairs",
    "median_fold_change", "median_fold_change_observed",
    "p25_fold_change", "p75_fold_change", "n_increase", "n_decrease",
]


def compute_fold_changes(config: dict[str, Any], classified: pd.DataFrame) -> pd.DataFrame:
    """Long fold-change table: one row per (threshold set × trigger × comparison × donor × antigen × subset)."""
    value_col = config["fold_change"]["value_column"]
    floor = config["fold_change"]["baseline_floor"]
    floor_enabled = bool(floor.get("enabled", True))
    floor_value = float(floor["floor_value"])
    floor_eligible = set(floor["floor_eligible_visits"])
    na_visits = set(floor["na_visits"])
    count_col = floor["count_column"]
    triggers = floor.get("count_trigger_sweep", [floor.get("count_trigger_primary", 3)])

    comparisons = config["visit_comparisons"]["comparisons"]
    key_cols = ["analysis_branch", "threshold_set_id", "background_method", "N", "f_LLOQ_label",
                "donor_id", "schedule", "antigen", "subset"]
    key_cols = [c for c in key_cols if c in classified.columns]

    frames: list[pd.DataFrame] = []
    for trigger in triggers:
        for comp in comparisons:
            baseline_visit = comp["baseline_visit"]
            followup_visit = comp["followup_visit"]
            schedule = comp["schedule"]
            sub = classified[
                (classified["schedule"] == schedule)
                & classified["visit"].isin([baseline_visit, followup_visit])
            ]
            if sub.empty:
                continue
            # The followup must be Quantifiable. The baseline is kept more permissively when the
            # floor is enabled so a too-LOW baseline can be rescued by the floor -- but only a
            # measured baseline qualifies: a Not-Evaluable baseline (a QC or viability-gate failure)
            # must never anchor the ratio, so it is dropped here too. (This is what makes the
            # viability gate actually bite the fold-change baseline, not just the followup.)
            followups = sub[(sub["visit"] == followup_visit) & sub["classification"].eq("Quantifiable")]
            baselines = sub[sub["visit"] == baseline_visit]
            if floor_enabled:
                baselines = baselines[baselines["classification"].ne("Not Evaluable")]
            else:
                baselines = baselines[baselines["classification"].eq("Quantifiable")]
            if followups.empty or baselines.empty:
                continue

            # Pair baseline <-> followup by the analysis key via a vectorized merge.
            merged = followups[key_cols + [value_col]].merge(
                baselines[key_cols + [value_col, count_col]],
                on=key_cols,
                suffixes=("_followup", "_baseline"),
                how="inner",
            )
            if merged.empty:
                continue

            f_val = pd.to_numeric(merged[f"{value_col}_followup"], errors="coerce")
            b_val = pd.to_numeric(merged[f"{value_col}_baseline"], errors="coerce")
            b_count = pd.to_numeric(merged[count_col], errors="coerce")

            below_trigger = floor_enabled & b_count.lt(trigger)
            floor_applied = below_trigger & (baseline_visit in floor_eligible)
            na = below_trigger & (baseline_visit in na_visits)
            b_used = b_val.where(~floor_applied, floor_value)

            fold = pd.Series(np.nan, index=merged.index)
            computable = (~na) & f_val.notna() & b_used.notna() & b_used.gt(0)
            fold[computable] = f_val[computable] / b_used[computable]

            status = pd.Series("computed", index=merged.index)
            status[floor_applied & computable] = "floored"
            status[na] = "na_below_count_threshold"
            status[(~na) & (f_val.isna() | b_used.isna())] = "missing_value"
            status[(~na) & b_used.notna() & b_used.le(0)] = "baseline_zero_or_negative"

            out = merged[key_cols].copy()
            out["count_trigger"] = int(trigger)
            out["comparison_name"] = comp["comparison_name"]
            out["baseline_visit"] = baseline_visit
            out["followup_visit"] = followup_visit
            out["baseline_value"] = b_val
            out["followup_value"] = f_val
            out["baseline_value_used"] = b_used
            out["baseline_floor_applied"] = floor_applied
            out["fold_change"] = fold
            out["fold_change_status"] = status
            frames.append(out)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fold_change_summary(fold_changes: pd.DataFrame) -> pd.DataFrame:
    """Per (threshold set × trigger × comparison × antigen × subset) summary.

    Reports statistics over all computed pairs AND over observed-only pairs
    (excluding floored/imputed baselines), so the two can be shown side by side.
    """
    if fold_changes.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    frame = fold_changes.copy()
    frame["fold_change"] = pd.to_numeric(frame["fold_change"], errors="coerce")
    floored = frame["baseline_floor_applied"].fillna(False).astype(bool)
    frame["_observed"] = frame["fold_change"].where(~floored)

    group_cols = ["analysis_branch", "threshold_set_id", "background_method", "N", "f_LLOQ_label",
                  "count_trigger", "comparison_name", "schedule", "antigen", "subset"]
    group_cols = [c for c in group_cols if c in frame.columns]
    summary = (
        frame.groupby(group_cols, dropna=False)
        .agg(
            n_candidate_pairs=("fold_change_status", "size"),
            n_computed_pairs=("fold_change", lambda s: int(s.notna().sum())),
            n_floored_pairs=("baseline_floor_applied", "sum"),
            n_observed_pairs=("_observed", lambda s: int(s.notna().sum())),
            n_observed_computed_pairs=("_observed", lambda s: int(s.notna().sum())),
            median_fold_change=("fold_change", "median"),
            median_fold_change_observed=("_observed", "median"),
            p25_fold_change=("fold_change", lambda s: s.quantile(0.25)),
            p75_fold_change=("fold_change", lambda s: s.quantile(0.75)),
            p05_fold_change_observed=("_observed", lambda s: s.quantile(0.05)),
            p95_fold_change_observed=("_observed", lambda s: s.quantile(0.95)),
            n_increase=("fold_change", lambda s: int((s > 1).sum())),
            n_decrease=("fold_change", lambda s: int((s < 1).sum())),
            n_increase_observed=("_observed", lambda s: int((s > 1).sum())),
            n_decrease_observed=("_observed", lambda s: int((s < 1).sum())),
        )
        .reset_index()
    )
    return summary


def run(config: dict[str, Any], classified: pd.DataFrame) -> dict[str, pd.DataFrame]:
    table = compute_fold_changes(config, classified)
    return {"fold_change_table": table, "fold_change_summary": fold_change_summary(table)}


if __name__ == "__main__":
    conf = cfg.load_config()
    ar = pd.read_csv(cfg.outputs_dir(conf) / "analysis_ready_results.csv")
    from . import classify

    classified = classify.run(conf, ar)["classified"]
    out = run(conf, classified)
    primary = conf["thresholds"]["primary"]
    tset = f"{primary['positivity_method']}_N{primary['N']}_f{primary['f_LLOQ_label']}".replace("%", "pct")
    summ = out["fold_change_summary"]
    summ = summ[(summ.threshold_set_id == tset) & (summ.count_trigger == 3)]
    print(summ[["comparison_name", "antigen", "subset", "n_observed_pairs",
                "median_fold_change_observed", "median_fold_change"]].to_string(index=False))
