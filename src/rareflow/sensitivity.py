"""Sensitivity analysis: parameter-retention table + robustness diagnostics.

This is the analytical centerpiece. It asks: *how much does the conclusion depend
on the analyst's threshold choices?*

Three layers:

1. **Parameter-retention table** — for every combination of {positivity method ×
   count minimum N × viability gate × f_LLOQ depth × denominator subset}, how many
   distinct donors and samples end up Quantifiable. This is the table that lets a
   reviewer see the cost of each choice at a glance.

2. **Viability-gate sweep** and **retention-by-visit** — one-dimensional views.

3. **Robustness** for two endpoints (the reported antigen-specific frequency and
   the peak fold change):
   * a **tornado** (how far each single parameter moves the endpoint),
   * a **first-order variance share** (Sobol-style: what fraction of the endpoint's
     variance across the whole grid each parameter explains), and
   * a **specification curve** (the endpoint under every combination, sorted, with
     the primary specification marked).
"""

from __future__ import annotations

import itertools
from typing import Any, Callable

import numpy as np
import pandas as pd

from . import config as cfg
from . import fold_change as fc


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
PRIMARY_BRANCH = "primary_qc_pass_only"


def _primary_branch(classified: pd.DataFrame) -> pd.DataFrame:
    """Restrict to the primary QC branch so two-branch classified tables are not double-counted.

    The clean sensitivity tables (retention, robustness) are reported on the primary branch; the
    second (review-required) branch exists for the dashboard's >=75% vs >=70% fold-change comparison.
    """
    if "analysis_branch" in classified.columns:
        return classified[classified["analysis_branch"] == PRIMARY_BRANCH]
    return classified


def viability_gate_label(gate: Any) -> str:
    return "no gate" if gate is None else f">={int(gate)}%"


def apply_viability_gate(classified: pd.DataFrame, gate: Any) -> pd.DataFrame:
    """Return a copy where results failing the viability gate are demoted.

    A result below the gate cannot be Quantifiable; we relabel it ``Not Evaluable``
    (viability failure) so the gate behaves like a real inclusion criterion across
    both the retention counts and the fold-change pairing.
    """
    if gate is None:
        return classified
    out = classified.copy()
    fail = out["viability"] < float(gate)
    out.loc[fail, "classification"] = "Not Evaluable"
    return out


def _candidate_gates(config: dict[str, Any]) -> list[Any]:
    return list(config["thresholds"]["candidate_viability_gate"])


# --------------------------------------------------------------------------- #
# 1. Parameter-retention table (the centerpiece)
# --------------------------------------------------------------------------- #
def parameter_retention(config: dict[str, Any], classified: pd.DataFrame) -> pd.DataFrame:
    """Distinct donors & samples Quantifiable under each parameter combination."""
    classified = _primary_branch(classified)
    rows: list[pd.DataFrame] = []
    for gate in _candidate_gates(config):
        gated = apply_viability_gate(classified, gate)
        quant = gated[gated["classification"] == "Quantifiable"]
        grp = quant.groupby(["background_method", "N", "f_LLOQ_label", "X", "subset"], dropna=False)
        agg = grp.agg(
            n_quantifiable_results=("result_id", "size"),
            n_donors=("donor_id", "nunique"),
            n_samples=("sample_id", "nunique"),
        ).reset_index()
        agg["viability_gate"] = viability_gate_label(gate)
        agg["viability_gate_value"] = "none" if gate is None else int(gate)
        rows.append(agg)
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    # reference totals (the full eligible population) for context
    total_donors = classified["donor_id"].nunique()
    total_samples = classified["sample_id"].nunique()
    table["pct_donors_retained"] = (table["n_donors"] / total_donors * 100).round(1)
    table["pct_samples_retained"] = (table["n_samples"] / total_samples * 100).round(1)
    return table.sort_values(
        ["subset", "background_method", "N", "f_LLOQ_label", "viability_gate"]
    ).reset_index(drop=True)


def viability_gate_sweep(config: dict[str, Any], classified: pd.DataFrame) -> pd.DataFrame:
    """For the primary threshold set, how retention moves as the viability gate tightens."""
    classified = _primary_branch(classified)
    primary = config["thresholds"]["primary"]
    method, n, f_label = primary["positivity_method"], primary["N"], primary["f_LLOQ_label"]
    rows: list[dict[str, Any]] = []
    for gate in _candidate_gates(config):
        gated = apply_viability_gate(classified, gate)
        sel = gated[
            (gated["background_method"] == method)
            & (gated["N"] == n)
            & (gated["f_LLOQ_label"] == f_label)
        ]
        for subset, sub in sel.groupby("subset"):
            rows.append(
                {
                    "viability_gate": viability_gate_label(gate),
                    "subset": subset,
                    "n_results": int(len(sub)),
                    "n_quantifiable": int((sub["classification"] == "Quantifiable").sum()),
                    "n_donors_quantifiable": int(sub.loc[sub["classification"] == "Quantifiable", "donor_id"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def retention_by_visit(config: dict[str, Any], classified: pd.DataFrame) -> pd.DataFrame:
    """Classification mix per visit, at the primary threshold set (no extra gate)."""
    classified = _primary_branch(classified)
    primary = config["thresholds"]["primary"]
    sel = classified[
        (classified["background_method"] == primary["positivity_method"])
        & (classified["N"] == primary["N"])
        & (classified["f_LLOQ_label"] == primary["f_LLOQ_label"])
    ]
    summary = (
        sel.groupby(["visit", "subset", "classification"], dropna=False)
        .size()
        .reset_index(name="n_results")
    )
    return summary


# --------------------------------------------------------------------------- #
# 2. Robustness engine (tornado, variance share, specification curve)
# --------------------------------------------------------------------------- #
def _full_factorial(param_levels: dict[str, list[Any]]) -> list[dict[str, Any]]:
    names = list(param_levels)
    return [dict(zip(names, combo)) for combo in itertools.product(*(param_levels[n] for n in names))]


def specification_table(
    param_levels: dict[str, list[Any]],
    endpoint: Callable[[dict[str, Any]], float],
) -> pd.DataFrame:
    """Endpoint value for every specification (full factorial of the parameter levels)."""
    records = []
    for spec in _full_factorial(param_levels):
        value = endpoint(spec)
        records.append({**spec, "endpoint": value})
    table = pd.DataFrame(records)
    table = table.sort_values("endpoint", na_position="last").reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    return table


def tornado(
    param_levels: dict[str, list[Any]],
    primary: dict[str, Any],
    endpoint: Callable[[dict[str, Any]], float],
) -> pd.DataFrame:
    """Range of the endpoint when each parameter varies alone, others held at primary."""
    rows = []
    base_value = endpoint(primary)
    for name, levels in param_levels.items():
        values = []
        for level in levels:
            spec = dict(primary)
            spec[name] = level
            values.append(endpoint(spec))
        finite = [v for v in values if v is not None and np.isfinite(v)]
        if not finite:
            continue
        rows.append(
            {
                "parameter": name,
                "low": min(finite),
                "high": max(finite),
                "range": max(finite) - min(finite),
                "base_value": base_value,
            }
        )
    table = pd.DataFrame(rows)
    return table.sort_values("range", ascending=False).reset_index(drop=True)


def variance_share(spec_table: pd.DataFrame, param_names: list[str]) -> pd.DataFrame:
    """First-order (Sobol-style) variance share of each parameter.

    S_i = Var( E[endpoint | parameter_i] ) / Var(endpoint), estimated from the full
    factorial grid (a correlation-ratio / main-effect decomposition). The sum over
    parameters is <= 1; the remainder is interaction variance.

    The estimate is exact for a *balanced* (complete, NaN-free) factorial. If some cells
    produced no endpoint (NaN), dropping them unbalances the groups and a raw share could
    fall outside [0, 1]; each share is therefore clamped to [0, 1] defensively and the
    residual is taken from the clamped total so the rows always sum to ~1.
    """
    valid = spec_table.dropna(subset=["endpoint"])
    total_var = float(np.var(valid["endpoint"], ddof=0)) if len(valid) else 0.0
    rows = []
    for name in param_names:
        if total_var <= 0:
            share = 0.0
        else:
            group_means = valid.groupby(name)["endpoint"].mean()
            group_sizes = valid.groupby(name)["endpoint"].size()
            grand = float(valid["endpoint"].mean())
            between = float((group_sizes * (group_means - grand) ** 2).sum() / len(valid))
            share = min(max(between / total_var, 0.0), 1.0)
        rows.append({"parameter": name, "variance_share": round(share, 4)})
    table = pd.DataFrame(rows).sort_values("variance_share", ascending=False).reset_index(drop=True)
    explained = float(table["variance_share"].sum())
    table = pd.concat(
        [table, pd.DataFrame([{"parameter": "interactions (residual)", "variance_share": round(max(1 - explained, 0.0), 4)}])],
        ignore_index=True,
    )
    return table


# --------------------------------------------------------------------------- #
# Endpoint definitions
# --------------------------------------------------------------------------- #
def _frequency_endpoint_factory(classified: pd.DataFrame, subset: str):
    """Median antigen-specific frequency (%) among Quantifiable results of a subset."""
    gate_cache: dict[Any, pd.DataFrame] = {}

    def endpoint(spec: dict[str, Any]) -> float:
        gate = spec["viability_gate"]
        if gate not in gate_cache:
            gate_cache[gate] = apply_viability_gate(classified, gate)
        gated = gate_cache[gate]
        sel = gated[
            (gated["background_method"] == spec["positivity_method"])
            & (gated["N"] == spec["N"])
            & (gated["f_LLOQ_label"] == spec["f_LLOQ_label"])
            & (gated["subset"] == subset)
            & (gated["classification"] == "Quantifiable")
        ]
        if sel.empty:
            return np.nan
        return float(sel["ag_specific_frequency"].median() * 100)

    return endpoint


def _fold_endpoint_factory(config: dict[str, Any], fold_by_gate: dict[Any, pd.DataFrame], subset: str):
    """Median observed peak fold change of a subset (excludes floored/imputed baselines)."""

    def endpoint(spec: dict[str, Any]) -> float:
        table = fold_by_gate[spec["viability_gate"]]
        sel = table[
            (table["background_method"] == spec["positivity_method"])
            & (table["N"] == spec["N"])
            & (table["f_LLOQ_label"] == spec["f_LLOQ_label"])
            & (table["count_trigger"] == spec["count_trigger"])
            & (table["subset"] == subset)
            & (~table["baseline_floor_applied"].fillna(False).astype(bool))
            & (table["fold_change"].notna())
        ]
        if sel.empty:
            return np.nan
        return float(sel["fold_change"].median())

    return endpoint


def _fold_changes_by_gate(config: dict[str, Any], classified: pd.DataFrame) -> dict[Any, pd.DataFrame]:
    """Pre-compute the fold-change table once per viability gate (gate changes pairing)."""
    out: dict[Any, pd.DataFrame] = {}
    for gate in _candidate_gates(config):
        gated = apply_viability_gate(classified, gate)
        out[gate] = fc.compute_fold_changes(config, gated)
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(config: dict[str, Any], classified: pd.DataFrame) -> dict[str, Any]:
    classified = _primary_branch(classified)
    primary = config["thresholds"]["primary"]
    subset = next(s["code"] for s in config["study"]["subsets"] if s.get("primary"))

    freq_levels = {
        "positivity_method": list(config["thresholds"]["positivity_methods"]),
        "N": [int(n) for n in config["thresholds"]["candidate_N"]],
        "f_LLOQ_label": [f["label"] for f in config["thresholds"]["candidate_f_LLOQ"]],
        "viability_gate": _candidate_gates(config),
    }
    triggers = config["fold_change"]["baseline_floor"]["count_trigger_sweep"]
    fold_levels = {**freq_levels, "count_trigger": [int(t) for t in triggers]}

    freq_primary = {
        "positivity_method": primary["positivity_method"],
        "N": primary["N"],
        "f_LLOQ_label": primary["f_LLOQ_label"],
        "viability_gate": primary["viability_gate"],
    }
    fold_primary = {**freq_primary, "count_trigger": int(config["fold_change"]["baseline_floor"]["count_trigger_primary"])}

    freq_endpoint = _frequency_endpoint_factory(classified, subset)
    fold_by_gate = _fold_changes_by_gate(config, classified)
    fold_endpoint = _fold_endpoint_factory(config, fold_by_gate, subset)

    freq_specs = specification_table(freq_levels, freq_endpoint)
    fold_specs = specification_table(fold_levels, fold_endpoint)

    return {
        "parameter_retention": parameter_retention(config, classified),
        "viability_gate_sweep": viability_gate_sweep(config, classified),
        "retention_by_visit": retention_by_visit(config, classified),
        "frequency_specification_curve": freq_specs,
        "frequency_tornado": tornado(freq_levels, freq_primary, freq_endpoint),
        "frequency_variance_share": variance_share(freq_specs, list(freq_levels)),
        "fold_specification_curve": fold_specs,
        "fold_tornado": tornado(fold_levels, fold_primary, fold_endpoint),
        "fold_variance_share": variance_share(fold_specs, list(fold_levels)),
        "_freq_primary": freq_primary,
        "_fold_primary": fold_primary,
    }


if __name__ == "__main__":
    conf = cfg.load_config()
    ar = pd.read_csv(cfg.outputs_dir(conf) / "analysis_ready_results.csv")
    from . import classify

    classified = classify.run(conf, ar)["classified"]
    out = run(conf, classified)
    print("=== parameter retention (head) ===")
    print(out["parameter_retention"].head(8).to_string(index=False))
    print("\n=== frequency variance share ===")
    print(out["frequency_variance_share"].to_string(index=False))
    print("\n=== fold tornado ===")
    print(out["fold_tornado"].to_string(index=False))
