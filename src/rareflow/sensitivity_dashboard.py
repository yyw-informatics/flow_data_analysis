"""Sensitivity-analysis dashboard.

A faithful adaptation of the real-study dashboard so this synthetic demonstration
reproduces the same sections, figures, tables, and logic. It is driven by adapter
frames built from the synthetic pipeline (see :mod:`rareflow.dashboard`); only the
biological labels differ (Treatment 1/2 instead of influenza/COVID, Antigen A/B/C
instead of H1/H3/Influenza B).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCHEMATIC_SECTION_TITLE = "Schematic: B-cell Gating Hierarchy and Antigen-Specific Readout"


def clean_text(value: object) -> str:
    if value is None:
        return ""
    try:
        if value != value:  # NaN
            return ""
    except Exception:
        pass
    return re.sub(r"\s+", " ", str(value).strip())


def _normalize_token(value: object) -> str:
    text = clean_text(value).lower()
    text = re.sub(r"[_/\\(){}\[\]:;,+*#]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def slugify(value: object, fallback: str = "value") -> str:
    text = re.sub(r"[^a-z0-9]+", "_", _normalize_token(value)).strip("_")
    return text or fallback

LOGGER = logging.getLogger(__name__)

DASHBOARD_TITLE = "Sensitivity Analysis — synthetic demonstration data"
ROW_UNIT = "normalized antigen-subset results"
SCHEMATIC_FILE = "sankey_bcell_hierarchy_schematic.html"

DENOMINATOR_SPECS = [
    {
        "id": "igd_parent",
        "label": "IgD- B cells",
        "short_label": "IgD- B cells",
        "count_column": "parent_count",
        "subset": "IgD-",
        "requires_viability_gt70": False,
    },
    {
        "id": "cd27_igd_parent",
        "label": "CD27+IgD- B cells",
        "short_label": "CD27+IgD- B cells",
        "count_column": "parent_count",
        "subset": "CD27+IgD-",
        "requires_viability_gt70": False,
    },
    {
        "id": "b_cells",
        "label": "B cells",
        "short_label": "B cells",
        "count_column": "b_cell_count",
        "subset": "",
        "requires_viability_gt70": False,
    },
    {
        "id": "lymphocytes",
        "label": "Lymphocytes",
        "short_label": "Lymphocytes",
        "count_column": "lymphocyte_count",
        "subset": "",
        "requires_viability_gt70": False,
    },
    {
        "id": "viable_cells",
        "label": "Viable cells (viability >70%)",
        "short_label": "Viable cells",
        "count_column": "viable_cell_count",
        "subset": "",
        "requires_viability_gt70": True,
    },
]

PARENT_DENOMINATOR_IDS = ("igd_parent", "cd27_igd_parent")
PARENT_SUBSETS = ("IgD-", "CD27+IgD-")


def _denominator_specs(config: dict[str, Any] | None) -> list[dict[str, Any]]:
    """C0/C6: candidate denominators from config, falling back to the module default.

    Each spec is normalized to the keys the dashboard expects (id, label, short_label,
    count_column, subset, requires_viability_gt70).
    """
    if config:
        configured = config.get("sensitivity_analysis", {}).get("candidate_denominators")
        if configured:
            return [
                {
                    "id": spec["id"],
                    "label": spec.get("label", spec["id"]),
                    "short_label": spec.get("short_label", spec.get("label", spec["id"])),
                    "count_column": spec["count_column"],
                    "subset": spec.get("subset", ""),
                    "requires_viability_gt70": bool(spec.get("requires_viability_gt70", False)),
                }
                for spec in configured
            ]
    return DENOMINATOR_SPECS


def _viability_gate_candidates(config: dict[str, Any] | None) -> list[Any]:
    """C8: swept viability inclusion gates from config; None means 'no gate'."""
    gate = (config or {}).get("sensitivity_analysis", {}).get("viability_inclusion_gate", {})
    candidates = gate.get("candidate_min_percent")
    if candidates is None:
        return [70, 75]
    return list(candidates)


def _viability_gate_label(threshold: Any) -> str:
    return "none" if threshold is None else f">= {int(threshold)}"


def _apply_parent_count_x_gate(config: dict[str, Any] | None) -> bool:
    """C2/C6: whether the parent-count X gate is applied to retention/quantifiability.

    Defaults to False (N-only quantifiability), matching the Stage-5 primary call.
    """
    if not config:
        return False
    return bool(
        config.get("stage5_parent_classification", {})
        .get("quantifiability_gate", {})
        .get("apply_parent_count_X_gate", False)
    )

CLASSIFICATION_COLORS = {
    "Not Evaluable": "#9aa4ad",
    "Not Detected": "#517ca3",
    "Detected below LLOQ": "#d49b35",
    "Quantifiable": "#3f8f62",
}


def generate_sensitivity_dashboard(
    output_paths: dict[str, Path],
    config: dict[str, Any],
    render_html: bool = True,
) -> dict[str, Path]:
    """Generate the optional 2023-2024 sensitivity diagnostics dashboard."""
    tables_dir = output_paths["tables"]
    reports_dir = output_paths["reports"]
    figures_dir = output_paths["figures"]

    frame = _load_stage4_frame(output_paths, config)
    thresholds = _load_threshold_grid(output_paths, config)
    stage5_summary = _read_optional_csv(tables_dir / "stage5_classification_summary.csv")
    background_thresholds = _read_optional_csv(tables_dir / "stage5_background_thresholds.csv")

    fold_change_summary = _read_optional_csv(tables_dir / "stage5_quantifiable_fold_change_summary.csv")
    classification_results = _read_optional_csv_cols(
        tables_dir / "stage5_classification_results.csv",
        usecols=[
            "analysis_branch", "N", "f_LLOQ_label", "background_method",
            "subset", "antigen", "stage5_classification", "ag_specific_frequency",
        ],
    )
    fold_change_pairs = _read_optional_csv_cols(
        tables_dir / "stage5_quantifiable_fold_change_table.csv",
        usecols=[
            "analysis_branch", "N", "f_LLOQ_label", "background_method", "comparison_name",
            "condition", "antigen", "subset", "panel_id", "fold_change", "baseline_floor_applied",
        ],
    )

    viability_summary = build_viability_threshold_summary(frame, config)
    viability_by_visit = build_viability_threshold_by_visit(frame, config)
    retention = build_retention_by_visit(frame, thresholds, config)
    background_summary = build_background_sensitivity_summary(stage5_summary)
    ag_specific_frequency_endpoint = build_ag_specific_frequency_endpoint(classification_results, config)
    fold_change_endpoint = build_fold_change_endpoint_summary(fold_change_summary, config)

    helper_tables = {
        "sensitivity_dashboard_viability_threshold_summary": viability_summary,
        "sensitivity_dashboard_viability_threshold_by_visit": viability_by_visit,
        "sensitivity_dashboard_retention_by_visit": retention,
        "sensitivity_dashboard_background_threshold_sensitivity": background_summary,
        "sensitivity_dashboard_ag_specific_frequency_endpoint": ag_specific_frequency_endpoint,
        "sensitivity_dashboard_fold_change_endpoint": fold_change_endpoint,
    }
    for name, table in helper_tables.items():
        path = tables_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        LOGGER.info("Wrote %s rows to %s", len(table), path)

    report_path = reports_dir / "sensitivity_dashboard_notes.md"
    write_dashboard_notes(report_path, helper_tables, background_thresholds)

    dashboard_path = figures_dir / "sensitivity_dashboard.html"
    if render_html:
        write_dashboard_html(
            dashboard_path,
            frame,
            thresholds,
            viability_summary,
            viability_by_visit,
            retention,
            background_summary,
            background_thresholds,
            classification_results,
            fold_change_pairs,
            ag_specific_frequency_endpoint,
            fold_change_endpoint,
            config,
        )
    return {
        "dashboard_html": dashboard_path,
        "notes_report": report_path,
        **{name: tables_dir / f"{name}.csv" for name in helper_tables},
    }


def build_denominator_long_table(frame: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    rows = []
    # C8: the per-denominator viability requirement threshold is config-sourced, not a literal 70.
    viable_gate = float(
        (config or {}).get("classification", {}).get("viability_not_evaluable_below_percent", 70)
    )
    for spec in _denominator_specs(config):
        subset = clean_text(spec["subset"])
        count_col = spec["count_column"]
        if count_col not in frame.columns:
            continue
        subset_frame = frame.copy()
        if subset:
            subset_frame = subset_frame[subset_frame.get("subset", "").astype(str).eq(subset)]
        if spec["requires_viability_gt70"]:
            subset_frame = subset_frame[pd.to_numeric(subset_frame.get("viability"), errors="coerce").gt(viable_gate)]
        out = subset_frame[
            [
                col
                for col in [
                    "result_id",
                    "source_row_id",
                    "subject_id",
                    "sample_id",
                    "visit_normalized",
                    "condition",
                    "antigen",
                    "subset",
                    "appendix_prethreshold_qc_status",
                    "prethreshold_qc_status",
                    "ag_specific_count",
                    "viability",
                    count_col,
                ]
                if col in subset_frame.columns
            ]
        ].copy()
        out["denominator_id"] = spec["id"]
        out["denominator_label"] = spec["label"]
        out["denominator_short_label"] = spec["short_label"]
        out["count_source_column"] = count_col
        out["count_value"] = pd.to_numeric(out[count_col], errors="coerce")
        rows.append(out)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True, sort=False)


def _sample_level_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    if "source_row_id" in frame.columns:
        return frame.drop_duplicates("source_row_id").copy()
    sample_cols = [
        col
        for col in ["subject_id", "sample_id", "visit_normalized", "condition", "panel_id", "experiment_id"]
        if col in frame.columns
    ]
    if sample_cols:
        return frame.drop_duplicates(sample_cols).copy()
    return frame.copy()


def build_viability_threshold_summary(frame: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    sample_frame = _sample_level_frame(frame)
    if sample_frame.empty or "viability" not in sample_frame.columns:
        return pd.DataFrame()
    result_viability = pd.to_numeric(frame.get("viability"), errors="coerce")
    sample_viability = pd.to_numeric(sample_frame.get("viability"), errors="coerce")
    rows = []
    # C8: sweep the viability inclusion gate from config; None = no gate (all rows retained).
    for threshold in _viability_gate_candidates(config):
        sample_present = sample_viability.notna()
        result_present = result_viability.notna()
        if threshold is None:
            sample_pass = pd.Series(True, index=sample_viability.index)
            result_pass = pd.Series(True, index=result_viability.index)
        else:
            sample_pass = sample_present & sample_viability.ge(threshold)
            result_pass = result_present & result_viability.ge(threshold)
        rows.append(
            {
                "viability_threshold_percent": np.nan if threshold is None else threshold,
                "viability_gate_label": _viability_gate_label(threshold),
                "n_source_rows": int(len(sample_frame)),
                "n_source_rows_with_viability": int(sample_present.sum()),
                "n_source_rows_passing": int(sample_pass.sum()),
                "n_source_rows_below_threshold": int((sample_present & ~sample_pass).sum()),
                "n_source_rows_missing_viability": int((~sample_present).sum()),
                # "among measured" counts only rows that have a viability value (so the no-gate row is
                # 100%, not >100% from including unmeasured rows in the numerator).
                "percent_source_rows_passing_among_measured": _pct(int((sample_pass & sample_present).sum()), int(sample_present.sum())),
                "percent_source_rows_passing_all": _pct(int(sample_pass.sum()), int(len(sample_frame))),
                "n_result_rows": int(len(frame)),
                "n_result_rows_with_viability": int(result_present.sum()),
                "n_result_rows_passing": int(result_pass.sum()),
                "percent_result_rows_passing_among_measured": _pct(int((result_pass & result_present).sum()), int(result_present.sum())),
                "percent_result_rows_passing_all": _pct(int(result_pass.sum()), int(len(frame))),
            }
        )
    return pd.DataFrame(rows)


def build_viability_threshold_by_visit(frame: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    sample_frame = _sample_level_frame(frame)
    if sample_frame.empty or "viability" not in sample_frame.columns:
        return pd.DataFrame()
    base = sample_frame.copy()
    base["viability"] = pd.to_numeric(base["viability"], errors="coerce")
    base["visit_normalized"] = base.get("visit_normalized", pd.Series("", index=base.index)).map(_display_missing)
    base["condition"] = base.get("condition", pd.Series("", index=base.index)).map(_display_missing)
    base = _observed_visit_condition_rows(base)
    rows = []
    group_cols = ["condition", "visit_normalized"]
    # C8: sweep the viability inclusion gate from config; None = no gate (all rows retained).
    for threshold in _viability_gate_candidates(config):
        for key, group in base.groupby(group_cols, dropna=False):
            condition, visit = key
            present = group["viability"].notna()
            if threshold is None:
                passing = pd.Series(True, index=group.index)
            else:
                passing = present & group["viability"].ge(threshold)
            rows.append(
                {
                    "viability_threshold_percent": np.nan if threshold is None else threshold,
                    "viability_gate_label": _viability_gate_label(threshold),
                    "condition": condition,
                    "visit_normalized": visit,
                    "n_source_rows": int(len(group)),
                    "n_with_viability": int(present.sum()),
                    "n_passing": int(passing.sum()),
                    "percent_passing_among_measured": _pct(int((passing & present).sum()), int(present.sum())),
                    "percent_passing_all": _pct(int(passing.sum()), int(len(group))),
                }
            )
    return pd.DataFrame(rows)


def build_retention_by_visit(
    frame: pd.DataFrame,
    thresholds: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    denominator_long = build_denominator_long_table(frame, config)
    qc_status_col = _qc_status_column(denominator_long)
    eligible_statuses = set(config.get("sensitivity_analysis", {}).get("qc_eligible_statuses", ["qc_pass_or_pending"]))
    # C6: quantifiability is N-only by default; X is a denominator-adequacy diagnostic. Report
    # N-only retention and the X-denominator overlay side by side, and let the config flag decide
    # which one is the default `n_retained`.
    apply_x_gate = _apply_parent_count_x_gate(config)
    rows = []
    for _, threshold in thresholds.iterrows():
        n_value = float(threshold["N"])
        x_value = float(threshold["X"])
        for spec in _denominator_specs(config):
            denom = denominator_long[denominator_long["denominator_id"].eq(spec["id"])].copy()
            denom["count_value"] = pd.to_numeric(denom["count_value"], errors="coerce")
            denom["ag_specific_count"] = pd.to_numeric(denom["ag_specific_count"], errors="coerce")
            denom["_is_evaluable"] = denom[qc_status_col].isin(eligible_statuses) & denom["count_value"].notna()
            # N-only: quantifiability depends on the antigen-specific count alone.
            denom["_is_retained_n_only"] = denom["_is_evaluable"] & denom["ag_specific_count"].ge(n_value)
            # With the X denominator-adequacy overlay applied.
            denom["_is_retained_with_x"] = denom["_is_retained_n_only"] & denom["count_value"].ge(x_value)
            denom["_is_retained"] = denom["_is_retained_with_x"] if apply_x_gate else denom["_is_retained_n_only"]
            grouped = denom.groupby(["denominator_id", "denominator_label", "visit_normalized", "condition"], dropna=False)
            for key, group in grouped:
                denominator_id, denominator_label, visit, condition = key
                n_results = len(group)
                n_evaluable = int(group["_is_evaluable"].sum())
                n_retained = int(group["_is_retained"].sum())
                n_retained_n_only = int(group["_is_retained_n_only"].sum())
                n_retained_with_x = int(group["_is_retained_with_x"].sum())
                rows.append(
                    {
                        **_threshold_fields(threshold),
                        "denominator_id": denominator_id,
                        "denominator_label": denominator_label,
                        "visit_normalized": _display_missing(visit),
                        "condition": _display_missing(condition),
                        "n_results": n_results,
                        "n_evaluable": n_evaluable,
                        "n_retained": n_retained,
                        "n_retained_n_only": n_retained_n_only,
                        "n_retained_with_x_denominator": n_retained_with_x,
                        "percent_evaluable": _pct(n_evaluable, n_results),
                        "percent_retained_among_evaluable": _pct(n_retained, n_evaluable),
                        "percent_retained_all_results": _pct(n_retained, n_results),
                        "percent_retained_n_only_among_evaluable": _pct(n_retained_n_only, n_evaluable),
                    }
                )
    return pd.DataFrame(rows)


def build_estimand_identity_summary(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Summarize Y/P, Y/V, P/V, and the algebraic identity linking them."""
    required = ["parent_count", "viable_cell_count", "ag_specific_count"]
    if frame.empty or any(col not in frame.columns for col in required):
        return pd.DataFrame()
    base = frame.copy()
    for col in [
        "parent_count",
        "viable_cell_count",
        "lymphocyte_count",
        "b_cell_count",
        "ag_specific_count",
        "ag_specific_frequency",
        "raw_probe_count",
        "raw_probe_frequency",
        "ag_specific_frequency_parent_calculated",
        "raw_probe_frequency_parent_calculated",
        "ag_specific_frequency_viable",
        "parent_fraction",
        "ag_specific_frequency_viable_from_identity",
        "ag_specific_frequency_viable_identity_residual",
    ]:
        if col in base.columns:
            base[col] = pd.to_numeric(base[col], errors="coerce")
    # B7: the count/parent identity holds on the RAW probe; use it as the identity numerator,
    # falling back per-row to ag_specific_count for legacy frames without a raw probe count.
    _raw_count = base["raw_probe_count"] if "raw_probe_count" in base.columns else pd.Series(np.nan, index=base.index)
    identity_numerator = _raw_count.where(_raw_count.notna(), base["ag_specific_count"])
    if "ag_specific_frequency_parent_calculated" not in base:
        base["ag_specific_frequency_parent_calculated"] = np.where(
            base["parent_count"].gt(0),
            identity_numerator / base["parent_count"],
            np.nan,
        )
    if "ag_specific_frequency_viable" not in base:
        base["ag_specific_frequency_viable"] = np.where(
            base["viable_cell_count"].gt(0),
            identity_numerator / base["viable_cell_count"],
            np.nan,
        )
    if "parent_fraction" not in base:
        base["parent_fraction"] = np.where(
            base["viable_cell_count"].gt(0),
            base["parent_count"] / base["viable_cell_count"],
            np.nan,
        )
    if "ag_specific_frequency_viable_from_identity" not in base:
        base["ag_specific_frequency_viable_from_identity"] = (
            base["ag_specific_frequency_parent_calculated"] * base["parent_fraction"]
        )
    if "ag_specific_frequency_viable_identity_residual" not in base:
        base["ag_specific_frequency_viable_identity_residual"] = (
            base["ag_specific_frequency_viable"] - base["ag_specific_frequency_viable_from_identity"]
        )
    base["lymphocyte_fraction"] = np.where(
        base["viable_cell_count"].gt(0) & base.get("lymphocyte_count", pd.Series(np.nan, index=base.index)).notna(),
        base.get("lymphocyte_count", pd.Series(np.nan, index=base.index)) / base["viable_cell_count"],
        np.nan,
    )
    base["b_cell_fraction"] = np.where(
        base["viable_cell_count"].gt(0) & base.get("b_cell_count", pd.Series(np.nan, index=base.index)).notna(),
        base.get("b_cell_count", pd.Series(np.nan, index=base.index)) / base["viable_cell_count"],
        np.nan,
    )
    base["viable_fraction"] = np.where(base["viable_cell_count"].gt(0), 1.0, np.nan)

    abs_tol = float(config.get("classification", {}).get("frequency_tolerance_absolute", 1e-8))
    rel_tol = float(config.get("classification", {}).get("frequency_tolerance_relative", 0.05))
    # B7: verify the source-vs-calculated identity on the RAW probe frequency (config-driven);
    # the subtracted RESULT % is reported separately, not counted as a tolerance failure.
    identity_source = config.get("classification", {}).get("identity_check_source", "raw_probe")
    source_col = "raw_probe_frequency" if identity_source == "raw_probe" else "ag_specific_frequency"
    if source_col in base.columns:
        source_parent = pd.to_numeric(base[source_col], errors="coerce")
    elif "ag_specific_frequency" in base.columns:
        source_parent = pd.to_numeric(base["ag_specific_frequency"], errors="coerce")
    else:
        source_parent = pd.Series(np.nan, index=base.index, dtype="float64")
    calculated_parent = base["ag_specific_frequency_parent_calculated"]
    source_parent_diff = (source_parent - calculated_parent).abs()
    source_parent_allowed = abs_tol + rel_tol * calculated_parent.abs().fillna(0)
    identity_residual = base["ag_specific_frequency_viable_identity_residual"].abs()
    identity_checkable = (
        base["ag_specific_frequency_parent_calculated"].notna()
        & base["ag_specific_frequency_viable"].notna()
        & base["parent_fraction"].notna()
    )
    group_cols = [col for col in ["subset", "antigen"] if col in base.columns]
    if not group_cols:
        group_cols = ["_all_results"]
        base["_all_results"] = "all"
    rows = []
    for key, group in base.groupby(group_cols, dropna=False):
        group_key = key if isinstance(key, tuple) else (key,)
        record = dict(zip(group_cols, group_key))
        idx = group.index
        valid = identity_checkable.loc[idx]
        source_valid = source_parent.loc[idx].notna() & calculated_parent.loc[idx].notna()
        rows.append(
            {
                **{col: _display_antigen(value) if col == "antigen" else _display_missing(value) for col, value in record.items()},
                "n_results": int(len(group)),
                "n_identity_checkable": int(valid.sum()),
                "median_Y_over_P_percent": _percent_value(group.loc[valid, "ag_specific_frequency_parent_calculated"].median()),
                "median_Y_over_V_percent": _percent_value(group.loc[valid, "ag_specific_frequency_viable"].median()),
                "median_P_over_V_percent": _percent_value(group.loc[valid, "parent_fraction"].median()),
                "median_lymphocyte_over_V_percent": _percent_value(group["lymphocyte_fraction"].median()),
                "median_B_over_V_percent": _percent_value(group["b_cell_fraction"].median()),
                "median_V_over_V_percent": _percent_value(group["viable_fraction"].median()),
                "max_identity_abs_residual": float(identity_residual.loc[idx][valid].max()) if int(valid.sum()) else np.nan,
                "n_source_parent_frequency_tolerance_failures": int(
                    (source_valid & source_parent_diff.loc[idx].gt(source_parent_allowed.loc[idx])).sum()
                ),
                "max_source_Y_over_P_abs_diff": (
                    float(source_parent_diff.loc[idx][source_valid].max()) if int(source_valid.sum()) else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def build_background_frequency_consistency(output_paths: dict[str, Path], config: dict[str, Any]) -> pd.DataFrame:
    """Audit whether SA-control source background frequency matches background count / parent count."""
    path = output_paths["normalized_data"] / "background_controls.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path, low_memory=False)
    required = ["parent_count", "background_positive_gate_count", "background_frequency"]
    if frame.empty or any(col not in frame.columns for col in required):
        return pd.DataFrame()
    for col in required:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame["background_frequency_calculated"] = np.where(
        frame["parent_count"].gt(0),
        frame["background_positive_gate_count"] / frame["parent_count"],
        np.nan,
    )
    frame["background_frequency_abs_diff"] = (
        frame["background_frequency"] - frame["background_frequency_calculated"]
    ).abs()
    abs_tol = float(config.get("classification", {}).get("frequency_tolerance_absolute", 1e-8))
    rel_tol = float(config.get("classification", {}).get("frequency_tolerance_relative", 0.05))
    frame["background_frequency_allowed_diff"] = (
        abs_tol + rel_tol * frame["background_frequency_calculated"].abs().fillna(0)
    )
    frame["background_frequency_tolerance_failure"] = (
        frame["background_frequency"].notna()
        & frame["background_frequency_calculated"].notna()
        & frame["background_frequency_abs_diff"].gt(frame["background_frequency_allowed_diff"])
    )
    group_cols = [col for col in ["subset", "antigen"] if col in frame.columns]
    if not group_cols:
        frame["_all_controls"] = "all"
        group_cols = ["_all_controls"]
    rows = []
    for key, group in frame.groupby(group_cols, dropna=False):
        group_key = key if isinstance(key, tuple) else (key,)
        record = dict(zip(group_cols, group_key))
        checkable = group["background_frequency_calculated"].notna() & group["background_frequency"].notna()
        failures = group[group["background_frequency_tolerance_failure"]]
        rows.append(
            {
                **{col: _display_antigen(value) if col == "antigen" else _display_missing(value) for col, value in record.items()},
                "n_background_controls": int(len(group)),
                "n_frequency_checkable": int(checkable.sum()),
                "n_tolerance_failures": int(group["background_frequency_tolerance_failure"].sum()),
                "max_abs_diff": float(group.loc[checkable, "background_frequency_abs_diff"].max()) if int(checkable.sum()) else np.nan,
                "max_source_background_frequency": (
                    float(failures["background_frequency"].max()) if not failures.empty else np.nan
                ),
                "max_calculated_background_frequency": (
                    float(failures["background_frequency_calculated"].max()) if not failures.empty else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def build_background_sensitivity_summary(stage5_summary: pd.DataFrame) -> pd.DataFrame:
    if stage5_summary.empty:
        return pd.DataFrame()
    frame = stage5_summary.copy()
    if "analysis_branch" in frame.columns:
        primary = frame[frame["analysis_branch"].eq("primary_qc_pass_only")]
        if not primary.empty:
            frame = primary
    frame["threshold_base_id"] = frame.apply(_threshold_base_id, axis=1)
    frame["threshold_button_label"] = frame.apply(_threshold_button_label, axis=1)
    return frame


def build_ag_specific_frequency_endpoint(classification_results: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Antigen-specific frequency among Quantifiable results at the default threshold, by antigen x subset.

    Sourced from the Stage-5 classification results (the same Quantifiable universe used by the
    result-category table and the fold-change endpoint), so all three endpoints agree on which
    results count. (The earlier Stage-4 `retained_distribution` source used a different `parent_rule`
    gate and disagreed -- e.g. it reported more Antigen B results than were actually Quantifiable.)
    """
    columns = ["subset", "antigen", "n_results", "median_ag_specific_frequency", "iqr_low", "iqr_high", "p05", "p95"]
    if classification_results is None or classification_results.empty:
        return pd.DataFrame(columns=columns)
    n, f = _primary_candidate(config)
    method = str(config.get("stage5_parent_classification", {}).get("plot_threshold_background_method", "p95"))
    df = classification_results
    selected = df[
        df.get("analysis_branch", "").astype(str).eq("primary_qc_pass_only")
        & pd.to_numeric(df.get("N"), errors="coerce").eq(n)
        & df.get("f_LLOQ_label", "").astype(str).eq(f)
        & df.get("background_method", "").astype(str).eq(method)
        & df.get("stage5_classification", "").astype(str).eq("Quantifiable")
    ].copy()
    if selected.empty:
        return pd.DataFrame(columns=columns)
    selected["ag_specific_frequency"] = pd.to_numeric(selected["ag_specific_frequency"], errors="coerce")
    grouped = (
        selected.groupby(["subset", "antigen"], dropna=False)["ag_specific_frequency"]
        .agg(
            n_results="count",
            median_ag_specific_frequency="median",
            iqr_low=lambda x: x.quantile(0.25),
            iqr_high=lambda x: x.quantile(0.75),
            p05=lambda x: x.quantile(0.05),
            p95=lambda x: x.quantile(0.95),
        )
        .reset_index()
    )
    return grouped[columns].sort_values(["subset", "antigen"]).reset_index(drop=True)


def build_fold_change_endpoint_summary(fold_change_summary: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Fold-change endpoints at the default threshold, by comparison x condition x antigen x subset.

    Reads the regenerated `stage5_quantifiable_fold_change_summary` (primary branch). The observed-only
    and with-floored medians are shown side by side so the effect of the 0.02% baseline floor is visible:
    `median_fold_change_observed` excludes imputed baselines, `median_fold_change_with_floored` includes them.
    """
    # Source columns selected from the summary; median_fold_change is the with-floored (all-computed) value.
    source_columns = [
        "comparison_name", "condition", "antigen", "subset", "panel_id",
        "n_observed_computed_pairs", "n_floored_pairs",
        "median_fold_change_observed", "median_fold_change",
        "p05_fold_change_observed", "p95_fold_change_observed",
        "n_increase_observed", "n_decrease_observed",
    ]
    rename = {"median_fold_change": "median_fold_change_with_floored"}
    columns = [rename.get(col, col) for col in source_columns]
    if fold_change_summary is None or fold_change_summary.empty:
        return pd.DataFrame(columns=columns)
    n, f = _primary_candidate(config)
    method = str(config.get("stage5_parent_classification", {}).get("plot_threshold_background_method", "p95"))
    df = fold_change_summary.copy()
    selected = df[
        df.get("analysis_branch", "").astype(str).eq("primary_qc_pass_only")
        & pd.to_numeric(df.get("N"), errors="coerce").eq(n)
        & df.get("f_LLOQ_label", "").astype(str).eq(f)
        & df.get("background_method", "").astype(str).eq(method)
    ]
    if selected.empty:
        return pd.DataFrame(columns=columns)
    present = [col for col in source_columns if col in selected.columns]
    out = selected[present].rename(columns=rename).copy()
    sort_cols = [col for col in ["subset", "antigen", "comparison_name", "condition", "panel_id"] if col in out.columns]
    return out.sort_values(sort_cols).reset_index(drop=True)


def write_dashboard_html(
    output_file: Path,
    frame: pd.DataFrame,
    thresholds: pd.DataFrame,
    viability_summary: pd.DataFrame,
    viability_by_visit: pd.DataFrame,
    retention: pd.DataFrame,
    background_summary: pd.DataFrame,
    background_thresholds: pd.DataFrame,
    classification_results: pd.DataFrame,
    fold_change_pairs: pd.DataFrame,
    ag_specific_frequency_endpoint: pd.DataFrame,
    fold_change_endpoint: pd.DataFrame,
    config: dict[str, Any],
) -> Path:
    asset_dir = output_file.parent / "sensitivity_dashboard_assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    _write_plotly_asset(asset_dir)

    viability_src = _write_plot_asset(
        _viability_threshold_figure(viability_by_visit),
        asset_dir / "viability_threshold_sensitivity.html",
        output_file.parent,
    )
    retention_trends_src = _write_plot_asset(
        _retention_visit_bar_figure(retention, thresholds),
        asset_dir / "retention_visit_threshold_overview.html",
        output_file.parent,
    )
    background_overview_src = _write_plot_asset(
        _background_overview_figure(background_summary, thresholds),
        asset_dir / "background_threshold_overview.html",
        output_file.parent,
    )
    ag_frequency_fig_src = _write_plot_asset(
        _ag_specific_frequency_figure(classification_results, config),
        asset_dir / "ag_specific_frequency_distribution.html",
        output_file.parent,
    )
    frequency_method_src = _write_plot_asset(
        _frequency_method_sensitivity_figure(classification_results, config),
        asset_dir / "frequency_method_sensitivity.html",
        output_file.parent,
    )
    schedule_visit_src = _write_plot_asset(
        _schedule_visit_figure(config),
        asset_dir / "schedule_visit_schematic.html",
        output_file.parent,
    )
    covid_baseline_src = _write_plot_asset(
        _covid_baseline_choice_figure(fold_change_pairs, config),
        asset_dir / "covid_baseline_choice.html",
        output_file.parent,
    )
    fold_change_dist_src = _write_plot_asset(
        _fold_change_distribution_figure(fold_change_pairs, config),
        asset_dir / "fold_change_distribution.html",
        output_file.parent,
    )
    fold_change_positivity_src = _write_plot_asset(
        _fold_change_positivity_sensitivity_figure(fold_change_pairs, config),
        asset_dir / "fold_change_positivity_sensitivity.html",
        output_file.parent,
    )
    fold_change_count_src = _write_plot_asset(
        _fold_change_count_sensitivity_figure(fold_change_pairs, config),
        asset_dir / "fold_change_count_sensitivity.html",
        output_file.parent,
    )
    explorer_data = build_fold_change_explorer_data(fold_change_pairs, config)
    explorer_src = (
        _write_explorer_asset(explorer_data, asset_dir / "fold_change_explorer.html", output_file.parent)
        if explorer_data else ""
    )
    # Threshold-robustness ("multiverse") analysis for both endpoints.
    fc_long = _robustness_grid_long_foldchange(fold_change_pairs, config)
    fc_robust_cells, fc_robust_attr = build_robustness_summary(fc_long, ["lane", "antigen", "subset"], config)
    fc_robust_table = _robustness_table_html(
        fc_robust_cells, ["lane", "antigen", "subset"],
        {"lane": "Schedule", "antigen": "Antigen", "subset": "Subset"}, "fold")
    fc_robust_sentence = _robustness_attr_sentence(fc_robust_attr)
    freq_long = _robustness_grid_long_frequency(classification_results, config)
    freq_robust_cells, freq_robust_attr = build_robustness_summary(freq_long, ["antigen", "subset"], config)
    freq_robust_table = _robustness_table_html(
        freq_robust_cells, ["antigen", "subset"], {"antigen": "Antigen", "subset": "Subset"}, "freq")
    freq_robust_sentence = _robustness_attr_sentence(freq_robust_attr)
    default_n, default_f = _primary_candidate(config)
    default_method_label = _METHOD_LABEL.get(_default_method(config), _default_method(config))
    default_threshold_text = (
        f"{default_method_label} background cutoff, N &ge; {default_n} antigen-specific events, "
        f"f<sub>LLOQ</sub> = {default_f}"
    )
    gate_params = _gate_parameter_blocks(thresholds, config, background_thresholds)
    gate_params_qc = gate_params["qc"]
    gate_params_positivity = gate_params["positivity"]
    gate_params_quantifiability = gate_params["quantifiability"]
    gate_params_frequency = gate_params["frequency"]
    gate_params_foldchange = gate_params["foldchange"]
    math_details = _math_details_html()
    viability_summary_table = _viability_summary_table_html(viability_summary)
    background_threshold_table = _background_threshold_table_html(background_thresholds)
    ag_specific_frequency_table = _ag_specific_frequency_table_html(ag_specific_frequency_endpoint)
    fold_change_endpoint_table = _fold_change_endpoint_table_html(fold_change_endpoint)
    baseline_imputation_table = _baseline_imputation_table_html(fold_change_pairs, config)
    explorer_section = (
        f"""
    <section id="q-foldchange-explorer">
      <h2>Explore your own thresholds</h2>
      <ul class="note-list">
        <li>Pick a positivity cutoff and a Treatment-2-first baseline; the figure redraws for your choice.</li>
        <li>These are the two gates that actually move the fold change.</li>
        <li>N, f<sub>LLOQ</sub> and the viability gate are held at the recommended values because they change the fold change negligibly.</li>
        <li>Box = IQR, line = median, whiskers = 5th&ndash;95th percentile; dotted line = 1&times;.</li>
      </ul>
      <iframe class="plot-frame xxtall" src="{explorer_src}" title="Interactive fold-change threshold explorer"></iframe>
    </section>"""
        if explorer_src else ""
    )
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{DASHBOARD_TITLE}</title>
  <script>
    window.MathJax = {{
      tex: {{ displayMath: [["\\\\[", "\\\\]"]], inlineMath: [["\\\\(", "\\\\)"]] }},
      svg: {{ fontCache: "global" }}
    }};
  </script>
  <script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
  <style>
    :root {{
      color-scheme: light;
      --ink: #16202a;
      --muted: #566273;
      --border: #d6dde5;
      --panel: #f7f9fb;
      --accent: #2f6f8f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: var(--ink);
      background: #ffffff;
    }}
    header {{
      padding: 18px 28px;
      border-bottom: 1px solid var(--border);
      background: #ffffff;
    }}
    h1 {{
      margin: 0;
      font-size: 28px;
      line-height: 1.15;
      font-weight: 700;
      letter-spacing: 0;
    }}
    main {{ background: #fbfcfd; }}
    section {{
      padding: 22px 28px;
      border-bottom: 1px solid var(--border);
      background: #ffffff;
    }}
    section:nth-of-type(even) {{ background: var(--panel); }}
    h2 {{
      margin: 0 0 12px;
      font-size: 23px;
      line-height: 1.2;
      font-weight: 700;
      letter-spacing: 0;
    }}
    h3 {{
      margin: 0 0 8px;
      font-size: 17px;
      line-height: 1.25;
      font-weight: 700;
      letter-spacing: 0;
    }}
    p, li {{
      font-size: 14px;
      line-height: 1.5;
      color: var(--muted);
    }}
    .schematic {{
      padding-top: 14px;
      padding-bottom: 14px;
      background: #ffffff;
    }}
    .schematic iframe {{
      width: 100%;
      height: 305px;
      border: 1px solid var(--border);
      background: white;
    }}
    .category-banner {{
      background: linear-gradient(180deg, #f1f7fb 0%, #ffffff 100%);
      border-left: 5px solid var(--accent);
      padding: 18px 28px 14px;
      border-bottom: 1px solid var(--border);
    }}
    .category-banner h2 {{
      font-size: 16px;
      font-weight: 600;
      margin: 4px 0 8px;
      color: var(--muted);
    }}
    .category-banner .banner-tag {{
      display: inline-block;
      background: var(--accent);
      color: white;
      font-size: 23px;
      font-weight: 700;
      letter-spacing: 0.5px;
      padding: 6px 14px;
      border-radius: 4px;
      margin-bottom: 4px;
      text-transform: uppercase;
    }}
    .category-banner p {{
      margin: 4px 0;
      color: var(--ink);
      font-size: 14px;
    }}
    .category-banner .banner-label {{
      display: block;
      font-weight: 700;
      color: var(--accent);
      margin: 12px 0 2px;
    }}
    .param {{
      margin: 4px 0 8px;
      font-size: 14px;
      color: var(--ink);
    }}
    .param .param-name {{
      font-weight: 700;
    }}
    .param .param-def {{
      color: var(--muted);
    }}
    .param ul.param-values {{
      margin: 3px 0 0;
      padding-left: 22px;
    }}
    .param ul.param-values li {{
      margin: 2px 0;
      font-size: 13.5px;
      color: var(--ink);
    }}
    .gate-index {{
      background: linear-gradient(180deg, #eef5fa 0%, #ffffff 100%);
      border-left: 5px solid var(--accent);
    }}
    .gate-index ol, .gate-index ul {{
      margin: 10px 0 0;
      padding-left: 22px;
    }}
    .gate-index ul ul {{
      margin: 4px 0 2px;
    }}
    .gate-index li {{
      margin: 6px 0;
      color: var(--ink);
      font-size: 14px;
    }}
    .gate-index li a {{
      color: var(--accent);
      font-weight: 700;
      text-decoration: none;
    }}
    .gate-index li a:hover {{ text-decoration: underline; }}
    .definitions-box {{
      background: #fbfbf3;
      border: 1px solid #e6e2cf;
      padding: 10px 14px;
      margin: 0 0 14px;
      max-width: 1180px;
    }}
    .definitions-box .term {{
      font-family: "Cambria Math", "STIX Two Math", Cambria, Georgia, serif;
      font-weight: 700;
      color: var(--accent);
      font-size: 15px;
    }}
    .definitions-box dt {{
      margin: 4px 0 0;
    }}
    .definitions-box dd {{
      margin: 0 0 6px 24px;
      color: var(--muted);
      font-size: 13px;
    }}
    .summary-table td.highlight-cell {{
      background: #fff6e0;
      font-weight: 700;
      color: var(--ink);
    }}
    .summary-table tr.highlight-row td {{
      background: #fef9ef;
    }}
    .summary-table tr.highlight-row td:first-child {{
      border-left: 3px solid #c98a1f;
      padding-left: 6px;
      font-weight: 700;
    }}
    .doc-grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }}
    .doc-item {{
      min-width: 0;
      padding: 10px 0;
      border-top: 2px solid var(--border);
    }}
    .doc-item strong {{
      display: block;
      margin-bottom: 4px;
      font-size: 13px;
      color: var(--ink);
    }}
    .note {{
      max-width: 1120px;
      margin: 6px 0 12px;
      color: var(--muted);
    }}
    .callout {{
      max-width: 1180px;
      padding: 12px 14px;
      border-left: 4px solid var(--accent);
      background: #eef6f9;
      color: var(--ink);
      font-size: 14px;
      line-height: 1.5;
    }}
    .callout .note-list {{
      margin: 0;
      color: var(--ink);
    }}
    .callout .note-list li {{
      color: var(--ink);
    }}
    .insight-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin: 12px 0;
    }}
    .insight-item {{
      min-width: 0;
      padding: 11px 0;
      border-top: 2px solid var(--border);
    }}
    .insight-item strong {{
      display: block;
      margin-bottom: 4px;
      color: var(--ink);
      font-size: 13px;
    }}
    .scroll-table {{
      width: 100%;
      overflow-x: auto;
    }}
    .parameter-list {{
      max-width: 1180px;
      margin: 4px 0 14px;
      padding-left: 20px;
    }}
    .parameter-list li {{
      margin-bottom: 10px;
    }}
    .parameter-list strong {{
      color: var(--ink);
    }}
    .parameter-list .definition {{
      color: var(--muted);
    }}
    .parameter-list .tested-values {{
      display: block;
      margin-top: 2px;
      color: var(--ink);
      font-size: 13px;
    }}
    .summary-table tr.primary-row td {{
      background: #fff6e0;
    }}
    .summary-table tr.primary-row td:first-child {{
      border-left: 3px solid #c98a1f;
      padding-left: 6px;
    }}
    .callout li.callout-highlight {{
      font-weight: 700;
      background: #fff6e0;
      padding: 2px 6px;
      margin-left: -6px;
      border-radius: 3px;
    }}
    .note-list {{
      max-width: 1180px;
      margin: 6px 0 12px;
      padding-left: 20px;
    }}
    .note-list li {{
      margin-bottom: 4px;
    }}
    .note-list ul {{
      margin: 4px 0 4px;
      padding-left: 22px;
    }}
    .sub-head {{
      display: block;
      font-weight: 700;
      font-size: 15px;
      color: var(--accent);
      margin: 16px 0 4px;
    }}
    .math-details {{
      max-width: 1180px;
      margin: 8px 0 4px;
      border-top: 2px solid var(--border);
      padding-top: 10px;
    }}
    .math-details summary {{
      cursor: pointer;
      font-weight: 700;
      color: var(--ink);
    }}
    .math-block {{
      padding: 8px 0 2px;
      color: var(--ink);
    }}
    .audit-table summary {{
      cursor: pointer;
      font-weight: 700;
      color: var(--ink);
      margin: 10px 0;
    }}
    .plot-slot {{ display: none; }}
    .plot-slot.active {{ display: block; }}
    .plot-frame {{
      width: 100%;
      border: 0;
      display: block;
      background: #ffffff;
    }}
    .plot-frame.xxtall {{ height: 880px; }}
    .plot-frame.xtall {{ height: 760px; }}
    .plot-frame.tall {{ height: 700px; }}
    .plot-frame.medium {{ height: 500px; }}
    .plot-frame.short {{ height: 430px; }}
    .summary-table {{
      width: 100%;
      border-collapse: collapse;
      margin-top: 8px;
      font-size: 13px;
      background: white;
    }}
    .summary-table th, .summary-table td {{
      border-bottom: 1px solid var(--border);
      padding: 7px 8px;
      text-align: left;
      white-space: nowrap;
    }}
    .summary-table th {{ color: var(--muted); font-weight: 700; }}
    .summary-table th[title] {{
      cursor: help;
      text-decoration: underline dotted;
      text-underline-offset: 3px;
    }}
    .summary-table td.wrap, .summary-table th.wrap {{
      white-space: normal;
      min-width: 260px;
    }}
    @media (max-width: 1050px) {{
      .doc-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .insight-grid {{ grid-template-columns: 1fr; }}
    }}
    @media (max-width: 680px) {{
      header, section {{ padding-left: 16px; padding-right: 16px; }}
      .doc-grid {{ grid-template-columns: 1fr; }}
      .schematic iframe {{ height: 340px; }}
    }}
  </style>
</head>
<body>
  <header><h1>{DASHBOARD_TITLE}</h1></header>
  <main>
    <section class="gate-index">
      <h2>Analysis workflow</h2>
      <p class="note">Each result is one antigen &times; parent-subset measurement from a sample. Results move through three classification gates and are then summarized as two endpoints. Each gate applies a single threshold whose candidate values are swept in the section below.</p>
      <ul>
        <li><a href="#cat-qc">QC acceptance</a>: is the sample usable? Failures are <em>Not Evaluable</em>.</li>
        <li><a href="#cat-positivity">Positivity</a>: does the raw probe frequency exceed the background cutoff T? Results are <em>Not Detected</em> or detected above background.</li>
        <li><a href="#cat-quantifiability">Quantifiability (LLOQ)</a>: are there at least N antigen-specific cells? Results are <em>Detected below LLOQ</em> or <em>Quantifiable</em>.</li>
        <li><a href="#cat-frequency">Endpoints</a>: the Quantifiable results are summarized as two endpoints:
          <ul>
            <li><a href="#q-frequency-size">Ag-specific frequency</a></li>
            <li><a href="#q-foldchange-size">Baseline-to-peak fold change</a></li>
          </ul>
        </li>
      </ul>
    </section>
    <section class="gate-index">
      <h2>Analysis questions</h2>
      <p class="note">Common questions about this analysis &mdash; <strong>each question is a link</strong>; click it to jump straight to the section that answers it.</p>
      <ul>
        <li><a href="#cat-qc">Which viability gate should we require?</a></li>
        <li><a href="#cat-positivity">What is the positivity threshold, and how is it set?</a></li>
        <li><a href="#cat-quantifiability">What count makes a result reliable enough to use (Quantifiable)?</a></li>
        <li><a href="#q-frequency-size">How large is the antigen-specific memory B-cell response?</a></li>
        <li><a href="#q-frequency-threshold">Does the positivity threshold change the Ag-specific frequency?</a></li>
        <li><a href="#q-frequency-robustness">Which threshold choice moves the Ag-specific frequency most?</a></li>
        <li><a href="#q-covid-baseline">For Treatment-2-first, which baseline should we use?</a></li>
        <li><a href="#q-foldchange-positivity">Does the positivity threshold change the fold change?</a></li>
        <li><a href="#q-foldchange-count">Does the quantifiability threshold (N) change the fold change?</a></li>
        <li><a href="#q-foldchange-robustness">Which threshold choice moves the fold change most?</a></li>
        <li><a href="#q-foldchange-size">How much do responses rise from baseline to peak (recommended settings)?</a></li>
        <li><a href="#q-foldchange-explorer">Explore the fold change under thresholds I choose.</a></li>
      </ul>
    </section>
    <section>
      <h2>Math reference</h2>
      <p class="note">Formal definitions and formulas, collapsed for readability.</p>
      {math_details}
    </section>
    <section class="schematic">
      <h2>{SCHEMATIC_SECTION_TITLE}</h2>
      <iframe src="{SCHEMATIC_FILE}" title="{SCHEMATIC_SECTION_TITLE}"></iframe>
    </section>

    <section class="category-banner" id="cat-qc">
      <span class="banner-tag">QC acceptance</span>
      <h2>Not Evaluable, and the viability gate</h2>
      <p>A sample is usable only with adequate viability, a matched SA-only control, comparable parent counts, and no unrecoverable artifact. Viability is applied as an inclusion gate and swept across candidate cutoffs.</p>
      <p class="banner-label">Parameters tested</p>
      {gate_params_qc}
    </section>
    <section>
      <h2>Viability gate sensitivity</h2>
      <p class="note">Pass rate at each viability gate (left) and the additional data lost by tightening, in percentage points (right). The no-gate row passes 100% of measured samples.</p>
      {viability_summary_table}
      <iframe class="plot-frame short" src="{viability_src}" title="Viability gate sensitivity"></iframe>
    </section>

    <section class="category-banner" id="cat-positivity">
      <span class="banner-tag">Positivity</span>
      <h2>Detected vs Not Detected</h2>
      <ul class="note-list">
        <li>A result is positive when its <strong>raw probe frequency</strong> exceeds the background cutoff T estimated from matched SA-only controls.</li>
        <li>Antigen B and Antigen C use <strong>panel-specific</strong> cutoffs; Antigen A uses a pooled cutoff.</li>
        <li>Positivity uses the raw probe frequency; the antigen-specific frequency reported as an endpoint is background-subtracted.</li>
      </ul>
      <p class="banner-label">Parameters tested</p>
      {gate_params_positivity}
    </section>
    <section>
      <h2>Background cutoff sensitivity</h2>
      <ul class="note-list">
        <li>Detection and quantifiable rates are shown among evaluable results under each cutoff method.</li>
        <li>Detection depends on the method alone, so it is shown once per subset.</li>
        <li>Quantifiable rates are shown for N = 3 and N = 5.</li>
        <li>By count, mean+3&middot;SD is the strictest method and median+3&middot;MAD the most permissive.</li>
        <li>So the positivity method changes retention more than N or f<sub>LLOQ</sub>.</li>
      </ul>
      <iframe class="plot-frame medium" src="{background_overview_src}" title="Background cutoff sensitivity"></iframe>
      <details class="audit-table">
        <summary>Background cutoffs and control counts</summary>
        <p class="note">The cutoff T each method produces per antigen and subset, the number of SA controls behind it, and any fallback, zero-MAD, or underpowered flag.</p>
        {background_threshold_table}
      </details>
    </section>

    <section class="category-banner" id="cat-quantifiability">
      <span class="banner-tag">Quantifiability (LLOQ)</span>
      <h2>Detected below LLOQ vs Quantifiable</h2>
      <p>A positive result is Quantifiable when it has at least N antigen-specific events. The call depends on N alone; the parent-cell depth X is reported only as a denominator-adequacy diagnostic.</p>
      <p class="banner-label">Parameters tested</p>
      {gate_params_quantifiability}
    </section>
    <section>
      <h2>Retention by visit</h2>
      <ul class="note-list">
        <li>Bar height is the percent of evaluable results that remain Quantifiable after the count requirement.</li>
        <li>Each bar is labeled with the raw <strong>retained / evaluable</strong> counts.</li>
        <li>Panels are arranged by parent subset (rows) and treatment schedule (columns).</li>
        <li>Within each panel the x-axis is the visit.</li>
        <li>Bar colour identifies the schedule; the lighter bar = N = 3 and the darker bar = N = 5.</li>
        <li>Control and missing-visit records are excluded.</li>
      </ul>
      <iframe class="plot-frame tall" src="{retention_trends_src}" title="Retention by visit"></iframe>
    </section>

    <section class="category-banner" id="cat-frequency">
      <span class="banner-tag">Endpoint: frequency</span>
      <h2>Antigen-specific frequency</h2>
      <p>The background-subtracted antigen-specific frequency (probe % &minus; SA %) of the Quantifiable results, by antigen and parent subset, at the default threshold.</p>
      <p class="banner-label">Parameters tested</p>
      {gate_params_frequency}
    </section>
    <section id="q-frequency-size">
      <h2>Frequency distribution (default threshold)</h2>
      <ul class="note-list">
        <li><strong>Default threshold:</strong> {default_threshold_text}.</li>
        <li>One box per antigen &times; subset (Quantifiable results).</li>
        <li>Box = IQR; line = median; whiskers = 5th&ndash;95th percentile.</li>
        <li>y-axis: % of parent subset, log scale.</li>
        <li><strong>Finding:</strong> frequencies cluster near 0.1&ndash;0.2%.</li>
      </ul>
      <iframe class="plot-frame medium" src="{ag_frequency_fig_src}" title="Antigen-specific frequency distribution"></iframe>
      <details class="audit-table">
        <summary>Show summary table</summary>
        {ag_specific_frequency_table}
      </details>
    </section>
    <section id="q-frequency-threshold">
      <h2>Does the positivity threshold change the Ag-specific frequency?</h2>
      <ul class="note-list">
        <li>One group of boxes per antigen; within each, one box per positivity method (N held fixed).</li>
        <li>The two subset panels share an identical y-axis, so they can be compared directly.</li>
        <li><strong>Finding:</strong> stricter cutoffs (mean+3&middot;SD, p99) increase the median.</li>
        <li>N and f<sub>LLOQ</sub> change it negligibly.</li>
      </ul>
      <iframe class="plot-frame medium" src="{frequency_method_src}" title="Ag-specific frequency by positivity method"></iframe>
    </section>
    <section id="q-frequency-robustness">
      <h2>Which threshold choice moves the Ag-specific frequency most?</h2>
      <ul class="note-list">
        <li>The frequency is recomputed at every combination of the threshold gates (positivity method &times; count N &times; viability) &mdash; 16 settings per cell.</li>
        <li>{freq_robust_sentence}</li>
        <li>f<sub>LLOQ</sub> is excluded because it has no effect (quantifiability is count-only).</li>
        <li>These are robustness ranges over defensible analyst choices, not confidence intervals.</li>
      </ul>
      <p class="note">For each antigen &times; subset: the <strong>range</strong> across all 16 settings, the <strong>swing</strong> (how many-fold the answer moves between its lowest and highest setting), and the <strong>most impactful threshold</strong> &mdash; the one knob that explains most of that movement. Sorted most-sensitive first; <strong>sensitive</strong> rows (swing &gt; 3&times;) are shaded.</p>
      {freq_robust_table}
    </section>

    <section class="category-banner" id="cat-foldchange">
      <span class="banner-tag">Endpoint: fold change</span>
      <h2>Fold change (baseline to peak)</h2>
      <p>Visit-to-visit ratio of the background-subtracted frequency. The schedule sets the baseline and peak visits (shown next).</p>
      <p class="banner-label">Parameters tested</p>
      {gate_params_foldchange}
    </section>
    <section>
      <h2>Schedule and visits</h2>
      <ul class="note-list">
        <li>Green star = Treatment-1 dose; gray = PBMC draw; arrows = baseline&rarr;peak comparison.</li>
        <li>Visits: V1 = Day 0, V2 = Day 28, V3 = Day 56, V4 = Day 180.</li>
        <li>Treatment-2-first gets Treatment 1 at V2 &rarr; two baselines: Day 0 (V1) and Treatment-1 dose day (V2), both vs the V3 peak.</li>
      </ul>
      <iframe class="plot-frame medium" src="{schedule_visit_src}" title="Treatment schedule and visits"></iframe>
    </section>
    <section id="q-covid-baseline">
      <h2>Treatment-2-first: which baseline?</h2>
      <p class="sub-head">First: how many baselines need imputing?</p>
      <ul class="note-list">
        <li>The Day 0 (V1) sample is pre-Treatment-1, so many subjects have a near-zero baseline.</li>
        <li>A near-zero baseline falls below the count trigger and must be imputed (set to the 0.02% floor).</li>
        <li>The Treatment-1 dose day (V2) sample is post-Treatment-1 and is always measurable.</li>
        <li><strong>Findings</strong>
          <ul>
            <li>The Day 0 baseline imputes many baselines.</li>
            <li>The Treatment-1 dose day baseline imputes none, so it is the more defensible baseline.</li>
          </ul>
        </li>
      </ul>
      {baseline_imputation_table}
      <p class="sub-head">Then: how the imputation changes the fold change</p>
      <ul class="note-list">
        <li>Three handlings of the baseline are shown per antigen:
          <ul>
            <li><strong>Day 0, near-zero baselines imputed</strong> &mdash; kept at the 0.02% floor.</li>
            <li><strong>Day 0, near-zero baselines excluded</strong> &mdash; those subjects removed.</li>
            <li><strong>Treatment-1 dose day</strong> &mdash; no imputation needed.</li>
          </ul>
        </li>
        <li>Box = IQR, line = median, whiskers = 5th&ndash;95th percentile.</li>
        <li>The dotted line marks 1&times; (no change).</li>
        <li><strong>Findings</strong>
          <ul>
            <li>Imputed divides the peak by the 0.02% floor, giving very large, inflated ratios.</li>
            <li>Excluded keeps only subjects with a measurable Day-0 baseline (Treatment-1-experienced), giving a biased, modest ratio.</li>
            <li>Either way Day 0 is problematic; the Treatment-1 dose day baseline avoids the choice.</li>
          </ul>
        </li>
      </ul>
      <iframe class="plot-frame medium" src="{covid_baseline_src}" title="Treatment-2-first baseline choice"></iframe>
    </section>
    <section id="q-foldchange-positivity">
      <h2>Does the positivity threshold change the fold change?</h2>
      <ul class="note-list">
        <li>Median observed fold change under each positivity method, one panel per schedule (N and f<sub>LLOQ</sub> held at the default).</li>
        <li><strong>Finding:</strong> a stricter positivity cutoff raises the fold change modestly.</li>
      </ul>
      <iframe class="plot-frame short" src="{fold_change_positivity_src}" title="Fold change vs positivity threshold"></iframe>
    </section>
    <section id="q-foldchange-count">
      <h2>Does the quantifiability threshold (N) change the fold change?</h2>
      <ul class="note-list">
        <li>Median observed fold change at N = 3 vs N = 5, one panel per schedule (positivity method and f<sub>LLOQ</sub> held at the default).</li>
        <li><strong>Finding:</strong> requiring 3 vs 5 antigen-specific cells barely changes the fold change.</li>
      </ul>
      <iframe class="plot-frame short" src="{fold_change_count_src}" title="Fold change vs quantifiability threshold"></iframe>
    </section>
    <section id="q-foldchange-robustness">
      <h2>Which threshold choice moves the fold change most?</h2>
      <ul class="note-list">
        <li>The fold change is recomputed at every combination of the threshold gates (positivity method &times; count N &times; viability) &mdash; 16 settings per cell.</li>
        <li>{fc_robust_sentence}</li>
        <li>f<sub>LLOQ</sub> is excluded because it has no effect (quantifiability is count-only).</li>
        <li>These are robustness ranges over defensible analyst choices, not confidence intervals.</li>
      </ul>
      <p class="note">For each schedule &times; antigen &times; subset: the <strong>range</strong> across all 16 settings, the <strong>swing</strong> (how many-fold the answer moves between its lowest and highest setting), and the <strong>most impactful threshold</strong> &mdash; the one knob that explains most of that movement. Sorted most-sensitive first; <strong>sensitive</strong> rows (swing &gt; 3&times;) are shaded.</p>
      {fc_robust_table}
    </section>
    <section id="q-foldchange-size">
      <h2>Fold-change end result (recommended settings)</h2>
      <p>This is the final fold-change result, computed with the recommended value or handling at every gate.</p>
      <p class="sub-head">Recommended settings used at each gate</p>
      <ul class="note-list">
        <li>Viability gate: &ge; 75% live cells (recommended); the &ge; 70% level is shown alongside it as a second colour.</li>
        <li>Positivity cutoff: {default_method_label} &mdash; the 95th percentile of the SA-only controls.</li>
        <li>Quantifiable count: N &ge; {default_n} antigen-specific events.</li>
        <li>f<sub>LLOQ</sub>: {default_f}.</li>
        <li>Treatment-2-first baseline: Treatment-1 dose day (V3/V2) &mdash; the recommended baseline, which needs no imputation.</li>
      </ul>
      <p class="sub-head">How to read it</p>
      <ul class="note-list">
        <li>Each panel is one antigen &times; parent subset.</li>
        <li>The x-axis is the treatment schedule (schedules are not pooled).</li>
        <li>The two box colours are the two viability-inclusion levels:
          <ul>
            <li><strong>&ge; 75%</strong> (recommended) &mdash; clean QC pass only.</li>
            <li><strong>&ge; 70% + review-required</strong> &mdash; also admits samples flagged for review, namely:
              <ul>
                <li>Borderline viability (70&ndash;75% live cells).</li>
                <li>Possible duplicate sample.</li>
                <li>Inconsistent visit assignment.</li>
                <li>Missing treatment group or treatment record.</li>
                <li>Missing V1 (baseline) sample.</li>
                <li>IgD-subset-tail source-exclusion flag.</li>
                <li>Antigen-specific source-exclusion flag (Antigen A, Antigen B, or Antigen C).</li>
              </ul>
            </li>
          </ul>
        </li>
        <li>Box = IQR, line = median, whiskers = 5th&ndash;95th percentile.</li>
        <li>The dotted line marks 1&times; (above = increase, below = decrease).</li>
        <li><strong>Findings</strong>
          <ul>
            <li>A consistent ~2&ndash;3&times; rise at the peak visit across antigens and schedules.</li>
            <li>The result is essentially unchanged between the &ge; 75% and &ge; 70% levels.</li>
          </ul>
        </li>
      </ul>
      <iframe class="plot-frame xtall" src="{fold_change_dist_src}" title="Fold-change end result"></iframe>
      <details class="audit-table">
        <summary>Show summary table (observed vs with-floored)</summary>
        {fold_change_endpoint_table}
      </details>
    </section>
{explorer_section}
  </main>
</body>
</html>
"""
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(html, encoding="utf-8")
    LOGGER.info("Wrote sensitivity dashboard to %s", output_file)
    return output_file


def write_dashboard_notes(
    report_path: Path,
    helper_tables: dict[str, pd.DataFrame],
    background_thresholds: pd.DataFrame,
) -> None:
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# {DASHBOARD_TITLE}\n\n")
        handle.write(f"- Pinned schematic section: `{SCHEMATIC_SECTION_TITLE}`.\n")
        handle.write("- Result unit: one normalized antigen-subset result is one antigen x parent subset result expanded from one source sample record.\n")
        handle.write("- `CD27+IgD-` is treated as a parent B-cell subset, not an antigen-specific population.\n")
        handle.write("- `Count(events)` remains distinct from viable cells and is not used as `viable_cell_count`.\n")
        handle.write("- Pre-threshold QC not eligible includes viability, matched-control, source-note, duplicate, visit, condition, and count-integrity reasons.\n")
        handle.write("- The dashboard defaults to the best available parent-denominator threshold from the guidance table when one exists.\n")
        handle.write("\n## Mathematical Interpretation\n\n")
        handle.write("- Antigen-specific count `N` = (probe - matched SA-only) events; the reported antigen-specific frequency (RESULT %) is the background-subtracted `probe% - SA%`.\n")
        handle.write("- Quantifiability depends on `N` only. `X = ceil(N / f_LLOQ)` is a parent-count denominator-adequacy depth, reported but not a gate.\n")
        handle.write("- Under `Y | P ~ Binomial(P, f)`, exact relative counting CV is `sqrt((1 - f) / (P * f))`; for rare events it is approximately `1 / sqrt(N)` when `N ~= P * f`.\n")
        handle.write("- Positivity is `raw probe % > T`, where `T` is estimated from matched SA-control frequencies (panel-split for Antigen B and Antigen C). Separate from quantifiability.\n")
        handle.write("- Fold change = followup RESULT % / baseline RESULT %; a V1/V4 baseline below the count trigger is floored to 0.02% (labeled imputed), a V2/V3 baseline is N/A.\n")
        handle.write("\n## Helper Tables\n\n")
        for name, table in helper_tables.items():
            handle.write(f"- `{name}.csv`: {len(table)} table records\n")
        if not background_thresholds.empty:
            methods = ", ".join(sorted(background_thresholds["background_method"].dropna().astype(str).unique()))
            handle.write(f"\nBackground threshold methods in Stage 5 outputs: {methods}\n")


def _viability_threshold_figure(viability_by_visit: pd.DataFrame):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if viability_by_visit.empty:
        fig = go.Figure()
        fig.add_annotation(text="No viability-by-visit table is available.", showarrow=False)
        fig.update_layout(height=360)
        return fig

    base = viability_by_visit.copy()
    base["viability_threshold_percent"] = pd.to_numeric(base["viability_threshold_percent"], errors="coerce")
    base["percent_passing_among_measured"] = pd.to_numeric(base["percent_passing_among_measured"], errors="coerce")
    base["n_passing"] = pd.to_numeric(base["n_passing"], errors="coerce")
    base["n_with_viability"] = pd.to_numeric(base["n_with_viability"], errors="coerce")
    # C8: numeric viability gates come from the swept table (config-driven), not a 70/75 literal.
    # The no-gate row carries a NaN threshold and is excluded from this numeric-axis figure.
    thresholds = sorted(base["viability_threshold_percent"].dropna().unique().tolist())
    conditions = _condition_order(base["condition"])
    visits = sorted(dict.fromkeys(base["visit_normalized"].dropna().astype(str).tolist()), key=_visit_rank)
    if len(thresholds) < 2 or not conditions or not visits:
        fig = go.Figure()
        fig.add_annotation(text="No paired viability threshold schedule cells are available.", showarrow=False)
        fig.update_layout(height=360)
        return fig

    pivot = base.pivot_table(
        index=["condition", "visit_normalized"],
        columns="viability_threshold_percent",
        values="percent_passing_among_measured",
        aggfunc="first",
    )
    n_passing = base.pivot_table(
        index=["condition", "visit_normalized"],
        columns="viability_threshold_percent",
        values="n_passing",
        aggfunc="first",
    )
    n_with = base.pivot_table(
        index=["condition", "visit_normalized"],
        columns="viability_threshold_percent",
        values="n_with_viability",
        aggfunc="first",
    )
    rows = []
    for condition in conditions:
        for visit in visits:
            key = (condition, visit)
            if key not in pivot.index:
                continue
            record = {
                "condition": condition,
                "visit_normalized": visit,
                "row_label": f"{condition} {visit}",
            }
            for threshold in thresholds:
                record[f"percent_{int(threshold)}"] = float(pivot.loc[key, threshold]) if threshold in pivot.columns and pd.notna(pivot.loc[key, threshold]) else np.nan
                record[f"n_passing_{int(threshold)}"] = int(n_passing.loc[key, threshold]) if threshold in n_passing.columns and pd.notna(n_passing.loc[key, threshold]) else 0
                record[f"n_with_{int(threshold)}"] = int(n_with.loc[key, threshold]) if threshold in n_with.columns and pd.notna(n_with.loc[key, threshold]) else 0
            rows.append(record)
    display = pd.DataFrame(rows)
    if display.empty:
        fig = go.Figure()
        fig.add_annotation(text="No paired viability threshold schedule cells are available.", showarrow=False)
        fig.update_layout(height=360)
        return fig

    low_threshold = int(thresholds[0])
    high_threshold = int(thresholds[-1])
    low_col = f"percent_{low_threshold}"
    high_col = f"percent_{high_threshold}"
    display["percent_point_drop"] = display[low_col] - display[high_col]
    display["additional_source_rows_excluded"] = (
        display[f"n_passing_{low_threshold}"] - display[f"n_passing_{high_threshold}"]
    )
    labels = display["row_label"].tolist()
    category_order = list(reversed(labels))

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.68, 0.32],
        subplot_titles=[
            f"Pass rate at {low_threshold}% vs {high_threshold}%",
            f"Loss at {high_threshold}% (pp)",
        ],
        horizontal_spacing=0.1,
    )
    for _, row in display.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[row[low_col], row[high_col]],
                y=[row["row_label"], row["row_label"]],
                mode="lines",
                line={"color": "#aab4bf", "width": 2},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=1,
            col=1,
        )
    # Viability gate = TEAL family (its own identity, distinct from antigen/method/baseline/schedule).
    colors = {low_threshold: "#5ab4ac", high_threshold: "#01665e"}
    for threshold in [low_threshold, high_threshold]:
        percent_col = f"percent_{threshold}"
        passing_col = f"n_passing_{threshold}"
        measured_col = f"n_with_{threshold}"
        customdata = np.stack(
            [
                display[passing_col].to_numpy(),
                display[measured_col].to_numpy(),
            ],
            axis=-1,
        )
        fig.add_trace(
            go.Scatter(
                x=display[percent_col],
                y=display["row_label"],
                mode="markers",
                name=f">= {threshold}%",
                marker={"size": 10, "color": colors.get(threshold, "#5d7f9f")},
                customdata=customdata,
                hovertemplate=(
                    f"Threshold >= {threshold}%<br>"
                    "Schedule cell=%{y}<br>"
                    "% passing=%{x:.1f}<br>"
                    "n passing=%{customdata[0]:.0f}<br>"
                    "n measured=%{customdata[1]:.0f}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
    delta_customdata = np.stack(
        [
            display["additional_source_rows_excluded"].to_numpy(),
            display[f"n_passing_{low_threshold}"].to_numpy(),
            display[f"n_passing_{high_threshold}"].to_numpy(),
        ],
        axis=-1,
    )
    fig.add_trace(
        go.Bar(
            x=display["percent_point_drop"],
            y=display["row_label"],
            orientation="h",
            marker_color="#7a8594",
            text=display["percent_point_drop"].map(lambda value: f"{value:.1f} pp"),
            textposition="outside",
            customdata=delta_customdata,
            showlegend=False,
            hovertemplate=(
                "Schedule cell=%{y}<br>"
                "Additional loss=%{x:.1f} percentage points<br>"
                "Additional source sample records excluded=%{customdata[0]:.0f}<br>"
                f"n passing at {low_threshold}%=%{{customdata[1]:.0f}}<br>"
                f"n passing at {high_threshold}%=%{{customdata[2]:.0f}}<extra></extra>"
            ),
        ),
        row=1,
        col=2,
    )
    max_delta = float(display["percent_point_drop"].max()) if display["percent_point_drop"].notna().any() else 0.0
    fig.update_xaxes(title_text="% passing among measured source sample records", range=[0, 100], row=1, col=1)
    fig.update_xaxes(title_text="percentage-point drop", range=[0, max(5.0, max_delta + 1.0)], row=1, col=2)
    fig.update_yaxes(categoryorder="array", categoryarray=category_order, title_text="Condition and visit", row=1, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=category_order, showticklabels=False, row=1, col=2)
    fig.update_layout(
        height=450,
        margin={"l": 145, "r": 55, "t": 75, "b": 60},
        legend_title_text="Viability threshold",
    )
    fig.update_annotations(font_size=12)
    return fig


# Each analysis dimension gets its own colour FAMILY so a colour never means two different things
# across figures: antigen = blue, positivity method = orange, baseline choice = red/purple,
# treatment schedule = green, parent subset = magenta, count threshold N = neutral grey.
N_COLORS = {3: "#bdbdbd", 5: "#525252"}  # count threshold: neutral greys
# Treatment schedule = GREEN family; per-schedule hue with a lighter (N = 3) and darker (N = 5) shade.
SCHEDULE_SHADES = {
    "Simultaneous": {3: "#c7e9c0", 5: "#238b45"},
    "Treatment 2 first": {3: "#74c476", 5: "#005a32"},
    "Treatment 1 first": {3: "#a1d99b", 5: "#41ab5d"},
}


def _retention_visit_bar_figure(retention: pd.DataFrame, thresholds: pd.DataFrame):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    def _empty():
        fig = go.Figure()
        fig.add_annotation(text="No scheduled-visit parent-subset retention records are available.", showarrow=False)
        fig.update_layout(height=420)
        return fig

    sub = _observed_visit_condition_rows(retention)
    sub = sub[sub["denominator_id"].isin(PARENT_DENOMINATOR_IDS)].copy()
    if sub.empty or "N" not in sub.columns:
        return _empty()
    # Quantifiability is N-only. Arrange as a grid: rows = parent subset, columns = treatment schedule;
    # within each panel the x-axis is the visit and the two bars compare N = 3 vs N = 5.
    sub["N"] = pd.to_numeric(sub["N"], errors="coerce")
    sub = sub[sub["N"].notna()]
    n_values = sorted(int(n) for n in sub["N"].unique())
    visits = sorted(sub["visit_normalized"].dropna().astype(str).unique().tolist(), key=_visit_rank)
    conditions = [c for c in _condition_order(sub["condition"]) if c != "(missing)"]
    denom_specs = [spec for spec in DENOMINATOR_SPECS if spec["id"] in PARENT_DENOMINATOR_IDS]
    if not n_values or not visits or not conditions:
        return _empty()

    fig = make_subplots(
        rows=len(denom_specs),
        cols=max(1, len(conditions)),
        subplot_titles=[
            f"{spec['short_label']} · {condition}"
            for spec in denom_specs
            for condition in conditions
        ],
        horizontal_spacing=0.06,
        vertical_spacing=0.16,
    )
    for row_idx, spec in enumerate(denom_specs, start=1):
        for col_idx, condition in enumerate(conditions, start=1):
            panel = sub[sub["denominator_id"].eq(spec["id"]) & sub["condition"].eq(condition)]
            def _grid(value_col: str) -> pd.DataFrame:
                return panel.pivot_table(
                    index="N", columns="visit_normalized", values=value_col, aggfunc="mean",
                ).reindex(index=n_values, columns=visits)

            pivot = _grid("percent_retained_among_evaluable")
            # Raw retained/evaluable counts are labeled on each bar (the bar height stays the percentage).
            ret_grid = _grid("n_retained") if "n_retained" in panel.columns else None
            evl_grid = _grid("n_evaluable") if "n_evaluable" in panel.columns else None
            first_panel = row_idx == 1 and col_idx == 1
            for n in n_values:
                values = [
                    float(pivot.loc[n, visit])
                    if n in pivot.index and visit in pivot.columns and pd.notna(pivot.loc[n, visit])
                    else None
                    for visit in visits
                ]
                labels = []
                for visit in visits:
                    r = ret_grid.loc[n, visit] if ret_grid is not None and n in ret_grid.index and visit in ret_grid.columns else None
                    e = evl_grid.loc[n, visit] if evl_grid is not None and n in evl_grid.index and visit in evl_grid.columns else None
                    labels.append(f"{int(round(r))}/{int(round(e))}" if pd.notna(r) and pd.notna(e) else "")
                fig.add_trace(
                    go.Bar(
                        x=visits,
                        y=values,
                        name=f"N = {n}",
                        legendgroup=f"N{n}",
                        showlegend=first_panel,
                        marker_color=SCHEDULE_SHADES.get(condition, {}).get(n, N_COLORS.get(n, "#7a8594")),
                        text=labels,
                        textposition="outside",
                        textfont={"size": 10},
                        hovertemplate=(
                            f"{condition}, N={n}<br>Visit=%{{x}}<br>"
                            "% retained/evaluable=%{y:.1f}<extra></extra>"
                        ),
                    ),
                    row=row_idx,
                    col=col_idx,
                )
            fig.update_xaxes(title_text="Visit" if row_idx == len(denom_specs) else "", row=row_idx, col=col_idx)
            fig.update_yaxes(
                title_text="% retained / evaluable" if col_idx == 1 else "",
                range=[0, 105],
                row=row_idx,
                col=col_idx,
            )
    fig.update_layout(
        barmode="group",
        bargap=0.25,
        bargroupgap=0.08,
        height=200 + 230 * len(denom_specs),
        margin={"l": 70, "r": 25, "t": 80, "b": 60},
        legend={"orientation": "h", "y": -0.08, "x": 0.0, "title": {"text": "Count threshold "}},
    )
    fig.update_annotations(font_size=12)
    return fig


def _background_overview_figure(background_summary: pd.DataFrame, thresholds: pd.DataFrame):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if background_summary.empty or "n_results" not in background_summary.columns:
        fig = go.Figure()
        fig.add_annotation(text="No Stage 5 background threshold summary is available.", showarrow=False)
        fig.update_layout(height=420)
        return fig

    methods = _background_method_order(background_summary["background_method"])
    subsets = [subset for subset in PARENT_SUBSETS if subset in set(background_summary["subset"].dropna().astype(str))]
    if not subsets:
        subsets = list(dict.fromkeys(background_summary["subset"].dropna().astype(str).tolist()))[:2]

    df = background_summary.copy()
    df["N"] = pd.to_numeric(df["N"], errors="coerce")
    # Category counts are invariant across f_LLOQ (X is a diagnostic, not a gate), so keep one f to avoid
    # summing duplicates. Rates are computed AMONG EVALUABLE results (Not Evaluable excluded), so the
    # positivity comparison across methods is not diluted by the method-independent Not-Evaluable share.
    if "f_LLOQ_label" in df.columns and df["f_LLOQ_label"].notna().any():
        first_f = sorted(df["f_LLOQ_label"].dropna().astype(str).unique())[0]
        df = df[df["f_LLOQ_label"].astype(str).eq(first_f)]
    n_values = sorted(int(n) for n in df["N"].dropna().unique())

    detected_pct: dict[tuple[str, str], float] = {}
    quant_pct: dict[tuple[str, str, int], float] = {}
    for (subset, method), group in df.groupby(["subset", "background_method"], dropna=False):
        for n in n_values:
            by_cat = group[group["N"].eq(n)].groupby("stage5_classification")["n_results"].sum()
            total = float(by_cat.sum())
            evaluable = total - float(by_cat.get("Not Evaluable", 0.0))
            if evaluable <= 0:
                continue
            detected = float(by_cat.get("Detected below LLOQ", 0.0) + by_cat.get("Quantifiable", 0.0))
            detected_pct[(str(subset), str(method))] = detected / evaluable * 100.0
            quant_pct[(str(subset), str(method), n)] = float(by_cat.get("Quantifiable", 0.0)) / evaluable * 100.0

    fig = make_subplots(
        rows=1,
        cols=max(1, len(subsets)),
        subplot_titles=[f"{subset}" for subset in subsets],
        horizontal_spacing=0.08,
    )
    series = [("Positivity: Detected above background", None, "#fdd0a2")] + [
        (f"Quantifiable (N = {n})", n, N_COLORS.get(n, "#7a8594")) for n in n_values
    ]
    for col_idx, subset in enumerate(subsets, start=1):
        first_panel = col_idx == 1
        for label, n, color in series:
            if n is None:
                values = [detected_pct.get((subset, m)) for m in methods]
            else:
                values = [quant_pct.get((subset, m, n)) for m in methods]
            fig.add_trace(
                go.Bar(
                    x=methods,
                    y=values,
                    name=label,
                    legendgroup=label,
                    showlegend=first_panel,
                    marker_color=color,
                    text=[f"{v:.0f}%" if v is not None else "" for v in values],
                    textposition="outside",
                    textfont={"size": 10},
                    hovertemplate=f"{label}<br>Method=%{{x}}<br>%{{y:.1f}}% of evaluable<extra></extra>",
                ),
                row=1,
                col=col_idx,
            )
        fig.update_xaxes(title_text="Background threshold calculation method", row=1, col=col_idx)
        fig.update_yaxes(
            title_text="% of evaluable results" if col_idx == 1 else "",
            range=[0, 105],
            row=1,
            col=col_idx,
        )
    fig.update_layout(
        barmode="group",
        bargap=0.25,
        bargroupgap=0.08,
        height=500,
        margin={"l": 70, "r": 25, "t": 70, "b": 70},
        legend={"orientation": "h", "y": -0.18, "x": 0.0},
    )
    fig.update_annotations(font_size=12)
    return fig


SUBSET_COLORS = {"IgD-": "#ae017e", "CD27+IgD-": "#f768a1"}  # parent subset = MAGENTA family
_ANTIGEN_ORDER = ["A", "B", "C"]
_COMPARISON_LABEL = {"V2_vs_V1": "V2/V1", "V3_vs_V1": "V3/V1", "V3_vs_V2": "V3/V2"}


def _ag_specific_frequency_figure(classification_results: pd.DataFrame, config: dict[str, Any]):
    """Box distributions of the background-subtracted antigen-specific frequency among Quantifiable
    results at the default threshold, grouped by antigen and parent subset."""
    import plotly.graph_objects as go

    def _empty():
        fig = go.Figure()
        fig.add_annotation(text="No Quantifiable antigen-specific frequency records are available.", showarrow=False)
        fig.update_layout(height=360)
        return fig

    if classification_results is None or classification_results.empty:
        return _empty()
    n, f = _primary_candidate(config)
    method = str(config.get("stage5_parent_classification", {}).get("plot_threshold_background_method", "p95"))
    df = classification_results
    sel = df[
        df.get("analysis_branch", "").astype(str).eq("primary_qc_pass_only")
        & pd.to_numeric(df.get("N"), errors="coerce").eq(n)
        & df.get("f_LLOQ_label", "").astype(str).eq(f)
        & df.get("background_method", "").astype(str).eq(method)
        & df.get("stage5_classification", "").astype(str).eq("Quantifiable")
    ].copy()
    if sel.empty:
        return _empty()
    sel["ag_specific_frequency"] = pd.to_numeric(sel["ag_specific_frequency"], errors="coerce")
    sel = sel[sel["ag_specific_frequency"].notna() & (sel["ag_specific_frequency"] > 0)]
    if sel.empty:
        return _empty()
    antigens = [a for a in _ANTIGEN_ORDER if a in set(sel["antigen"].astype(str))]
    subsets = [s for s in PARENT_SUBSETS if s in set(sel["subset"].astype(str))]
    fig = go.Figure()
    for subset in subsets:
        s = sel[sel["subset"].astype(str).eq(subset)]
        fig.add_trace(
            go.Box(
                x=[_display_antigen(a) for a in s["antigen"]],
                y=(s["ag_specific_frequency"] * 100.0).tolist(),
                name=subset,
                marker_color=SUBSET_COLORS.get(subset, "#7a8594"),
                boxpoints="outliers",
                line={"width": 1.4},
            )
        )
    fig.update_layout(
        boxmode="group",
        height=500,
        margin={"l": 80, "r": 25, "t": 40, "b": 55},
        yaxis={
            "title": "Antigen-specific frequency<br>(% of parent subset, log scale)",
            "type": "log",
            "tickvals": [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5],
            "ticktext": ["0.02%", "0.05%", "0.1%", "0.2%", "0.5%", "1%", "2%", "5%"],
            "tickfont": {"size": 12},
        },
        xaxis={
            "title": "Antigen",
            "categoryorder": "array",
            "categoryarray": [_display_antigen(a) for a in antigens],
            "tickfont": {"size": 13},
        },
        legend={"orientation": "h", "y": -0.14, "x": 0.0, "title": {"text": "Subset "}},
    )
    return fig


ANTIGEN_COLORS = {"A": "#08519c", "B": "#3182bd", "C": "#6baed6"}  # antigen = BLUE family
# Clean log-axis ticks for fold change (avoids confusing auto sub-1 labels like 0.6, 0.8).
_FC_LOG_TICKVALS = [0.25, 0.5, 1, 2, 4, 8, 16]
_FC_LOG_TICKTEXT = ["0.25×", "0.5×", "1×", "2×", "4×", "8×", "16×"]
_FREQ_LOG_TICKVALS = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5]
_FREQ_LOG_TICKTEXT = ["0.02%", "0.05%", "0.1%", "0.2%", "0.5%", "1%", "2%", "5%"]
_METHOD_LABEL = {"p95": "p95", "median_3mad": "median+3·MAD", "mean_3sd": "mean+3·SD", "p99": "p99"}
# Each (schedule, comparison) is a single treatment schedule -- never pool schedules under a bare comparison.
_SCHEDULE_COMPARISON_LABEL = {
    ("Simultaneous", "V2_vs_V1"): "Simultaneous (V2/V1)",
    ("Treatment 1 first", "V2_vs_V1"): "Treatment 1 first (V2/V1)",
    ("Treatment 2 first", "V3_vs_V1"): "Treatment-2-first: vs Day 0 (V3/V1)",
    ("Treatment 2 first", "V3_vs_V2"): "Treatment-2-first: vs Treatment-1 dose (V3/V2)",
}
_SCHEDULE_COMPARISON_ORDER = [
    "Simultaneous (V2/V1)", "Treatment 1 first (V2/V1)",
    "Treatment-2-first: vs Day 0 (V3/V1)", "Treatment-2-first: vs Treatment-1 dose (V3/V2)",
]
# Treatment-2-first baseline names requested by the user (used by the imputation table).
_BASELINE_LABEL = {"V3_vs_V1": "Day 0", "V3_vs_V2": "Treatment-1 dose day"}
# For Treatment-2-first, the recommended baseline (from the sensitivity analysis) is the Treatment-1 dose day (V3/V2),
# which needs no imputation; the end-result figure uses it instead of the near-zero Day-0 baseline.
_RECOMMENDED_COVID_BASELINE = "V3_vs_V2"
# The end-result figure shows both viability-inclusion levels as colour-coded series. The QC branches are
# the closest the fold-change data gets to a 70%-vs-75% viability comparison: the primary branch excludes
# review-required samples (so requires clean QC incl. viability >= 75%); the sensitivity branch also admits
# review-required samples (the 70-75% viability band, plus several other borderline QC flags). Viability =
# TEAL family; >= 75% (strict) is the darker teal, >= 70% (permissive) the lighter teal.
_VIABILITY_LEVEL_ORDER = ["primary_qc_pass_only", "sensitivity_include_review_required"]
_VIABILITY_LEVEL_COLOR = {
    "primary_qc_pass_only": "#01665e",
    "sensitivity_include_review_required": "#5ab4ac",
}
_VIABILITY_LEVEL_LEGEND = {
    "primary_qc_pass_only": "viability >= 75% (recommended)",
    "sensitivity_include_review_required": "viability >= 70% + review-required",
}
# Baseline choice = RED/PURPLE family. The two Day-0 treatments are red shades (same baseline,
# different handling of the near-zero baselines); Treatment-1-dose-day is a distinct purple (different baseline).
_BASELINE_TREATMENT_IMPUTED = "Day 0 — near-zero baselines imputed"
_BASELINE_TREATMENT_EXCLUDED = "Day 0 — near-zero baselines excluded"
_BASELINE_TREATMENT_FLU = "Treatment-1 dose day"
BASELINE_COLORS = {
    _BASELINE_TREATMENT_IMPUTED: "#cb181d",
    _BASELINE_TREATMENT_EXCLUDED: "#fb6a4a",
    _BASELINE_TREATMENT_FLU: "#6a51a3",
}


def _schedule_comparison_label(condition: Any, comparison: Any) -> str:
    return _SCHEDULE_COMPARISON_LABEL.get(
        (str(condition), str(comparison)), f"{condition} ({_COMPARISON_LABEL.get(str(comparison), comparison)})"
    )


def _default_method(config: dict[str, Any]) -> str:
    return str(config.get("stage5_parent_classification", {}).get("plot_threshold_background_method", "p95"))


def _empty_figure(message: str, height: int = 360):
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.add_annotation(text=message, showarrow=False)
    fig.update_layout(height=height)
    return fig


METHOD_COLORS = {"p95": "#e6550d", "median_3mad": "#fd8d3c", "mean_3sd": "#fdbe85", "p99": "#a63603"}  # positivity method = ORANGE family


def _frequency_method_sensitivity_figure(classification_results: pd.DataFrame, config: dict[str, Any]):
    """Does the positivity threshold change the Ag-specific frequency? Per antigen, the Quantifiable frequency
    under each positivity method (one box per method). N and f_LLOQ change it negligibly, so N is held fixed.
    Both subset panels share an identical y-axis range so they can be compared directly."""
    import math

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if classification_results is None or classification_results.empty:
        return _empty_figure("No Quantifiable frequency records are available.")
    n, f = _primary_candidate(config)
    df = classification_results
    sel = df[
        df.get("analysis_branch", "").astype(str).eq("primary_qc_pass_only")
        & pd.to_numeric(df.get("N"), errors="coerce").eq(n)
        & df.get("f_LLOQ_label", "").astype(str).eq(f)
        & df.get("stage5_classification", "").astype(str).eq("Quantifiable")
    ].copy()
    sel["ag_specific_frequency"] = pd.to_numeric(sel["ag_specific_frequency"], errors="coerce")
    sel = sel[sel["ag_specific_frequency"] > 0]
    if sel.empty:
        return _empty_figure("No Quantifiable frequency records are available.")
    methods = _background_method_order(sel["background_method"])
    subsets = [s for s in PARENT_SUBSETS if s in set(sel["subset"].astype(str))]
    antigens = [a for a in _ANTIGEN_ORDER if a in set(sel["antigen"].astype(str))]
    ant_labels = [_display_antigen(a) for a in antigens]
    # One shared log y-range across both subset panels, padded a little, for direct comparison.
    pct = sel["ag_specific_frequency"] * 100.0
    y_range = [math.log10(float(pct.min()) * 0.8), math.log10(float(pct.max()) * 1.25)]

    fig = make_subplots(rows=1, cols=len(subsets), subplot_titles=list(subsets), horizontal_spacing=0.06)
    for col_idx, subset in enumerate(subsets, start=1):
        for method in methods:
            s = sel[sel["subset"].astype(str).eq(subset) & sel["background_method"].astype(str).eq(method)]
            if s.empty:
                continue
            fig.add_trace(
                go.Box(
                    x=[_display_antigen(a) for a in s["antigen"]],
                    y=(s["ag_specific_frequency"] * 100.0).tolist(),
                    name=_METHOD_LABEL.get(method, method),
                    legendgroup=method,
                    showlegend=col_idx == 1,
                    marker_color=METHOD_COLORS.get(method, "#7a8594"),
                    boxpoints=False,
                    line={"width": 1.2},
                ),
                row=1,
                col=col_idx,
            )
        fig.update_xaxes(categoryorder="array", categoryarray=ant_labels, row=1, col=col_idx)
        fig.update_yaxes(
            title_text="Ag-specific frequency<br>(% of parent subset, log)" if col_idx == 1 else "",
            type="log", range=y_range, tickvals=_FREQ_LOG_TICKVALS, ticktext=_FREQ_LOG_TICKTEXT,
            showticklabels=True, row=1, col=col_idx,
        )
    fig.update_layout(
        boxmode="group", height=500, margin={"l": 90, "r": 25, "t": 60, "b": 60},
        legend={"orientation": "h", "y": -0.14, "x": 0.0, "title": {"text": "Positivity method "}},
    )
    fig.update_annotations(font_size=13)
    return fig


def _observed_default_pairs(fold_change_pairs: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Observed (non-floored) computed pairs at the default N / f_LLOQ / background method."""
    n, f = _primary_candidate(config)
    method = _default_method(config)
    df = fold_change_pairs
    out = df[
        df.get("analysis_branch", "").astype(str).eq("primary_qc_pass_only")
        & pd.to_numeric(df.get("N"), errors="coerce").eq(n)
        & df.get("f_LLOQ_label", "").astype(str).eq(f)
        & df.get("background_method", "").astype(str).eq(method)
    ].copy()
    out["fold_change"] = pd.to_numeric(out["fold_change"], errors="coerce")
    floored = out.get("baseline_floor_applied")
    floored = floored.fillna(False).astype(bool) if floored is not None else pd.Series(False, index=out.index)
    return out, out[out["fold_change"].notna() & ~floored]


def _covid_baseline_choice_figure(fold_change_pairs: pd.DataFrame, config: dict[str, Any]):
    """Treatment-2-first only: fold change under three handlings of the baseline, by antigen and subset:
    (1) Day 0 (V3/V1) keeping the near-zero baselines imputed at the 0.02% floor, (2) Day 0 with those
    near-zero baselines excluded, and (3) Treatment-1 dose day (V3/V2), which needs no imputation. Showing both
    Day-0 treatments side by side makes the imputation effect explicit rather than hidden."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if fold_change_pairs is None or fold_change_pairs.empty:
        return _empty_figure("No fold-change pairs are available.")
    allp, obs = _observed_default_pairs(fold_change_pairs, config)
    cf_all = allp[allp["condition"].astype(str).eq("Treatment 2 first")]
    cf_obs = obs[obs["condition"].astype(str).eq("Treatment 2 first")]
    if cf_all.empty:
        return _empty_figure("No Treatment-2-first fold-change pairs are available.")
    # Three box series: Day-0 imputed (all V3/V1 pairs, floored baselines kept), Day-0 excluded
    # (non-floored V3/V1 only), and Treatment-1 dose day (V3/V2, never imputed).
    series = [
        (_BASELINE_TREATMENT_IMPUTED, cf_all[cf_all["comparison_name"].astype(str).eq("V3_vs_V1")]),
        (_BASELINE_TREATMENT_EXCLUDED, cf_obs[cf_obs["comparison_name"].astype(str).eq("V3_vs_V1")]),
        (_BASELINE_TREATMENT_FLU, cf_obs[cf_obs["comparison_name"].astype(str).eq("V3_vs_V2")]),
    ]
    series = [(label, frame) for label, frame in series if not frame.empty]
    subsets = [s for s in PARENT_SUBSETS if s in set(cf_all["subset"].astype(str))]
    antigens = [a for a in _ANTIGEN_ORDER if a in set(cf_all["antigen"].astype(str))]
    ant_labels = [_display_antigen(a) for a in antigens]

    fig = make_subplots(rows=1, cols=len(subsets), subplot_titles=list(subsets), horizontal_spacing=0.10)
    for col_idx, subset in enumerate(subsets, start=1):
        for label, frame in series:
            s = frame[frame["subset"].astype(str).eq(subset)]
            fig.add_trace(
                go.Box(
                    x=[_display_antigen(a) for a in s["antigen"]],
                    y=s["fold_change"].tolist(),
                    name=label,
                    legendgroup=label,
                    showlegend=col_idx == 1,
                    marker_color=BASELINE_COLORS.get(label, "#7a8594"),
                    boxpoints=False,
                    line={"width": 1.2},
                ),
                row=1,
                col=col_idx,
            )
        fig.update_xaxes(categoryorder="array", categoryarray=ant_labels, row=1, col=col_idx)
        fig.update_yaxes(
            title_text="Fold change (log)" if col_idx == 1 else "", type="log",
            tickvals=_FC_LOG_TICKVALS, ticktext=_FC_LOG_TICKTEXT, row=1, col=col_idx,
        )
    fig.add_hline(y=1.0, line_width=1, line_dash="dot", line_color="#99a3ad")
    fig.update_layout(
        boxmode="group", height=480, margin={"l": 70, "r": 25, "t": 60, "b": 80},
        legend={"orientation": "h", "y": -0.20, "x": 0.0, "title": {"text": "Baseline handling "}},
    )
    fig.update_annotations(font_size=13)
    return fig


def _baseline_imputation_table_html(fold_change_pairs: pd.DataFrame, config: dict[str, Any]) -> str:
    """Treatment-2-first only: how many baselines each choice must impute (floor to 0.02%) because the baseline
    sample is below the count trigger. Day 0 (V3/V1) imputes many; Treatment-1 dose day (V3/V2) imputes none. A
    small table is enough because the Treatment-1-dose-day column is all zeros."""
    if fold_change_pairs is None or fold_change_pairs.empty:
        return "<p>No Treatment-2-first fold-change pairs are available.</p>"
    allp, _ = _observed_default_pairs(fold_change_pairs, config)
    cf = allp[allp["condition"].astype(str).eq("Treatment 2 first")].copy()
    if cf.empty:
        return "<p>No Treatment-2-first fold-change pairs are available.</p>"
    cf["_floored"] = cf["baseline_floor_applied"].fillna(False).astype(bool)
    subsets = [s for s in PARENT_SUBSETS if s in set(cf["subset"].astype(str))]
    antigens = [a for a in _ANTIGEN_ORDER if a in set(cf["antigen"].astype(str))]
    day0_col, flu_col = "Day 0 (V3/V1) imputed", "Treatment-1 dose day (V3/V2) imputed"

    def _count(subset: str, antigen: str, comp: str) -> int:
        m = (
            cf["subset"].astype(str).eq(subset)
            & cf["antigen"].astype(str).eq(antigen)
            & cf["comparison_name"].astype(str).eq(comp)
            & cf["_floored"]
        )
        return int(m.sum())

    rows = []
    for subset in subsets:
        for antigen in antigens:
            rows.append({
                "Parent subset": subset,
                "Antigen": _display_antigen(antigen),
                day0_col: _count(subset, antigen, "V3_vs_V1"),
                flu_col: _count(subset, antigen, "V3_vs_V2"),
            })
    table = pd.DataFrame(rows)
    total = {
        "Parent subset": "All", "Antigen": "All antigens",
        day0_col: int(table[day0_col].sum()), flu_col: int(table[flu_col].sum()),
    }
    table = pd.concat([table, pd.DataFrame([total])], ignore_index=True)
    row_classes = [""] * (len(table) - 1) + ["highlight-row"]
    return _dataframe_table_html(
        table,
        count_columns={day0_col, flu_col},
        row_classes=row_classes,
        column_tooltips={
            day0_col: "Number of Day-0 (V3/V1) baselines floored to 0.02% because the Day-0 sample is below the count trigger (Treatment-1-naive subjects).",
            flu_col: "Number of Treatment-1-dose-day (V3/V2) baselines floored to 0.02% (none -- the Treatment-1-dose-day sample is always measurable).",
        },
    )


def _fold_change_distribution_figure(fold_change_pairs: pd.DataFrame, config: dict[str, Any]):
    """The fold-change END RESULT at the recommended settings, by treatment schedule and antigen. Uses the
    recommended value/handling at every gate (default N / f_LLOQ / positivity method, and for Treatment-2-first the
    recommended Treatment-1 dose day baseline only). The two rows are the two viability-inclusion levels: viability
    >= 75% (recommended, QC pass only) on top and viability >= 70% (also admits review-required samples)
    below, so the result is shown to be stable across the viability choice. Columns are the parent subsets;
    schedules are never pooled."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if fold_change_pairs is None or fold_change_pairs.empty:
        return _empty_figure("No fold-change pairs are available.")
    n, f = _primary_candidate(config)
    method = _default_method(config)
    df = fold_change_pairs[
        pd.to_numeric(fold_change_pairs.get("N"), errors="coerce").eq(n)
        & fold_change_pairs.get("f_LLOQ_label", "").astype(str).eq(f)
        & fold_change_pairs.get("background_method", "").astype(str).eq(method)
        & fold_change_pairs.get("analysis_branch", "").astype(str).isin(_VIABILITY_LEVEL_ORDER)
    ].copy()
    df["fold_change"] = pd.to_numeric(df["fold_change"], errors="coerce")
    floored = df.get("baseline_floor_applied")
    floored = floored.fillna(False).astype(bool) if floored is not None else pd.Series(False, index=df.index)
    df = df[df["fold_change"].notna() & ~floored]
    # Treatment-2-first: keep only the recommended baseline (Treatment-1 dose day, V3/V2); drop the non-recommended
    # near-zero Day-0 (V3/V1) comparison so this end-result uses the recommended handling at every gate.
    df = df[
        ~(df["condition"].astype(str).eq("Treatment 2 first")
          & df["comparison_name"].astype(str).ne(_RECOMMENDED_COVID_BASELINE))
    ]
    if df.empty:
        return _empty_figure("No observed fold-change pairs are available.")
    df = df.assign(_sched=[_schedule_comparison_label(c, m) for c, m in zip(df["condition"], df["comparison_name"])])
    sched_order = [s for s in _SCHEDULE_COMPARISON_ORDER if s in set(df["_sched"])]
    subsets = [s for s in PARENT_SUBSETS if s in set(df["subset"].astype(str))]
    antigens = [a for a in _ANTIGEN_ORDER if a in set(df["antigen"].astype(str))]
    branches = [b for b in _VIABILITY_LEVEL_ORDER if b in set(df["analysis_branch"].astype(str))]
    sched_wrapped = [s.replace(": ", ":<br>").replace(" (", "<br>(") for s in sched_order]

    # Both viability levels are merged into one set of panels (subset rows x antigen cols) and drawn as
    # two colour-coded boxes per schedule, so >= 75% and >= 70% sit side by side for easy comparison.
    titles = [f"{_display_antigen(a)} &middot; {subset}" for subset in subsets for a in antigens]
    fig = make_subplots(
        rows=len(subsets), cols=len(antigens), subplot_titles=titles,
        horizontal_spacing=0.07, vertical_spacing=0.13,
    )
    for row_idx, subset in enumerate(subsets, start=1):
        for col_idx, antigen in enumerate(antigens, start=1):
            for branch in branches:
                s = df[
                    df["analysis_branch"].astype(str).eq(branch)
                    & df["subset"].astype(str).eq(subset)
                    & df["antigen"].astype(str).eq(antigen)
                ]
                if s.empty:
                    continue
                fig.add_trace(
                    go.Box(
                        x=s["_sched"].tolist(),
                        y=s["fold_change"].tolist(),
                        name=_VIABILITY_LEVEL_LEGEND.get(branch, branch),
                        legendgroup=branch,
                        showlegend=row_idx == 1 and col_idx == 1,
                        marker_color=_VIABILITY_LEVEL_COLOR.get(branch, "#7a8594"),
                        boxpoints=False,
                        line={"width": 1.2},
                    ),
                    row=row_idx,
                    col=col_idx,
                )
            fig.update_xaxes(
                categoryorder="array", categoryarray=sched_order,
                tickvals=sched_order, ticktext=sched_wrapped, tickfont={"size": 9}, row=row_idx, col=col_idx,
            )
            fig.update_yaxes(
                title_text="Fold change (log)" if col_idx == 1 else "", type="log",
                tickvals=_FC_LOG_TICKVALS, ticktext=_FC_LOG_TICKTEXT, row=row_idx, col=col_idx,
            )
    fig.add_hline(y=1.0, line_width=1, line_dash="dot", line_color="#99a3ad")
    fig.update_layout(
        boxmode="group", height=300 * len(subsets) + 90, margin={"l": 70, "r": 25, "t": 60, "b": 70},
        legend={"orientation": "h", "y": -0.14, "x": 0.0, "title": {"text": "Viability gate "}},
    )
    fig.update_annotations(font_size=12)
    return fig


# Lanes for the interactive explorer: (lane_key, condition, comparison, handling). The Treatment-2-first lane
# is chosen by the user; "all" keeps floored (imputed) baselines, "observed" drops them.
_EXPLORER_LANES = [
    ("sim", "Simultaneous", "V2_vs_V1", "observed"),
    ("flu", "Treatment 1 first", "V2_vs_V1", "observed"),
    ("fludose", "Treatment 2 first", "V3_vs_V2", "observed"),
    ("day0_excluded", "Treatment 2 first", "V3_vs_V1", "observed"),
    ("day0_imputed", "Treatment 2 first", "V3_vs_V1", "all"),
]
_EXPLORER_COVID_OPTIONS = [
    ["fludose", "Treatment-1 dose day (V3/V2) - recommended"],
    ["day0_excluded", "Day 0, near-zero baselines excluded (V3/V1)"],
    ["day0_imputed", "Day 0, near-zero baselines imputed (V3/V1)"],
]


def build_fold_change_explorer_data(fold_change_pairs: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any] | None:
    """Pre-aggregate fold-change box statistics for the interactive explorer so it redraws client-side with
    no recompute. Only the two gates that actually move the fold change are exposed (positivity method and
    the Treatment-2-first baseline); N, f_LLOQ and the viability level are held at the recommended values because
    they change the fold change negligibly. The result is a small JSON (~tens of KB)."""
    if fold_change_pairs is None or fold_change_pairs.empty:
        return None
    n_def, f_def = _primary_candidate(config)
    branch = "primary_qc_pass_only"  # recommended viability >= 75% (QC pass only)
    df = fold_change_pairs[
        fold_change_pairs.get("f_LLOQ_label", "").astype(str).eq(f_def)
        & pd.to_numeric(fold_change_pairs.get("N"), errors="coerce").eq(n_def)
        & fold_change_pairs.get("analysis_branch", "").astype(str).eq(branch)
    ].copy()
    if df.empty:
        return None
    df["_fc"] = pd.to_numeric(df["fold_change"], errors="coerce")
    floored = df.get("baseline_floor_applied")
    df["_floored"] = floored.fillna(False).astype(bool) if floored is not None else False
    methods = _background_method_order(df["background_method"])
    subsets = [s for s in PARENT_SUBSETS if s in set(df["subset"].astype(str))]
    antigens = [a for a in _ANTIGEN_ORDER if a in set(df["antigen"].astype(str))]

    stats: dict[str, dict[str, float]] = {}
    for method in methods:
        base = df[df["background_method"].astype(str).eq(method)]
        for lane_key, cond, comp, handling in _EXPLORER_LANES:
            lane = base[base["condition"].astype(str).eq(cond) & base["comparison_name"].astype(str).eq(comp)]
            if handling == "observed":
                lane = lane[~lane["_floored"]]
            lane = lane[lane["_fc"].notna()]
            if lane.empty:
                continue
            for antigen in antigens:
                for subset in subsets:
                    v = lane[lane["antigen"].astype(str).eq(antigen) & lane["subset"].astype(str).eq(subset)]["_fc"].to_numpy()
                    if v.size == 0:
                        continue
                    p = np.percentile(v, [5, 25, 50, 75, 95])
                    stats["|".join([method, lane_key, antigen, subset])] = {
                        "p05": round(float(p[0]), 4), "q1": round(float(p[1]), 4),
                        "median": round(float(p[2]), 4), "q3": round(float(p[3]), 4),
                        "p95": round(float(p[4]), 4), "n": int(v.size),
                    }
    return {
        "options": {
            "method": [[m, _METHOD_LABEL.get(m, m)] for m in methods],
            "covid_baseline": _EXPLORER_COVID_OPTIONS,
        },
        "defaults": {"method": _default_method(config), "covid_baseline": "fludose"},
        "antigens": antigens,
        "antigen_labels": {a: _display_antigen(a) for a in antigens},
        "antigen_colors": {a: ANTIGEN_COLORS.get(a, "#3a6ea5") for a in antigens},
        "subsets": subsets,
        "stats": stats,
    }


def _fold_change_explorer_html(explorer_data: dict[str, Any]) -> str:
    """Self-contained interactive HTML for the fold-change explorer: two dropdowns + a small JS layer that
    redraws the 6-panel box figure with Plotly.react() from the pre-aggregated box stats. No server/recompute."""
    import json

    template = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <script src="plotly.min.js"></script>
  <style>
    html, body { margin: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: #16202a; }
    #controls { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 18px; padding: 10px 14px; border-bottom: 1px solid #d6dde5; background: #f7f9fb; }
    .ctl { display: flex; flex-direction: column; font-size: 12px; color: #566273; }
    .ctl span { margin-bottom: 2px; font-weight: 600; }
    .ctl select { font-size: 13px; padding: 3px 5px; border: 1px solid #c3ccd6; border-radius: 4px; background: #fff; }
    #explorer-plot { width: 100%; }
  </style>
</head>
<body>
  <div id="controls">
    <label class="ctl"><span>Positivity cutoff method</span><select id="g_method"></select></label>
    <label class="ctl"><span>Treatment-2-first baseline</span><select id="g_covid_baseline"></select></label>
  </div>
  <div id="explorer-plot"></div>
  <script>
    const DATA = __DATA_JSON__;
    const ANT = DATA.antigens, SUB = DATA.subsets, ANTLAB = DATA.antigen_labels, ANTCOL = DATA.antigen_colors;
    const STATS = DATA.stats, OPT = DATA.options, DEF = DATA.defaults;
    const SCHED = ["Simultaneous", "Treatment 1 first", "Treatment-2-first"];
    const FCV = [0.25, 0.5, 1, 2, 4, 8, 16], FCT = ["0.25×", "0.5×", "1×", "2×", "4×", "8×", "16×"];
    const GATES = [["method", "g_method"], ["covid_baseline", "g_covid_baseline"]];

    function populate() {
      GATES.forEach(function (g) {
        const sel = document.getElementById(g[1]);
        OPT[g[0]].forEach(function (o) {
          const op = document.createElement("option");
          op.value = String(o[0]); op.textContent = o[1]; sel.appendChild(op);
        });
        sel.value = String(DEF[g[0]]);
        sel.addEventListener("change", render);
      });
    }
    function readSel() {
      return { method: document.getElementById("g_method").value,
               covid_baseline: document.getElementById("g_covid_baseline").value };
    }
    function laneFor(sel, sched) {
      if (sched === "Simultaneous") return "sim";
      if (sched === "Treatment 1 first") return "flu";
      return sel.covid_baseline;
    }
    function statOf(sel, sched, ant, sub) {
      return STATS[[sel.method, laneFor(sel, sched), ant, sub].join("|")];
    }
    function panelTrace(sel, suf, ant, sub) {
      const x = [], q1 = [], md = [], q3 = [], lf = [], uf = [];
      SCHED.forEach(function (sch) {
        const st = statOf(sel, sch, ant, sub);
        x.push(sch);
        q1.push(st ? st.q1 : null); md.push(st ? st.median : null); q3.push(st ? st.q3 : null);
        lf.push(st ? st.p05 : null); uf.push(st ? st.p95 : null);
      });
      return { type: "box", x: x, q1: q1, median: md, q3: q3, lowerfence: lf, upperfence: uf,
               showlegend: false, marker: { color: ANTCOL[ant] || "#3a6ea5" }, line: { width: 1.2 },
               boxpoints: false, xaxis: "x" + suf, yaxis: "y" + suf };
    }
    function buildLayout() {
      const nr = SUB.length, nc = ANT.length, hg = 0.06, vg = 0.16;
      const w = (1 - hg * (nc - 1)) / nc, h = (1 - vg * (nr - 1)) / nr;
      const L = { height: 300 * nr + 120, margin: { l: 60, r: 15, t: 55, b: 45 }, boxmode: "group",
                  showlegend: false, shapes: [], annotations: [], paper_bgcolor: "#fff", plot_bgcolor: "#fff" };
      let idx = 0;
      for (let r = 0; r < nr; r++) for (let c = 0; c < nc; c++) {
        idx++; const suf = idx === 1 ? "" : String(idx);
        const x0 = c * (w + hg), x1 = x0 + w, yt = 1 - r * (h + vg), y0 = yt - h, y1 = yt;
        L["xaxis" + suf] = { domain: [x0, x1], anchor: "y" + suf, type: "category",
                             categoryorder: "array", categoryarray: SCHED, tickfont: { size: 9 } };
        L["yaxis" + suf] = { domain: [y0, y1], anchor: "x" + suf, type: "log", tickvals: FCV, ticktext: FCT,
                             tickfont: { size: 9 }, title: { text: c === 0 ? "Fold change (log)" : "", font: { size: 11 } } };
        L.annotations.push({ text: ANTLAB[ANT[c]] + " · " + SUB[r], x: (x0 + x1) / 2, y: y1,
                             xref: "paper", yref: "paper", xanchor: "center", yanchor: "bottom",
                             showarrow: false, font: { size: 12 } });
        L.shapes.push({ type: "line", xref: "x" + suf + " domain", x0: 0, x1: 1, yref: "y" + suf, y0: 1, y1: 1,
                        line: { color: "#99a3ad", width: 1, dash: "dot" } });
      }
      return L;
    }
    function buildTraces() {
      const sel = readSel(), tr = []; let idx = 0;
      for (let r = 0; r < SUB.length; r++) for (let c = 0; c < ANT.length; c++) {
        idx++; tr.push(panelTrace(sel, idx === 1 ? "" : String(idx), ANT[c], SUB[r]));
      }
      return tr;
    }
    function render() { Plotly.react("explorer-plot", buildTraces(), buildLayout(), { displayModeBar: false, responsive: true }); }
    populate(); render();
  </script>
</body>
</html>
"""
    return template.replace("__DATA_JSON__", json.dumps(explorer_data))


def _write_explorer_asset(explorer_data: dict[str, Any], path: Path, dashboard_dir: Path) -> str:
    path.write_text(_fold_change_explorer_html(explorer_data), encoding="utf-8")
    return _relative_path(path, dashboard_dir)


# ---- Robustness / specification-curve analysis (a "multiverse" over the threshold grid) ----
# The grid is the three gates that can move the endpoint: positivity method x count N x viability level.
# f_LLOQ is held at the default because quantifiability is count-only, so it has zero effect (verified).
_VIAB_SHORT = {"primary_qc_pass_only": ">= 75%", "sensitivity_include_review_required": ">= 70%"}
_VIAB_SHORT_ORDER = [">= 75%", ">= 70%"]
_ROBUST_GATE_LABELS = {"background_method": "positivity cutoff", "N": "count N", "viability": "viability gate"}
_ROBUST_GATE_COLS = ["background_method", "N", "viability"]


def _robustness_grid_long_foldchange(fold_change_pairs: pd.DataFrame, config: dict[str, Any]):
    """Median observed fold change at every (method, N, viability) grid point, per (schedule, antigen,
    subset) cell. Treatment-2-first uses the recommended Treatment-1-dose baseline (the grid is a separate axis)."""
    if fold_change_pairs is None or fold_change_pairs.empty:
        return None
    _, f_def = _primary_candidate(config)
    df = fold_change_pairs[
        fold_change_pairs.get("f_LLOQ_label", "").astype(str).eq(f_def)
        & fold_change_pairs.get("analysis_branch", "").astype(str).isin(_VIABILITY_LEVEL_ORDER)
    ].copy()
    if df.empty:
        return None
    df["value"] = pd.to_numeric(df["fold_change"], errors="coerce")
    fl = df.get("baseline_floor_applied")
    df["_fl"] = fl.fillna(False).astype(bool) if fl is not None else False
    df = df[df["value"].notna() & ~df["_fl"]]
    df = df[~(df["condition"].astype(str).eq("Treatment 2 first") & df["comparison_name"].astype(str).ne(_RECOMMENDED_COVID_BASELINE))]
    if df.empty:
        return None
    df["lane"] = [_schedule_comparison_label(c, m) for c, m in zip(df["condition"], df["comparison_name"])]
    df["viability"] = df["analysis_branch"].astype(str).map(_VIAB_SHORT)
    df["N"] = pd.to_numeric(df["N"], errors="coerce").astype("Int64")
    g = df.groupby(["background_method", "N", "viability", "lane", "antigen", "subset"], dropna=True)["value"].median().reset_index()
    g["N"] = g["N"].astype(int)
    return g


def _robustness_grid_long_frequency(classification_results: pd.DataFrame, config: dict[str, Any]):
    """Median antigen-specific frequency among Quantifiable results at every (method, N, viability) grid
    point, per (antigen, subset) cell."""
    if classification_results is None or classification_results.empty:
        return None
    _, f_def = _primary_candidate(config)
    df = classification_results[
        classification_results.get("f_LLOQ_label", "").astype(str).eq(f_def)
        & classification_results.get("analysis_branch", "").astype(str).isin(_VIABILITY_LEVEL_ORDER)
        & classification_results.get("stage5_classification", "").astype(str).eq("Quantifiable")
    ].copy()
    if df.empty:
        return None
    df["value"] = pd.to_numeric(df["ag_specific_frequency"], errors="coerce")
    df = df[df["value"] > 0]
    if df.empty:
        return None
    df["viability"] = df["analysis_branch"].astype(str).map(_VIAB_SHORT)
    df["N"] = pd.to_numeric(df["N"], errors="coerce").astype("Int64")
    g = df.groupby(["background_method", "N", "viability", "antigen", "subset"], dropna=True)["value"].median().reset_index()
    g["N"] = g["N"].astype(int)
    return g


def _robustness_gate_cols(long: pd.DataFrame) -> list[str]:
    return [c for c in _ROBUST_GATE_COLS if c in long.columns and long[c].astype(str).nunique() > 1]


def build_robustness_summary(long: pd.DataFrame, cell_cols: list[str], config: dict[str, Any]):
    """Per-cell spread of the endpoint across the threshold grid plus a variance attribution (first-order
    Sobol / ANOVA share of the log2 spread, per gate). Returns (cells_df, attribution_dict)."""
    if long is None or long.empty:
        return pd.DataFrame(), {}
    gate_cols = _robustness_gate_cols(long)
    n_def, _ = _primary_candidate(config)
    default_key = {"background_method": _default_method(config), "N": n_def, "viability": ">= 75%"}
    # The ANOVA main-effect SS fraction equals the first-order Sobol index only on a COMPLETE balanced
    # factorial; restrict the attribution to full-grid cells so the shares are a valid partition (<= 100%).
    full_n = max((cg[cg["value"].notna() & (cg["value"] > 0)].shape[0] for _, cg in long.groupby(cell_cols)), default=0)
    rows, attr_rows = [], []
    for cellvals, cg in long.groupby(cell_cols):
        cg = cg[cg["value"].notna() & (cg["value"] > 0)]
        vals = cg["value"].to_numpy()
        if vals.size < 2:
            continue
        sel = cg
        for gk, gv in default_key.items():
            if gk in cg.columns:
                sel = sel[sel[gk].astype(str).eq(str(gv))]
        default_val = float(sel["value"].iloc[0]) if not sel.empty else float("nan")
        y = np.log2(vals)
        gm = float(y.mean())
        sst = float(((y - gm) ** 2).sum())
        shares = {}
        if sst > 0:
            for gk in gate_cols:
                ss = sum(len(s) * (float(np.log2(s["value"]).mean()) - gm) ** 2 for _, s in cg.groupby(gk))
                shares[gk] = ss / sst
        dom = max(shares, key=shares.get) if shares else None
        cv = tuple(cellvals) if isinstance(cellvals, tuple) else (cellvals,)
        p01 = float(np.percentile(vals, 1))
        p99 = float(np.percentile(vals, 99))
        rows.append({
            **dict(zip(cell_cols, cv)),
            "default": default_val, "min": float(vals.min()), "max": float(vals.max()),
            "p01": p01, "p99": p99,
            # Relative vibration of effects (Patel/Ioannidis 2015): 99th / 1st percentile of the estimate
            # across the grid (robust to single outliers, unlike max/min).
            "relvib": (p99 / p01) if p01 > 0 else float("nan"),
            "n_grid": int(vals.size),
            "dominant": dom, "dominant_pct": float(shares.get(dom, float("nan"))) if dom else float("nan"),
        })
        if vals.size == full_n:  # only complete cells contribute to the (valid) variance decomposition
            attr_rows.append({"sst": sst, **shares})
    cells = pd.DataFrame(rows)
    attr = {}
    if attr_rows:
        A = pd.DataFrame(attr_rows).fillna(0.0)
        w = A["sst"]
        if float(w.sum()) > 0:
            attr = {gk: float((A.get(gk, 0.0) * w).sum() / w.sum()) for gk in gate_cols}
    return cells, attr


def _robustness_attr_sentence(attr: dict[str, float]) -> str:
    if not attr:
        return ""
    parts = sorted(attr.items(), key=lambda kv: kv[1], reverse=True)
    bits = ", ".join(f"{_ROBUST_GATE_LABELS.get(k, k)} {v * 100:.0f}%" for k, v in parts)
    top = parts[0]
    return (
        f"Of the spread across the grid, the <strong>{_ROBUST_GATE_LABELS.get(top[0], top[0])}</strong> "
        f"accounts for {top[1] * 100:.0f}% ({bits})."
    )


def _robustness_stability_label(relvib: float) -> str:
    if not pd.notna(relvib):
        return "—"
    if relvib < 1.5:
        return "robust"
    if relvib < 3.0:
        return "moderate"
    return "sensitive"


def _robustness_table_html(cells: pd.DataFrame, cell_cols: list[str], cell_labels: dict[str, str], kind: str) -> str:
    if cells is None or cells.empty:
        return "<p>No robustness records are available.</p>"

    def fmt(v: float) -> str:
        return f"{v:.2f}×" if kind == "fold" else f"{v * 100:.3f}%"

    # Most threshold-sensitive cells first, so the eye lands on the ones that need a caveat.
    c = cells.sort_values("relvib", ascending=False).reset_index(drop=True)
    disp = pd.DataFrame()
    for col in cell_cols:
        disp[cell_labels.get(col, col)] = c[col].map(_display_antigen) if col == "antigen" else c[col]
    disp["Stability"] = c["relvib"].map(_robustness_stability_label)
    disp["Range across thresholds"] = [f"{fmt(a)} – {fmt(b)}" for a, b in zip(c["p01"], c["p99"])]
    disp["Swing (high ÷ low)"] = c["relvib"].map(lambda v: f"{v:.1f}×" if pd.notna(v) else "—")
    disp["Most impactful threshold"] = [
        f"{_ROBUST_GATE_LABELS.get(d, d)} ({p * 100:.0f}%)" if isinstance(d, str) and pd.notna(p) else "—"
        for d, p in zip(c["dominant"], c["dominant_pct"])
    ]
    # Highlight the sensitive rows so they stand out at a glance.
    row_classes = ["highlight-row" if lab == "sensitive" else "" for lab in disp["Stability"]]
    return _dataframe_table_html(disp, row_classes=row_classes, column_tooltips={
        "Stability": "robust = swings < 1.5×; moderate = 1.5–3×; sensitive = > 3× across the threshold grid.",
        "Range across thresholds": "Lowest to highest value over the 16-setting grid (1st–99th percentile of positivity method × N × viability), trimming extremes.",
        "Swing (high ÷ low)": "Highest ÷ lowest across the grid (99th ÷ 1st percentile) — the vibration-of-effects ratio (Patel/Ioannidis 2015); how many-fold the answer moves.",
        "Most impactful threshold": "The single threshold knob explaining most of the across-grid movement (first-order Sobol / variance share), with its share.",
    })


def _robustness_cell_label(row: Any, cell_cols: list[str]) -> str:
    parts = []
    for k in cell_cols:
        v = row[k]
        if k == "antigen":
            parts.append(_display_antigen(v))
        elif k == "lane":
            parts.append(str(v).split(" (")[0].split(":")[0].strip())  # short schedule
        else:
            parts.append(str(v))
    return " · ".join(parts)


def _fold_change_threshold_panels(
    fold_change_pairs: pd.DataFrame, mask: pd.Series, group_col: str, group_values: list,
    group_labels: list[str], colors: list[str], hover_label: str,
):
    """Shared builder: median observed fold change vs one swept threshold (`group_col`), one bar per
    swept value, one panel per treatment schedule. Used for the positivity and the count (N) sweeps."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    df = fold_change_pairs[mask].copy()
    df["fold_change"] = pd.to_numeric(df["fold_change"], errors="coerce")
    floored = df.get("baseline_floor_applied")
    floored = floored.fillna(False).astype(bool) if floored is not None else pd.Series(False, index=df.index)
    df = df[df["fold_change"].notna() & ~floored]
    if df.empty:
        return _empty_figure("No observed fold-change pairs are available.")
    df = df.assign(_sched=[_schedule_comparison_label(c, m) for c, m in zip(df["condition"], df["comparison_name"])])
    sched_order = [s for s in _SCHEDULE_COMPARISON_ORDER if s in set(df["_sched"])]

    fig = make_subplots(rows=1, cols=len(sched_order), subplot_titles=sched_order, horizontal_spacing=0.05)
    for col_idx, sched in enumerate(sched_order, start=1):
        sub = df[df["_sched"].eq(sched)]
        med = sub.groupby(group_col)["fold_change"].median().reindex(group_values)
        fig.add_trace(
            go.Bar(
                x=group_labels, y=med.to_numpy(),
                marker_color=colors, showlegend=False,
                text=[f"{v:.2f}×" if pd.notna(v) else "" for v in med.to_numpy()],
                textposition="outside", textfont={"size": 10},
                hovertemplate=f"{hover_label}=%{{x}}<br>median fold change=%{{y:.2f}}<extra></extra>",
            ),
            row=1, col=col_idx,
        )
        fig.update_xaxes(tickfont={"size": 10}, tickangle=-20, row=1, col=col_idx)
        fig.update_yaxes(title_text="Median fold change" if col_idx == 1 else "", rangemode="tozero", row=1, col=col_idx)
    fig.add_hline(y=1.0, line_width=1, line_dash="dot", line_color="#99a3ad")
    fig.update_layout(height=430, margin={"l": 70, "r": 25, "t": 70, "b": 70})
    fig.update_annotations(font_size=12)
    return fig


def _fold_change_positivity_sensitivity_figure(fold_change_pairs: pd.DataFrame, config: dict[str, Any]):
    """Does the POSITIVITY threshold change the fold change? Median observed fold change vs positivity
    method, one panel per treatment schedule, with N and f_LLOQ held at the default."""
    if fold_change_pairs is None or fold_change_pairs.empty:
        return _empty_figure("No fold-change pairs are available.")
    n, f = _primary_candidate(config)
    mask = (
        fold_change_pairs.get("analysis_branch", "").astype(str).eq("primary_qc_pass_only")
        & pd.to_numeric(fold_change_pairs.get("N"), errors="coerce").eq(n)
        & fold_change_pairs.get("f_LLOQ_label", "").astype(str).eq(f)
    )
    methods = _background_method_order(fold_change_pairs.loc[mask, "background_method"]) if mask.any() else []
    if not methods:
        return _empty_figure("No observed fold-change pairs are available.")
    return _fold_change_threshold_panels(
        fold_change_pairs, mask, "background_method", methods,
        [_METHOD_LABEL.get(m, m) for m in methods],
        [METHOD_COLORS.get(m, "#7a8594") for m in methods], "Positivity method",
    )


def _fold_change_count_sensitivity_figure(fold_change_pairs: pd.DataFrame, config: dict[str, Any]):
    """Does the QUANTIFIABILITY threshold (N) change the fold change? Median observed fold change at
    N = 3 vs N = 5, one panel per treatment schedule, with the positivity method and f_LLOQ held at the default."""
    if fold_change_pairs is None or fold_change_pairs.empty:
        return _empty_figure("No fold-change pairs are available.")
    _, f = _primary_candidate(config)
    method = _default_method(config)
    mask = (
        fold_change_pairs.get("analysis_branch", "").astype(str).eq("primary_qc_pass_only")
        & fold_change_pairs.get("f_LLOQ_label", "").astype(str).eq(f)
        & fold_change_pairs.get("background_method", "").astype(str).eq(method)
    )
    if not mask.any():
        return _empty_figure("No observed fold-change pairs are available.")
    n_values = sorted(int(v) for v in pd.to_numeric(fold_change_pairs.loc[mask, "N"], errors="coerce").dropna().unique())
    if not n_values:
        return _empty_figure("No observed fold-change pairs are available.")
    mask = mask & pd.to_numeric(fold_change_pairs.get("N"), errors="coerce").notna()
    return _fold_change_threshold_panels(
        fold_change_pairs.assign(N=pd.to_numeric(fold_change_pairs.get("N"), errors="coerce")),
        mask, "N", n_values, [f"N = {n}" for n in n_values],
        [N_COLORS.get(n, "#7a8594") for n in n_values], "N",
    )


def _schedule_visit_figure(config: dict[str, Any]):
    """Schematic of the treatment schedule and visits (Treatment 1 focus): when Treatment 1 is given in
    each schedule, the PBMC draws at each visit, and the baseline->peak fold-change comparisons."""
    import plotly.graph_objects as go

    visits = ["V1", "V2", "V3", "V4"]
    visit_x = {v: i + 1 for i, v in enumerate(visits)}
    visit_day = {"V1": "D0", "V2": "D28", "V3": "D56", "V4": "D180"}
    schedules = ["Simultaneous", "Treatment 1 first", "Treatment 2 first"]
    flu_dose_visit = {"Simultaneous": "V1", "Treatment 1 first": "V1", "Treatment 2 first": "V2"}
    lane_gap = 1.9
    lane_y = {s: (len(schedules) - i) * lane_gap for i, s in enumerate(schedules)}

    fig = go.Figure()
    for schedule in schedules:
        y = lane_y[schedule]
        fig.add_trace(
            go.Scatter(
                x=[visit_x[v] for v in visits],
                y=[y] * len(visits),
                mode="markers",
                marker={"size": 16, "color": "#c7ced6", "line": {"color": "#8b95a1", "width": 1}},
                hoverinfo="text",
                hovertext=[f"{schedule}: {v} ({visit_day[v]}) PBMC draw" for v in visits],
                showlegend=False,
            )
        )
        fv = flu_dose_visit[schedule]
        fig.add_trace(
            go.Scatter(
                x=[visit_x[fv]],
                y=[y],
                mode="markers+text",
                marker={"size": 22, "color": "#2f8f4e", "symbol": "star", "line": {"color": "#1f6b39", "width": 1}},
                text=["T1"],
                textposition="middle right",
                textfont={"size": 15, "color": "#1f6b39"},
                hoverinfo="text",
                hovertext=[f"{schedule}: Treatment 1 given at {fv}"],
                showlegend=False,
            )
        )
    comparisons = (config or {}).get("visit_comparisons", {}).get("comparisons", [])
    grouped: dict[str, list] = {}
    for comp in comparisons:
        grouped.setdefault(str(comp.get("condition")), []).append(comp)
    for schedule in schedules:
        y = lane_y[schedule]
        comps = grouped.get(schedule, [])
        # Role tags under the relevant visits. A schedule with two baselines (Treatment-2-first) numbers them.
        baselines = [v for v in visits if v in {c.get("baseline_visit") for c in comps}]
        peaks = {c.get("followup_visit") for c in comps}
        multi = len(baselines) > 1
        roles: dict[str, str] = {}
        for i, b in enumerate(baselines, start=1):
            roles[b] = f"Baseline {i}" if multi else "Baseline"
        for p in peaks:
            if p in visit_x:
                roles[p] = "Peak"
        for visit, label in roles.items():
            fig.add_annotation(
                x=visit_x[visit], y=y - 0.46, text=label, showarrow=False,
                yanchor="top", font={"size": 14, "color": "#566273"},
            )
        for k, comp in enumerate(comps):
            baseline, followup = comp.get("baseline_visit"), comp.get("followup_visit")
            if baseline not in visit_x or followup not in visit_x:
                continue
            yoff = y + 0.38 + 0.34 * k
            fig.add_annotation(
                x=visit_x[followup], y=yoff, ax=visit_x[baseline], ay=yoff,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=3, arrowwidth=2, arrowsize=1, arrowcolor="#2f6f8f", text="",
            )
            caption = f"{followup}/{baseline}"
            if multi:  # only the dual-baseline (Treatment-2-first) gets the explanatory descriptor
                if baseline == flu_dose_visit.get(schedule):
                    caption += " · peak vs Treatment-1 dose day"
                elif baseline == "V1":
                    caption += " · peak vs Day-0 (Treatment-1-naive)"
            fig.add_annotation(
                x=(visit_x[baseline] + visit_x[followup]) / 2, y=yoff + 0.15,
                text=caption, showarrow=False, font={"size": 14, "color": "#2f6f8f"},
            )
    fig.update_xaxes(
        tickvals=[visit_x[v] for v in visits],
        ticktext=[f"{v}<br>{visit_day[v]}" for v in visits],
        range=[0.5, 4.75], side="top", title_text="", tickfont={"size": 16},
    )
    fig.update_yaxes(
        tickvals=[lane_y[s] for s in schedules], ticktext=schedules,
        range=[min(lane_y.values()) - 0.95, max(lane_y.values()) + 1.45], title_text="", tickfont={"size": 16},
    )
    fig.update_layout(
        height=460,
        margin={"l": 130, "r": 60, "t": 60, "b": 40},
        plot_bgcolor="#ffffff",
    )
    return fig


def _write_plotly_asset(asset_dir: Path) -> None:
    from plotly.offline import get_plotlyjs

    plotly_path = asset_dir / "plotly.min.js"
    if not plotly_path.exists():
        plotly_path.write_text(get_plotlyjs(), encoding="utf-8")


def _write_plot_asset(fig: Any, path: Path, dashboard_dir: Path) -> str:
    import plotly.io as pio

    div = pio.to_html(fig, full_html=False, include_plotlyjs=False)
    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <script src="plotly.min.js"></script>
  <style>
    html, body {{ margin: 0; width: 100%; min-height: 100%; font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    .plotly-graph-div {{ width: 100% !important; }}
  </style>
</head>
<body>
  {div}
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
    return _relative_path(path, dashboard_dir)


def _relative_path(path: Path, start: Path) -> str:
    try:
        return path.resolve().relative_to(start.resolve()).as_posix()
    except ValueError:
        return path.name


def _primary_candidate(config: dict[str, Any] | None) -> tuple[int, str]:
    """C7: the config-driven primary (default) candidate (N, f_LLOQ_label)."""
    candidate = (config or {}).get("sensitivity_analysis", {}).get("primary_candidate", {})
    return int(candidate.get("N", 5)), str(candidate.get("f_LLOQ_label", "0.10%"))


def _preferred_threshold_id(
    thresholds: pd.DataFrame,
    guidance: pd.DataFrame,
    config: dict[str, Any] | None = None,
) -> str | None:
    if not guidance.empty:
        parent_guidance = guidance[guidance["denominator_id"].isin(PARENT_DENOMINATOR_IDS)]
        ordered = (parent_guidance if not parent_guidance.empty else guidance).sort_values(
            ["guidance_tier_order", "percent_retained_among_evaluable", "percent_meeting_required_denominator"],
            ascending=[True, False, False],
        )
        if not ordered.empty:
            return str(ordered.iloc[0]["threshold_set_id"])
    if thresholds.empty:
        return None
    # C7: the primary candidate (N, f_LLOQ_label) is config-driven, not a hard-coded 5 / 0.10%.
    candidate_n, candidate_f = _primary_candidate(config)
    candidate = thresholds[
        thresholds["N"].eq(candidate_n) & thresholds["f_LLOQ_label"].astype(str).eq(candidate_f)
    ]
    if not candidate.empty:
        return str(candidate.iloc[0]["threshold_set_id"])
    return str(thresholds.iloc[0]["threshold_set_id"])


def _load_stage4_frame(output_paths: dict[str, Path], config: dict[str, Any]) -> pd.DataFrame:
    path = output_paths["tables"] / "stage4_sensitivity_input_frame.csv"
    if path.exists():
        frame = pd.read_csv(path, low_memory=False)
        missing_derived = [
            col
            for col in [
                "parent_fraction",
                "ag_specific_frequency_parent_calculated",
                "ag_specific_frequency_viable",
                "ag_specific_frequency_viable_from_identity",
                "ag_specific_frequency_viable_identity_residual",
            ]
            if col not in frame.columns
        ]
        if missing_derived:
            frame = prepare_sensitivity_frame(frame, config)
        return frame
    LOGGER.info("Stage 4 input frame missing; loading canonical analysis_ready_results.csv")
    return prepare_sensitivity_frame(load_analysis_ready_results(output_paths), config)


def _load_threshold_grid(output_paths: dict[str, Path], config: dict[str, Any]) -> pd.DataFrame:
    path = output_paths["tables"] / "rule_threshold_grid.csv"
    if path.exists():
        frame = pd.read_csv(path)
    else:
        rows = []
        for n_value in config.get("thresholds", {}).get("candidate_N", []):
            for freq_spec in config.get("thresholds", {}).get("candidate_f_LLOQ", []):
                n = int(n_value)
                raw_f = freq_spec.get("value")
                f_label = str(freq_spec.get("label", raw_f))
                # "no threshold": no X depth required (X = 0 == any parent count adequate).
                f_value = float("nan") if raw_f is None else float(raw_f)
                x = 0 if raw_f is None else int(np.ceil(n / f_value))
                rows.append(
                    {
                        "threshold_set_id": f"N{n}_f{f_label}",
                        "N": n,
                        "f_LLOQ_label": f_label,
                        "f_LLOQ": f_value,
                        "X": x,
                    }
                )
        frame = pd.DataFrame(rows)
    frame = frame.copy()
    frame["N"] = pd.to_numeric(frame["N"], errors="coerce").astype(int)
    frame["f_LLOQ"] = pd.to_numeric(frame["f_LLOQ"], errors="coerce")
    frame["X"] = pd.to_numeric(frame["X"], errors="coerce").astype(int)
    frame["threshold_button_label"] = frame.apply(_threshold_button_label, axis=1)
    return frame.sort_values(["N", "f_LLOQ"]).reset_index(drop=True)


def _read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _read_optional_csv_cols(path: Path, usecols: list[str]) -> pd.DataFrame:
    """Read only the requested columns from a (possibly very large) CSV, tolerating absent ones."""
    if not path.exists():
        return pd.DataFrame()
    header = pd.read_csv(path, nrows=0)
    available = [col for col in usecols if col in header.columns]
    if not available:
        return pd.DataFrame()
    return pd.read_csv(path, usecols=available, low_memory=False)


def _threshold_fields(threshold: pd.Series) -> dict[str, Any]:
    x_raw = threshold["X"]
    return {
        "threshold_set_id": threshold["threshold_set_id"],
        "threshold_button_label": threshold.get("threshold_button_label", _threshold_button_label(threshold)),
        "N": int(threshold["N"]),
        "f_LLOQ_label": threshold["f_LLOQ_label"],
        "f_LLOQ": float(threshold["f_LLOQ"]),
        "X": int(x_raw) if pd.notna(x_raw) else 0,
    }


def _threshold_button_label(row: pd.Series) -> str:
    f_label = str(row["f_LLOQ_label"])
    x = row["X"]
    # The "no threshold" f_LLOQ has no X denominator-adequacy depth -> display N/A.
    x_text = "N/A" if (f_label.lower() == "none" or pd.isna(x)) else f"{int(x):,}"
    return f"N {int(row['N'])}, f_LLOQ {f_label}, X {x_text}"


def _threshold_base_id(row: pd.Series) -> str:
    return f"N{int(row['N'])}_f{str(row['f_LLOQ_label']).replace('%', 'pct').replace('.', '_')}_X{int(row['X'])}"


def _row_value(row: Any, field: str) -> Any:
    if isinstance(row, pd.Series):
        return row[field]
    if isinstance(row, dict):
        return row[field]
    return getattr(row, field)


def _compact_count(value: Any) -> str:
    if pd.isna(value):
        return ""
    number = float(value)
    sign = "-" if number < 0 else ""
    number = abs(number)
    if number >= 1_000_000:
        return f"{sign}{number / 1_000_000:g}M"
    if number >= 1_000:
        return f"{sign}{number / 1_000:g}k"
    if number.is_integer():
        return f"{sign}{int(number)}"
    return f"{sign}{number:g}"


def _compact_threshold_label(row: Any) -> str:
    return (
        f"N{int(_row_value(row, 'N'))} | "
        f"{_row_value(row, 'f_LLOQ_label')} | "
        f"X{_compact_count(_row_value(row, 'X'))}"
    )


def _threshold_order_frame(thresholds: pd.DataFrame) -> pd.DataFrame:
    if thresholds.empty:
        return thresholds.copy()
    ordered = thresholds.copy()
    ordered["_x_sort"] = pd.to_numeric(ordered["X"], errors="coerce")
    ordered["_n_sort"] = pd.to_numeric(ordered["N"], errors="coerce")
    ordered["_f_sort"] = pd.to_numeric(ordered["f_LLOQ"], errors="coerce")
    return (
        ordered.sort_values(["_x_sort", "_n_sort", "_f_sort"], ascending=[True, True, False])
        .drop(columns=["_x_sort", "_n_sort", "_f_sort"])
        .reset_index(drop=True)
    )


def _observed_visit_condition_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    out = frame.copy()
    out["visit_normalized"] = out.get("visit_normalized", pd.Series("", index=out.index)).map(_display_missing)
    out["condition"] = out.get("condition", pd.Series("", index=out.index)).map(_display_missing)
    visit_upper = out["visit_normalized"].astype(str).str.upper()
    return out[~visit_upper.isin({"CONTROL", "(MISSING)"}) & ~out["condition"].eq("(missing)")].copy()


def _background_method_order(values: pd.Series) -> list[str]:
    # Display order requested by the user: most-retained methods first, the strictest last.
    preferred = ["p95", "median_3mad", "mean_3sd", "p99"]
    observed = list(dict.fromkeys(values.dropna().astype(str).tolist()))
    ordered = [method for method in preferred if method in observed]
    ordered.extend(sorted(set(observed).difference(ordered)))
    return ordered


def _qc_status_column(frame: pd.DataFrame) -> str:
    if "appendix_prethreshold_qc_status" in frame.columns:
        return "appendix_prethreshold_qc_status"
    if "prethreshold_qc_status" in frame.columns:
        return "prethreshold_qc_status"
    frame["appendix_prethreshold_qc_status"] = "qc_pass_or_pending"
    return "appendix_prethreshold_qc_status"


def _pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return np.nan
    return round(float(numerator) / float(denominator) * 100.0, 2)


def _percent_value(value: Any) -> float:
    if pd.isna(value):
        return np.nan
    return float(value) * 100.0


def _display_missing(value: Any) -> str:
    text = clean_text(value)
    return text if text else "(missing)"


def _display_antigen(value: Any) -> str:
    text = _display_missing(value)
    if text in {"A", "B", "C"}:
        return f"Antigen {text}"
    return text


def _condition_order(values: pd.Series) -> list[str]:
    preferred = ["Simultaneous", "Treatment 2 first", "Treatment 1 first", "(missing)"]
    observed = {_display_missing(value) for value in values.dropna().tolist()}
    ordered = [value for value in preferred if value in observed]
    ordered.extend(sorted(observed.difference(ordered)))
    return ordered


def _visit_rank(value: Any) -> tuple[int, str]:
    text = _display_missing(value).upper()
    if text.startswith("V") and text[1:].isdigit():
        return (int(text[1:]), text)
    if text == "CONTROL":
        return (900, text)
    return (800, text)


def _parameter_block_html(name: str, definition: str, value_meanings: list[tuple[str, str]]) -> str:
    """One parameter at a gate: name, short definition, then each candidate value with its meaning."""
    bullets = "".join(
        f"<li><strong>{_html(str(value))}</strong> &mdash; {_html(meaning)}</li>"
        for value, meaning in value_meanings
    )
    values_html = f'<ul class="param-values">{bullets}</ul>' if bullets else ""
    return (
        f'<div class="param"><span class="param-name">{_html(name)}.</span> '
        f'<span class="param-def">{_html(definition)}</span>{values_html}</div>'
    )


def _math_details_html() -> str:
    return """<details class="math-details">
  <summary>Show formal definitions</summary>
  <div class="math-block">
    <p class="note">The antigen-specific count and frequency are background-subtracted against the matched SA-only control, then normalized within the parent subset (P = parent-subset count):</p>
    \\[
      N = Y_{\\text{probe}} - Y_{\\text{SA}}, \\qquad
      \\hat f_{\\text{parent}} = \\frac{Y_{\\text{probe}} - Y_{\\text{SA}}}{P} = \\%_{\\text{probe}} - \\%_{\\text{SA}}
    \\]
    <p class="note">Positivity uses the raw (un-subtracted) probe frequency against the background cutoff T:</p>
    \\[
      \\text{positive} \\iff \\frac{Y_{\\text{probe}}}{P} > T
    \\]
    <p class="note">The background cutoff T is estimated from the matched SA-only control frequencies (panel-specific for Antigen B and Antigen C):</p>
    \\[
      T_{95} = Q_{0.95}, \\quad
      T_{99} = Q_{0.99}, \\quad
      T_{\\text{MAD}} = \\operatorname{median} + 3\\,\\operatorname{MAD}, \\quad
      T_{\\text{SD}} = \\operatorname{mean} + 3\\,\\operatorname{SD}
    \\]
    <p class="note">Quantifiability depends on the count N alone. X is the parent-count depth at the LLOQ &mdash; an adequacy diagnostic, never a gate:</p>
    \\[
      X = \\left\\lceil \\frac{N}{f_{\\text{LLOQ}}} \\right\\rceil
    \\]
    <p class="note">Fold change is the ratio of background-subtracted frequencies between visits. A V1 or V4 baseline whose count is below the trigger is set to the 0.02% floor (imputed and labeled):</p>
    \\[
      \\text{FC} = \\frac{\\hat f_{\\text{parent}}(\\text{follow-up})}{\\hat f_{\\text{parent}}(\\text{baseline})}, \\qquad
      f_{\\text{floor}} = 0.02\\%
    \\]
  </div>
</details>"""


def _gate_parameter_blocks(
    thresholds: pd.DataFrame,
    config: dict[str, Any],
    background_thresholds: pd.DataFrame,
) -> dict[str, str]:
    """Per-gate parameter blocks. Each parameter is defined once, at the gate where it first applies,
    with its candidate values and a plain-language meaning for each (config-driven values)."""
    n_values = [int(v) for v in sorted(thresholds["N"].dropna().unique())] if not thresholds.empty else [3, 5]
    if not thresholds.empty:
        f_rows = thresholds[["f_LLOQ_label", "f_LLOQ"]].drop_duplicates().sort_values("f_LLOQ")
        f_labels = [str(row.f_LLOQ_label) for row in f_rows.itertuples()]
    else:
        f_labels = ["none", "0.10%", "0.20%"]
    methods = list(config.get("thresholds", {}).get("positivity_methods", []))
    if not methods and not background_thresholds.empty:
        methods = sorted(background_thresholds["background_method"].dropna().astype(str).unique())
    methods = _background_method_order(pd.Series(methods)) if methods else ["p95", "median_3mad", "mean_3sd", "p99"]
    viability_gates = _viability_gate_candidates(config)

    method_meaning = {
        "p95": "95th percentile of the matched SA-only control frequencies",
        "p99": "99th percentile of the controls (strictest cutoff)",
        "median_3mad": "median + 3 x MAD of the controls, where MAD is the median absolute deviation (a robust, outlier-resistant measure of spread)",
        "mean_3sd": "mean + 3 x SD (standard deviation) of the controls",
    }
    f_meaning = {
        "none": "no parent-count depth required (X not applied)",
        "0.10%": "parent-count depth X = ceil(N / 0.001)",
        "0.20%": "parent-count depth X = ceil(N / 0.002)",
    }
    denom_id_meaning = {
        "igd_parent": "IgD-negative memory B cells",
        "cd27_igd_parent": "class-switched (CD27+ IgD-) memory B cells",
    }

    def viability_meaning(gate: Any) -> str:
        if gate is None:
            return "include any sample with a measured viability value"
        return f"require at least {int(gate)}% live cells"

    # config's candidate list already includes None (no gate); dedupe so it is not listed twice.
    viability_gate_order = list(dict.fromkeys([None, *viability_gates]))
    qc = _parameter_block_html(
        "Viability inclusion gate",
        "How strict the live-cell requirement is; swept rather than fixed at one cut. Only impossible viability values are removed outright.",
        [(_viability_gate_label(gate), viability_meaning(gate)) for gate in viability_gate_order],
    )
    positivity = _parameter_block_html(
        "Background cutoff method (T)",
        "How the background cutoff T is estimated from the matched SA-only controls; a result is positive when its raw probe frequency exceeds T.",
        [(method, method_meaning.get(method, "cutoff from the SA-only controls")) for method in methods],
    )
    quantifiability = _parameter_block_html(
        "N (antigen-specific count)",
        "Minimum background-subtracted antigen-specific events required in the parent subset. Quantifiability depends on N alone.",
        [(str(n), f"require at least {n} antigen-specific events") for n in n_values],
    ) + _parameter_block_html(
        "f_LLOQ (target lower limit of quantification)",
        "The lowest antigen-specific frequency the assay aims to quantify. It defines the parent-cell depth X = ceil(N / f_LLOQ) needed to resolve that frequency with N events; X is reported as a denominator-adequacy diagnostic and does not enter the quantifiability decision.",
        [(label, f_meaning.get(label, "parent-count depth at this fraction")) for label in f_labels],
    )
    parent_specs = [spec for spec in _denominator_specs(config) if spec.get("id") in PARENT_DENOMINATOR_IDS]
    frequency = _parameter_block_html(
        "Parent denominators",
        "The antigen-specific frequency is normalized within the parent B-cell subset.",
        [(spec.get("short_label", spec.get("label", spec["id"])), denom_id_meaning.get(spec["id"], spec.get("label", "")))
         for spec in parent_specs],
    )
    foldchange = _parameter_block_html(
        "Fold-change comparisons",
        "Visit-to-visit ratio of the background-subtracted frequency; the treatment schedule sets the baseline and peak visits.",
        [
            ("Simultaneous & Treatment-1-first", "single baseline: V2 / V1 (Treatment 1 given at V1, peak at V2)"),
            ("Treatment-2-first — Day 0 baseline", "V3 / V1 (Treatment-1-naive Day 0 vs the V3 peak)"),
            ("Treatment-2-first — Treatment-1 dose day baseline", "V3 / V2 (Treatment-1 dose day vs the V3 peak; Treatment 1 given at V2)"),
            ("Baseline floor", "a V1 or V4 baseline below the count trigger is set to 0.02% (imputed)"),
        ],
    )
    return {
        "qc": qc, "positivity": positivity, "quantifiability": quantifiability,
        "frequency": frequency, "foldchange": foldchange,
    }


def _background_threshold_table_html(background_thresholds: pd.DataFrame) -> str:
    if background_thresholds.empty:
        return "<p>No background threshold table is available.</p>"
    cols = [
        "antigen",
        "subset",
        "background_method",
        "background_threshold",
        "n_background_controls",
        "background_underpowered",
        "background_fallback_applied",
        "background_zero_mad",
        "background_threshold_floor_applied",
    ]
    available = [col for col in cols if col in background_thresholds.columns]
    table = background_thresholds[available].copy()
    if "antigen" in table:
        table["antigen"] = table["antigen"].map(_display_antigen)
    table = table.rename(
        columns={
            "background_method": "method",
            "background_threshold": "frequency cutoff",
            "n_background_controls": "n SA controls",
            "background_underpowered": "underpowered",
            "background_fallback_applied": "fallback",
            "background_zero_mad": "zero MAD",
            "background_threshold_floor_applied": "floor applied",
        }
    )
    audit_tooltips = {
        "antigen": "Antigen probe (Antigen A, Antigen B, or Antigen C).",
        "subset": "Parent B-cell subset (IgD- or CD27+IgD-).",
        "method": "Background cutoff method: p95 / p99 = percentile of SA-control frequencies; median_3mad = median + 3*MAD; mean_3sd = mean + 3*SD.",
        "frequency cutoff": "The actual cutoff value T this method produces. A sample is called positive when Y/P > T.",
        "n SA controls": "Number of matched SA-only control records used to estimate this cutoff.",
        "underpowered": "True if the SA-control count was too small for a stable cutoff estimate.",
        "fallback": "True if a fallback rule was applied because the primary method could not produce a usable cutoff.",
        "zero MAD": "True if the MAD of the SA-control distribution was zero (degenerate case for the MAD method).",
        "floor applied": "True if a configured minimum-cutoff floor replaced the method's raw estimate.",
    }
    return _dataframe_table_html(
        table,
        frequency_columns={"frequency cutoff"},
        count_columns={"n SA controls"},
        column_tooltips=audit_tooltips,
    )


def _viability_summary_table_html(viability_summary: pd.DataFrame) -> str:
    if viability_summary.empty:
        return "<p>No viability threshold summary is available.</p>"
    source = viability_summary.copy()

    def _combined(n_value: Any, pct_value: Any) -> str:
        n_text = "" if pd.isna(n_value) else f"{float(n_value):,.0f}"
        pct_text = "" if pd.isna(pct_value) else f"{float(pct_value):.1f}%"
        if n_text and pct_text:
            return f"{n_text} ({pct_text})"
        return n_text or pct_text

    source["source_passing_combined"] = [
        _combined(n, pct)
        for n, pct in zip(
            source["n_source_rows_passing"],
            source["percent_source_rows_passing_among_measured"],
        )
    ]
    source["result_passing_combined"] = [
        _combined(n, pct)
        for n, pct in zip(
            source["n_result_rows_passing"],
            source["percent_result_rows_passing_among_measured"],
        )
    ]
    table = source[
        [
            "viability_threshold_percent",
            "n_source_rows",
            "n_source_rows_with_viability",
            "source_passing_combined",
            "n_source_rows_below_threshold",
            "n_source_rows_missing_viability",
            "result_passing_combined",
        ]
    ].copy()
    table = table.rename(
        columns={
            "viability_threshold_percent": "viability threshold",
            "n_source_rows": "n source sample records",
            "n_source_rows_with_viability": "n measured",
            "source_passing_combined": "source sample records passing, n (%)",
            "n_source_rows_below_threshold": "n below threshold",
            "n_source_rows_missing_viability": "n missing viability",
            "result_passing_combined": "antigen-subset results passing, n (%)",
        }
    )
    # C8: the swept "no gate" row carries a NaN threshold; render it as a label, not int().
    table["viability threshold"] = table["viability threshold"].map(
        lambda value: "none (no gate)" if pd.isna(value) else f"{int(value)}%"
    )
    tooltips = {
        "viability threshold": "Candidate minimum percent viability required for a source sample record to pass this sensitivity screen.",
        "n source sample records": "Unique source sample records represented in the Stage 4 sensitivity input.",
        "n measured": "Source sample records with a non-missing viability value.",
        "source sample records passing, n (%)": "Source sample records with viability at or above the candidate threshold (count and percent of measured).",
        "n below threshold": "Unique source sample records with measured viability below the candidate threshold.",
        "n missing viability": "Unique source sample records without a usable viability value.",
        "antigen-subset results passing, n (%)": "Normalized antigen-subset results whose source sample record passes the candidate threshold (count and percent of measured).",
    }
    return _dataframe_table_html(
        table,
        count_columns={
            "n source sample records",
            "n measured",
            "n below threshold",
            "n missing viability",
        },
        column_tooltips=tooltips,
    )


def _background_frequency_consistency_table_html(consistency: pd.DataFrame) -> str:
    if consistency.empty:
        return "<p>No background frequency consistency table is available.</p>"
    cols = [
        col
        for col in [
            "subset",
            "antigen",
            "n_background_controls",
            "n_frequency_checkable",
            "n_tolerance_failures",
            "max_abs_diff",
            "max_source_background_frequency",
            "max_calculated_background_frequency",
        ]
        if col in consistency.columns
    ]
    table = consistency[cols].copy().rename(
        columns={
            "n_background_controls": "n controls",
            "n_frequency_checkable": "n checkable",
            "n_tolerance_failures": "n tolerance failures",
            "max_abs_diff": "max abs diff",
            "max_source_background_frequency": "max source freq among failures",
            "max_calculated_background_frequency": "max calculated freq among failures",
        }
    )
    return _dataframe_table_html(
        table,
        frequency_columns={
            "max abs diff",
            "max source freq among failures",
            "max calculated freq among failures",
        },
        count_columns={"n controls", "n checkable", "n tolerance failures"},
        column_tooltips={
            "subset": "Parent B-cell subset (IgD- or CD27+IgD-).",
            "antigen": "Antigen probe (Antigen A, Antigen B, or Antigen C).",
            "n controls": "Total number of SA-only control records for this (subset, antigen) cell.",
            "n checkable": "Number of SA-control records with both source and computable background frequencies, eligible for the consistency check.",
            "n tolerance failures": "Number of SA-control records where source background_frequency disagrees with the count-derived value beyond the configured tolerance. Expected to be zero or very small.",
            "max abs diff": "Maximum absolute difference between source background_frequency and background_positive_gate_count / parent_count.",
            "max source freq among failures": "Largest source background frequency among SA-control records failing the configured frequency tolerance.",
            "max calculated freq among failures": "Largest count-derived background frequency among SA-control records failing the configured frequency tolerance.",
        },
    )


def _estimand_summary_table_html(estimand_summary: pd.DataFrame) -> str:
    if estimand_summary.empty:
        return "<p>No denominator comparison summary is available.</p>"
    audience_cols = [
        col
        for col in [
            "subset",
            "antigen",
            "n_results",
            "median_Y_over_P_percent",
            "median_Y_over_V_percent",
            "median_P_over_V_percent",
        ]
        if col in estimand_summary.columns
    ]
    audience = estimand_summary[audience_cols].copy()
    audience = audience.rename(
        columns={
            "n_results": "n antigen-subset results",
            "median_Y_over_P_percent": "Median antigen-specific % within parent (Y/P)",
            "median_Y_over_V_percent": "Median antigen-specific % of viable cells (Y/V)",
            "median_P_over_V_percent": "Median parent-subset % of viable cells (P/V)",
        }
    )
    audience_tooltips = {
        "n antigen-subset results": "Number of normalized antigen-subset results (sample x antigen).",
        "Median antigen-specific % within parent (Y/P)": "Half of samples have an antigen-specific frequency at or below this value, measured inside the parent B-cell subset. This is the biologically meaningful frequency.",
        "Median antigen-specific % of viable cells (Y/V)": "The same antigen-specific cells, but expressed as a fraction of all viable cells. Much smaller because B-cell subsets are a small slice of viable cells.",
        "Median parent-subset % of viable cells (P/V)": "How big the parent B-cell subset is relative to viable cells. Highly variable across samples; this is the factor that makes Y/V different from Y/P.",
    }
    audience_table = _dataframe_table_html(
        audience,
        percent_columns={
            "Median antigen-specific % within parent (Y/P)",
            "Median antigen-specific % of viable cells (Y/V)",
            "Median parent-subset % of viable cells (P/V)",
        },
        count_columns={"n antigen-subset results"},
        column_tooltips=audience_tooltips,
    )

    audit_cols = [
        col
        for col in [
            "subset",
            "antigen",
            "n_results",
            "n_identity_checkable",
            "median_Y_over_P_percent",
            "median_Y_over_V_percent",
            "median_P_over_V_percent",
            "median_lymphocyte_over_V_percent",
            "median_B_over_V_percent",
            "median_V_over_V_percent",
            "max_identity_abs_residual",
            "n_source_parent_frequency_tolerance_failures",
            "max_source_Y_over_P_abs_diff",
        ]
        if col in estimand_summary.columns
    ]
    audit = estimand_summary[audit_cols].copy()
    audit = audit.rename(
        columns={
            "n_results": "n antigen-subset results",
            "n_identity_checkable": "n identity checkable",
            "median_Y_over_P_percent": "median Y/P %",
            "median_Y_over_V_percent": "median Y/V %",
            "median_P_over_V_percent": "median P/V %",
            "median_lymphocyte_over_V_percent": "median lymphocytes/V %",
            "median_B_over_V_percent": "median B cells/V %",
            "median_V_over_V_percent": "median V/V %",
            "max_identity_abs_residual": "max identity residual",
            "n_source_parent_frequency_tolerance_failures": "source Y/P tolerance failures",
            "max_source_Y_over_P_abs_diff": "max source Y/P diff",
        }
    )
    audit_table = _dataframe_table_html(
        audit,
        percent_columns={
            "median Y/P %",
            "median Y/V %",
            "median P/V %",
            "median lymphocytes/V %",
            "median B cells/V %",
            "median V/V %",
        },
        frequency_columns={"max identity residual", "max source Y/P diff"},
        count_columns={"n antigen-subset results", "n identity checkable", "source Y/P tolerance failures"},
        column_tooltips={
            "median Y/P %": "Median antigen-specific frequency inside the parent population, calculated from Y / P.",
            "median Y/V %": "Median antigen-specific frequency among viable cells, calculated from Y / V.",
            "median P/V %": "Median parent-population fraction among viable cells, calculated from P / V.",
            "median lymphocytes/V %": "Median lymphocyte fraction among viable cells, calculated from lymphocyte_count / viable_cell_count.",
            "median B cells/V %": "Median B-cell fraction among viable cells, calculated from b_cell_count / viable_cell_count.",
            "median V/V %": "Sanity-check viable-cell fraction among itself; expected to be 100% for normalized antigen-subset results with valid viable counts.",
            "max identity residual": "Maximum absolute difference between Y/V and (Y/P)*(P/V).",
            "source Y/P tolerance failures": "Normalized antigen-subset results where source ag_specific_frequency differs from Y/P beyond the configured tolerance.",
            "max source Y/P diff": "Maximum absolute difference between source ag_specific_frequency and Y/P.",
        },
    )
    return (
        f"{audience_table}"
        '<details class="math-details">'
        '<summary>Full audit table (residuals, upstream fractions, source-frequency tolerance checks)</summary>'
        '<p class="note">Used to verify that Y/V = (Y/P) &times; (P/V) holds in the data (max identity residual is essentially zero) and that source-reported frequencies agree with count-derived frequencies within tolerance.</p>'
        f"{audit_table}"
        '</details>'
    )


def _ag_specific_frequency_table_html(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "<p>No antigen-specific frequency endpoint is available.</p>"
    display = frame.copy()
    if "antigen" in display.columns:
        display["antigen"] = display["antigen"].map(_display_antigen)
    display = display.rename(
        columns={
            "n_results": "n (Quantifiable)",
            "median_ag_specific_frequency": "median",
            "iqr_low": "25th percentile",
            "iqr_high": "75th percentile",
            "p05": "5th percentile",
            "p95": "95th percentile",
        }
    )
    return _dataframe_table_html(
        display,
        count_columns={"n (Quantifiable)"},
        frequency_columns={"median", "25th percentile", "75th percentile", "5th percentile", "95th percentile"},
        column_tooltips={
            "median": "Median background-subtracted antigen-specific frequency (% of the parent subset) among Quantifiable results at the default threshold.",
            "25th percentile": "25th percentile of the antigen-specific frequency (lower edge of the interquartile range).",
            "75th percentile": "75th percentile (upper edge of the interquartile range).",
        },
    )


def _fold_change_endpoint_table_html(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "<p>No fold-change endpoint is available.</p>"
    return _dataframe_table_html(
        frame,
        count_columns={"n_observed_computed_pairs", "n_floored_pairs", "n_increase_observed", "n_decrease_observed"},
        column_tooltips={
            "n_observed_computed_pairs": "Computed fold-change pairs excluding baselines floored to 0.02%.",
            "n_floored_pairs": "Pairs whose baseline was imputed at the 0.02% floor.",
            "median_fold_change_observed": "Median followup/baseline ratio (background-subtracted RESULT %) over OBSERVED pairs only -- imputed baselines excluded.",
            "median_fold_change_with_floored": "Same median but INCLUDING the floored (0.02%-imputed) baselines; larger than observed wherever V1/V4 baselines were floored.",
            "p05_fold_change_observed": "5th percentile of the observed-pair fold change.",
            "p95_fold_change_observed": "95th percentile of the observed-pair fold change.",
            "n_increase_observed": "Observed pairs with fold change > 1.",
            "n_decrease_observed": "Observed pairs with fold change < 1.",
        },
    )


def _dataframe_table_html(
    frame: pd.DataFrame,
    *,
    wrap_columns: set[str] | None = None,
    percent_columns: set[str] | None = None,
    frequency_columns: set[str] | None = None,
    count_columns: set[str] | None = None,
    column_tooltips: dict[str, str] | None = None,
    row_classes: list[str] | None = None,
    value_tooltips: dict[str, dict[str, str]] | None = None,
    cell_highlights: dict[tuple[int, str], str] | None = None,
) -> str:
    if frame.empty:
        return "<p>No table records are available.</p>"
    wrap_columns = wrap_columns or set()
    percent_columns = percent_columns or set()
    frequency_columns = frequency_columns or set()
    count_columns = count_columns or set()
    column_tooltips = column_tooltips or {}
    value_tooltips = value_tooltips or {}
    cell_highlights = cell_highlights or {}
    if row_classes is not None and len(row_classes) != len(frame):
        raise ValueError("row_classes length must match the number of rows in frame")
    header_cells = []
    for col in frame.columns:
        css_class = "wrap" if col in wrap_columns else ""
        title = f' title="{_html(column_tooltips[col])}"' if col in column_tooltips else ""
        header_cells.append(f'<th class="{css_class}"{title}>{_html(col)}</th>')
    header = "".join(header_cells)
    rows = []
    for row_idx, (_, row) in enumerate(frame.iterrows()):
        cells = []
        for col in frame.columns:
            value = row[col]
            classes = []
            if col in wrap_columns:
                classes.append("wrap")
            highlight_tooltip = cell_highlights.get((row_idx, col))
            if highlight_tooltip:
                classes.append("highlight-cell")
            if pd.isna(value):
                text = ""
            elif col in percent_columns:
                numeric = float(value)
                if numeric == 0:
                    text = "0.0%"
                elif abs(numeric) < 0.01:
                    text = f"{numeric:.4f}%"
                elif abs(numeric) < 0.1:
                    text = f"{numeric:.3f}%"
                else:
                    text = f"{numeric:.1f}%"
            elif col in frequency_columns:
                text = f"{float(value) * 100:.3f}%"
            elif col in count_columns and isinstance(value, (int, float, np.integer, np.floating)):
                text = f"{float(value):,.0f}"
            elif isinstance(value, (float, np.floating)):
                text = f"{float(value):.2f}"
            else:
                text = str(value)
            value_tooltip = value_tooltips.get(col, {}).get(text)
            tooltip_text = highlight_tooltip or value_tooltip
            title_attr = f' title="{_html(tooltip_text)}"' if tooltip_text else ""
            class_attr = f' class="{" ".join(classes)}"' if classes else ""
            cells.append(f"<td{class_attr}{title_attr}>{_html(text)}</td>")
        row_class = ""
        if row_classes is not None and row_classes[row_idx]:
            row_class = f' class="{row_classes[row_idx]}"'
        rows.append(f"<tr{row_class}>{''.join(cells)}</tr>")
    return f'<div class="scroll-table"><table class="summary-table"><thead><tr>{header}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _html(value: Any) -> str:
    text = str(value)
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )
