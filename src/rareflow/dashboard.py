"""Build the sensitivity dashboard.

This module wires the synthetic pipeline outputs into :mod:`rareflow.sensitivity_dashboard`
— a faithful adaptation of the real-study dashboard. It does three things:

1. builds a small **config shim** so the dashboard's config lookups resolve against
   the synthetic ``config.yaml`` (which is organised differently);
2. builds **adapter frames** that present the synthetic pipeline's tables under the
   exact column names / values the dashboard figures and tables expect; and
3. generates the **gating-hierarchy schematic** and calls ``write_dashboard_html``.

The output is ``outputs/dashboard.html`` plus a ``sensitivity_dashboard_assets/``
folder (embedded Plotly + one HTML per figure, exactly like the real dashboard).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from . import config as cfg
from . import sensitivity_dashboard as sd
from .pipeline import run_pipeline

PRIMARY_BRANCH = "primary_qc_pass_only"


# --------------------------------------------------------------------------- #
# Config shim: map the synthetic config to the keys the dashboard reads.
# --------------------------------------------------------------------------- #
def _shim_config(config: dict[str, Any]) -> dict[str, Any]:
    primary = config["thresholds"]["primary"]
    comparisons = [
        {
            "condition": c["schedule"],
            "comparison_name": c["comparison_name"],
            "baseline_visit": c["baseline_visit"],
            "followup_visit": c["followup_visit"],
        }
        for c in config["visit_comparisons"]["comparisons"]
    ]
    return {
        "sensitivity_analysis": {
            "primary_candidate": {"N": primary["N"], "f_LLOQ_label": primary["f_LLOQ_label"]},
            "viability_inclusion_gate": {"candidate_min_percent": list(config["thresholds"]["candidate_viability_gate"])},
            "qc_eligible_statuses": ["qc_pass_or_pending"],
        },
        "stage5_parent_classification": {
            "plot_threshold_background_method": primary["positivity_method"],
            "quantifiability_gate": {
                "apply_parent_count_X_gate": bool(config["quantifiability"].get("apply_parent_count_X_gate", False))
            },
        },
        "thresholds": {
            "positivity_methods": list(config["thresholds"]["positivity_methods"]),
            "candidate_N": list(config["thresholds"]["candidate_N"]),
            "candidate_f_LLOQ": list(config["thresholds"]["candidate_f_LLOQ"]),
        },
        "classification": {
            "viability_not_evaluable_below_percent": config["qc"]["viability_not_evaluable_below_percent"],
            "frequency_tolerance_absolute": 1e-8,
            "frequency_tolerance_relative": 0.05,
            "identity_check_source": "raw_probe",
        },
        "visit_comparisons": {"comparisons": comparisons},
    }


# --------------------------------------------------------------------------- #
# Adapter frames
# --------------------------------------------------------------------------- #
def _stage4_frame(results: dict[str, Any]) -> pd.DataFrame:
    """One row per result, renamed to the dashboard's expected schema (the 'frame' arg)."""
    frame = results["analysis_frame"].copy()
    frame = frame.rename(
        columns={
            "schedule": "condition",
            "visit": "visit_normalized",
            "donor_id": "subject_id",
            "qc_status": "appendix_prethreshold_qc_status",
        }
    )
    # one source sample record per (donor, visit) — all of its antigen x subset results share it
    frame["source_row_id"] = frame["sample_id"].astype(str)
    return frame


def _threshold_grid(config: dict[str, Any], results: dict[str, Any]) -> pd.DataFrame:
    """Per (N, f_LLOQ) threshold grid the dashboard expects (method is a separate axis)."""
    grid = results["threshold_grid"][["N", "f_LLOQ_label", "f_LLOQ", "X"]].drop_duplicates().copy()
    grid["threshold_set_id"] = grid.apply(lambda r: f"N{int(r['N'])}_f{r['f_LLOQ_label']}", axis=1)
    grid["threshold_button_label"] = grid.apply(sd._threshold_button_label, axis=1)
    return grid.sort_values(["N", "f_LLOQ"]).reset_index(drop=True)


def _classification_results(results: dict[str, Any]) -> pd.DataFrame:
    cols = ["analysis_branch", "N", "f_LLOQ_label", "background_method", "subset", "antigen",
            "classification", "ag_specific_frequency"]
    out = results["classified"][cols].rename(columns={"classification": "stage5_classification"})
    return out


def _fold_change_pairs(config: dict[str, Any], results: dict[str, Any]) -> pd.DataFrame:
    """Single-trigger fold-change pairs (the dashboard's `fold_change_pairs`)."""
    trigger = int(config["fold_change"]["baseline_floor"]["count_trigger_primary"])
    table = results["fold_change_table"]
    out = table[table["count_trigger"] == trigger].rename(columns={"schedule": "condition"}).copy()
    return out


def _fold_change_summary(config: dict[str, Any], results: dict[str, Any]) -> pd.DataFrame:
    trigger = int(config["fold_change"]["baseline_floor"]["count_trigger_primary"])
    summary = results["fold_change_summary"]
    out = summary[summary["count_trigger"] == trigger].rename(columns={"schedule": "condition"}).copy()
    return out


def _stage5_summary(results: dict[str, Any]) -> pd.DataFrame:
    return results["classification_summary"].rename(columns={"classification": "stage5_classification"}).copy()


def _background_thresholds(results: dict[str, Any]) -> pd.DataFrame:
    out = results["background_thresholds"].copy()
    if "background_zero_mad_floor_applied" in out.columns:
        out = out.rename(columns={"background_zero_mad_floor_applied": "background_threshold_floor_applied"})
    out["background_zero_mad"] = False
    return out


# --------------------------------------------------------------------------- #
# Gating-hierarchy schematic (standalone HTML, referenced by an iframe)
# --------------------------------------------------------------------------- #
def _write_schematic(path: Path, asset_rel: str = "sensitivity_dashboard_assets/plotly.min.js") -> None:
    import plotly.graph_objects as go
    import plotly.io as pio

    labels = [
        "Acquired events", "Lymphocytes", "Single cells", "Live cells", "B cells",
        "IgD⁻ (all memory B)", "CD27⁺IgD⁻ (classical memory B)",
        "Antigen A⁺", "Antigen B⁺", "Antigen C⁺",
    ]
    # representative gating fractions (illustrative, for the schematic only)
    src = [0, 1, 2, 3, 4, 5, 5, 5, 5, 6, 6, 6]
    dst = [1, 2, 3, 4, 5, 6, 7, 8, 9, 7, 8, 9]
    val = [100, 60, 55, 50, 12, 5, 0.01, 0.01, 0.01, 0.005, 0.005, 0.005]
    node_color = ["#cbd5e1", "#cbd5e1", "#cbd5e1", "#cbd5e1", "#9ecae1",
                  "#ae017e", "#f768a1", "#08519c", "#3182bd", "#6baed6"]
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(label=labels, color=node_color, pad=18, thickness=18,
                      line=dict(color="#8b95a1", width=0.5)),
            link=dict(source=src, target=dst, value=val, color="rgba(160,170,185,0.35)"),
        )
    )
    fig.update_layout(
        title=dict(text=("Gating hierarchy: acquired events → live B cells → memory subsets → "
                         "antigen-specific cells. The antigen-specific readout is "
                         "<b>probe − matched SA-only control</b> within each parent subset."),
                   font=dict(size=13)),
        font=dict(size=12), height=300, margin=dict(l=10, r=10, t=60, b=10),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    )
    div = pio.to_html(fig, full_html=False, include_plotlyjs=False)
    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="{asset_rel}"></script>
<style>html,body{{margin:0;width:100%;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;}}
.plotly-graph-div{{width:100% !important;}}</style></head>
<body>{div}</body></html>"""
    path.write_text(html, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def build_dashboard(config: dict[str, Any], results: dict[str, Any] | None = None) -> str:
    if results is None:
        results = run_pipeline(config, regenerate=False, write=True)

    shim = _shim_config(config)
    frame = _stage4_frame(results)
    thresholds = _threshold_grid(config, results)
    classification_results = _classification_results(results)
    fold_change_pairs = _fold_change_pairs(config, results)
    fold_change_summary = _fold_change_summary(config, results)
    stage5_summary = _stage5_summary(results)
    background_thresholds = _background_thresholds(results)

    viability_summary = sd.build_viability_threshold_summary(frame, shim)
    viability_by_visit = sd.build_viability_threshold_by_visit(frame, shim)
    retention = sd.build_retention_by_visit(frame, thresholds, shim)
    background_summary = sd.build_background_sensitivity_summary(stage5_summary)
    ag_specific_frequency_endpoint = sd.build_ag_specific_frequency_endpoint(classification_results, shim)
    fold_change_endpoint = sd.build_fold_change_endpoint_summary(fold_change_summary, shim)

    out_path = config["_paths"]["dashboard_html"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # the schematic sits next to the dashboard HTML and is referenced by a relative iframe
    _write_schematic(out_path.parent / sd.SCHEMATIC_FILE)

    sd.write_dashboard_html(
        out_path,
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
        shim,
    )
    return str(out_path)


if __name__ == "__main__":
    conf = cfg.load_config()
    path = build_dashboard(conf)
    print(f"Dashboard written to {path}")
