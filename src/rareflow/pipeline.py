"""End-to-end pipeline orchestration.

Runs every stage in order and (optionally) writes each table to ``outputs/``:

    generate -> normalize -> qc -> classify -> fold change -> sensitivity

Both the dashboard and the command-line scripts call :func:`run_pipeline`, so the
analysis is defined in exactly one place.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from . import classify, config as cfg, fold_change, generate, normalize, qc, sensitivity


def run_pipeline(config: dict[str, Any], regenerate: bool = False, write: bool = True) -> dict[str, Any]:
    """Run the whole analysis and return every table in a dict.

    ``regenerate`` forces a fresh synthetic dataset; otherwise an existing
    ``data/raw_flow_data.csv`` is reused if present.
    """
    raw_path = config["_paths"]["raw_data"]
    if regenerate or not raw_path.exists():
        generate.write_raw_data(config)
    raw = pd.read_csv(raw_path)

    analysis_ready = normalize.normalize(config, raw)
    flagged = qc.apply_qc(config, analysis_ready)
    frame = qc.analysis_frame(config, flagged)
    backgrounds = classify.estimate_background_thresholds(config, frame)
    classified = classify.classify(config, frame, backgrounds)
    classification_summary = classify.classification_summary(classified)
    fold = fold_change.run(config, classified)
    sens = sensitivity.run(config, classified)

    results: dict[str, Any] = {
        "raw": raw,
        "analysis_ready": analysis_ready,
        "qc_flagged": flagged,
        "analysis_frame": frame,
        "background_thresholds": backgrounds,
        "threshold_grid": classify.threshold_grid(config),
        "classified": classified,
        "classification_summary": classification_summary,
        "fold_change_table": fold["fold_change_table"],
        "fold_change_summary": fold["fold_change_summary"],
        **sens,
    }

    if write:
        out_dir = cfg.outputs_dir(config)
        tables = {
            "analysis_ready_results": analysis_ready,
            "qc_flagged_results": flagged,
            "background_thresholds": backgrounds,
            "classification_results": classified,
            "classification_summary": classification_summary,
            "fold_change_table": fold["fold_change_table"],
            "fold_change_summary": fold["fold_change_summary"],
            "parameter_retention": sens["parameter_retention"],
            "viability_gate_sweep": sens["viability_gate_sweep"],
            "retention_by_visit": sens["retention_by_visit"],
            "frequency_specification_curve": sens["frequency_specification_curve"],
            "frequency_tornado": sens["frequency_tornado"],
            "frequency_variance_share": sens["frequency_variance_share"],
            "fold_specification_curve": sens["fold_specification_curve"],
            "fold_tornado": sens["fold_tornado"],
            "fold_variance_share": sens["fold_variance_share"],
        }
        for name, table in tables.items():
            table.to_csv(out_dir / f"{name}.csv", index=False)

    return results


if __name__ == "__main__":
    conf = cfg.load_config()
    run_pipeline(conf, regenerate=True)
    print(f"Pipeline complete. Tables written to {cfg.outputs_dir(conf)}")
