"""Normalize the tube-level raw data into a tidy long analysis table.

Input  : ``data/raw_flow_data.csv`` — one row per *tube* (probe or SA control).
Output : one row per (sample, visit, subset, antigen) "result", with the
         antigen-specific value computed by matched-control subtraction.

Two quantities are derived per result (matching the real-study two-step design):

* ``ag_specific_count`` (N)      = probe count − matched SA-control count
* ``ag_specific_frequency`` (%)  = probe % − matched SA-control %  (stored as a proportion)

Negative subtracted values are *kept* (a negative means the specific signal sat
below background — a Not-Detected candidate). The raw probe frequency is retained
separately because positivity is judged on the raw probe value, while
quantification uses the background-subtracted value.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import config as cfg


def _to_proportion(percent: float) -> float:
    return percent / 100.0 if pd.notna(percent) else np.nan


def normalize(config: dict[str, Any], raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the long analysis-ready results table."""
    cols = config["columns"]
    meta = cols["metadata"]
    qc = cols["qc"]
    tmpl = cols["subset_templates"]
    probe_value = cols["tube_values"]["probe"]
    sa_value = cols["tube_values"]["sa_control"]
    mismatch_ratio = config["qc"]["parent_count_mismatch_ratio"]
    ref_regex = config["qc"]["analysis_exclusions"]["reference_donor_regex"]

    if raw is None:
        raw = pd.read_csv(config["_paths"]["raw_data"])

    records: list[dict[str, Any]] = []
    # Each (sample_id, visit) group holds at most one probe and one SA-control tube.
    group_cols = [meta["sample_id"], meta["visit"]]
    for (sample_id, visit), group in raw.groupby(group_cols, dropna=False):
        probe_rows = group[group[meta["tube_type"]] == probe_value]
        sa_rows = group[group[meta["tube_type"]] == sa_value]
        if probe_rows.empty:
            continue  # nothing to quantify without a probe tube
        probe = probe_rows.iloc[0]
        sa = sa_rows.iloc[0] if not sa_rows.empty else None
        missing_sa = sa is None

        for subset in config["study"]["subsets"]:
            prefix = subset["column_prefix"]
            parent_col = tmpl["parent_count"].format(prefix=prefix)
            probe_parent = float(probe[parent_col])
            if missing_sa:
                sa_parent = np.nan
                parent_ratio = np.nan
                parent_mismatch = False
            else:
                sa_parent = float(sa[parent_col])
                hi, lo = max(probe_parent, sa_parent), min(probe_parent, sa_parent)
                parent_ratio = hi / lo if lo > 0 else np.inf
                parent_mismatch = parent_ratio >= mismatch_ratio

            for code in config["study"]["antigen_codes"]:
                count_col = tmpl["antigen_count"].format(prefix=prefix, code=code)
                pct_col = tmpl["antigen_pct"].format(prefix=prefix, code=code)
                probe_count = float(probe[count_col])
                probe_pct = float(probe[pct_col])
                if missing_sa:
                    sa_count = np.nan
                    sa_pct = np.nan
                    ag_count = np.nan
                    ag_freq = np.nan
                else:
                    sa_count = float(sa[count_col])
                    sa_pct = float(sa[pct_col])
                    ag_count = probe_count - sa_count                 # N (negatives kept)
                    ag_freq = _to_proportion(probe_pct - sa_pct)      # RESULT %

                records.append(
                    {
                        "result_id": f"{sample_id}|{subset['code']}|{code}",
                        "donor_id": probe[meta["donor_id"]],
                        "sample_id": sample_id,
                        "schedule": probe[meta["schedule"]],
                        "schedule_group": probe[meta["schedule_group"]],
                        "visit": visit,
                        "panel_id": int(probe[meta["panel"]]),
                        "experiment_id": probe[meta["experiment_id"]],
                        "antigen": code,
                        "subset": subset["code"],
                        "parent_count": probe_parent,
                        "raw_probe_count": probe_count,
                        "raw_probe_frequency": _to_proportion(probe_pct),
                        "matched_background_count": sa_count,
                        "matched_background_frequency": _to_proportion(sa_pct),
                        "ag_specific_count": ag_count,
                        "ag_specific_frequency": ag_freq,
                        "viability": float(probe[qc["viability_pct"]]),
                        "viable_cell_count": float(probe[qc["viable_cell_count"]]),
                        "lymphocyte_count": float(probe[qc["lymphocyte_count"]]),
                        "b_cell_count": float(probe[qc["b_cell_count"]]),
                        "exclusion_note": str(probe[qc["exclusion_note"]] or ""),
                        "data_available": str(probe[qc["data_available"]] or ""),
                        "missing_sa_control": missing_sa,
                        "sa_probe_parent_ratio": parent_ratio,
                        "parent_count_mismatch": parent_mismatch,
                        "is_reference": bool(
                            pd.Series([str(probe[meta["donor_id"]])])
                            .str.contains(ref_regex, case=False, regex=True)
                            .iloc[0]
                        ),
                    }
                )

    frame = pd.DataFrame.from_records(records)
    return frame


def write_normalized(config: dict[str, Any], raw: pd.DataFrame | None = None) -> pd.DataFrame:
    frame = normalize(config, raw)
    out = cfg.outputs_dir(config) / "analysis_ready_results.csv"
    frame.to_csv(out, index=False)
    return frame


if __name__ == "__main__":
    conf = cfg.load_config()
    df = write_normalized(conf)
    print(f"Normalized {len(df)} results -> {cfg.outputs_dir(conf) / 'analysis_ready_results.csv'}")
