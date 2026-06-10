"""Synthetic data generator.

Produces a tube-level CSV that mimics the structure of an antigen-specific
memory B-cell flow-cytometry experiment WITHOUT using any real data. The
biological model is deliberately simple but captures the features that make the
downstream sensitivity analysis interesting:

* Antigen-specific memory B cells are *rare* (~0.1% of the parent subset), so
  small count thresholds materially change the answer.
* Each sample×visit is measured in two tubes: a ``probe`` tube (specific signal
  + streptavidin background) and an ``SA control`` tube (background only). The
  antigen-specific value is ``probe − matched SA control``.
* Three antigens (A/B/C) are specific to Treatment 1, so the vaccination
  *schedule* controls when the response peaks (groups 1–2 peak at V2, the
  Treatment-2-first group peaks at V3).
* Panel 2 is brighter for antigens B & C (a fluorochrome batch effect).
* Realistic QC problems are injected: missing controls, parent-count
  mismatches, low viability, free-text exclusion notes, and Leukopak reference
  runs.

Everything is driven by the ``generator`` and ``study`` blocks of ``config.yaml``
and is reproducible from a single seed.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd

from . import config as cfg


def _lognormal(rng: np.random.Generator, geomean: float, log_sd: float, size=None) -> np.ndarray | float:
    """Draw from a lognormal parameterised by its geometric mean."""
    return np.exp(rng.normal(np.log(geomean), log_sd, size=size))


def _peak_multipliers(treatment1_visit: str, peak_boost: float, gen: dict[str, Any]) -> dict[str, float]:
    """Treatment-1 response multiplier per visit, given when Treatment 1 was administered.

    The response is ~0 (multiplier 1 = baseline) until Treatment 1 is given, peaks
    ~28 days later, then wanes. This is what makes the peak visit schedule-aware.
    """
    v3_keep = gen["v3_retained_fraction"]
    v4_keep = gen["v4_retained_fraction"]
    rise = peak_boost - 1.0
    if treatment1_visit == "V1":
        # Treatment 1 at baseline: peak at V2, maintenance V3, waning V4.
        return {"V1": 1.0, "V2": peak_boost, "V3": 1.0 + rise * v3_keep, "V4": 1.0 + rise * v4_keep}
    # Treatment 1 at V2 (Treatment-2-first): V1 and V2 are both pre-Treatment-1 baseline,
    # peak at V3, waning at V4.
    return {"V1": 1.0, "V2": 1.0, "V3": peak_boost, "V4": 1.0 + rise * v4_keep}


def generate_raw_data(config: dict[str, Any]) -> pd.DataFrame:
    """Build the tube-level synthetic dataset as a tidy DataFrame."""
    gen = config["generator"]
    study = config["study"]
    cols = config["columns"]
    rng = np.random.default_rng(gen["seed"])

    antigen_codes = study["antigen_codes"]
    panel_antigens = set(study["panel_affected_antigens"])
    subsets = study["subsets"]
    visits = study["visits"]
    schedules = {s["group"]: s for s in study["schedules"]}
    subset_freq_factor = {"igd": 1.0, "cd27": 1.3}  # antigen-specific cells enriched in classical memory

    base_date = dt.date(2024, 1, 8)
    rows: list[dict[str, Any]] = []

    # ---- assign donors to schedule groups (round-robin keeps groups balanced) ----
    n_donors = gen["n_donors"]
    donor_records = []
    for i in range(n_donors):
        group = (i % 3) + 1
        donor_id = f"D{i + 1:03d}"
        donor_records.append((donor_id, group))

    # Per donor×antigen latent biology: baseline frequency, responder flag, peak boost.
    def donor_biology(donor_idx: int) -> dict[str, dict[str, float]]:
        bio: dict[str, dict[str, float]] = {}
        for code in antigen_codes:
            baseline = float(_lognormal(rng, gen["baseline_freq_geomean"], gen["baseline_freq_log_sd"]))
            is_responder = rng.random() < gen["responder_fraction"]
            if is_responder:
                boost = float(_lognormal(rng, gen["peak_boost_geomean"], gen["peak_boost_log_sd"]))
            else:
                boost = float(_lognormal(rng, 1.0, 0.1))  # essentially flat
            bio[code] = {"baseline": baseline, "boost": max(boost, 1.0)}
        return bio

    experiment_counter = 0

    def next_experiment() -> tuple[str, int]:
        """Group a few sample×visits into an experiment; panel alternates by experiment."""
        nonlocal experiment_counter
        experiment_counter += 1
        exp_id = f"EXP{experiment_counter:03d}"
        panel = 1 if experiment_counter % 2 == 1 else 2
        return exp_id, panel

    # ---- main donors ----
    for donor_idx, (donor_id, group) in enumerate(donor_records):
        schedule = schedules[group]
        bio = donor_biology(donor_idx)
        for code in antigen_codes:
            mults = _peak_multipliers(schedule["treatment1_visit"], bio[code]["boost"], gen)
            bio[code]["mults"] = mults

        for visit_def in visits:
            visit = visit_def["code"]
            exp_id, panel = next_experiment()
            acq_date = base_date + dt.timedelta(days=visit_def["day"] + experiment_counter)

            # Sample-level QC draws (shared by both tubes of this sample×visit).
            if rng.random() < gen["viability_low_tail_fraction"]:
                viability = float(rng.normal(60, 8))
            else:
                viability = float(rng.normal(gen["viability_mean"], gen["viability_sd"]))
            viability = float(np.clip(viability, 30, 99.5))
            viable_cells = float(_lognormal(rng, gen["viable_cell_geomean"], gen["viable_cell_log_sd"]))

            # Decide injected QC issues for this sample×visit.
            missing_sa = rng.random() < gen["missing_sa_fraction"]
            parent_mismatch = (not missing_sa) and rng.random() < gen["parent_2x_mismatch_fraction"]
            note = ""
            if rng.random() < gen["exclusion_note_fraction"]:
                note = rng.choice(
                    [
                        "Antigen A tail: exclude",
                        "Antigen B tail: exclude",
                        "Antigen C tail: exclude",
                        "acquisition problem: exclude all",
                    ]
                )
            if missing_sa:
                note = "no SA control: exclude all"

            rows.extend(
                _sample_visit_rows(
                    rng=rng,
                    config=config,
                    donor_id=donor_id,
                    group=group,
                    schedule_label=schedule["label"],
                    visit=visit,
                    exp_id=exp_id,
                    panel=panel,
                    acq_date=acq_date,
                    viability=viability,
                    viable_cells=viable_cells,
                    bio=bio,
                    subset_freq_factor=subset_freq_factor,
                    panel_antigens=panel_antigens,
                    subsets=subsets,
                    antigen_codes=antigen_codes,
                    missing_sa=missing_sa,
                    parent_mismatch=parent_mismatch,
                    note=note,
                    is_reference=False,
                )
            )

    # ---- Leukopak reference runs (same control PBMC in several experiments) ----
    ref_label = study["reference_donor_label"]
    ref_bio = {code: {"baseline": gen["baseline_freq_geomean"], "boost": 1.0,
                      "mults": {v["code"]: 1.0 for v in visits}} for code in antigen_codes}
    for r in range(gen["n_reference_runs"]):
        exp_id, panel = next_experiment()
        acq_date = base_date + dt.timedelta(days=30 * r)
        viability = float(np.clip(rng.normal(90, 3), 30, 99.5))
        viable_cells = float(_lognormal(rng, gen["viable_cell_geomean"], 0.15))
        rows.extend(
            _sample_visit_rows(
                rng=rng,
                config=config,
                donor_id=ref_label,
                group=0,
                schedule_label="control",
                visit="control",
                exp_id=exp_id,
                panel=panel,
                acq_date=acq_date,
                viability=viability,
                viable_cells=viable_cells,
                bio=ref_bio,
                subset_freq_factor=subset_freq_factor,
                panel_antigens=panel_antigens,
                subsets=subsets,
                antigen_codes=antigen_codes,
                missing_sa=False,
                parent_mismatch=False,
                note="",
                is_reference=True,
                sample_id_override=f"{ref_label}-{exp_id}",
            )
        )

    frame = pd.DataFrame(rows)
    return frame


def _sample_visit_rows(
    *,
    rng: np.random.Generator,
    config: dict[str, Any],
    donor_id: str,
    group: int,
    schedule_label: str,
    visit: str,
    exp_id: str,
    panel: int,
    acq_date: dt.date,
    viability: float,
    viable_cells: float,
    bio: dict[str, dict[str, Any]],
    subset_freq_factor: dict[str, float],
    panel_antigens: set[str],
    subsets: list[dict[str, Any]],
    antigen_codes: list[str],
    missing_sa: bool,
    parent_mismatch: bool,
    note: str,
    is_reference: bool,
    sample_id_override: str | None = None,
) -> list[dict[str, Any]]:
    """Emit the (SA control, probe) tube rows for one sample×visit.

    The SA-control row is written first so that the probe's matched control is the
    immediately preceding row (the adjacent-previous-control convention).
    """
    gen = config["generator"]
    cols = config["columns"]
    # Reference (Leukopak) runs reuse one donor/visit across several experiments, so they need
    # an explicit unique sample_id (per experiment) to keep each run a distinct pairing group.
    sample_id = sample_id_override or f"{donor_id}-{visit}"

    # Upstream gating sizes (shared latent sample, redrawn per tube with mild noise).
    igd_parent_base = float(_lognormal(rng, gen["igd_parent_geomean"], gen["igd_parent_log_sd"]))
    cd27_parent_base = igd_parent_base * gen["cd27_fraction_of_igd"] * float(rng.uniform(0.8, 1.2))
    b_cell_base = igd_parent_base / float(rng.uniform(0.45, 0.70))
    lymph_base = b_cell_base / float(rng.uniform(0.06, 0.14))

    tube_order = [] if missing_sa else [cols["tube_values"]["sa_control"]]
    tube_order.append(cols["tube_values"]["probe"])

    out: list[dict[str, Any]] = []
    for tube in tube_order:
        is_probe = tube == cols["tube_values"]["probe"]
        # Parent counts per tube. A ">=2x" mismatch is injected on the SA tube.
        parent_noise = float(rng.uniform(0.9, 1.1))
        if (not is_probe) and parent_mismatch:
            parent_noise *= rng.choice([0.35, 3.0])  # forces a >=2x discrepancy vs the probe
        igd_parent = max(int(round(igd_parent_base * parent_noise)), 1)
        cd27_parent = max(int(round(cd27_parent_base * parent_noise)), 1)
        b_cell = max(int(round(b_cell_base * parent_noise)), igd_parent)
        lymph = max(int(round(lymph_base * parent_noise)), b_cell)

        row: dict[str, Any] = {
            cols["metadata"]["experiment_id"]: exp_id,
            cols["metadata"]["acquisition_date"]: acq_date.isoformat(),
            cols["metadata"]["panel"]: panel,
            cols["metadata"]["donor_id"]: donor_id,
            cols["metadata"]["sample_id"]: sample_id,
            cols["metadata"]["schedule"]: schedule_label,
            cols["metadata"]["schedule_group"]: group,
            cols["metadata"]["visit"]: visit,
            cols["metadata"]["tube_type"]: tube,
            cols["qc"]["viability_pct"]: round(viability, 1),
            cols["qc"]["viable_cell_count"]: int(round(viable_cells)),
            cols["qc"]["lymphocyte_count"]: lymph,
            cols["qc"]["b_cell_count"]: b_cell,
            cols["qc"]["b_cell_pct"]: round(b_cell / lymph * 100, 3),
            cols["qc"]["exclusion_note"]: note if is_probe else "",
            cols["qc"]["data_available"]: "no SA control" if missing_sa and is_probe else "yes",
        }

        for subset in subsets:
            prefix = subset["column_prefix"]
            parent_count = igd_parent if prefix == "igd" else cd27_parent
            parent_of = lymph if prefix == "igd" else igd_parent
            row[cols["subset_templates"]["parent_count"].format(prefix=prefix)] = parent_count
            row[cols["subset_templates"]["parent_pct"].format(prefix=prefix)] = round(
                parent_count / parent_of * 100, 3
            )
            for code in antigen_codes:
                # True antigen-specific frequency (proportion) for this visit.
                # Reference/control rows have no scheduled visit -> baseline multiplier.
                mult = bio[code]["mults"].get(visit, 1.0)
                true_freq = bio[code]["baseline"] * mult * subset_freq_factor.get(prefix, 1.0)
                # Streptavidin background frequency, brighter on panel 2 for B/C.
                bg = float(_lognormal(rng, gen["background_freq_geomean"], gen["background_freq_log_sd"]))
                if code in panel_antigens and panel == 2:
                    bg *= gen["panel2_brightness_factor"]
                    true_freq *= 1.0  # specific signal unaffected; only background brightens
                if is_probe:
                    expected = (true_freq + bg) * parent_count
                else:
                    expected = bg * parent_count
                count = int(rng.poisson(max(expected, 0.0)))
                pct = count / parent_count * 100.0
                row[cols["subset_templates"]["antigen_count"].format(prefix=prefix, code=code)] = count
                row[cols["subset_templates"]["antigen_pct"].format(prefix=prefix, code=code)] = round(pct, 4)
        out.append(row)
    return out


def write_raw_data(config: dict[str, Any]) -> pd.DataFrame:
    """Generate and write the raw tube-level CSV to the configured path."""
    frame = generate_raw_data(config)
    path = config["_paths"]["raw_data"]
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


if __name__ == "__main__":
    conf = cfg.load_config()
    df = write_raw_data(conf)
    print(f"Wrote {len(df)} tube rows to {conf['_paths']['raw_data']}")
