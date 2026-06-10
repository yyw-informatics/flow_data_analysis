"""Pre-threshold quality control.

Assigns every normalized result a ``qc_status`` BEFORE any positivity threshold
is applied. The status decides whether a result can enter the analysis at all:

* ``not_evaluable``      — a hard QC failure (cannot be used for positivity or quantitation)
* ``review_required``    — a soft flag (kept out of the primary branch, available in a sensitivity branch)
* ``qc_pass_or_pending`` — usable

Reasons are recorded in a semicolon-joined ``qc_reasons`` string for transparency.

The viability gate is intentionally NOT applied here when ``viability_inclusion_mode``
is ``swept`` — viability is treated as a sensitivity dimension downstream so the
dashboard can show how the answer moves as the gate changes. In ``hard`` mode the
legacy <70 / 70–75 gating is restored.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd

from . import config as cfg

PASS = "qc_pass_or_pending"
NOT_EVALUABLE = "not_evaluable"
REVIEW = "review_required"

# status precedence: the most severe status wins.
_SEVERITY = {PASS: 0, REVIEW: 1, NOT_EVALUABLE: 2}


def _worst(current: str, candidate: str) -> str:
    return candidate if _SEVERITY[candidate] > _SEVERITY[current] else current


def apply_qc(config: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``frame`` with ``qc_status`` and ``qc_reasons`` columns."""
    qc_cfg = config["qc"]
    frame = frame.copy()

    statuses: list[str] = []
    reasons: list[str] = []

    # donor-level "no V1" exclusions are resolved up front.
    drop_donors = _donors_to_drop(qc_cfg, frame)

    for _, row in frame.iterrows():
        status = PASS
        why: list[str] = []
        note = str(row.get("exclusion_note", "") or "")
        antigen = row.get("antigen")

        # 1. missing matched SA control -> cannot background-subtract.
        if bool(row.get("missing_sa_control", False)):
            status = _worst(status, NOT_EVALUABLE)
            why.append("missing_sa_control")

        # 2. SA vs probe parent count differ >= configured ratio -> subtraction unreliable.
        if bool(row.get("parent_count_mismatch", False)):
            status = _worst(status, NOT_EVALUABLE)
            why.append("sa_vs_probe_parent_count_mismatch")

        # 3. free-text exclusion notes (antigen-scoped, exclude-all, or drop-donor).
        for rule in qc_cfg.get("exclusion_rules", []):
            if not note:
                continue
            if not re.search(rule["pattern"], note, flags=re.IGNORECASE):
                continue
            scope = rule.get("scope", "all")
            if scope == "antigen" and str(rule.get("antigen")) != str(antigen):
                continue  # an antigen-named note only touches that antigen
            if scope == "donor":
                continue  # handled via drop_donors below
            status = _worst(status, rule["status"])
            why.append(f"note:{scope}:{rule['status']}")

        # 4. donor-level drop (e.g. "no V1").
        if row.get("donor_id") in drop_donors:
            status = _worst(status, REVIEW)
            why.append("donor_flagged_no_v1")

        # 5. viability gate (only in hard mode; swept mode defers to the sensitivity sweep).
        if qc_cfg.get("viability_inclusion_mode") == "hard":
            viability = row.get("viability")
            if pd.notna(viability):
                if viability < qc_cfg["viability_not_evaluable_below_percent"]:
                    status = _worst(status, NOT_EVALUABLE)
                    why.append("viability_below_70")
                elif viability < qc_cfg["viability_review_below_percent"]:
                    status = _worst(status, REVIEW)
                    why.append("viability_70_to_75")

        statuses.append(status)
        reasons.append("; ".join(why))

    frame["qc_status"] = statuses
    frame["qc_reasons"] = reasons
    return frame


def _donors_to_drop(qc_cfg: dict[str, Any], frame: pd.DataFrame) -> set[str]:
    drop: set[str] = set()
    for rule in qc_cfg.get("exclusion_rules", []):
        if rule.get("scope") != "donor":
            continue
        mask = frame["exclusion_note"].fillna("").str.contains(rule["pattern"], case=False, regex=True)
        drop.update(frame.loc[mask, "donor_id"].unique().tolist())
    return drop


def analysis_frame(config: dict[str, Any], frame: pd.DataFrame) -> pd.DataFrame:
    """Drop reference/control rows that must not enter the schedule analysis.

    Leukopak reference runs and ``control``-visit rows are removed here (they are
    kept in the normalized output for the panel-offset estimate, but never feed
    the schedule-response or fold-change analyses).
    """
    excl = config["qc"]["analysis_exclusions"]
    out = frame.copy()
    if "is_reference" in out.columns:
        out = out[~out["is_reference"].astype(bool)]
    excluded_visits = set(excl.get("excluded_visits", []))
    if excluded_visits:
        out = out[~out["visit"].isin(excluded_visits)]
    return out.reset_index(drop=True)


if __name__ == "__main__":
    conf = cfg.load_config()
    norm = pd.read_csv(cfg.outputs_dir(conf) / "analysis_ready_results.csv")
    flagged = apply_qc(conf, norm)
    print(flagged["qc_status"].value_counts())
