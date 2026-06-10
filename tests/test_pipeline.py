"""Comprehensive test suite for the rare-event-flow-sensitivity pipeline.

Covers the whole analysis path on 100% synthetic data: the seeded generator, the
matched-control subtraction, pre-threshold QC, background thresholds, the four-way
classification cascade, parameter retention, schedule-aware fold change with the
baseline floor, the variance-share robustness diagnostic, and an end-to-end smoke
test of the pipeline + dashboard.

The tests are deterministic and read the real APIs from ``src/rareflow``. They never
mutate ``src/`` — a product bug, if found, is reported, not patched.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

# Put src/ on the path so ``import rareflow`` resolves the package under test.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from rareflow import classify, config as cfg, fold_change, generate, normalize, qc, sensitivity  # noqa: E402
from rareflow import dashboard, pipeline  # noqa: E402


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def config():
    return cfg.load_config()


@pytest.fixture(scope="module")
def raw(config):
    """The seeded synthetic tube-level dataset (generated once per module)."""
    return generate.generate_raw_data(config)


@pytest.fixture(scope="module")
def pipeline_results(config):
    """Full pipeline run in-memory (no file writes), shared across tests."""
    return pipeline.run_pipeline(config, regenerate=True, write=False)


@pytest.fixture(scope="module")
def classified(pipeline_results):
    return pipeline_results["classified"]


# --------------------------------------------------------------------------- #
# Helpers for building tiny, controlled frames
# --------------------------------------------------------------------------- #
def _tube_row(config, *, tube_type, sample_id, visit, donor_id="D001", panel=1,
              schedule="Simultaneous", group=1, note="", data_available="yes",
              igd_parent=10000, cd27_parent=4500,
              igd_A_count=50, igd_A_pct=0.5, igd_B_count=50, igd_B_pct=0.5,
              igd_C_count=50, igd_C_pct=0.5,
              cd27_A_count=25, cd27_A_pct=0.55, cd27_B_count=25, cd27_B_pct=0.55,
              cd27_C_count=25, cd27_C_pct=0.55):
    """Build one fully-formed tube row matching the generator's column schema."""
    cols = config["columns"]
    meta, qcc = cols["metadata"], cols["qc"]
    row = {
        meta["experiment_id"]: "EXP001",
        meta["acquisition_date"]: "2024-01-08",
        meta["panel"]: panel,
        meta["donor_id"]: donor_id,
        meta["sample_id"]: sample_id,
        meta["schedule"]: schedule,
        meta["schedule_group"]: group,
        meta["visit"]: visit,
        meta["tube_type"]: tube_type,
        qcc["viability_pct"]: 90.0,
        qcc["viable_cell_count"]: 1_800_000,
        qcc["lymphocyte_count"]: 200000,
        qcc["b_cell_count"]: 15000,
        qcc["b_cell_pct"]: 7.5,
        qcc["exclusion_note"]: note,
        qcc["data_available"]: data_available,
        "igd_parent_count": igd_parent,
        "igd_parent_pct": 7.5,
        "igd_antigenA_count": igd_A_count, "igd_antigenA_pct": igd_A_pct,
        "igd_antigenB_count": igd_B_count, "igd_antigenB_pct": igd_B_pct,
        "igd_antigenC_count": igd_C_count, "igd_antigenC_pct": igd_C_pct,
        "cd27_parent_count": cd27_parent,
        "cd27_parent_pct": 3.4,
        "cd27_antigenA_count": cd27_A_count, "cd27_antigenA_pct": cd27_A_pct,
        "cd27_antigenB_count": cd27_B_count, "cd27_antigenB_pct": cd27_B_pct,
        "cd27_antigenC_count": cd27_C_count, "cd27_antigenC_pct": cd27_C_pct,
    }
    return row


def _classified_base_row(**kw):
    """A single normalized+qc'd result row ready for ``classify``."""
    row = dict(
        result_id="r", donor_id="D001", sample_id="S", schedule="Simultaneous",
        schedule_group=1, visit="V2", panel_id=1, experiment_id="E",
        antigen="A", subset="IgD-", parent_count=10000.0, raw_probe_count=50.0,
        raw_probe_frequency=0.005, matched_background_count=5.0,
        matched_background_frequency=0.0005, ag_specific_count=45.0,
        ag_specific_frequency=0.0045, viability=90.0, qc_status=qc.PASS,
    )
    row.update(kw)
    return row


def _explicit_thresholds(config, threshold=0.001, antigen="A", subset="IgD-",
                         panel="_pooled_"):
    """Background-threshold table covering all four methods for one stratum."""
    return pd.DataFrame([
        {"antigen": antigen, "subset": subset, "background_panel": panel,
         "background_method": m, "background_threshold": threshold}
        for m in config["thresholds"]["positivity_methods"]
    ])


# --------------------------------------------------------------------------- #
# 1. Generator reproducibility
# --------------------------------------------------------------------------- #
def test_generator_is_reproducible(config):
    first = generate.generate_raw_data(config)
    second = generate.generate_raw_data(config)
    assert first.equals(second)


# --------------------------------------------------------------------------- #
# 2. Generator shape / columns
# --------------------------------------------------------------------------- #
def test_generator_shape_and_columns(config, raw):
    cols = config["columns"]
    meta = cols["metadata"]
    # core metadata columns present
    for key in ("experiment_id", "panel", "donor_id", "sample_id", "schedule",
                "visit", "tube_type"):
        assert meta[key] in raw.columns

    # per-subset parent + per-antigen count/pct columns present
    for subset in config["study"]["subsets"]:
        prefix = subset["column_prefix"]
        assert cols["subset_templates"]["parent_count"].format(prefix=prefix) in raw.columns
        for code in config["study"]["antigen_codes"]:
            assert cols["subset_templates"]["antigen_count"].format(prefix=prefix, code=code) in raw.columns
            assert cols["subset_templates"]["antigen_pct"].format(prefix=prefix, code=code) in raw.columns

    # both tube types present
    tube_types = set(raw[meta["tube_type"]].unique())
    assert cols["tube_values"]["probe"] in tube_types
    assert cols["tube_values"]["sa_control"] in tube_types

    # all three schedule labels present (plus the control label for references)
    schedules = set(raw[meta["schedule"]].unique())
    for s in config["study"]["schedules"]:
        assert s["label"] in schedules

    # 42 donors + Leukopak references
    assert config["study"]["reference_donor_label"] in set(raw[meta["donor_id"]].unique())
    main_donors = {d for d in raw[meta["donor_id"]].unique()
                   if d != config["study"]["reference_donor_label"]}
    assert len(main_donors) == config["generator"]["n_donors"]


# --------------------------------------------------------------------------- #
# 3. Normalization — matched-control subtraction
# --------------------------------------------------------------------------- #
def test_normalize_subtraction_and_negatives_kept(config):
    # probe minus SA control, with probe < SA so the result is negative.
    sa = _tube_row(config, tube_type="SA control", sample_id="D001-V2", visit="V2",
                   igd_A_count=10, igd_A_pct=0.10)
    probe = _tube_row(config, tube_type="probe", sample_id="D001-V2", visit="V2",
                      igd_A_count=6, igd_A_pct=0.06)
    raw = pd.DataFrame([sa, probe])
    out = normalize.normalize(config, raw)
    a_igd = out[(out["antigen"] == "A") & (out["subset"] == "IgD-")].iloc[0]

    assert a_igd["ag_specific_count"] == 6 - 10            # == -4, negative KEPT
    assert a_igd["ag_specific_count"] < 0
    assert a_igd["ag_specific_frequency"] == pytest.approx((0.06 - 0.10) / 100)
    # raw probe frequency retained as a proportion for the positivity step
    assert a_igd["raw_probe_frequency"] == pytest.approx(0.06 / 100)
    assert a_igd["matched_background_frequency"] == pytest.approx(0.10 / 100)
    assert bool(a_igd["missing_sa_control"]) is False
    assert bool(a_igd["parent_count_mismatch"]) is False


def test_normalize_missing_sa_control(config):
    # only a probe tube -> SA missing -> NaN ag-specific values + missing flag.
    probe = _tube_row(config, tube_type="probe", sample_id="D001-V2", visit="V2",
                      data_available="no SA control")
    out = normalize.normalize(config, pd.DataFrame([probe]))
    a_igd = out[(out["antigen"] == "A") & (out["subset"] == "IgD-")].iloc[0]
    assert bool(a_igd["missing_sa_control"]) is True
    assert pd.isna(a_igd["ag_specific_count"])
    assert pd.isna(a_igd["ag_specific_frequency"])


def test_normalize_parent_count_mismatch(config):
    # SA parent vastly different from probe parent (>=2x) -> mismatch flips True.
    sa = _tube_row(config, tube_type="SA control", sample_id="D001-V2", visit="V2",
                   igd_parent=2000)               # 5x smaller than probe's 10000
    probe = _tube_row(config, tube_type="probe", sample_id="D001-V2", visit="V2",
                      igd_parent=10000)
    out = normalize.normalize(config, pd.DataFrame([sa, probe]))
    a_igd = out[(out["antigen"] == "A") & (out["subset"] == "IgD-")].iloc[0]
    assert bool(a_igd["parent_count_mismatch"]) is True
    assert a_igd["sa_probe_parent_ratio"] >= config["qc"]["parent_count_mismatch_ratio"]

    # matched parents -> no mismatch.
    sa_ok = _tube_row(config, tube_type="SA control", sample_id="D002-V2", visit="V2",
                      donor_id="D002", igd_parent=9800)
    probe_ok = _tube_row(config, tube_type="probe", sample_id="D002-V2", visit="V2",
                         donor_id="D002", igd_parent=10000)
    out_ok = normalize.normalize(config, pd.DataFrame([sa_ok, probe_ok]))
    a_ok = out_ok[(out_ok["antigen"] == "A") & (out_ok["subset"] == "IgD-")].iloc[0]
    assert bool(a_ok["parent_count_mismatch"]) is False


# --------------------------------------------------------------------------- #
# 4. QC
# --------------------------------------------------------------------------- #
def test_qc_missing_sa_is_not_evaluable(config):
    frame = pd.DataFrame([
        _classified_base_row(result_id="m", missing_sa_control=True,
                             exclusion_note="no SA control: exclude all"),
    ])
    flagged = qc.apply_qc(config, frame)
    assert flagged.iloc[0]["qc_status"] == qc.NOT_EVALUABLE


def test_qc_antigen_scoped_note_touches_only_that_antigen(config):
    note = "Antigen B tail: exclude"
    rows = [
        _classified_base_row(result_id="A", antigen="A", exclusion_note=note),
        _classified_base_row(result_id="B", antigen="B", exclusion_note=note),
        _classified_base_row(result_id="C", antigen="C", exclusion_note=note),
    ]
    flagged = qc.apply_qc(config, pd.DataFrame(rows))
    status = dict(zip(flagged["antigen"], flagged["qc_status"]))
    # only antigen B is flagged (review_required); A and C pass.
    assert status["B"] == qc.REVIEW
    assert status["A"] == qc.PASS
    assert status["C"] == qc.PASS


def test_analysis_frame_drops_reference_and_control_rows(config):
    rows = [
        _classified_base_row(result_id="keep", donor_id="D001", visit="V2", is_reference=False),
        _classified_base_row(result_id="ref", donor_id="Leukopak", visit="control", is_reference=True),
        _classified_base_row(result_id="ctrl", donor_id="D002", visit="control", is_reference=False),
    ]
    frame = pd.DataFrame(rows)
    out = qc.analysis_frame(config, frame)
    kept = set(out["result_id"])
    assert "keep" in kept
    assert "ref" not in kept       # Leukopak reference dropped
    assert "ctrl" not in kept      # control-visit dropped


def test_analysis_frame_drops_real_references(pipeline_results):
    frame = pipeline_results["analysis_frame"]
    assert not frame["is_reference"].any()
    assert "control" not in set(frame["visit"].unique())
    assert "Leukopak" not in set(frame["donor_id"].unique())


# --------------------------------------------------------------------------- #
# 5. Background thresholds — textbook values + panel stratification
# --------------------------------------------------------------------------- #
def test_background_threshold_textbook_values(config):
    # 16 values clears the min-controls floor (15) so no fallback / pooling.
    vals = np.linspace(0.0001, 0.0016, 16)
    rows = [{"antigen": "A", "subset": "IgD-", "panel_id": 1,
             "matched_background_frequency": v, "qc_status": qc.PASS} for v in vals]
    bt = classify.estimate_background_thresholds(config, pd.DataFrame(rows))

    def thresh(method):
        return float(bt[bt["background_method"] == method]["background_threshold"].iloc[0])

    median = np.median(vals)
    mad = np.median(np.abs(vals - median))
    assert thresh("p95") == pytest.approx(np.quantile(vals, 0.95))
    assert thresh("p99") == pytest.approx(np.quantile(vals, 0.99))
    assert thresh("median_3mad") == pytest.approx(median + 3.0 * mad)
    assert thresh("mean_3sd") == pytest.approx(np.mean(vals) + 3.0 * np.std(vals, ddof=1))


def test_background_panel_stratified_for_bc_pooled_for_a(config):
    rows = []
    # Antigen B: 16 controls per panel -> panel-stratified (distinct rows per panel).
    for panel in (1, 2):
        for i in range(16):
            rows.append({"antigen": "B", "subset": "IgD-", "panel_id": panel,
                         "matched_background_frequency": 0.0003 + 0.00001 * i,
                         "qc_status": qc.PASS})
    # Antigen A: same controls but pooled across panels.
    for panel in (1, 2):
        for i in range(16):
            rows.append({"antigen": "A", "subset": "IgD-", "panel_id": panel,
                         "matched_background_frequency": 0.0002 + 0.00001 * i,
                         "qc_status": qc.PASS})
    bt = classify.estimate_background_thresholds(config, pd.DataFrame(rows))

    b_panels = set(bt[bt["antigen"] == "B"]["background_panel"].astype(str).unique())
    a_panels = set(bt[bt["antigen"] == "A"]["background_panel"].astype(str).unique())
    assert b_panels == {"1", "2"}            # B split by panel
    assert a_panels == {"_pooled_"}          # A pooled across panels


# --------------------------------------------------------------------------- #
# 6. Classification cascade
# --------------------------------------------------------------------------- #
def test_classification_four_classes_and_n_only_quantifiability(config):
    rows = [
        _classified_base_row(result_id="ne", qc_status=qc.NOT_EVALUABLE),
        _classified_base_row(result_id="nd", raw_probe_frequency=0.0001),       # below bg
        _classified_base_row(result_id="lloq", ag_specific_count=2.0),          # too few cells
        _classified_base_row(result_id="quant"),                                # quantifiable
        # high N but a tiny parent gate (parent_count << X) -> stays Quantifiable
        # because apply_parent_count_X_gate is false (N-only quantifiability).
        _classified_base_row(result_id="tiny", parent_count=50.0, ag_specific_count=40.0),
    ]
    frame = pd.DataFrame(rows)
    out = classify.classify(config, frame, _explicit_thresholds(config, threshold=0.001))
    p = config["thresholds"]["primary"]
    prim = out[(out["background_method"] == p["positivity_method"])
               & (out["N"] == p["N"]) & (out["f_LLOQ_label"] == p["f_LLOQ_label"])
               & (out["analysis_branch"] == "primary_qc_pass_only")]
    cls = dict(zip(prim["result_id"], prim["classification"]))

    assert cls["ne"] == "Not Evaluable"
    assert cls["nd"] == "Not Detected"
    assert cls["lloq"] == "Detected below LLOQ"
    assert cls["quant"] == "Quantifiable"
    # N-only: parent gate far below X but still Quantifiable.
    tiny = prim[prim["result_id"] == "tiny"].iloc[0]
    assert tiny["parent_count"] < tiny["X"]
    assert cls["tiny"] == "Quantifiable"
    assert config["quantifiability"]["apply_parent_count_X_gate"] is False


# --------------------------------------------------------------------------- #
# 7. Retention monotonicity
# --------------------------------------------------------------------------- #
def test_retention_monotone_in_N(config, classified):
    retention = sensitivity.parameter_retention(config, classified)
    method = config["thresholds"]["primary"]["positivity_method"]
    f_label = config["thresholds"]["primary"]["f_LLOQ_label"]
    gate = sensitivity.viability_gate_label(None)
    for subset in retention["subset"].unique():
        sel = retention[(retention["subset"] == subset)
                        & (retention["background_method"] == method)
                        & (retention["f_LLOQ_label"] == f_label)
                        & (retention["viability_gate"] == gate)]
        n3 = sel[sel["N"] == 3]["n_samples"]
        n5 = sel[sel["N"] == 5]["n_samples"]
        if not n3.empty and not n5.empty:
            assert int(n5.iloc[0]) <= int(n3.iloc[0])


def test_retention_monotone_in_viability_gate(config, classified):
    retention = sensitivity.parameter_retention(config, classified)
    method = config["thresholds"]["primary"]["positivity_method"]
    n = config["thresholds"]["primary"]["N"]
    f_label = config["thresholds"]["primary"]["f_LLOQ_label"]
    for subset in retention["subset"].unique():
        sel = retention[(retention["subset"] == subset)
                        & (retention["background_method"] == method)
                        & (retention["N"] == n)
                        & (retention["f_LLOQ_label"] == f_label)]
        by_gate = sel.set_index("viability_gate")["n_samples"]
        none = by_gate.get("no gate")
        g70 = by_gate.get(">=70%")
        g75 = by_gate.get(">=75%")
        if none is not None and g70 is not None:
            assert int(g70) <= int(none)         # tighter gate never retains more
        if g70 is not None and g75 is not None:
            assert int(g75) <= int(g70)


# --------------------------------------------------------------------------- #
# 8. Fold-change baseline floor
# --------------------------------------------------------------------------- #
def _fold_row(**kw):
    row = dict(
        threshold_set_id="p95_N5_f0.10pct", background_method="p95", N=5,
        f_LLOQ_label="0.10%", donor_id="D001", schedule="Simultaneous",
        antigen="A", subset="IgD-", visit="V2", classification="Quantifiable",
        ag_specific_frequency=0.005, ag_specific_count=50.0,
    )
    row.update(kw)
    return row


def test_fold_change_v1_baseline_floored(config):
    floor_value = float(config["fold_change"]["baseline_floor"]["floor_value"])
    rows = [
        _fold_row(visit="V2", ag_specific_frequency=0.005),                       # quantifiable followup
        _fold_row(visit="V1", ag_specific_frequency=0.00001, ag_specific_count=1.0),  # baseline below trigger
    ]
    table = fold_change.compute_fold_changes(config, pd.DataFrame(rows))
    sel = table[(table["comparison_name"] == "V2_vs_V1") & (table["count_trigger"] == 3)].iloc[0]
    assert bool(sel["baseline_floor_applied"]) is True
    assert sel["baseline_value_used"] == pytest.approx(floor_value)
    assert sel["fold_change_status"] == "floored"
    assert sel["fold_change"] == pytest.approx(0.005 / floor_value)


def test_fold_change_v2_baseline_below_trigger_is_na(config):
    rows = [
        _fold_row(schedule="Treatment 2 first", donor_id="D003", visit="V3",
                  ag_specific_frequency=0.005),
        _fold_row(schedule="Treatment 2 first", donor_id="D003", visit="V2",
                  ag_specific_frequency=0.00001, ag_specific_count=1.0),
    ]
    table = fold_change.compute_fold_changes(config, pd.DataFrame(rows))
    sel = table[(table["comparison_name"] == "V3_vs_V2") & (table["count_trigger"] == 3)].iloc[0]
    assert bool(sel["baseline_floor_applied"]) is False
    assert sel["fold_change_status"] == "na_below_count_threshold"
    assert pd.isna(sel["fold_change"])


def test_fold_summary_observed_excludes_floored(config):
    # one observed pair + one floored pair, same group/antigen/subset.
    rows = [
        _fold_row(donor_id="D001", visit="V2", ag_specific_frequency=0.005),
        _fold_row(donor_id="D001", visit="V1", ag_specific_frequency=0.002,
                  ag_specific_count=20.0),                                   # observed (above trigger)
        _fold_row(donor_id="D004", visit="V2", ag_specific_frequency=0.006),
        _fold_row(donor_id="D004", visit="V1", ag_specific_frequency=0.00001,
                  ag_specific_count=1.0),                                    # floored (below trigger)
    ]
    table = fold_change.compute_fold_changes(config, pd.DataFrame(rows))
    summary = fold_change.fold_change_summary(table)
    sel = summary[(summary["comparison_name"] == "V2_vs_V1")
                  & (summary["count_trigger"] == 3)
                  & (summary["antigen"] == "A")
                  & (summary["subset"] == "IgD-")].iloc[0]
    # both pairs computed, but only the non-floored one counts as observed.
    assert int(sel["n_floored_pairs"]) == 1
    assert int(sel["n_observed_pairs"]) == 1
    assert int(sel["n_computed_pairs"]) == 2


# --------------------------------------------------------------------------- #
# 9. Variance share
# --------------------------------------------------------------------------- #
def test_variance_share_bounds_and_sum(pipeline_results):
    vs = pipeline_results["frequency_variance_share"]
    assert (vs["variance_share"] >= 0).all()
    assert (vs["variance_share"] <= 1).all()
    # the parameter shares + interactions residual sum to ~1.
    assert vs["variance_share"].sum() == pytest.approx(1.0, abs=1e-3)


def test_variance_share_positivity_method_is_top_driver(pipeline_results):
    vs = pipeline_results["frequency_variance_share"]
    # exclude the residual row; the top real parameter is positivity_method.
    params = vs[vs["parameter"] != "interactions (residual)"]
    top = params.sort_values("variance_share", ascending=False).iloc[0]
    assert top["parameter"] == "positivity_method"
    assert top["variance_share"] > 0.5


# --------------------------------------------------------------------------- #
# 10. End-to-end smoke + dashboard
# --------------------------------------------------------------------------- #
def test_pipeline_returns_expected_keys(pipeline_results):
    expected = {
        "raw", "analysis_ready", "qc_flagged", "analysis_frame",
        "background_thresholds", "threshold_grid", "classified",
        "classification_summary", "fold_change_table", "fold_change_summary",
        "parameter_retention", "viability_gate_sweep", "retention_by_visit",
        "frequency_specification_curve", "frequency_tornado",
        "frequency_variance_share", "fold_specification_curve",
        "fold_tornado", "fold_variance_share",
    }
    assert expected.issubset(set(pipeline_results.keys()))
    assert not pipeline_results["classified"].empty
    # the verified primary count: 628 Quantifiable at p95 / N=5 / f=0.10%.
    p = pipeline_results["classified"]
    prim = p[(p["background_method"] == "p95") & (p["N"] == 5)
             & (p["f_LLOQ_label"] == "0.10%")
             & (p["analysis_branch"] == "primary_qc_pass_only")]
    assert int((prim["classification"] == "Quantifiable").sum()) == 628


def test_dashboard_builds_valid_html(config, pipeline_results, tmp_path):
    # redirect the dashboard output into a temp dir so we don't touch outputs/.
    cfg_local = cfg.load_config()
    cfg_local["_paths"]["dashboard_html"] = tmp_path / "dashboard.html"
    out_path = pathlib.Path(dashboard.build_dashboard(cfg_local, results=pipeline_results))
    html = out_path.read_text(encoding="utf-8")
    # The dashboard mirrors the real study layout: an HTML page plus a sibling assets folder
    # (embedded Plotly + one HTML per figure) and the gating schematic.
    assert "<section" in html
    assert "Sensitivity Analysis" in html
    assets = out_path.parent / "sensitivity_dashboard_assets"
    assert (assets / "plotly.min.js").exists()
    assert (out_path.parent / "sankey_bcell_hierarchy_schematic.html").exists()
    # the named sections of the real dashboard are all present
    for heading in ["Viability gate sensitivity", "Background cutoff sensitivity",
                    "Retention by visit", "Fold-change end result (recommended settings)",
                    "Explore your own thresholds"]:
        assert heading in html
    # synthetic relabeling held: no real-study biology terms leak into the page
    assert "influenza" not in html.lower()
    assert "vaccine" not in html.lower()
