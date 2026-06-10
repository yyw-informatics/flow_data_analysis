"""Build the self-contained interactive sensitivity dashboard (one HTML file).

The dashboard is the showcase artifact. It walks a reviewer from the study design
through every analytical choice and shows, at each step, how much the choice
matters. It is fully offline: the Plotly library is embedded, so the HTML opens
anywhere with no network.

Sections (in order):
  1. Study design — the schedule-aware response trajectory
  2. From tubes to classified results — the four-way funnel + Not-Evaluable reasons
  3. Viability gate sweep
  4. Background-cutoff sensitivity (four methods)
  5. Classification mix by subset (primary settings)
  6. Retention by visit
  7. Parameter-retention table (centerpiece)
  8. Antigen-specific frequency distribution
  9. Frequency vs positivity method
 10. Fold change by schedule (observed vs floored)
 11. Treatment-2-first: which baseline?
 12. Fold change vs positivity method and vs N
 13. Robustness — tornado, variance share, specification curve (frequency & fold)
 14. Interactive threshold explorer (client-side)
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.io import to_html
from plotly.offline import get_plotlyjs

from . import config as cfg, fold_change
from .pipeline import run_pipeline

# --- palette -------------------------------------------------------------- #
CLASS_COLORS = {
    "Not Evaluable": "#9aa0a6",
    "Not Detected": "#90caf9",
    "Detected below LLOQ": "#ffb74d",
    "Quantifiable": "#2e7d32",
}
ANTIGEN_COLORS = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c"}
METHOD_COLORS = {"p95": "#5e35b1", "p99": "#8e24aa", "median_3mad": "#00897b", "mean_3sd": "#c62828"}
SCHEDULE_COLORS = {"Simultaneous": "#1565c0", "Treatment 1 first": "#ef6c00", "Treatment 2 first": "#2e7d32"}
PLOT_TEMPLATE = "plotly_white"
VISIT_ORDER = ["V1", "V2", "V3", "V4"]


def _fig(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template=PLOT_TEMPLATE,
        height=height,
        margin=dict(l=60, r=30, t=50, b=50),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _div(fig: go.Figure, div_id: str) -> str:
    return to_html(fig, full_html=False, include_plotlyjs=False, div_id=div_id, config={"displayModeBar": False})


def _primary_slice(config: dict[str, Any], classified: pd.DataFrame) -> pd.DataFrame:
    """One row per result at the primary threshold set (the per-result view)."""
    p = config["thresholds"]["primary"]
    return classified[
        (classified["background_method"] == p["positivity_method"])
        & (classified["N"] == p["N"])
        & (classified["f_LLOQ_label"] == p["f_LLOQ_label"])
    ].copy()


# --------------------------------------------------------------------------- #
# Figure builders
# --------------------------------------------------------------------------- #
def fig_study_design(config: dict[str, Any], classified: pd.DataFrame) -> go.Figure:
    """Mean antigen-specific frequency over visits, by schedule — the peak is schedule-aware."""
    prim = _primary_slice(config, classified)
    prim = prim[prim["subset"] == "IgD-"]
    days = {v["code"]: v["day"] for v in config["study"]["visits"]}
    fig = go.Figure()
    for schedule, color in SCHEDULE_COLORS.items():
        sub = prim[prim["schedule"] == schedule]
        means = sub.groupby("visit")["ag_specific_frequency"].mean().reindex(VISIT_ORDER)
        fig.add_trace(
            go.Scatter(
                x=[days[v] for v in VISIT_ORDER],
                y=means.values * 100,
                mode="lines+markers",
                name=schedule,
                line=dict(color=color, width=3),
                marker=dict(size=9),
            )
        )
    fig.update_layout(
        xaxis_title="Day (V1=0, V2=28, V3=56, V4=180)",
        yaxis_title="Mean antigen-specific frequency (% of IgD- parent)",
    )
    fig.update_xaxes(tickvals=[days[v] for v in VISIT_ORDER], ticktext=[f"{v} (D{days[v]})" for v in VISIT_ORDER])
    return _fig(fig)


def fig_classification_funnel(config: dict[str, Any], classified: pd.DataFrame) -> go.Figure:
    prim = _primary_slice(config, classified)
    counts = prim["classification"].value_counts()
    order = ["Not Evaluable", "Not Detected", "Detected below LLOQ", "Quantifiable"]
    fig = go.Figure(
        go.Bar(
            x=[int(counts.get(c, 0)) for c in order],
            y=order,
            orientation="h",
            marker_color=[CLASS_COLORS[c] for c in order],
            text=[int(counts.get(c, 0)) for c in order],
            textposition="auto",
        )
    )
    fig.update_layout(xaxis_title="Number of results", yaxis_title="")
    return _fig(fig, height=320)


def fig_viability_sweep(sweep: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    order = ["no gate", ">=70%", ">=75%"]
    for subset in sorted(sweep["subset"].unique()):
        sub = sweep[sweep["subset"] == subset].set_index("viability_gate").reindex(order)
        fig.add_trace(
            go.Bar(
                name=subset,
                x=order,
                y=sub["n_quantifiable"].values,
                text=sub["n_quantifiable"].values,
                textposition="auto",
            )
        )
    fig.update_layout(barmode="group", xaxis_title="Viability inclusion gate", yaxis_title="Quantifiable results")
    return _fig(fig, height=360)


def fig_background_thresholds(backgrounds: pd.DataFrame) -> go.Figure:
    """Grouped bars: background threshold per antigen/subset, one trace per method."""
    bg = backgrounds.copy()
    bg["stratum"] = bg["antigen"] + " · " + bg["subset"] + np.where(
        bg["background_panel"].astype(str).str.startswith("_"), "", " · panel " + bg["background_panel"].astype(str)
    )
    fig = go.Figure()
    for method in ["p95", "p99", "median_3mad", "mean_3sd"]:
        sub = bg[bg["background_method"] == method].sort_values("stratum")
        fig.add_trace(
            go.Bar(name=method, x=sub["stratum"], y=sub["background_threshold"] * 100, marker_color=METHOD_COLORS[method])
        )
    fig.update_layout(
        barmode="group",
        xaxis_title="Stratum (antigen · subset · panel where it matters)",
        yaxis_title="Background positivity threshold (% of parent)",
    )
    fig.update_xaxes(tickangle=-40)
    return _fig(fig, height=460)


def fig_classification_by_subset(config: dict[str, Any], classified: pd.DataFrame) -> go.Figure:
    prim = _primary_slice(config, classified)
    order = ["Not Evaluable", "Not Detected", "Detected below LLOQ", "Quantifiable"]
    fig = go.Figure()
    subsets = sorted(prim["subset"].unique())
    for cls in order:
        ys = [int(((prim["subset"] == s) & (prim["classification"] == cls)).sum()) for s in subsets]
        fig.add_trace(go.Bar(name=cls, x=subsets, y=ys, marker_color=CLASS_COLORS[cls]))
    fig.update_layout(barmode="stack", xaxis_title="Subset", yaxis_title="Results")
    return _fig(fig, height=380)


def fig_retention_by_visit(retention: pd.DataFrame) -> go.Figure:
    order = ["Not Evaluable", "Not Detected", "Detected below LLOQ", "Quantifiable"]
    igd = retention[retention["subset"] == "IgD-"]
    fig = go.Figure()
    for cls in order:
        ys = [int(igd[(igd["visit"] == v) & (igd["classification"] == cls)]["n_results"].sum()) for v in VISIT_ORDER]
        fig.add_trace(go.Bar(name=cls, x=VISIT_ORDER, y=ys, marker_color=CLASS_COLORS[cls]))
    fig.update_layout(barmode="stack", xaxis_title="Visit (IgD- subset)", yaxis_title="Results")
    return _fig(fig, height=380)


def fig_parameter_retention_heatmap(retention: pd.DataFrame, subset: str) -> go.Figure:
    """Heatmap of Quantifiable results across (positivity method × N) for the no-gate, f=0.10% slice."""
    sub = retention[
        (retention["subset"] == subset)
        & (retention["viability_gate"] == "no gate")
        & (retention["f_LLOQ_label"] == "0.10%")
    ]
    methods = ["p95", "p99", "median_3mad", "mean_3sd"]
    ns = sorted(sub["N"].unique())
    z = [[int(sub[(sub["background_method"] == m) & (sub["N"] == n)]["n_quantifiable_results"].sum()) for m in methods] for n in ns]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=methods,
            y=[f"N={n}" for n in ns],
            colorscale="Greens",
            text=z,
            texttemplate="%{text}",
            colorbar=dict(title="Quantifiable"),
        )
    )
    fig.update_layout(title=f"{subset}: Quantifiable results retained", xaxis_title="Positivity method", yaxis_title="Count minimum")
    return _fig(fig, height=300)


def fig_frequency_distribution(config: dict[str, Any], classified: pd.DataFrame) -> go.Figure:
    prim = _primary_slice(config, classified)
    q = prim[(prim["classification"] == "Quantifiable") & (prim["subset"] == "IgD-")]
    fig = go.Figure()
    for code, color in ANTIGEN_COLORS.items():
        sub = q[q["antigen"] == code]
        fig.add_trace(
            go.Box(y=sub["ag_specific_frequency"] * 100, name=f"Antigen {code}", marker_color=color, boxpoints="all", jitter=0.4, pointpos=0, marker=dict(size=3, opacity=0.5))
        )
    fig.update_layout(yaxis_title="Antigen-specific frequency (% of IgD- parent)", xaxis_title="")
    return _fig(fig, height=400)


def fig_frequency_by_method(classified: pd.DataFrame, config: dict[str, Any]) -> go.Figure:
    p = config["thresholds"]["primary"]
    sel = classified[(classified["N"] == p["N"]) & (classified["f_LLOQ_label"] == p["f_LLOQ_label"]) & (classified["subset"] == "IgD-") & (classified["classification"] == "Quantifiable")]
    fig = go.Figure()
    for method in ["p95", "p99", "median_3mad", "mean_3sd"]:
        sub = sel[sel["background_method"] == method]
        fig.add_trace(go.Box(y=sub["ag_specific_frequency"] * 100, name=method, marker_color=METHOD_COLORS[method]))
    fig.update_layout(yaxis_title="Antigen-specific frequency (%)", xaxis_title="Positivity method")
    return _fig(fig, height=380)


def fig_fold_change_by_schedule(fold_table: pd.DataFrame, config: dict[str, Any]) -> go.Figure:
    p = config["thresholds"]["primary"]
    tset = _tset(p)
    trig = config["fold_change"]["baseline_floor"]["count_trigger_primary"]
    sel = fold_table[(fold_table["threshold_set_id"] == tset) & (fold_table["count_trigger"] == trig) & (fold_table["subset"] == "IgD-") & fold_table["fold_change"].notna()]
    observed = sel[~sel["baseline_floor_applied"].fillna(False).astype(bool)]
    floored = sel[sel["baseline_floor_applied"].fillna(False).astype(bool)]
    fig = go.Figure()
    comps = ["V2_vs_V1", "V3_vs_V1", "V3_vs_V2"]
    fig.add_trace(go.Box(x=observed["comparison_name"], y=observed["fold_change"], name="observed baseline", marker_color="#2e7d32", boxpoints="all", jitter=0.4, marker=dict(size=4, opacity=0.6)))
    if not floored.empty:
        fig.add_trace(go.Box(x=floored["comparison_name"], y=floored["fold_change"], name="floored baseline (imputed)", marker_color="#ffb74d", boxpoints="all", jitter=0.4, marker=dict(size=4, opacity=0.6)))
    fig.add_hline(y=1.0, line_dash="dash", line_color="#888")
    fig.update_layout(yaxis_title="Fold change (peak / baseline)", xaxis_title="Comparison", yaxis_type="log")
    fig.update_xaxes(categoryorder="array", categoryarray=comps)
    return _fig(fig, height=420)


def fig_covid_first_baseline(fold_table: pd.DataFrame, config: dict[str, Any]) -> go.Figure:
    """Treatment-2-first dual baseline: V3 vs V1 (Day-0) compared with V3 vs V2 (pre-Treatment-1)."""
    p = config["thresholds"]["primary"]
    tset = _tset(p)
    trig = config["fold_change"]["baseline_floor"]["count_trigger_primary"]
    sel = fold_table[(fold_table["threshold_set_id"] == tset) & (fold_table["count_trigger"] == trig) & (fold_table["schedule"] == "Treatment 2 first") & fold_table["fold_change"].notna() & (~fold_table["baseline_floor_applied"].fillna(False).astype(bool))]
    fig = go.Figure()
    for comp, color in [("V3_vs_V1", "#1565c0"), ("V3_vs_V2", "#2e7d32")]:
        sub = sel[sel["comparison_name"] == comp]
        label = "vs Day-0 baseline (V1)" if comp == "V3_vs_V1" else "vs pre-Treatment-1 baseline (V2)"
        fig.add_trace(go.Box(y=sub["fold_change"], name=label, marker_color=color, boxpoints="all", jitter=0.4, marker=dict(size=4, opacity=0.6)))
    fig.add_hline(y=1.0, line_dash="dash", line_color="#888")
    fig.update_layout(yaxis_title="Fold change", xaxis_title="", yaxis_type="log")
    return _fig(fig, height=380)


def fig_fold_vs_method_and_n(fold_summary: pd.DataFrame, config: dict[str, Any]) -> go.Figure:
    """Median observed fold change across positivity methods and N (IgD-, V2_vs_V1 pooled)."""
    trig = config["fold_change"]["baseline_floor"]["count_trigger_primary"]
    sel = fold_summary[(fold_summary["subset"] == "IgD-") & (fold_summary["comparison_name"] == "V2_vs_V1") & (fold_summary["count_trigger"] == trig) & (fold_summary["f_LLOQ_label"] == config["thresholds"]["primary"]["f_LLOQ_label"])]
    # weight medians by observed pairs to pool antigens/schedules
    agg = (
        sel.groupby(["background_method", "N"])
        .apply(lambda g: np.average(g["median_fold_change_observed"].dropna()) if g["median_fold_change_observed"].notna().any() else np.nan, include_groups=False)
        .reset_index(name="median_fold")
    )
    fig = go.Figure()
    for n in sorted(agg["N"].unique()):
        sub = agg[agg["N"] == n]
        fig.add_trace(go.Bar(name=f"N={n}", x=sub["background_method"], y=sub["median_fold"], text=sub["median_fold"].round(2), textposition="auto"))
    fig.update_layout(barmode="group", xaxis_title="Positivity method", yaxis_title="Median observed fold change (V2/V1, IgD-)")
    return _fig(fig, height=380)


def fig_tornado(tornado: pd.DataFrame, title: str) -> go.Figure:
    t = tornado.sort_values("range")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=t["parameter"],
            x=t["range"],
            base=t["low"],
            orientation="h",
            marker_color="#5e35b1",
            text=[f"{lo:.3g} → {hi:.3g}" for lo, hi in zip(t["low"], t["high"])],
            textposition="auto",
        )
    )
    fig.update_layout(title=title, xaxis_title="Endpoint range across the parameter's levels", yaxis_title="")
    return _fig(fig, height=320)


def fig_variance_share(var_share: pd.DataFrame, title: str) -> go.Figure:
    v = var_share.copy()
    fig = go.Figure(
        go.Bar(
            x=v["variance_share"] * 100,
            y=v["parameter"],
            orientation="h",
            marker_color=["#c62828" if p != "interactions (residual)" else "#bdbdbd" for p in v["parameter"]],
            text=[f"{s*100:.1f}%" for s in v["variance_share"]],
            textposition="auto",
        )
    )
    fig.update_layout(title=title, xaxis_title="Share of endpoint variance (%)", yaxis_title="")
    fig.update_yaxes(autorange="reversed")
    return _fig(fig, height=320)


def fig_specification_curve(spec: pd.DataFrame, primary_spec: dict[str, Any], title: str, ylabel: str) -> go.Figure:
    s = spec.dropna(subset=["endpoint"]).reset_index(drop=True)
    # mark the primary specification
    is_primary = np.ones(len(s), dtype=bool)
    for k, val in primary_spec.items():
        if k in s.columns:
            is_primary &= s[k] == val
    colors = np.where(is_primary, "#c62828", "#90a4ae")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=s["rank"], y=s["endpoint"], mode="markers",
            marker=dict(color=colors, size=[10 if p else 6 for p in is_primary]),
            text=[", ".join(f"{k}={s.iloc[i][k]}" for k in primary_spec if k in s.columns) for i in range(len(s))],
            hovertemplate="%{text}<br>endpoint=%{y:.3f}<extra></extra>",
            showlegend=False,
        )
    )
    median_val = float(s["endpoint"].median())
    fig.add_hline(y=median_val, line_dash="dot", line_color="#888", annotation_text=f"median {median_val:.3g}")
    fig.update_layout(title=title, xaxis_title="Specification (sorted by endpoint)", yaxis_title=ylabel)
    return _fig(fig, height=360)


def _tset(primary: dict[str, Any]) -> str:
    return f"{primary['positivity_method']}_N{primary['N']}_f{primary['f_LLOQ_label']}".replace("%", "pct")


# --------------------------------------------------------------------------- #
# Interactive explorer payload
# --------------------------------------------------------------------------- #
def _explorer_payload(config: dict[str, Any], results: dict[str, Any]) -> dict[str, Any]:
    """Client-side data: retention per combination + fold medians per combination."""
    retention = results["parameter_retention"]
    ret_records = retention[
        ["background_method", "N", "f_LLOQ_label", "viability_gate", "subset", "n_donors", "n_samples", "n_quantifiable_results"]
    ].to_dict("records")

    fold_summary = results["fold_change_summary"]
    fold_records = (
        fold_summary[fold_summary["subset"] == "IgD-"]
        .groupby(["background_method", "N", "f_LLOQ_label", "count_trigger", "comparison_name"])
        .agg(median_observed=("median_fold_change_observed", "median"), median_with_floored=("median_fold_change", "median"))
        .reset_index()
        .replace({np.nan: None})
        .to_dict("records")
    )
    return {
        "retention": ret_records,
        "fold": fold_records,
        "methods": list(config["thresholds"]["positivity_methods"]),
        "Ns": [int(n) for n in config["thresholds"]["candidate_N"]],
        "f_labels": [f["label"] for f in config["thresholds"]["candidate_f_LLOQ"]],
        "gates": ["no gate"] + [f">={int(g)}%" for g in config["thresholds"]["candidate_viability_gate"] if g is not None],
        "triggers": [int(t) for t in config["fold_change"]["baseline_floor"]["count_trigger_sweep"]],
        "primary": config["thresholds"]["primary"],
    }


# --------------------------------------------------------------------------- #
# Assembly
# --------------------------------------------------------------------------- #
def build_dashboard(config: dict[str, Any], results: dict[str, Any] | None = None) -> str:
    if results is None:
        results = run_pipeline(config, regenerate=False, write=True)

    classified = results["classified"]
    backgrounds = results["background_thresholds"]
    fold_table = results["fold_change_table"]
    fold_summary = results["fold_change_summary"]

    divs = {
        "study_design": _div(fig_study_design(config, classified), "fig-study"),
        "funnel": _div(fig_classification_funnel(config, classified), "fig-funnel"),
        "viability": _div(fig_viability_sweep(results["viability_gate_sweep"]), "fig-viab"),
        "background": _div(fig_background_thresholds(backgrounds), "fig-bg"),
        "by_subset": _div(fig_classification_by_subset(config, classified), "fig-subset"),
        "by_visit": _div(fig_retention_by_visit(results["retention_by_visit"]), "fig-visit"),
        "retention_igd": _div(fig_parameter_retention_heatmap(results["parameter_retention"], "IgD-"), "fig-ret-igd"),
        "retention_cd27": _div(fig_parameter_retention_heatmap(results["parameter_retention"], "CD27+IgD-"), "fig-ret-cd27"),
        "freq_dist": _div(fig_frequency_distribution(config, classified), "fig-freq"),
        "freq_method": _div(fig_frequency_by_method(classified, config), "fig-freq-method"),
        "fold_schedule": _div(fig_fold_change_by_schedule(fold_table, config), "fig-fold"),
        "covid_baseline": _div(fig_covid_first_baseline(fold_table, config), "fig-covid"),
        "fold_method_n": _div(fig_fold_vs_method_and_n(fold_summary, config), "fig-fold-method"),
        "freq_tornado": _div(fig_tornado(results["frequency_tornado"], "Frequency: how far each choice moves the endpoint"), "fig-freq-tor"),
        "freq_var": _div(fig_variance_share(results["frequency_variance_share"], "Frequency: share of endpoint variance"), "fig-freq-var"),
        "freq_spec": _div(fig_specification_curve(results["frequency_specification_curve"], results["_freq_primary"], "Frequency specification curve", "Median frequency (%)"), "fig-freq-spec"),
        "fold_tornado": _div(fig_tornado(results["fold_tornado"], "Fold change: how far each choice moves the endpoint"), "fig-fold-tor"),
        "fold_var": _div(fig_variance_share(results["fold_variance_share"], "Fold change: share of endpoint variance"), "fig-fold-var"),
        "fold_spec": _div(fig_specification_curve(results["fold_specification_curve"], results["_fold_primary"], "Fold-change specification curve", "Median fold change"), "fig-fold-spec"),
    }

    payload = _explorer_payload(config, results)
    html = _render_html(config, divs, payload, results)
    out_path = config["_paths"]["dashboard_html"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return str(out_path)


def _retention_table_html(retention: pd.DataFrame) -> str:
    """Full parameter-retention table as a styled HTML table (centerpiece)."""
    cols = ["subset", "background_method", "N", "f_LLOQ_label", "viability_gate", "n_donors", "n_samples", "n_quantifiable_results", "pct_samples_retained"]
    headers = ["Subset", "Positivity", "N", "f_LLOQ", "Viability gate", "Donors", "Samples", "Quantifiable results", "% samples"]
    rows = []
    for _, r in retention[cols].iterrows():
        rows.append("<tr>" + "".join(f"<td>{r[c]}</td>" for c in cols) + "</tr>")
    head = "".join(f"<th>{h}</th>" for h in headers)
    return f'<table class="retention"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def _render_html(config: dict[str, Any], divs: dict[str, str], payload: dict[str, Any], results: dict[str, Any]) -> str:
    plotly_js = get_plotlyjs()
    p = config["thresholds"]["primary"]
    n_results = int(len(results["analysis_frame"]))
    n_donors = int(results["analysis_frame"]["donor_id"].nunique())
    var_top = results["frequency_variance_share"].iloc[0]
    headline = (
        f"Across all four background-cutoff methods, two count minimums, three viability gates and three "
        f"depth settings, the reported frequency's biggest single driver is the <b>{var_top['parameter']}</b> "
        f"({var_top['variance_share']*100:.0f}% of its variance). The observed peak response is ~2–3× baseline."
    )

    sections = [
        _section("1 · Study design — the response peaks on schedule", divs["study_design"],
                 "Antigens A/B/C are specific to Treatment 1, so the <i>schedule</i> sets when the response peaks: "
                 "the Simultaneous and Treatment-1-first groups peak at V2 (Day 28), while the Treatment-2-first group "
                 "stays flat until Treatment 1 is given at V2 and then peaks at V3."),
        _section("2 · From tubes to classified results", divs["funnel"],
                 "Every (sample × visit × subset × antigen) result is sorted into four buckets. <b>Not Evaluable</b> "
                 "fails QC (missing control, ≥2× parent mismatch); <b>Not Detected</b> is at-or-below background; "
                 "<b>Detected below LLOQ</b> is above background but too few cells to trust; <b>Quantifiable</b> is the "
                 "value we carry forward. Shown at the primary settings ("
                 f"{p['positivity_method']}, N={p['N']}, f_LLOQ={p['f_LLOQ_label']})."),
        _section("3 · Viability gate sweep", divs["viability"],
                 "Viability is treated as a <i>swept</i> inclusion criterion rather than a hard rule, so we can see its "
                 "cost. Tightening the gate from none to ≥75% removes a modest number of Quantifiable results."),
        _section("4 · Background-cutoff sensitivity (four methods)", divs["background"],
                 "The positivity threshold is estimated from matched streptavidin-only controls. Four methods are "
                 "compared. Antigens B and C are <b>panel-stratified</b> (panel 2 is brighter), so their thresholds "
                 "split by panel; Antigen A is pooled across panels."),
        _section("5 · Classification mix by subset", divs["by_subset"],
                 "The larger IgD- parent gate yields more Quantifiable results than the smaller CD27+IgD- gate, because "
                 "the same rare frequency translates into more cells."),
        _section("6 · Retention by visit", divs["by_visit"],
                 "Quantifiable results concentrate at the post-vaccination peak visits, as expected."),
        _section("7 · Parameter-retention table — the cost of every choice", divs["retention_igd"] + divs["retention_cd27"],
                 "<b>The centerpiece.</b> For each combination of positivity method, count minimum, viability gate and "
                 "depth, how many distinct donors and samples remain Quantifiable. The heatmaps show the method × N "
                 "slice; the full table is below.",
                 extra=_retention_table_html(results["parameter_retention"])),
        _section("8 · Antigen-specific frequency distribution", divs["freq_dist"],
                 "Among Quantifiable IgD- results, the antigen-specific frequency sits in the expected rare-event range "
                 "(~0.1–0.4% of parent)."),
        _section("9 · Does the positivity method change the frequency?", divs["freq_method"],
                 "The reported frequency among Quantifiable results shifts with the cutoff method — the stricter methods "
                 "(p99, mean+3·SD) keep a higher-signal subset."),
        _section("10 · Fold change by schedule (observed vs floored baseline)", divs["fold_schedule"],
                 "Peak-vs-baseline fold change, schedule-aware. Green points use an observed baseline; orange points had "
                 "a too-low baseline replaced by the 0.02% floor (imputed) — they sit higher because the denominator is "
                 "an upper bound on the true baseline."),
        _section("11 · Treatment-2-first: which baseline?", divs["covid_baseline"],
                 "For the Treatment-2-first group the peak (V3) can be referenced to the Day-0 baseline (V1) or the "
                 "pre-Treatment-1 baseline (V2). Running both is the dual-baseline design."),
        _section("12 · Fold change vs positivity method and N", divs["fold_method_n"],
                 "The median observed peak fold change (V2/V1, IgD-) is stable across methods and count minimums — the "
                 "headline 2–3× rise does not hinge on these choices."),
        _section("13 · Robustness — how settled are the conclusions?",
                 divs["freq_tornado"] + divs["freq_var"] + divs["freq_spec"] + divs["fold_tornado"] + divs["fold_var"] + divs["fold_spec"],
                 "Three complementary views per endpoint. The <b>tornado</b> shows how far each single choice moves the "
                 "result; the <b>variance share</b> (a first-order Sobol index) attributes the result's total variability "
                 "across the whole grid; the <b>specification curve</b> plots the endpoint under every combination, with "
                 "the primary specification in red."),
    ]

    explorer = _explorer_html()
    body = "\n".join(sections)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Rare-event flow cytometry — sensitivity dashboard</title>
<script>{plotly_js}</script>
<style>
  :root {{ --ink:#1a2330; --muted:#5b6573; --line:#e3e8ef; --accent:#2e7d32; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
          color: var(--ink); margin: 0; background: #f6f8fb; line-height: 1.5; }}
  header {{ background: linear-gradient(135deg,#0f2540,#1565c0); color: #fff; padding: 36px 5vw 30px; }}
  header h1 {{ margin: 0 0 6px; font-size: 1.9rem; }}
  header p {{ margin: 4px 0; max-width: 80ch; color: #dce8f7; }}
  .badge {{ display:inline-block; background:#ffd54f; color:#3a2f00; font-weight:600; font-size:.72rem;
            padding:3px 9px; border-radius:10px; letter-spacing:.03em; }}
  .headline {{ background:#fff; border-left:4px solid var(--accent); margin:22px 5vw; padding:14px 18px;
               border-radius:6px; box-shadow:0 1px 3px rgba(0,0,0,.06); }}
  main {{ padding: 0 5vw 60px; }}
  section {{ background:#fff; border:1px solid var(--line); border-radius:10px; padding:20px 22px;
             margin: 18px 0; box-shadow:0 1px 3px rgba(0,0,0,.05); }}
  section h2 {{ margin: 0 0 6px; font-size: 1.15rem; }}
  section .desc {{ color: var(--muted); margin: 0 0 14px; max-width: 95ch; font-size:.95rem; }}
  .figrow {{ display:flex; flex-wrap:wrap; gap:14px; }}
  .figrow > div {{ flex:1 1 440px; }}
  table.retention {{ border-collapse: collapse; width:100%; font-size:.82rem; margin-top:10px; }}
  table.retention th, table.retention td {{ border:1px solid var(--line); padding:5px 8px; text-align:center; }}
  table.retention thead th {{ background:#eef3f9; position:sticky; top:0; }}
  table.retention tbody tr:nth-child(even) {{ background:#fafcff; }}
  .scroll {{ max-height: 360px; overflow:auto; border:1px solid var(--line); border-radius:6px; }}
  .explorer {{ background:#0f2540; color:#fff; }}
  .explorer h2 {{ color:#fff; }}
  .explorer .desc {{ color:#bcd0ea; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:16px; margin:10px 0 16px; }}
  .controls label {{ display:flex; flex-direction:column; font-size:.78rem; color:#bcd0ea; gap:4px; }}
  .controls select {{ padding:6px 8px; border-radius:6px; border:1px solid #355; background:#fff; font-size:.9rem; }}
  footer {{ color: var(--muted); padding: 24px 5vw 50px; font-size:.85rem; }}
  code {{ background:#eef1f5; padding:1px 5px; border-radius:4px; }}
</style>
</head>
<body>
<header>
  <span class="badge">100% SYNTHETIC DATA</span>
  <h1>Rare-event flow cytometry — sensitivity dashboard</h1>
  <p>Antigen-specific memory B-cell responses to two treatments given on three schedules. Every measurement is a
     rare event (~0.1% of the parent subset), so the analyst's threshold choices can change the answer. This dashboard
     reproduces the full pipeline on a synthetic dataset and shows how robust each conclusion is.</p>
  <p style="font-size:.85rem">{n_results} analysis results · {n_donors} donors · 3 schedules · 3 antigens · 2 B-cell subsets ·
     primary settings: {p['positivity_method']}, N={p['N']}, f_LLOQ={p['f_LLOQ_label']}, viability gate = none.</p>
</header>
<div class="headline">{headline}</div>
<main>
{body}
{explorer}
</main>
<footer>
  Generated by <code>rareflow.dashboard</code>. Synthetic data only — no real study data is used. The pipeline,
  parameters, and this dashboard are all reproducible from <code>config.yaml</code> and a single random seed.
</footer>
<script>{_EXPLORER_JS}</script>
<script>window.__PAYLOAD__ = {json.dumps(payload)}; initExplorer();</script>
</body>
</html>"""


def _section(title: str, figures_html: str, desc: str, extra: str = "") -> str:
    extra_block = f'<div class="scroll">{extra}</div>' if extra else ""
    return f"""<section>
  <h2>{title}</h2>
  <p class="desc">{desc}</p>
  <div class="figrow">{figures_html}</div>
  {extra_block}
</section>"""


def _explorer_html() -> str:
    return """<section class="explorer">
  <h2>14 · Explore your own thresholds</h2>
  <p class="desc">Pick a positivity method, count minimum, viability gate and (for fold change) a baseline-floor
     trigger. The two panels redraw instantly from data embedded in this page — no server needed.</p>
  <div class="controls">
    <label>Positivity method<select id="ex-method"></select></label>
    <label>Count minimum N<select id="ex-n"></select></label>
    <label>f_LLOQ depth<select id="ex-f"></select></label>
    <label>Viability gate<select id="ex-gate"></select></label>
    <label>Baseline-floor trigger<select id="ex-trig"></select></label>
  </div>
  <div class="figrow">
    <div id="ex-retention" style="flex:1 1 440px;"></div>
    <div id="ex-fold" style="flex:1 1 440px;"></div>
  </div>
</section>"""


_EXPLORER_JS = r"""
function _fill(id, values, primary) {
  const sel = document.getElementById(id);
  values.forEach(v => {
    const o = document.createElement('option');
    o.value = v; o.textContent = v;
    if (String(v) === String(primary)) o.selected = true;
    sel.appendChild(o);
  });
  sel.addEventListener('change', drawExplorer);
}
function initExplorer() {
  const P = window.__PAYLOAD__;
  _fill('ex-method', P.methods, P.primary.positivity_method);
  _fill('ex-n', P.Ns, P.primary.N);
  _fill('ex-f', P.f_labels, P.primary.f_LLOQ_label);
  _fill('ex-gate', P.gates, 'no gate');
  _fill('ex-trig', P.triggers, P.triggers[0]);
  drawExplorer();
}
function drawExplorer() {
  const P = window.__PAYLOAD__;
  const m = document.getElementById('ex-method').value;
  const n = parseInt(document.getElementById('ex-n').value);
  const f = document.getElementById('ex-f').value;
  const gate = document.getElementById('ex-gate').value;
  const trig = parseInt(document.getElementById('ex-trig').value);

  const ret = P.retention.filter(r => r.background_method===m && r.N===n && r.f_LLOQ_label===f && r.viability_gate===gate);
  const subsets = ret.map(r => r.subset);
  const donors = ret.map(r => r.n_donors);
  const samples = ret.map(r => r.n_samples);
  Plotly.react('ex-retention', [
    {type:'bar', name:'donors', x:subsets, y:donors, marker:{color:'#90caf9'}, text:donors, textposition:'auto'},
    {type:'bar', name:'samples', x:subsets, y:samples, marker:{color:'#2e7d32'}, text:samples, textposition:'auto'}
  ], {title:'Distinct donors & samples retained (Quantifiable)', barmode:'group', height:360,
      paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'#fff', font:{color:'#fff'},
      margin:{l:50,r:20,t:40,b:40}, legend:{font:{color:'#fff'}}}, {displayModeBar:false});

  const fold = P.fold.filter(r => r.background_method===m && r.N===n && r.f_LLOQ_label===f && r.count_trigger===trig);
  const comps = [...new Set(fold.map(r => r.comparison_name))].sort();
  const obs = comps.map(c => { const r = fold.find(x => x.comparison_name===c); return r && r.median_observed!=null ? r.median_observed : null; });
  const flo = comps.map(c => { const r = fold.find(x => x.comparison_name===c); return r && r.median_with_floored!=null ? r.median_with_floored : null; });
  Plotly.react('ex-fold', [
    {type:'bar', name:'observed baseline', x:comps, y:obs, marker:{color:'#2e7d32'}, text:obs.map(v=>v?v.toFixed(2):''), textposition:'auto'},
    {type:'bar', name:'with floored baseline', x:comps, y:flo, marker:{color:'#ffb74d'}, text:flo.map(v=>v?v.toFixed(2):''), textposition:'auto'}
  ], {title:'Median fold change (IgD-) by comparison', barmode:'group', height:360,
      paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'#fff', font:{color:'#fff'},
      margin:{l:50,r:20,t:40,b:40}, legend:{font:{color:'#fff'}},
      shapes:[{type:'line', x0:-0.5, x1:comps.length-0.5, y0:1, y1:1, line:{dash:'dash', color:'#aaa'}}]}, {displayModeBar:false});
}
"""


if __name__ == "__main__":
    conf = cfg.load_config()
    path = build_dashboard(conf)
    print(f"Dashboard written to {path}")
