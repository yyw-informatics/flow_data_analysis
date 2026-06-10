"""Render static PNG previews of the key figures for the README.

The interactive dashboard is HTML/Plotly, which GitHub will not render inline, so
this script draws a handful of the same views as static matplotlib panels into
``docs/images/``. Run it after the pipeline (it reads the tables in ``outputs/``).

    python scripts/make_previews.py [--config config.yaml]
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from rareflow import config as cfg
from rareflow.pipeline import run_pipeline

CLASS_COLORS = {
    "Not Evaluable": "#9aa0a6",
    "Not Detected": "#90caf9",
    "Detected below LLOQ": "#ffb74d",
    "Quantifiable": "#2e7d32",
}
SCHEDULE_COLORS = {"Simultaneous": "#1565c0", "Treatment 1 first": "#ef6c00", "Treatment 2 first": "#2e7d32"}
VISITS = ["V1", "V2", "V3", "V4"]


def _primary(config, classified):
    p = config["thresholds"]["primary"]
    return classified[
        (classified["background_method"] == p["positivity_method"])
        & (classified["N"] == p["N"])
        & (classified["f_LLOQ_label"] == p["f_LLOQ_label"])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = cfg.load_config(args.config)
    results = run_pipeline(config, regenerate=False, write=True)
    images = config["_repo_root"] / "docs" / "images"
    images.mkdir(parents=True, exist_ok=True)

    classified = results["classified"]
    prim = _primary(config, classified)
    days = {v["code"]: v["day"] for v in config["study"]["visits"]}

    # 1. Schedule-aware response trajectory --------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.2))
    igd = prim[prim["subset"] == "IgD-"]
    for schedule, color in SCHEDULE_COLORS.items():
        means = igd[igd["schedule"] == schedule].groupby("visit")["ag_specific_frequency"].mean().reindex(VISITS)
        ax.plot([days[v] for v in VISITS], means.values * 100, "-o", color=color, lw=2.5, ms=8, label=schedule)
    ax.set_xticks([days[v] for v in VISITS])
    ax.set_xticklabels([f"{v}\nD{days[v]}" for v in VISITS])
    ax.set_ylabel("Mean antigen-specific frequency\n(% of IgD- parent)")
    ax.set_title("Schedule-aware response: the peak visit depends on the schedule")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(images / "study_design.png", dpi=130)
    plt.close(fig)

    # 2. Parameter-retention heatmap (samples retained) -------------------
    ret = results["parameter_retention"]
    sub = ret[(ret["subset"] == "IgD-") & (ret["viability_gate"] == "no gate") & (ret["f_LLOQ_label"] == "0.10%")]
    methods = ["p95", "p99", "median_3mad", "mean_3sd"]
    ns = sorted(sub["N"].unique())
    z = np.array([[int(sub[(sub["background_method"] == m) & (sub["N"] == n)]["n_quantifiable_results"].sum()) for m in methods] for n in ns])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    im = ax.imshow(z, cmap="Greens", aspect="auto")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods)
    ax.set_yticks(range(len(ns)))
    ax.set_yticklabels([f"N={n}" for n in ns])
    for i in range(len(ns)):
        for j in range(len(methods)):
            ax.text(j, i, z[i, j], ha="center", va="center", color="#1a2330", fontweight="bold")
    ax.set_title("Quantifiable results retained by parameter choice (IgD-)")
    fig.colorbar(im, ax=ax, label="Quantifiable results")
    fig.tight_layout()
    fig.savefig(images / "parameter_retention.png", dpi=130)
    plt.close(fig)

    # 3. Frequency variance share (robustness) ----------------------------
    var = results["frequency_variance_share"]
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    colors = ["#c62828" if p != "interactions (residual)" else "#bdbdbd" for p in var["parameter"]]
    ax.barh(var["parameter"], var["variance_share"] * 100, color=colors)
    ax.invert_yaxis()
    ax.set_xlabel("Share of endpoint variance (%)")
    ax.set_title("What drives the reported frequency?\n(first-order variance share)", fontsize=11)
    for i, v in enumerate(var["variance_share"]):
        ax.text(v * 100 + 1, i, f"{v*100:.0f}%", va="center", fontsize=9)
    ax.set_xlim(0, 105)
    fig.tight_layout()
    fig.savefig(images / "variance_share.png", dpi=130)
    plt.close(fig)

    # 4. Fold change by comparison ----------------------------------------
    p = config["thresholds"]["primary"]
    tset = f"{p['positivity_method']}_N{p['N']}_f{p['f_LLOQ_label']}".replace("%", "pct")
    trig = config["fold_change"]["baseline_floor"]["count_trigger_primary"]
    ft = results["fold_change_table"]
    sel = ft[(ft["threshold_set_id"] == tset) & (ft["count_trigger"] == trig) & (ft["subset"] == "IgD-") & ft["fold_change"].notna()]
    obs = sel[~sel["baseline_floor_applied"].fillna(False).astype(bool)]
    comps = ["V2_vs_V1", "V3_vs_V1", "V3_vs_V2"]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    data = [obs[obs["comparison_name"] == c]["fold_change"].values for c in comps]
    bp = ax.boxplot(data, labels=comps, patch_artist=True, showfliers=False)
    for patch in bp["boxes"]:
        patch.set_facecolor("#2e7d32")
        patch.set_alpha(0.5)
    for i, d in enumerate(data, start=1):
        ax.scatter(np.random.normal(i, 0.05, len(d)), d, s=10, color="#1a2330", alpha=0.4)
    ax.axhline(1.0, ls="--", color="#888")
    ax.set_yscale("log")
    ax.set_ylabel("Fold change (peak / baseline)")
    ax.set_title("Schedule-aware peak fold change (observed baselines)")
    fig.tight_layout()
    fig.savefig(images / "fold_change.png", dpi=130)
    plt.close(fig)

    print(f"Wrote 4 preview images to {images}")


if __name__ == "__main__":
    main()
