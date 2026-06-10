"""Run the whole pipeline and build the dashboard in one command.

    python scripts/run_all.py [--config config.yaml] [--regenerate]

Writes every analysis table to ``outputs/`` and the interactive dashboard to
``outputs/dashboard.html``.
"""

import argparse

import _bootstrap  # noqa: F401  (puts src/ on sys.path)

from rareflow import config as cfg
from rareflow.dashboard import build_dashboard
from rareflow.pipeline import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="path to config.yaml")
    parser.add_argument("--regenerate", action="store_true", help="regenerate the synthetic dataset")
    args = parser.parse_args()

    config = cfg.load_config(args.config)
    print("Running pipeline (generate -> normalize -> qc -> classify -> fold change -> sensitivity) ...")
    results = run_pipeline(config, regenerate=args.regenerate, write=True)

    frame = results["analysis_frame"]
    primary = config["thresholds"]["primary"]
    prim = results["classified"]
    prim = prim[
        (prim["background_method"] == primary["positivity_method"])
        & (prim["N"] == primary["N"])
        & (prim["f_LLOQ_label"] == primary["f_LLOQ_label"])
        & (prim["analysis_branch"] == "primary_qc_pass_only")
    ]
    n_quant = int((prim["classification"] == "Quantifiable").sum())
    print(f"  {len(frame)} analysis results from {frame['donor_id'].nunique()} donors")
    print(f"  {n_quant} Quantifiable at primary settings "
          f"({primary['positivity_method']}, N={primary['N']}, f_LLOQ={primary['f_LLOQ_label']})")

    print("Building dashboard ...")
    path = build_dashboard(config, results)
    print(f"Done. Open: {path}")


if __name__ == "__main__":
    main()
