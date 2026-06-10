"""Stage 3 — QC, background thresholds, and the four-way classification.

    python scripts/03_classify.py [--config config.yaml]
"""

import argparse

import pandas as pd

import _bootstrap  # noqa: F401

from rareflow import classify, config as cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = cfg.load_config(args.config)
    out_dir = cfg.outputs_dir(config)

    analysis_ready = pd.read_csv(out_dir / "analysis_ready_results.csv")
    result = classify.run(config, analysis_ready)
    result["background_thresholds"].to_csv(out_dir / "background_thresholds.csv", index=False)
    result["classified"].to_csv(out_dir / "classification_results.csv", index=False)
    result["classification_summary"].to_csv(out_dir / "classification_summary.csv", index=False)

    primary = config["thresholds"]["primary"]
    prim = result["classified"]
    prim = prim[
        (prim["background_method"] == primary["positivity_method"])
        & (prim["N"] == primary["N"])
        & (prim["f_LLOQ_label"] == primary["f_LLOQ_label"])
        & (prim["analysis_branch"] == "primary_qc_pass_only")
    ]
    print("Classification at primary settings:")
    print(prim["classification"].value_counts().to_string())


if __name__ == "__main__":
    main()
