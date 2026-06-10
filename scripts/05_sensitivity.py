"""Stage 5 — parameter-retention table and robustness diagnostics.

    python scripts/05_sensitivity.py [--config config.yaml]
"""

import argparse

import pandas as pd

import _bootstrap  # noqa: F401

from rareflow import classify, config as cfg, sensitivity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = cfg.load_config(args.config)
    out_dir = cfg.outputs_dir(config)

    analysis_ready = pd.read_csv(out_dir / "analysis_ready_results.csv")
    classified = classify.run(config, analysis_ready)["classified"]
    result = sensitivity.run(config, classified)
    for name in [
        "parameter_retention", "viability_gate_sweep", "retention_by_visit",
        "frequency_specification_curve", "frequency_tornado", "frequency_variance_share",
        "fold_specification_curve", "fold_tornado", "fold_variance_share",
    ]:
        result[name].to_csv(out_dir / f"{name}.csv", index=False)
    print("=== Frequency endpoint: variance share by parameter ===")
    print(result["frequency_variance_share"].to_string(index=False))
    print(f"\nWrote 9 sensitivity tables to {out_dir}")


if __name__ == "__main__":
    main()
