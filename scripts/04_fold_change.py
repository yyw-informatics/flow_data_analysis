"""Stage 4 — schedule-aware fold change with the baseline floor.

    python scripts/04_fold_change.py [--config config.yaml]
"""

import argparse

import pandas as pd

import _bootstrap  # noqa: F401

from rareflow import classify, config as cfg, fold_change


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = cfg.load_config(args.config)
    out_dir = cfg.outputs_dir(config)

    analysis_ready = pd.read_csv(out_dir / "analysis_ready_results.csv")
    classified = classify.run(config, analysis_ready)["classified"]
    result = fold_change.run(config, classified)
    result["fold_change_table"].to_csv(out_dir / "fold_change_table.csv", index=False)
    result["fold_change_summary"].to_csv(out_dir / "fold_change_summary.csv", index=False)
    print(f"Wrote fold-change table ({len(result['fold_change_table'])} rows) and summary to {out_dir}")


if __name__ == "__main__":
    main()
