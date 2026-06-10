"""Stage 2 — normalize tube-level data into the long analysis table.

    python scripts/02_normalize.py [--config config.yaml]
"""

import argparse

import _bootstrap  # noqa: F401

from rareflow import config as cfg
from rareflow.normalize import write_normalized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = cfg.load_config(args.config)
    frame = write_normalized(config)
    print(f"Normalized {len(frame)} results -> {cfg.outputs_dir(config) / 'analysis_ready_results.csv'}")


if __name__ == "__main__":
    main()
