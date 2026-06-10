"""Stage 1 — generate the synthetic tube-level dataset.

    python scripts/01_generate_data.py [--config config.yaml]
"""

import argparse

import _bootstrap  # noqa: F401

from rareflow import config as cfg
from rareflow.generate import write_raw_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = cfg.load_config(args.config)
    frame = write_raw_data(config)
    print(f"Wrote {len(frame)} tube rows to {config['_paths']['raw_data']}")


if __name__ == "__main__":
    main()
