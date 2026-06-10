"""Stage 6 — build the interactive sensitivity dashboard.

    python scripts/06_dashboard.py [--config config.yaml]

Re-runs the pipeline (reusing the existing synthetic data) and writes
``outputs/dashboard.html``.
"""

import argparse

import _bootstrap  # noqa: F401

from rareflow import config as cfg
from rareflow.dashboard import build_dashboard


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    config = cfg.load_config(args.config)
    path = build_dashboard(config)
    print(f"Dashboard written to {path}")


if __name__ == "__main__":
    main()
