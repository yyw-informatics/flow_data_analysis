"""Load and lightly validate ``config.yaml``.

The whole pipeline reads its parameters from one YAML file so that thresholds,
sweeps, and the data column map live in exactly one place. Code never hard-codes
a path or a study parameter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Repository root = two levels up from this file (src/rareflow/config.py).
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Read the YAML config into a plain dict.

    Relative paths inside the ``paths`` block are resolved against the repo root
    and returned as absolute :class:`~pathlib.Path` objects under ``config['_paths']``
    so downstream code does not have to care about the current working directory.
    """
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(config_path) as handle:
        config = yaml.safe_load(handle)

    resolved: dict[str, Path] = {}
    for key, value in config.get("paths", {}).items():
        resolved[key] = (REPO_ROOT / value).resolve()
    config["_paths"] = resolved
    config["_repo_root"] = REPO_ROOT
    return config


def outputs_dir(config: dict[str, Any]) -> Path:
    """Return (and create) the outputs directory."""
    path = config["_paths"]["outputs_dir"]
    path.mkdir(parents=True, exist_ok=True)
    return path


def antigen_codes(config: dict[str, Any]) -> list[str]:
    return list(config["study"]["antigen_codes"])


def subsets(config: dict[str, Any]) -> list[dict[str, Any]]:
    return list(config["study"]["subsets"])


def schedules(config: dict[str, Any]) -> list[dict[str, Any]]:
    return list(config["study"]["schedules"])


def visit_days(config: dict[str, Any]) -> dict[str, int]:
    return {v["code"]: v["day"] for v in config["study"]["visits"]}
