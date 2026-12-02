"""Configuration loading and path handling.

All tunable numbers live in ``config/config.yaml``; this module only reads it and
resolves the data/results directories.
"""

from __future__ import annotations

import datetime as dt
import pathlib
from dataclasses import dataclass
from typing import Any

import yaml

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PACKAGE_ROOT / "config" / "config.yaml"


@dataclass(frozen=True)
class Domain:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    def contains(self, lat, lon):
        import numpy as np

        lat = np.asarray(lat)
        lon = np.asarray(lon)
        return (
            (lat >= self.lat_min)
            & (lat <= self.lat_max)
            & (lon >= self.lon_min)
            & (lon <= self.lon_max)
        )


def load_config(path: str | pathlib.Path | None = None) -> dict[str, Any]:
    """Read the YAML configuration and attach resolved directories."""
    path = pathlib.Path(path) if path is not None else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)

    data_root = pathlib.Path(cfg.get("paths", {}).get("data_root", PACKAGE_ROOT / "data"))
    results_root = pathlib.Path(
        cfg.get("paths", {}).get("results_root", PACKAGE_ROOT / "results")
    )
    for sub in ("raw", "interim", "processed"):
        (data_root / sub).mkdir(parents=True, exist_ok=True)
    for sub in ("tables", "figures", "logs"):
        (results_root / sub).mkdir(parents=True, exist_ok=True)

    cfg["data_root"] = data_root
    cfg["results_root"] = results_root
    cfg["domain_obj"] = Domain(
        cfg["domain"]["lat_min"],
        cfg["domain"]["lat_max"],
        cfg["domain"]["lon_min"],
        cfg["domain"]["lon_max"],
    )
    return cfg


def all_days(cfg: dict[str, Any]) -> list[str]:
    """Every configured day, quiet first then storm, without duplicates."""
    seen: list[str] = []
    for group in ("quiet", "storm"):
        for day in cfg["days"][group]:
            if day not in seen:
                seen.append(day)
    return seen


def day_group(cfg: dict[str, Any], day: str) -> str:
    for group in ("quiet", "storm"):
        if day in cfg["days"][group]:
            return group
    raise KeyError(f"{day} is not in the configuration")


def parse_day(day: str) -> dt.date:
    return dt.date.fromisoformat(day)


def doy(day: str) -> int:
    return parse_day(day).timetuple().tm_yday
