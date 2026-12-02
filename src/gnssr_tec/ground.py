"""Build the ground observation table: slant TEC with geometry.

For every station-day this produces one record per (epoch, satellite) with the
elevation angle, the ionospheric pierce point and the mapping function, which
is what the map inversion and the fusion experiment consume.
"""

from __future__ import annotations

import datetime as dt
import pathlib

import numpy as np
import pandas as pd

from . import geom
from .orbits import satellite_positions
from .rinex import read_rinex3_nav, read_rinex3_obs
from .stec import leveled_stec


def station_observations(
    obs_path: pathlib.Path,
    nav_path: pathlib.Path,
    cfg: dict,
    station: str,
    day: str,
    dcb_tecu: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Observation table for one station-day."""
    obs = read_rinex3_obs(obs_path)
    nav = read_rinex3_nav(nav_path)
    leveled = leveled_stec(obs)

    times = [dt.datetime.fromisoformat(str(t)) for t in obs.times]
    prns, positions = satellite_positions(nav, times)
    prn_index = {prn: j for j, prn in enumerate(prns)}

    # RINEX states the approximate position in metres; the geometry module
    # works in kilometres.
    receiver = obs.approx_xyz / 1000.0
    if not np.all(np.isfinite(receiver)):
        raise ValueError(f"{station} {day}: no approximate position in the header")
    rec_lat, rec_lon, rec_h = geom.ecef_to_geodetic(receiver)

    rows: list[dict] = []
    for prn, data in leveled.items():
        if prn not in prn_index:
            continue
        j = prn_index[prn]
        idx = data["index"]
        for k, epoch_index in enumerate(idx):
            sat = positions[epoch_index, j]
            if not np.all(np.isfinite(sat)):
                continue
            elevation, azimuth = geom.elevation_azimuth(receiver, sat)
            if elevation < cfg["elevation_cutoff_deg"]:
                continue
            ipp_lat, ipp_lon = geom.pierce_point(
                receiver, sat, shell_height_km=cfg["iono_shell_height_km"]
            )
            rows.append(
                {
                    "station": station,
                    "day": day,
                    "time": times[epoch_index],
                    "prn": prn,
                    "arc": int(data["arc"][k]),
                    "elev_deg": float(elevation),
                    "az_deg": float(azimuth),
                    "ipp_lat": float(ipp_lat),
                    "ipp_lon": float(ipp_lon),
                    "mapping": float(geom.mapping_function(elevation, cfg["iono_shell_height_km"])),
                    "stec_tecu": float(data["stec"][k]) - (dcb_tecu or {}).get(prn, 0.0),
                    "rec_lat": float(rec_lat),
                    "rec_lon": float(rec_lon),
                    "rec_height_km": float(rec_h),
                }
            )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame.sort_values(["time", "prn"]).reset_index(drop=True)
    return frame


def save_station_table(frame: pd.DataFrame, cfg: dict, day: str, station: str) -> pathlib.Path:
    out = cfg["data_root"] / "processed" / "ground" / day
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{station}.parquet"
    frame.to_parquet(path, index=False)
    return path
