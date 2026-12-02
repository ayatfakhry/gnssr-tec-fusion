"""Synthetic inputs for the tests: an analytic ionosphere, a small ground network and reflections."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gnssr_tec import geom  # noqa: E402
from gnssr_tec.config import load_config  # noqa: E402
from gnssr_tec.invert import Grid  # noqa: E402

DAY = "2024-05-10"


class AnalyticGim:
    """Stands in for an IONEX map: a smooth field with a moving crest."""

    def at(self, time, lat, lon):
        lat = np.asarray(lat, float)
        lon = np.asarray(lon, float)
        h = (np.datetime64(time, "s") - np.datetime64(DAY)).astype(float) / 3600.0
        crest = 18.0 + 6.0 * np.sin(2 * np.pi * (h - 6) / 24)
        return 15.0 + 25.0 * np.exp(-((lat - crest) / 8.0) ** 2) * (1 + 0.3 * np.sin(np.radians(lon * 4)))


def make_ground(n_per_station=600, seed=0, stations=None):
    rng = np.random.default_rng(seed)
    stations = stations or {"AAA1": (32.0, 0.0), "BBB1": (36.0, 8.0), "CCC1": (30.0, 14.0), "DDD1": (38.0, 18.0)}
    rows = []
    for name, (la, lo) in stations.items():
        rec = geom_ecef(la, lo, 0.1)
        for k in range(n_per_station):
            az, el = rng.uniform(0, 360), rng.uniform(15, 89)
            far = rec + 25000.0 * enu_dir(la, lo, az, el)
            ipp_lat, ipp_lon = geom.pierce_point(rec, far, shell_height_km=450.0)
            rows.append({"station": name, "time": pd.Timestamp(DAY) + pd.Timedelta(seconds=int(rng.uniform(0, 86399))),
                         "prn": f"G{1 + k % 30:02d}", "arc": k // 50, "elev_deg": el, "az_deg": az,
                         "ipp_lat": float(ipp_lat), "ipp_lon": float(ipp_lon),
                         "mapping": float(geom.mapping_function(el, 450.0)),
                         "rec_lat": la, "rec_lon": lo, "rec_height_km": 0.1, "stec_tecu": 0.0})
    return pd.DataFrame(rows)


def geom_ecef(lat, lon, h_km):
    r = 6371.0 + h_km
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([r * np.cos(la) * np.cos(lo), r * np.cos(la) * np.sin(lo), r * np.sin(la)])


def enu_dir(lat, lon, az, el):
    e, n, u = geom.enu_basis(np.array(lat), np.array(lon))
    az, el = np.radians(az), np.radians(el)
    return np.cos(el) * np.sin(az) * e + np.cos(el) * np.cos(az) * n + np.sin(el) * u


def make_reflections(n_tracks=60, per_track=12, seed=1, alt_km=376.0):
    rng = np.random.default_rng(seed)
    rows = []
    shell_ref = alt_km / 2
    for t in range(n_tracks):
        lat0, lon0 = rng.uniform(25, 40), rng.uniform(-2, 20)
        start = rng.uniform(0, 86000)
        az_i, el_i = rng.uniform(0, 360), rng.uniform(30, 80)
        az_r = (az_i + 180) % 360
        for k in range(per_track):
            la, lo = lat0 + 0.05 * k, lon0 + 0.08 * k
            sp = geom_ecef(la, lo, 0.0)
            inc_far = sp + 25000.0 * enu_dir(la, lo, az_i, el_i)
            ref_far = sp + 3000.0 * enu_dir(la, lo, az_r, el_i)
            ii = geom.pierce_point(sp, inc_far, shell_height_km=450.0)
            ir = geom.pierce_point(sp, ref_far, shell_height_km=shell_ref)
            rows.append({"receiver": f"R{t % 7}", "gps_prn": f"G{t % 31 + 1:02d}",
                         "time": pd.Timestamp("2026-11-15") + pd.Timedelta(seconds=int(start + 20 * k)),
                         "sp_lat": la, "sp_lon": lo, "incidence_deg": 90 - el_i,
                         "ipp_inc_lat": float(ii[0]), "ipp_inc_lon": float(ii[1]),
                         "ipp_ref_lat": float(ir[0]), "ipp_ref_lon": float(ir[1]),
                         "elev_inc_deg": el_i, "elev_ref_deg": el_i,
                         "mf_inc": float(geom.mapping_function(el_i, 450.0)),
                         "mf_ref": float(geom.mapping_function(el_i, shell_ref)),
                         "shell_ref_km": shell_ref})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def cfg():
    c = load_config()
    c["fusion"]["coverage_radius_km"] = 400.0
    return c


@pytest.fixture(scope="session")
def grid():
    return Grid(24.0, 44.0, -4.0, 22.0, 2.0, 2.0)


@pytest.fixture(scope="session")
def gim():
    return AnalyticGim()
