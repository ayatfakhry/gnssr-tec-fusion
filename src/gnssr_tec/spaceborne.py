"""CYGNSS reflection geometry from real orbital elements.

Specular points are found on the WGS84 ellipsoid for every CYGNSS receiver and
every GPS transmitter visible from the point, using two-line elements for the
receivers and broadcast ephemerides for the transmitters.  For each surviving
reflection the two ionospheric pierce points are kept separately: the incident
leg (GPS to specular point) and the reflected leg (specular point to the
receiver), which is the geometry the fusion needs.
"""

from __future__ import annotations

import datetime as dt
import pathlib

import numpy as np
import pandas as pd
from sgp4.api import Satrec, jday

from . import geom
from .orbits import best_ephemeris, satellite_position
from .rinex import BroadcastEphemeris

OMEGA_EARTH = 7.2921150e-5  # rad s^-1


def read_tle_file(path: str | pathlib.Path) -> list[tuple[str, Satrec]]:
    """Parse a two-line element file into ``(name, Satrec)`` pairs."""
    lines = [line.rstrip("\n") for line in open(path, "r", errors="replace") if line.strip()]
    out = []
    for i in range(0, len(lines) - 1, 3):
        name = lines[i].strip()
        sat = Satrec.twoline2rv(lines[i + 1], lines[i + 2])
        out.append((name, sat))
    return out


def gmst(time: dt.datetime) -> float:
    """Greenwich mean sidereal time in radians (IAU 1982 expression)."""
    jd, fr = jday(time.year, time.month, time.day, time.hour, time.minute, time.second)
    T = ((jd - 2451545.0) + fr) / 36525.0
    theta = (
        280.46061837
        + 360.98564736629 * ((jd - 2451545.0) + fr)
        + 0.000387933 * T**2
        - T**3 / 38710000.0
    )
    return np.radians(theta % 360.0)


def teme_to_ecef(position_km: np.ndarray, time: dt.datetime) -> np.ndarray:
    """Rotate a TEME position into the Earth-fixed frame."""
    theta = gmst(time)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    x, y, z = position_km
    return np.array([cos_t * x + sin_t * y, -sin_t * x + cos_t * y, z])


def receiver_positions(
    sat: Satrec, times: list[dt.datetime]
) -> np.ndarray:
    """CYGNSS receiver positions in ECEF (km) for a list of epochs."""
    jd = np.array([jday(t.year, t.month, t.day, t.hour, t.minute, t.second) for t in times])
    error, positions, _ = sat.sgp4_array(
        np.ascontiguousarray(jd[:, 0]), np.ascontiguousarray(jd[:, 1])
    )
    out = np.full((len(times), 3), np.nan)
    for k in range(len(times)):
        if error[k] != 0:
            continue
        out[k] = teme_to_ecef(positions[k], times[k])
    return out


def reflection_geometry(
    cfg: dict,
    day: str,
    nav: dict[str, list[BroadcastEphemeris]],
    step_seconds: int = 10,
) -> pd.DataFrame:
    """All specular points inside the study domain for one day."""
    start = dt.datetime.fromisoformat(f"{day}T00:00:00")
    times = [start + dt.timedelta(seconds=s) for s in range(0, 86400, step_seconds)]

    tle_path = cfg["data_root"] / "raw" / "tle" / "cygnss.tle"
    satellites = read_tle_file(tle_path)
    domain = cfg["domain_obj"]
    shell = cfg["iono_shell_height_km"]

    # GPS transmitter positions once per epoch (shared by all receivers).
    prns = sorted(nav)
    gps = np.full((len(times), len(prns), 3), np.nan)
    for j, prn in enumerate(prns):
        for i, time in enumerate(times):
            eph = best_ephemeris(nav[prn], time)
            if abs((eph.toe - time).total_seconds()) > 7200.0:
                continue
            gps[i, j] = satellite_position(eph, time)

    rows: list[dict] = []
    for name, sat in satellites:
        rec = receiver_positions(sat, times)
        finite = np.isfinite(rec[:, 0])
        for i in np.flatnonzero(finite):
            rec_i = rec[i]
            lat_rec, lon_rec, alt_rec = geom.ecef_to_geodetic(rec_i)
            if alt_rec < 250.0 or alt_rec > 800.0:
                continue
            # Only steps whose ground track can put a specular point in the
            # domain are worth the geometry solve.
            if not (
                domain.lat_min - 12.0 <= lat_rec <= domain.lat_max + 12.0
                and domain.lon_min - 15.0 <= lon_rec <= domain.lon_max + 15.0
            ):
                continue
            valid = np.isfinite(gps[i, :, 0])
            if not valid.any():
                continue
            tx = gps[i, valid]
            sp = geom.specular_point(rec_i, tx)
            sp_lat, sp_lon, _ = geom.ecef_to_geodetic(sp)
            inside = domain.contains(sp_lat, sp_lon)
            if not inside.any():
                continue
            inc = geom.incidence_angle(sp[inside], rec_i)
            good = inc < 65.0
            if not good.any():
                continue
            tx_good = tx[inside][good]
            sp_good = sp[inside][good]
            inc_good = inc[good]
            labels = np.array(prns)[valid][inside][good]

            # incident leg: GPS transmitter -> specular point
            el_inc, _ = geom.elevation_azimuth(sp_good, tx_good)
            ipp_inc = geom.shell_crossing(sp_good, tx_good, shell)
            ipp_inc_lat, ipp_inc_lon, _ = geom.ecef_to_geodetic(ipp_inc)
            # Reflected leg: specular point -> receiver.  The receiver can fly
            # below the 450 km shell (the constellation has decayed well below
            # its original 520 km), so this leg is referred to the centroid of
            # the electron content it actually crosses, taken as half the
            # receiver altitude, capped at the standard shell.
            alt_rec_km = float(alt_rec)
            shell_ref = min(shell, 0.5 * alt_rec_km)
            el_ref, _ = geom.elevation_azimuth(sp_good, np.broadcast_to(rec_i, sp_good.shape))
            ipp_ref = geom.shell_crossing(sp_good, np.broadcast_to(rec_i, sp_good.shape), shell_ref)
            ipp_ref_lat, ipp_ref_lon, _ = geom.ecef_to_geodetic(ipp_ref)

            sp_lat_g, sp_lon_g, _ = geom.ecef_to_geodetic(sp_good)
            if not np.all(np.isfinite(ipp_ref_lat)):
                continue
            for k in range(len(labels)):
                rows.append(
                    {
                        "day": day,
                        "time": times[i],
                        "receiver": name,
                        "gps_prn": labels[k],
                        "sp_lat": float(sp_lat_g[k]),
                        "sp_lon": float(sp_lon_g[k]),
                        "incidence_deg": float(inc_good[k]),
                        "ipp_inc_lat": float(ipp_inc_lat[k]),
                        "ipp_inc_lon": float(ipp_inc_lon[k]),
                        "ipp_ref_lat": float(ipp_ref_lat[k]),
                        "ipp_ref_lon": float(ipp_ref_lon[k]),
                        "elev_inc_deg": float(el_inc[k]),
                        "elev_ref_deg": float(el_ref[k]),
                        "mf_inc": float(geom.mapping_function(el_inc[k], shell)),
                        "mf_ref": float(geom.mapping_function(el_ref[k], shell_ref)),
                        "shell_ref_km": float(shell_ref),
                    }
                )
    return pd.DataFrame(rows)
