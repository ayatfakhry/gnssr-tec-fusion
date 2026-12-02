"""Broadcast-ephemeris propagation for GPS satellites.

Implements the position algorithm of the GPS interface specification (ICD-GPS-200)
to sub-metre level, which is far below what the geometry in this study needs.
"""

from __future__ import annotations

import datetime as dt

import numpy as np

from .rinex import BroadcastEphemeris

MU = 3.986005e14  # m^3 s^-2
OMEGA_E = 7.2921151467e-5  # rad s^-1
F_REL = -4.442807633e-10  # s / sqrt(m)


def gps_seconds(time: dt.datetime) -> float:
    """Seconds since the GPS epoch."""
    epoch = dt.datetime(1980, 1, 6)
    return (time - epoch).total_seconds()


def satellite_position(eph: BroadcastEphemeris, time: dt.datetime) -> np.ndarray:
    """ECEF position (km) of one GPS satellite at ``time``."""
    tk = gps_seconds(time) - gps_seconds(eph.toe)
    # week crossover
    if tk > 302400.0:
        tk -= 604800.0
    elif tk < -302400.0:
        tk += 604800.0

    a = eph.sqrt_a**2
    n0 = np.sqrt(MU / a**3)
    n = n0 + eph.delta_n
    mean_anomaly = eph.m0 + n * tk

    ecc_anomaly = mean_anomaly
    for _ in range(12):
        ecc_anomaly = mean_anomaly + eph.ecc * np.sin(ecc_anomaly)

    true_anomaly = np.arctan2(
        np.sqrt(1.0 - eph.ecc**2) * np.sin(ecc_anomaly), np.cos(ecc_anomaly) - eph.ecc
    )
    arg_lat = true_anomaly + eph.omega

    du = eph.cus * np.sin(2 * arg_lat) + eph.cuc * np.cos(2 * arg_lat)
    dr = eph.crs * np.sin(2 * arg_lat) + eph.crc * np.cos(2 * arg_lat)
    di = eph.cis * np.sin(2 * arg_lat) + eph.cic * np.cos(2 * arg_lat)

    u = arg_lat + du
    r = a * (1.0 - eph.ecc * np.cos(ecc_anomaly)) + dr
    i = eph.i0 + di + eph.idot * tk

    x_orb = r * np.cos(u)
    y_orb = r * np.sin(u)

    omega = eph.omega0 + (eph.omega_dot - OMEGA_E) * tk - OMEGA_E * eph.toe_seconds
    x = x_orb * np.cos(omega) - y_orb * np.cos(i) * np.sin(omega)
    y = x_orb * np.sin(omega) + y_orb * np.cos(i) * np.cos(omega)
    z = y_orb * np.sin(i)
    return np.array([x, y, z]) / 1000.0


def best_ephemeris(ephs: list[BroadcastEphemeris], time: dt.datetime) -> BroadcastEphemeris:
    """The ephemeris whose time of applicability is nearest ``time``."""
    return min(ephs, key=lambda e: abs((e.toe - time).total_seconds()))


def satellite_positions(
    nav: dict[str, list[BroadcastEphemeris]], times: list[dt.datetime]
) -> tuple[list[str], np.ndarray]:
    """ECEF positions for every satellite at every time.

    Returns
    -------
    prns : list of str
    positions : ndarray, shape (n_time, n_prn, 3), km
    """
    prns = sorted(nav)
    out = np.full((len(times), len(prns), 3), np.nan)
    for j, prn in enumerate(prns):
        ephs = nav[prn]
        for i, time in enumerate(times):
            eph = best_ephemeris(ephs, time)
            if abs((eph.toe - time).total_seconds()) > 7200.0:
                continue
            out[i, j, :] = satellite_position(eph, time)
    return prns, out
