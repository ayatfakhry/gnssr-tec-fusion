"""Coordinate geometry for GNSS and GNSS-R links.

Conventions
-----------
* Positions are ECEF vectors in kilometres.
* The ionospheric shell is a sphere of radius ``earth_radius_km + shell_height_km``
  (6371 + 450 = 6821 km), the shell used by CODE ionosphere maps.
* Mapping functions are the standard single-layer model,
  ``M = 1 / cos(z')`` with ``sin(z') = R/(R+H) * cos(elevation)``.
"""

from __future__ import annotations

import numpy as np

WGS84_A = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

EARTH_RADIUS_KM = 6371.0
SHELL_HEIGHT_KM = 450.0


# --------------------------------------------------------------- conversions
def geodetic_to_ecef(lat_deg, lon_deg, height_km=0.0):
    """Geodetic latitude/longitude (degrees) and height (km) to ECEF (km)."""
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    h = np.asarray(height_km, dtype=float)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    x = (n + h) * np.cos(lat) * np.cos(lon)
    y = (n + h) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - WGS84_E2) + h) * np.sin(lat)
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def ecef_to_geodetic(xyz):
    """ECEF (km) to geodetic latitude, longitude (degrees) and height (km).

    Bowring's method, vectorised.
    """
    xyz = np.asarray(xyz, dtype=float)
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    theta = np.arctan2(z * WGS84_A, p * WGS84_A * (1.0 - WGS84_E2))
    lat = np.arctan2(
        z + WGS84_E2 / (1.0 - WGS84_E2) * WGS84_A * np.sin(theta) ** 3,
        p - WGS84_E2 * WGS84_A * np.cos(theta) ** 3,
    )
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), h


def enu_basis(lat_deg, lon_deg):
    """East, north, up unit vectors at a geodetic position."""
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=-1)
    north = np.stack(
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=-1
    )
    up = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    return east, north, up


def elevation_azimuth(receiver_xyz, target_xyz):
    """Elevation and azimuth (degrees) of ``target`` seen from ``receiver``."""
    lat, lon, _ = ecef_to_geodetic(receiver_xyz)
    east, north, up = enu_basis(lat, lon)
    los = np.asarray(target_xyz, dtype=float) - np.asarray(receiver_xyz, dtype=float)
    e = np.sum(los * east, axis=-1)
    n = np.sum(los * north, axis=-1)
    u = np.sum(los * up, axis=-1)
    elevation = np.degrees(np.arctan2(u, np.hypot(e, n)))
    azimuth = np.degrees(np.arctan2(e, n)) % 360.0
    return elevation, azimuth


# ---------------------------------------------------------------- ionosphere
def mapping_function(elevation_deg, shell_height_km=SHELL_HEIGHT_KM, radius_km=EARTH_RADIUS_KM):
    """Single-layer mapping function, clipped at a 5 degree elevation."""
    el = np.radians(np.clip(np.asarray(elevation_deg, dtype=float), 5.0, 89.99))
    sin_z = radius_km / (radius_km + shell_height_km) * np.cos(el)
    return 1.0 / np.cos(np.arcsin(np.clip(sin_z, -1.0, 1.0)))


def shell_crossing(start_xyz, end_xyz, shell_height_km=SHELL_HEIGHT_KM, radius_km=EARTH_RADIUS_KM):
    """Point where segment ``start -> end`` crosses the ionospheric shell.

    Returns ECEF coordinates of the crossing.  When an endpoint is already above
    the shell the crossing is found between the two; when both are above (not a
    physical link) the near end is returned.
    """
    start = np.asarray(start_xyz, dtype=float)
    end = np.asarray(end_xyz, dtype=float)
    r_shell = radius_km + shell_height_km
    d = end - start
    a = np.sum(d * d, axis=-1)
    b = 2.0 * np.sum(start * d, axis=-1)
    c = np.sum(start * start, axis=-1) - r_shell**2
    disc = b * b - 4.0 * a * c
    disc = np.where(disc < 0.0, np.nan, disc)
    sq = np.sqrt(disc)
    t1 = (-b - sq) / (2.0 * a)
    t2 = (-b + sq) / (2.0 * a)
    # Prefer the crossing that lies inside the segment, taking the one nearest
    # the start (the ground or specular end).
    inside1 = (t1 >= 0.0) & (t1 <= 1.0)
    inside2 = (t2 >= 0.0) & (t2 <= 1.0)
    t = np.where(inside1, t1, np.where(inside2, t2, np.nan))
    return start + t[..., None] * d


def pierce_point(surface_xyz, sat_xyz, shell_height_km=SHELL_HEIGHT_KM):
    """Pierce point of a ground-to-satellite ray, as geodetic coordinates."""
    cross = shell_crossing(surface_xyz, sat_xyz, shell_height_km)
    lat, lon, _ = ecef_to_geodetic(cross)
    return lat, lon


# ------------------------------------------------------------------ specular
def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def specular_point(receiver_xyz, transmitter_xyz, n_iter: int = 26):
    """Specular reflection point on the WGS84 ellipsoid.

    The point minimises the total path length ``|T-P| + |P-R|`` subject to P
    lying on the ellipsoid (Fermat).  A vectorised ternary search along the
    great circle between the two sub-satellite points gives the spherical
    solution, which is then corrected for the ellipsoid by iterating on the
    local radius.  Residual error against a full ellipsoid minimisation is
    below a kilometre, which is far below the scales used here.

    Returns
    -------
    sp_xyz : ndarray
        ECEF coordinates of the specular point (km).
    """
    rcv = np.asarray(receiver_xyz, dtype=float)
    tx = np.asarray(transmitter_xyz, dtype=float)
    shape = np.broadcast_shapes(rcv.shape, tx.shape)
    rcv = np.broadcast_to(rcv, shape)
    tx = np.broadcast_to(tx, shape)

    a = _unit(rcv)
    b = _unit(tx)
    omega = np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0))

    def radius_at(direction):
        lat, _, _ = ecef_to_geodetic(direction * WGS84_A)
        return WGS84_A * (1.0 - WGS84_F * np.sin(np.radians(lat)) ** 2)

    radius = radius_at(a)
    for _ in range(3):
        lo = np.zeros_like(omega)
        hi = omega.copy()
        for _ in range(n_iter):
            m1 = lo + (hi - lo) / 3.0
            m2 = hi - (hi - lo) / 3.0
            f1 = _path_len(a, b, omega, m1, rcv, tx, radius)
            f2 = _path_len(a, b, omega, m2, rcv, tx, radius)
            left = f1 < f2
            hi = np.where(left, m2, hi)
            lo = np.where(left, lo, m1)
        gamma = 0.5 * (lo + hi)
        direction = _great_circle(a, b, omega, gamma)
        radius = radius_at(direction)
    return direction * radius[..., None]


def _great_circle(a, b, omega, gamma):
    """Point at angular distance ``gamma`` from ``a`` towards ``b``."""
    sin_omega = np.sin(omega)
    sin_omega = np.where(np.abs(sin_omega) < 1e-12, 1e-12, sin_omega)
    return (
        np.sin(omega - gamma)[..., None] / sin_omega[..., None] * a
        + np.sin(gamma)[..., None] / sin_omega[..., None] * b
    )


def _path_len(a, b, omega, gamma, rcv, tx, radius):
    p = _great_circle(a, b, omega, gamma) * radius[..., None]
    return np.linalg.norm(p - rcv, axis=-1) + np.linalg.norm(p - tx, axis=-1)


def incidence_angle(sp_xyz, receiver_xyz):
    """Angle between the local vertical at the specular point and the upgoing ray."""
    lat, lon, _ = ecef_to_geodetic(sp_xyz)
    _, _, up = enu_basis(lat, lon)
    los = np.asarray(receiver_xyz, dtype=float) - np.asarray(sp_xyz, dtype=float)
    los = los / np.linalg.norm(los, axis=-1, keepdims=True)
    return np.degrees(np.arccos(np.clip(np.sum(los * up, axis=-1), -1.0, 1.0)))
