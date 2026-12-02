"""A three-dimensional ionosphere built on the CODE map, and slant TEC along real rays.

The v1 fusion experiment generated every observation from the CODE map with the
same thin-shell model that the inversion then fitted (an "inverse crime"), so the
inversion could only fail through noise and missing coverage. Here the truth is
three-dimensional and the observations are integrals along the actual rays:

    Ne(lat, lon, h, t) = VTEC_CODE(lat, lon, t) * p(h)

with ``p`` a Chapman layer plus an exponential plasmasphere, normalised so that
its vertical integral is one. The vertical TEC of the truth is therefore exactly
the CODE map, which stays the scoring reference, but slant values now depend on
the layer height and on horizontal gradients along the ray, which the
thin-shell inversion does not model.

The delay-based GNSS-R observable is the excess delay of the reflected signal
relative to the direct one. The topside above the receiver is crossed by both
and cancels to first order, leaving the column below the receiver crossed twice:
down along the incident leg and up along the reflected leg.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import geom

R_EARTH_KM = 6371.0
GPS_ALT_KM = 20200.0


@dataclass(frozen=True)
class Profile:
    hmf2_km: float = 320.0
    scale_height_km: float = 60.0
    plasmasphere_fraction: float = 0.10
    plasmasphere_scale_km: float = 2500.0
    # Optional measured peak-height field (gnssr_tec.ionosonde.HmF2Field). When set,
    # the peak height is looked up at the ray position and the current hour instead
    # of using ``hmf2_km``; ``with_hour`` binds the hour before a set of rays.
    hmf2_field: object | None = None
    hour: object | None = None

    def with_hour(self, hour):
        """Bind the field's hour; a constant-height profile is returned unchanged."""
        return replace(self, hour=hour) if self.hmf2_field is not None else self

    def hmf2_at(self, lat, lon):
        """Peak height (km) at a position: the field value, or the constant."""
        if self.hmf2_field is None or lat is None:
            return self.hmf2_km
        return self.hmf2_field.at(self.hour, lat, lon)

    def density(self, h_km, lat=None, lon=None) -> np.ndarray:
        """Normalised electron density per km (vertical integral 1 from 0 to GPS altitude).

        With a measured field the peak height varies along the ray, so the Chapman
        normalisation is computed per ray (along the last axis) instead of once.
        """
        h = np.asarray(h_km, dtype=float)
        hm = self.hmf2_at(lat, lon)
        pf = self.plasmasphere_fraction
        if np.ndim(hm) == 0:
            return (1.0 - pf) * self._chapman(h, hm) / self._chapman_norm(hm) + \
                pf * self._plasma(h) / self._plasma_norm()
        hm = np.asarray(hm, dtype=float)
        if hm.shape != h.shape:  # one peak height per ray, constant along it
            hm = np.broadcast_to(hm[..., None] if hm.ndim < h.ndim else hm, h.shape)
        hh = _altitude_grid(GPS_ALT_KM)
        num = self._chapman(h, hm)
        hm_ray = hm.reshape(hm.shape[0], -1)[:, :1] if hm.ndim > 1 else hm
        den = np.trapezoid(self._chapman(hh[None, :], hm_ray), hh, axis=-1)
        return (1.0 - pf) * num / den[..., None] + pf * self._plasma(h) / self._plasma_norm()

    def _chapman(self, h, hmf2=None):
        hmf2 = self.hmf2_km if hmf2 is None else hmf2
        z = (h - hmf2) / self.scale_height_km
        return np.where(h >= 0, np.exp(0.5 * (1.0 - z - np.exp(-np.clip(z, -50, None)))), 0.0)

    def _plasma(self, h):
        return np.where(h >= 1000.0, np.exp(-(h - 1000.0) / self.plasmasphere_scale_km), 0.0)

    def _chapman_norm(self, hmf2=None):
        hh = _altitude_grid(GPS_ALT_KM)
        return np.trapezoid(self._chapman(hh, hmf2), hh)

    def _plasma_norm(self):
        hh = _altitude_grid(GPS_ALT_KM)
        return float(np.trapezoid(self._plasma(hh), hh))

    def fraction_below(self, h_km: float, lat=None, lon=None) -> float:
        """Share of the vertical column below altitude ``h_km``."""
        hh = _altitude_grid(h_km)
        return float(np.trapezoid(self.density(hh, lat, lon), hh))


def _altitude_grid(top_km: float) -> np.ndarray:
    """Altitude samples, dense through the F layer, sparse in the plasmasphere."""
    parts = [np.arange(0.0, min(top_km, 1000.0), 5.0)]
    if top_km > 1000.0:
        parts.append(np.geomspace(1000.0, top_km, 120))
    else:
        parts.append(np.array([top_km]))
    return np.unique(np.concatenate(parts))


def _ecef(lat, lon, h_km):
    lat, lon = np.radians(lat), np.radians(lon)
    r = R_EARTH_KM + np.asarray(h_km, dtype=float)
    return np.stack([r * np.cos(lat) * np.cos(lon), r * np.cos(lat) * np.sin(lon), r * np.sin(lat)], axis=-1)


def _latlon(xyz):
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    r = np.sqrt(x * x + y * y + z * z)
    return np.degrees(np.arcsin(z / r)), np.degrees(np.arctan2(y, x)), r - R_EARTH_KM


def ray_stec(start_lat, start_lon, start_h_km, through_lat, through_lon, through_h_km,
             top_km, vtec_fn, profile: Profile) -> np.ndarray:
    """Slant TEC (TECU) along straight rays from a start point, through a second point, up to ``top_km``.

    ``vtec_fn(lat, lon)`` returns the vertical TEC at arrays of positions. Rays
    are on a sphere of radius 6371 km, consistent with the thin-shell geometry.
    """
    p0 = _ecef(start_lat, start_lon, start_h_km)
    p1 = _ecef(through_lat, through_lon, through_h_km)
    u = p1 - p0
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    hh = _altitude_grid(top_km)
    hh = hh[hh >= np.min(start_h_km)]
    r = R_EARTH_KM + hh  # (k,)
    b = np.sum(p0 * u, axis=-1)  # (n,)
    c = np.sum(p0 * p0, axis=-1)
    s = -b[:, None] + np.sqrt(np.clip(b[:, None] ** 2 - c[:, None] + r[None, :] ** 2, 0.0, None))
    pts = p0[:, None, :] + s[..., None] * u[:, None, :]
    lat, lon, h = _latlon(pts)
    dens = profile.density(h, lat, lon) * np.asarray(vtec_fn(lat.ravel(), lon.ravel())).reshape(lat.shape)
    return np.trapezoid(dens, s, axis=1)


def ground_stec(frame, vtec_fn, profile: Profile) -> np.ndarray:
    """Slant TEC for ground observations (columns rec_lat, rec_lon, rec_height_km, az_deg, elev_deg)."""
    rec = _ecef(frame["rec_lat"].to_numpy(), frame["rec_lon"].to_numpy(), frame["rec_height_km"].to_numpy())
    east, north, up = geom.enu_basis(frame["rec_lat"].to_numpy(), frame["rec_lon"].to_numpy())
    el, az = np.radians(frame["elev_deg"].to_numpy()), np.radians(frame["az_deg"].to_numpy())
    d = (np.cos(el) * np.sin(az))[:, None] * east + (np.cos(el) * np.cos(az))[:, None] * north + \
        np.sin(el)[:, None] * up
    through = rec + 1000.0 * d
    tlat, tlon, th = _latlon(through)
    return ray_stec(frame["rec_lat"].to_numpy(), frame["rec_lon"].to_numpy(), frame["rec_height_km"].to_numpy(),
                    tlat, tlon, th, GPS_ALT_KM, vtec_fn, profile)


def gnssr_stec(frame, vtec_fn, profile: Profile, shell_km: float = 450.0) -> np.ndarray:
    """Differential slant TEC of a reflection: incident and reflected legs below the receiver.

    Uses the geometry table columns sp_lat, sp_lon, ipp_inc_lat/lon (on the
    ``shell_km`` shell), ipp_ref_lat/lon and shell_ref_km (receiver altitude is
    twice shell_ref_km, see spaceborne.py).
    """
    alt = 2.0 * frame["shell_ref_km"].to_numpy()
    sp_lat, sp_lon = frame["sp_lat"].to_numpy(), frame["sp_lon"].to_numpy()
    zeros = np.zeros(len(frame))
    out = np.empty(len(frame))
    for top in np.unique(np.round(alt, 0)):
        k = np.flatnonzero(np.round(alt, 0) == top)
        inc = ray_stec(sp_lat[k], sp_lon[k], zeros[k], frame["ipp_inc_lat"].to_numpy()[k],
                       frame["ipp_inc_lon"].to_numpy()[k], np.full(k.size, shell_km), top, vtec_fn, profile)
        ref = ray_stec(sp_lat[k], sp_lon[k], zeros[k], frame["ipp_ref_lat"].to_numpy()[k],
                       frame["ipp_ref_lon"].to_numpy()[k], frame["shell_ref_km"].to_numpy()[k], top, vtec_fn, profile)
        out[k] = inc + ref
    return out
