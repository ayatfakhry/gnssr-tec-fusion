"""Regional vertical-TEC map inversion from slant observations.

The model is the one used to build global ionosphere maps, applied to a small
region: slant TEC is the vertical TEC at the pierce point times a single-layer
mapping function, plus one unknown receiver bias per station and day.  The
vertical TEC field is a regular latitude/longitude grid, one set of node values
per hour, smoothed in space by a Laplacian penalty and in time by a first
difference penalty.

GNSS-R observations enter the same system as ordinary slant observations; that
is the whole point of the fusion experiment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class Grid:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    dlat: float
    dlon: float

    @property
    def lats(self) -> np.ndarray:
        n = int(round((self.lat_max - self.lat_min) / self.dlat)) + 1
        return self.lat_min + self.dlat * np.arange(n)

    @property
    def lons(self) -> np.ndarray:
        n = int(round((self.lon_max - self.lon_min) / self.dlon)) + 1
        return self.lon_min + self.dlon * np.arange(n)

    @property
    def shape(self) -> tuple[int, int]:
        return len(self.lats), len(self.lons)

    @property
    def n_nodes(self) -> int:
        return self.shape[0] * self.shape[1]


def bilinear_weights(grid: Grid, lat: float, lon: float) -> tuple[list[int], list[float]]:
    """Node indices and weights for bilinear interpolation inside the grid."""
    lats, lons = grid.lats, grid.lons
    n_lon = len(lons)
    i = int(np.clip(np.searchsorted(lats, lat) - 1, 0, len(lats) - 2))
    j = int(np.clip(np.searchsorted(lons, lon) - 1, 0, n_lon - 2))
    ty = (lat - lats[i]) / (lats[i + 1] - lats[i])
    tx = (lon - lons[j]) / (lons[j + 1] - lons[j])
    ty = float(np.clip(ty, 0.0, 1.0))
    tx = float(np.clip(tx, 0.0, 1.0))
    idx = [i * n_lon + j, i * n_lon + j + 1, (i + 1) * n_lon + j, (i + 1) * n_lon + j + 1]
    wts = [(1 - ty) * (1 - tx), (1 - ty) * tx, ty * (1 - tx), ty * tx]
    return idx, wts


def hour_index(times: pd.Series, start: pd.Timestamp) -> np.ndarray:
    return np.floor((times - start).dt.total_seconds() / 3600.0).astype(int).to_numpy()


def _bilinear_many(grid: Grid, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised ``bilinear_weights``: (n, 4) node indices and weights."""
    lats, lons = grid.lats, grid.lons
    n_lon = len(lons)
    i = np.clip(np.searchsorted(lats, lat) - 1, 0, len(lats) - 2)
    j = np.clip(np.searchsorted(lons, lon) - 1, 0, n_lon - 2)
    ty = np.clip((lat - lats[i]) / (lats[i + 1] - lats[i]), 0.0, 1.0)
    tx = np.clip((lon - lons[j]) / (lons[j + 1] - lons[j]), 0.0, 1.0)
    idx = np.stack([i * n_lon + j, i * n_lon + j + 1, (i + 1) * n_lon + j, (i + 1) * n_lon + j + 1], axis=1)
    wts = np.stack([(1 - ty) * (1 - tx), (1 - ty) * tx, ty * (1 - tx), ty * tx], axis=1)
    return idx, wts


def observation_weights(obs: pd.DataFrame, elevation_power: float, sigma_floor: float = 1.0) -> np.ndarray:
    """Least-squares weight of each observation.

    ``sin(elevation) ** elevation_power``, so that low rays, which carry the
    largest mapping-function error, count least, divided by ``sigma ** 2`` when
    the table has a ``sigma`` column (TECU). Version 1.0.0 used the cosine of
    the elevation, which gave low rays the largest weight and zenith rays almost
    none; it also gave every GNSS-R observation the weight of a ground one,
    whatever its error.
    """
    w = np.maximum(np.sin(np.radians(obs["elev_deg"].to_numpy(dtype=float))), 0.05) ** elevation_power
    if "sigma" in obs.columns:
        sig = obs["sigma"].fillna(1.0).to_numpy(dtype=float)
        w = w / np.maximum(sig, 1e-3) ** 2
    return w / sigma_floor**2


def invert(
    obs: pd.DataFrame,
    grid: Grid,
    hours: int,
    stations: list[str] | None = None,
    laplacian_weight: float = 1.0,
    time_weight: float = 1.0,
    elevation_power: float = 2.0,
    sigma_floor: float = 1.0,
    weights: np.ndarray | None = None,
    start: pd.Timestamp | None = None,
) -> dict:
    """Solve for the hourly VTEC grid and one bias per bias group.

    Required columns: ``time``, ``ipp_lat``, ``ipp_lon``, ``mapping``,
    ``stec_tecu``, ``elev_deg``. Optional:

    * ``ipp2_lat``, ``ipp2_lon``, ``mapping2``: a second pierce point added to
      the same observation (the incident leg of a reflection); NaN when absent.
    * ``scale``: factor on the modelled slant TEC (the share of the column a
      reflection crosses below the receiver); 1 when absent.
    * ``bias_id``: observations with the same non-empty id share one unknown
      bias (a receiver-day, or a GNSS-R track). Without the column the
      ``station`` column is used, as in version 1.0.0.
    * ``sigma``: observation error in TECU, used in the weights.
    """
    if start is None:
        start = pd.Timestamp(obs["time"].min()).floor("h")
    hidx = hour_index(pd.to_datetime(obs["time"]), start)
    keep = (hidx >= 0) & (hidx < hours)
    obs = obs.loc[keep].reset_index(drop=True)
    hidx = hidx[keep]
    n_obs = len(obs)

    n_nodes = grid.n_nodes
    n_vtec = n_nodes * hours
    groups = obs["bias_id"].astype(str) if "bias_id" in obs.columns else obs["station"].astype(str)
    if stations is not None and "bias_id" not in obs.columns:
        names = list(stations)
    else:
        names = sorted(g for g in groups.unique() if g)
    bias_index = {name: k for k, name in enumerate(names)}

    scale = obs["scale"].fillna(1.0).to_numpy(dtype=float) if "scale" in obs.columns else np.ones(n_obs)
    idx, wts = _bilinear_many(grid, obs["ipp_lat"].to_numpy(dtype=float), obs["ipp_lon"].to_numpy(dtype=float))
    vals = wts * (obs["mapping"].to_numpy(dtype=float) * scale)[:, None]
    rows = np.repeat(np.arange(n_obs), 4)
    cols = (hidx[:, None] * n_nodes + idx).ravel()
    vals = vals.ravel()
    if "ipp2_lat" in obs.columns:
        has2 = np.isfinite(obs["ipp2_lat"].to_numpy(dtype=float))
        k = np.flatnonzero(has2)
        if k.size:
            i2, w2 = _bilinear_many(grid, obs["ipp2_lat"].to_numpy(dtype=float)[k],
                                    obs["ipp2_lon"].to_numpy(dtype=float)[k])
            v2 = w2 * (obs["mapping2"].to_numpy(dtype=float)[k] * scale[k])[:, None]
            rows = np.concatenate([rows, np.repeat(k, 4)])
            cols = np.concatenate([cols, (hidx[k][:, None] * n_nodes + i2).ravel()])
            vals = np.concatenate([vals, v2.ravel()])
    g_idx = groups.map(bias_index)
    bk = np.flatnonzero(g_idx.notna().to_numpy())
    rows = np.concatenate([rows, bk])
    cols = np.concatenate([cols, n_vtec + g_idx.to_numpy()[bk].astype(int)])
    vals = np.concatenate([vals, np.ones(bk.size)])

    w_obs = observation_weights(obs, elevation_power, sigma_floor) if weights is None else np.asarray(weights)[keep]

    # spatial Laplacian on every hourly grid
    nlat, nlon = grid.shape
    lap_r, lap_c, lap_v = [], [], []
    r0 = n_obs
    for h in range(hours):
        off = h * n_nodes
        for i in range(nlat):
            for j in range(nlon):
                centre = off + i * nlon + j
                nb = [centre - nlon] * (i > 0) + [centre + nlon] * (i < nlat - 1) + \
                    [centre - 1] * (j > 0) + [centre + 1] * (j < nlon - 1)
                lap_r += [r0] * (len(nb) + 1)
                lap_c += [centre] + nb
                lap_v += [float(len(nb))] + [-1.0] * len(nb)
                r0 += 1
    n_lap = r0 - n_obs
    # first difference in time at every node
    t_rows = np.arange((hours - 1) * n_nodes)
    t_r = np.concatenate([r0 + t_rows, r0 + t_rows])
    t_c = np.concatenate([n_nodes + t_rows, t_rows])
    t_v = np.concatenate([np.ones(t_rows.size), -np.ones(t_rows.size)])
    n_rows = r0 + t_rows.size

    matrix = sp.csr_matrix(
        (np.concatenate([vals, lap_v, t_v]),
         (np.concatenate([rows, lap_r, t_r]), np.concatenate([cols, lap_c, t_c]))),
        shape=(n_rows, n_vtec + len(names)),
    )
    b_all = np.concatenate([obs["stec_tecu"].to_numpy(dtype=float), np.zeros(n_rows - n_obs)])
    w_all = np.concatenate([w_obs, np.full(n_lap, laplacian_weight), np.full(t_rows.size, time_weight)])
    sqrt_w = np.sqrt(w_all)
    solution = spla.lsqr(sp.diags(sqrt_w) @ matrix, sqrt_w * b_all, atol=1e-10, btol=1e-10, iter_lim=6000)[0]

    vtec = solution[:n_vtec].reshape(hours, nlat, nlon)
    bias = {name: float(solution[n_vtec + k]) for name, k in bias_index.items()}
    return {
        "grid": grid,
        "start": start,
        "hours": hours,
        "vtec": vtec,
        "receiver_bias_tecu": bias,
        "n_obs": n_obs,
    }


def sample_vtec(model: dict, lat, lon, hour: float) -> np.ndarray:
    """Bilinear VTEC at a fractional hour."""
    grid: Grid = model["grid"]
    lat = np.atleast_1d(np.asarray(lat, dtype=float))
    lon = np.atleast_1d(np.asarray(lon, dtype=float))
    hour = np.atleast_1d(np.asarray(hour, dtype=float))
    lat_b, lon_b, hour_b = np.broadcast_arrays(
        lat.reshape(-1, 1), lon.reshape(1, -1), hour.reshape(-1, 1)
    )
    h0 = np.clip(np.floor(hour_b).astype(int), 0, model["hours"] - 1)
    h1 = np.clip(h0 + 1, 0, model["hours"] - 1)
    frac = np.clip(hour_b - h0, 0.0, 1.0)
    out = np.empty(h0.shape)
    for k in range(h0.size):
        nodes, wts = bilinear_weights(grid, float(lat_b.flat[k]), float(lon_b.flat[k]))
        i, j = np.unravel_index(nodes, grid.shape)
        v0 = float(np.sum([model["vtec"][h0.flat[k], i[m], j[m]] * wts[m] for m in range(4)]))
        v1 = float(np.sum([model["vtec"][h1.flat[k], i[m], j[m]] * wts[m] for m in range(4)]))
        out.flat[k] = v0 * (1 - frac.flat[k]) + v1 * frac.flat[k]
    return out
