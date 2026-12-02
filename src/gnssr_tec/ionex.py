"""Reader and interpolator for IONEX vertical-TEC maps (CODE final GIMs).

The parser follows the IONEX 1.0 specification as written by CODE: maps on a
regular latitude/longitude grid, one map per epoch, TEC in units of
``10**exponent`` TECU.
"""

from __future__ import annotations

import datetime as dt
import gzip
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np

_EPOCH_LABEL = "EPOCH OF CURRENT MAP"
_END_LABEL = "END OF HEADER"


@dataclass
class Ionex:
    """A set of VTEC maps on a common grid."""

    epochs: list[dt.datetime]
    vtec: np.ndarray  # shape (n_epochs, n_lat, n_lon), TECU
    lat: np.ndarray  # degrees, north to south as stored
    lon: np.ndarray  # degrees
    height_km: float
    exponent: int
    rms: np.ndarray | None = None
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ access
    def grid(self):
        return np.meshgrid(self.lat, self.lon, indexing="ij")

    def at(self, time, lat, lon, wrap_lon: bool = True) -> np.ndarray:
        """Bilinear VTEC in space and linear interpolation in time.

        Parameters are broadcast element-wise: ``at(t, [30, 40], [10, 20])``
        returns two values, not a grid.
        """
        times = np.atleast_1d(np.asarray(time, dtype="datetime64[s]"))
        hours = np.array(
            [
                (np.datetime64(t, "s").astype(object) - self.epochs[0]).total_seconds() / 3600.0
                for t in times
            ]
        )
        hours_b, lat_b, lon_b = np.broadcast_arrays(
            hours, np.asarray(lat, dtype=float), np.asarray(lon, dtype=float)
        )
        step = (self.epochs[1] - self.epochs[0]).total_seconds() / 3600.0
        idx = np.clip(np.floor(hours_b / step).astype(int), 0, len(self.epochs) - 2)
        frac = np.clip(hours_b / step - idx, 0.0, 1.0)

        if wrap_lon:
            lon_b = (lon_b + 180.0) % 360.0 - 180.0
        lat_b = np.clip(lat_b, self.lat.min(), self.lat.max())

        i, ty = self._index(self.lat, lat_b)
        j, tx = self._index(self.lon, lon_b)
        w00 = (1 - ty) * (1 - tx)
        w01 = (1 - ty) * tx
        w10 = ty * (1 - tx)
        w11 = ty * tx
        vtec = self.vtec
        v0 = (
            vtec[idx, i, j] * w00
            + vtec[idx, i, j + 1] * w01
            + vtec[idx, i + 1, j] * w10
            + vtec[idx, i + 1, j + 1] * w11
        )
        v1 = (
            vtec[idx + 1, i, j] * w00
            + vtec[idx + 1, i, j + 1] * w01
            + vtec[idx + 1, i + 1, j] * w10
            + vtec[idx + 1, i + 1, j + 1] * w11
        )
        return v0 * (1.0 - frac) + v1 * frac

    @staticmethod
    def _index(axis: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Lower index and interpolation fraction along one grid axis."""
        if axis[0] > axis[-1]:
            i = np.searchsorted(-axis, -value, side="right") - 1
        else:
            i = np.searchsorted(axis, value, side="right") - 1
        i = np.clip(i, 0, len(axis) - 2)
        lo, hi = axis[i], axis[i + 1]
        frac = np.where(hi == lo, 0.0, (value - lo) / (hi - lo))
        return i, np.clip(frac, 0.0, 1.0)


def _read_text(path: pathlib.Path) -> list[str]:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", errors="replace") as handle:
            return handle.read().splitlines()
    return path.read_text(errors="replace").splitlines()


def read_ionex(path: str | pathlib.Path) -> Ionex:
    """Parse an IONEX file into :class:`Ionex`."""
    path = pathlib.Path(path)
    lines = _read_text(path)

    meta: dict = {}
    n_maps_header = None
    exponent = -1
    height = 450.0
    lat_axis = lon_axis = None
    n_lat = n_lon = None

    i = 0
    for i, line in enumerate(lines):
        label = line[60:].strip()
        if label == "EXPONENT":
            exponent = int(line[:6])
        elif label == "HGT1 / HGT2 / DHGT":
            height = float(line.split()[0])
        elif label == "LAT1 / LAT2 / DLAT":
            lat1, lat2, dlat = (float(v) for v in line.split()[:3])
            lat_axis = lat1 + dlat * np.arange(int(round((lat2 - lat1) / dlat)) + 1)
        elif label == "LON1 / LON2 / DLON":
            lon1, lon2, dlon = (float(v) for v in line.split()[:3])
            lon_axis = lon1 + dlon * np.arange(int(round((lon2 - lon1) / dlon)) + 1)
        elif label == "END OF HEADER":
            break

    if lat_axis is None or lon_axis is None:
        raise ValueError(f"{path}: grid axes not found in header")
    n_lat, n_lon = len(lat_axis), len(lon_axis)

    epochs: list[dt.datetime] = []
    maps: list[np.ndarray] = []
    rmss: list[np.ndarray] = []

    i += 1
    while i < len(lines):
        line = lines[i]
        if line.rstrip().endswith(_EPOCH_LABEL):
            parts = line[:60].split()
            epochs.append(dt.datetime(*[int(p) for p in parts[:6]]))
            i += 1
            block = np.full((n_lat, n_lon), np.nan)
            while i < len(lines) and lines[i].rstrip().endswith("LAT/LON1/LON2/DLON/H"):
                head = lines[i]
                lat0 = float(re.findall(r"-?\d+\.\d+", head[:16])[0])
                row = int(round((lat0 - lat_axis[0]) / (lat_axis[1] - lat_axis[0])))
                i += 1
                values: list[int] = []
                while i < len(lines) and len(values) < n_lon:
                    chunk = [int(v) for v in re.findall(r"-?\d+", lines[i][:80])]
                    values.extend(chunk[: n_lon - len(values)])
                    i += 1
                tec = np.array(values[:n_lon], dtype=float)
                tec[tec == 9999] = np.nan
                block[row, :] = tec * 10.0**exponent
            maps.append(block)
            if n_maps_header is not None and len(maps) >= n_maps_header:
                break
        elif line.rstrip().endswith("START OF RMS MAP"):
            break
        else:
            i += 1

    if not maps:
        raise ValueError(f"{path}: no maps found")

    return Ionex(
        epochs=epochs,
        vtec=np.stack(maps),
        lat=lat_axis,
        lon=lon_axis,
        height_km=height,
        exponent=exponent,
        rms=np.stack(rmss) if rmss else None,
        meta=meta,
    )
