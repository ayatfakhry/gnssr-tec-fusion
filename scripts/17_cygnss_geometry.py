"""Specular-point geometry for the study days from the real CYGNSS Level 1 files.

This is the geometry study, option 1: instead of propagating TLEs, take the specular
point, the transmitter and the receiver positions straight out of the L1 v3.2
netCDF files, so the geometry is the one the instrument actually flew.

The output has the same columns as `data/processed/geometry_<day>.parquet` plus
`source` (always "cygnss_l1_v3.2"), `ddm_snr_db` and `quality_flags`, so the
fusion code can read either file.

The pierce points, elevations and mapping functions are computed with the same
`gnssr_tec.geom` calls and the same conventions as `gnssr_tec.spaceborne`
(the reflected leg is referred to min(shell, half the receiver altitude)).

Usage:  python scripts/17_cygnss_geometry.py [--days 2024-05-05 2024-05-10]
"""

from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import sys

import netCDF4 as nc
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnssr_tec import geom  # noqa: E402
from gnssr_tec.config import load_config  # noqa: E402

# Flags that disqualify a DDM for this use.  ocean_poor_overall_quality (1) is a
# composite of the ocean-retrieval checks and is deliberately not applied: the
# fusion uses land and coastal reflections, which that composite rejects.
DROP_FLAGS = {
    "black_body_ddm": 16,
    "ddmi_reconfigured": 32,
    "spacewire_crc_invalid": 64,
    "ddm_is_test_pattern": 128,
    "channel_idle": 256,
}
MAX_INCIDENCE_DEG = 65.0


def read_one(path: pathlib.Path, cfg: dict) -> pd.DataFrame:
    domain = cfg["domain_obj"]
    shell = float(cfg["iono_shell_height_km"])
    with nc.Dataset(path) as d:
        epoch = d.variables["ddm_timestamp_utc"].units.split(" since ")[1]
        e = epoch.strip()
        if "." in e:
            head, frac = e.split(".", 1)
            base = dt.datetime.fromisoformat(head) + dt.timedelta(seconds=float("0." + frac))
        else:
            base = dt.datetime.fromisoformat(e)
        t_off = np.ma.filled(d.variables["ddm_timestamp_utc"][:].astype(float), np.nan)
        time = np.array([base + dt.timedelta(seconds=float(s)) for s in t_off])

        sc = np.column_stack([np.ma.filled(d.variables[f"sc_pos_{a}"][:].astype(float), np.nan)
                              for a in "xyz"]) / 1000.0
        sp = np.stack([np.ma.filled(d.variables[f"sp_pos_{a}"][:].astype(float), np.nan)
                       for a in "xyz"], axis=-1) / 1000.0
        tx = np.stack([np.ma.filled(d.variables[f"tx_pos_{a}"][:].astype(float), np.nan)
                       for a in "xyz"], axis=-1) / 1000.0
        sp_lat = np.ma.filled(d.variables["sp_lat"][:].astype(float), np.nan)
        sp_lon = np.ma.filled(d.variables["sp_lon"][:].astype(float), np.nan)
        inc = np.ma.filled(d.variables["sp_inc_angle"][:].astype(float), np.nan)
        snr = np.ma.filled(d.variables["ddm_snr"][:].astype(float), np.nan)
        prn = np.ma.filled(d.variables["prn_code"][:].astype(int), -1)
        flags = np.ma.filled(d.variables["quality_flags"][:].astype(np.int64), 0)

    keep = (np.isfinite(sp_lat) & np.isfinite(sp_lon) & np.isfinite(inc)
            & (inc < MAX_INCIDENCE_DEG) & (snr > 0.0) & (prn > 0))
    for mask in DROP_FLAGS.values():
        keep &= (flags & mask) == 0
    keep &= (sp_lat >= domain.lat_min) & (sp_lat <= domain.lat_max)
    keep &= (sp_lon >= domain.lon_min) & (sp_lon <= domain.lon_max)

    idx = np.flatnonzero(keep)
    sample, channel = np.unravel_index(idx, sp_lat.shape)
    sp_g, tx_g = sp[sample, channel], tx[sample, channel]
    rec_g = sc[sample]

    el_inc, _ = geom.elevation_azimuth(sp_g, tx_g)
    ipp_inc = geom.shell_crossing(sp_g, tx_g, shell)
    ipp_inc_lat, ipp_inc_lon, _ = geom.ecef_to_geodetic(ipp_inc)

    _, _, alt_rec = geom.ecef_to_geodetic(rec_g)
    shell_ref = np.minimum(shell, 0.5 * alt_rec)
    el_ref, _ = geom.elevation_azimuth(sp_g, rec_g)
    ipp_ref = np.array([geom.shell_crossing(sp_g[k], rec_g[k], shell_ref[k]) for k in range(len(idx))])
    ipp_ref_lat, ipp_ref_lon, _ = geom.ecef_to_geodetic(ipp_ref)

    sat = path.name[:5].upper()
    return pd.DataFrame({
        "day": pd.Series(time[sample]).dt.strftime("%Y-%m-%d").to_numpy(),
        "time": time[sample],
        "receiver": sat,
        "gps_prn": [f"G{p:02d}" for p in prn[sample, channel]],
        "sp_lat": sp_lat[sample, channel],
        "sp_lon": sp_lon[sample, channel],
        "incidence_deg": inc[sample, channel],
        "ipp_inc_lat": ipp_inc_lat,
        "ipp_inc_lon": ipp_inc_lon,
        "ipp_ref_lat": ipp_ref_lat,
        "ipp_ref_lon": ipp_ref_lon,
        "elev_inc_deg": el_inc,
        "elev_ref_deg": el_ref,
        "mf_inc": geom.mapping_function(el_inc, shell),
        "mf_ref": geom.mapping_function(el_ref, shell_ref),
        "shell_ref_km": shell_ref,
        "source": "cygnss_l1_v3.2",
        "ddm_snr_db": snr[sample, channel],
        "quality_flags": flags[sample, channel],
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="*", default=["2024-05-05", "2024-05-10"])
    ap.add_argument("--limit-files", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config()
    for day in args.days:
        files = sorted((ROOT / "data" / "raw" / "cygnss" / day).glob("*.nc"))
        if args.limit_files:
            files = files[: args.limit_files]
        frames = []
        for path in files:
            frame = read_one(path, cfg)
            print(f"[{day}] {path.name[:5]}: {len(frame)} specular points", flush=True)
            frames.append(frame)
        out = pd.concat(frames, ignore_index=True).sort_values("time")
        target = ROOT / "data" / "processed" / f"geometry_cygnss_{day}.parquet"
        out.to_parquet(target, index=False)
        print(f"[{day}] wrote {target.name}: {len(out)} rows, "
              f"{out.receiver.nunique()} satellites", flush=True)


if __name__ == "__main__":
    main()
