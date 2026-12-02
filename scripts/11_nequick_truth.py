"""NeQuick-G slant TEC for the ground and GNSS-R rays of one study day.

Run this with the NeQuick virtualenv (numpy<2, package `nequick`), because the
JRC/ESA implementation pins numpy below 2 and the project itself does not:

    $NEQUICK_PYTHON scripts/11_nequick_truth.py --day 2024-05-05 --az 236.831641

The model is the Galileo NeQuick-G implementation from the JRC
(github.com/mgfernan/NeQuickJRC, MIT). It is driven by the effective ionisation
level Az, which can come either from F10.7 or from the Galileo
broadcast coefficients. Az is therefore a required argument: this script does
not invent a value for it.

Output: data/processed/nequick_stec_<day>.parquet with one row per observation
(kind = ground or gnssr, row = position in the frame file, stec_tecu), plus a
JSON sidecar recording Az, the model version and the epoch of every hour.

Geometry, matching truth3d: a ground ray runs from the receiver to a point at
20 200 km along the line of sight; a GNSS-R observation is the sum of the
incident leg (specular point to the 450 km shell) and the reflected leg
(specular point to the receiver altitude), as in gnssr_stec.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnssr_tec import geom, truth3d  # noqa: E402
from gnssr_tec.config import load_config  # noqa: E402


def ground_endpoints(frame: pd.DataFrame, top_km: float = truth3d.GPS_ALT_KM):
    """Far end of each ground ray, at ``top_km`` altitude, on the same sphere model as truth3d."""
    rec = truth3d._ecef(frame["rec_lat"].to_numpy(), frame["rec_lon"].to_numpy(), frame["rec_height_km"].to_numpy())
    east, north, up = geom.enu_basis(frame["rec_lat"].to_numpy(), frame["rec_lon"].to_numpy())
    el = np.radians(frame["elev_deg"].to_numpy())
    az = np.radians(frame["az_deg"].to_numpy())
    d = (np.cos(el) * np.sin(az))[:, None] * east + (np.cos(el) * np.cos(az))[:, None] * north + np.sin(el)[:, None] * up
    # extend the unit line of sight until it reaches top_km above the sphere
    b = np.sum(rec * d, axis=-1)
    c = np.sum(rec * rec, axis=-1) - (truth3d.R_EARTH_KM + top_km) ** 2
    s = -b + np.sqrt(np.clip(b * b - c, 0.0, None))
    far = rec + s[:, None] * d
    return truth3d._latlon(far)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--az", type=float, required=True,
                    help="effective ionisation level Az (sfu); from F10.7 or the Galileo broadcast coefficients")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows of each frame (smoke test)")
    a = ap.parse_args()

    from nequick import NeQuick  # imported here so the script fails clearly outside the venv

    cfg = load_config()
    day = a.day
    model = NeQuick(a.az, 0.0, 0.0)  # Az only: a0 = Az, a1 = a2 = 0 is the NeQuick-G convention
    start = pd.Timestamp(day)

    frames = sorted((cfg["data_root"] / "processed" / "ground" / day).glob("*.parquet"))
    ground = pd.concat([pd.read_parquet(p) for p in frames], ignore_index=True)
    ground["time"] = pd.to_datetime(ground["time"])
    if a.limit:
        ground = ground.iloc[: a.limit]

    refl = pd.read_parquet(cfg["data_root"] / "processed" / f"geometry_{cfg['geometry_day']}.parquet")
    refl = refl[cfg["domain_obj"].contains(refl["sp_lat"], refl["sp_lon"])].reset_index(drop=True)
    if a.limit:
        refl = refl.iloc[: a.limit]

    out_rows = []
    for kind, frame in (("ground", ground), ("gnssr", refl)):
        if kind == "ground":
            far_lat, far_lon, far_h = ground_endpoints(frame)
            src_lat, src_lon, src_h = (frame["rec_lat"].to_numpy(), frame["rec_lon"].to_numpy(),
                                       frame["rec_height_km"].to_numpy())
        for i in range(len(frame)):
            t = start + pd.Timedelta(seconds=float((pd.Timestamp(frame["time"].iloc[i]) -
                                                    pd.Timestamp(frame["time"].iloc[0])).total_seconds()))
            epoch = dt.datetime(t.year, t.month, t.day, t.hour, t.minute, t.second)
            if kind == "ground":
                stec = model.compute_stec(epoch, float(src_lon[i]), float(src_lat[i]), 1e3 * float(src_h[i]),
                                          float(far_lon[i]), float(far_lat[i]), 1e3 * float(far_h[i]))
            else:
                slat, slon = float(frame["sp_lat"].iloc[i]), float(frame["sp_lon"].iloc[i])
                inc = model.compute_stec(epoch, slon, slat, 0.0, float(frame["ipp_inc_lon"].iloc[i]),
                                         float(frame["ipp_inc_lat"].iloc[i]), 1e3 * cfg["iono_shell_height_km"])
                ref = model.compute_stec(epoch, slon, slat, 0.0, float(frame["ipp_ref_lon"].iloc[i]),
                                         float(frame["ipp_ref_lat"].iloc[i]), 1e3 * float(frame["shell_ref_km"].iloc[i]))
                stec = inc + ref
            out_rows.append((kind, i, float(stec)))

    out = pd.DataFrame(out_rows, columns=["kind", "row", "stec_tecu"])
    path = cfg["data_root"] / "processed" / f"nequick_stec_{day}.parquet"
    out.to_parquet(path, index=False)
    side = {"day": day, "az": a.az, "model": "NeQuick-G (JRC, PyPI nequick 1.0.0)",
            "n_ground": int((out.kind == "ground").sum()), "n_gnssr": int((out.kind == "gnssr").sum()),
            "generated": dt.datetime.utcnow().isoformat() + "Z"}
    path.with_suffix(".json").write_text(json.dumps(side, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(side))
    print(out.groupby("kind")["stec_tecu"].describe().round(2).to_string())


if __name__ == "__main__":
    main()
