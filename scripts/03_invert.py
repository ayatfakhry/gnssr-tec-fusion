"""Regional VTEC inversion per day, scored against CODE final maps.

Usage:  python scripts/03_invert.py [--days 2024-05-10 ...]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gnssr_tec import ionex  # noqa: E402
from gnssr_tec.config import all_days, doy, load_config  # noqa: E402
from gnssr_tec.invert import Grid, invert  # noqa: E402


def load_day(cfg, day: str) -> pd.DataFrame:
    frames = []
    for path in sorted((cfg["data_root"] / "processed" / "ground" / day).glob("*.parquet")):
        frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame()
    frame = pd.concat(frames, ignore_index=True)
    frame["time"] = pd.to_datetime(frame["time"])
    return frame


def score(model: dict, gim: ionex.Ionex, cfg) -> pd.DataFrame:
    grid: Grid = model["grid"]
    lats, lons = grid.lats, grid.lons
    rows = []
    for h in range(model["hours"]):
        epoch = model["start"].to_pydatetime() + pd.Timedelta(hours=h)
        if epoch > gim.epochs[-1]:
            break
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        ref = np.asarray(gim.at(epoch, lat_grid, lon_grid), dtype=float)
        mine = model["vtec"][h]
        diff = mine - ref
        for i, lat in enumerate(lats):
            rows.append(
                {
                    "hour": h,
                    "lat": float(lat),
                    "bias": float(np.nanmean(diff[i])),
                    "rmse": float(np.sqrt(np.nanmean(diff[i] ** 2))),
                    "n": int(np.isfinite(diff[i]).sum()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config()
    grid = Grid(
        cfg["domain"]["lat_min"],
        cfg["domain"]["lat_max"],
        cfg["domain"]["lon_min"],
        cfg["domain"]["lon_max"],
        cfg["grid"]["dlat"],
        cfg["grid"]["dlon"],
    )
    out_dir = cfg["results_root"] / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    for day in args.days or all_days(cfg):
        frame = load_day(cfg, day)
        if frame.empty:
            print(f"[{day}] no ground tables", flush=True)
            continue
        stations = sorted(frame["station"].unique())
        print(f"[{day}] {len(frame)} observations from {len(stations)} stations", flush=True)
        model = invert(
            frame,
            grid,
            hours=24,
            stations=stations,
            laplacian_weight=cfg["inversion"]["laplacian_weight"],
            time_weight=cfg["inversion"]["time_smooth_weight"],
            elevation_power=cfg["inversion"]["elevation_weight_power"],
        )
        yyyy, ddd = day[:4], f"{doy(day):03d}"
        gim_path = sorted((cfg["data_root"] / "raw" / "code").glob(f"COD0OPSFIN_{yyyy}{ddd}*_GIM.INX.gz"))[0]
        gim = ionex.read_ionex(gim_path)
        table = score(model, gim, cfg)
        table["day"] = day
        table.to_csv(out_dir / f"inversion_score_{day}.csv", index=False)
        np.savez_compressed(
            cfg["data_root"] / "processed" / f"vtec_map_{day}.npz",
            vtec=model["vtec"],
            lats=grid.lats,
            lons=grid.lons,
            start=np.array([str(model["start"])]),
            bias=np.array([model["receiver_bias_tecu"]]),
        )
        pooled = float(np.sqrt((table.rmse**2 * table.n).sum() / table.n.sum()))
        print(f"[{day}] RMSE vs CODE (pooled over all nodes and hours): {pooled:.2f} TECU, "
              f"bias {table.bias.mean():+.2f} TECU", flush=True)


if __name__ == "__main__":
    main()
