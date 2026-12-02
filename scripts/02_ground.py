"""Build the ground observation tables from downloaded RINEX files.

Usage:  python scripts/02_ground.py [--days 2024-05-10 ...] [--workers 4]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gnssr_tec import ground, osb  # noqa: E402
from gnssr_tec.config import all_days, doy, load_config  # noqa: E402
from gnssr_tec.stec import _K  # noqa: E402


def build_one(args) -> str:
    cfg, day, station, dcb = args
    raw = cfg["data_root"] / "raw" / "rinex" / day
    obs = next(raw.glob(f"{station}*_30S_MO.rnx"), None)
    nav = next(raw.glob(f"{station}*_MN.rnx.gz"), None)
    if obs is None or nav is None:
        return f"[{day}] {station}: no files"
    out = cfg["data_root"] / "processed" / "ground" / day / f"{station}.parquet"
    if out.exists():
        return f"[{day}] {station}: cached"
    try:
        frame = ground.station_observations(obs, nav, cfg, station, day, dcb)
    except Exception as exc:
        return f"[{day}] {station}: failed ({exc})"
    if frame.empty:
        return f"[{day}] {station}: empty"
    ground.save_station_table(frame, cfg, day, station)
    return f"[{day}] {station}: {len(frame)} observations"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="*", default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config()
    days = args.days or all_days(cfg)

    for day in days:
        code_dir = cfg["data_root"] / "raw" / "code"
        yyyy, ddd = day[:4], f"{doy(day):03d}"
        osb_files = sorted(code_dir.glob(f"COD0OPSFIN_{yyyy}{ddd}*_OSB.BIA.gz"))
        dcb = {}
        if osb_files:
            dcb = osb.satellite_dcb_tecu(osb.read_osb(osb_files[0]), _K)
        raw = cfg["data_root"] / "raw" / "rinex" / day
        stations = sorted({p.name[:4] for p in raw.glob("*_30S_MO.rnx")})
        if not stations:
            print(f"[{day}] no observation files", flush=True)
            continue
        jobs = [(cfg, day, station, dcb) for station in stations]
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            for message in pool.map(build_one, jobs):
                print(message, flush=True)


if __name__ == "__main__":
    main()
