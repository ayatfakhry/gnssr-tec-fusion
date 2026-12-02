"""Download every input the study needs for the configured days.

Usage:  python scripts/01_fetch.py [--days 2024-05-10 ...] [--stations NICO ...]
"""

from __future__ import annotations

import argparse
import concurrent.futures
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gnssr_tec import acquire  # noqa: E402
from gnssr_tec.config import all_days, load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", nargs="*", default=None)
    parser.add_argument("--stations", nargs="*", default=None)
    args = parser.parse_args()

    cfg = load_config()
    days = args.days or all_days(cfg)
    stations = args.stations or cfg["stations"]

    for day in days:
        print(f"[{day}] listing archives", flush=True)
        available = acquire.station_obs_files(cfg, day)
        print(f"[{day}] {len(available)} stations in the archives", flush=True)
        def work(station: str) -> str:
            try:
                got = acquire.fetch_station_day(cfg, day, station, available)
            except Exception as exc:  # one station failing is not fatal
                return f"[{day}] {station}: download failed ({exc})"
            if got is None:
                return f"[{day}] {station}: not in the archive"
            obs_gz, _ = got
            try:
                acquire.decompress_obs(obs_gz)
            except Exception as exc:
                return f"[{day}] {station}: decompression failed ({exc})"
            return f"[{day}] {station}: ok"

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for message in pool.map(work, stations):
                print(message, flush=True)
        gim, osb = acquire.fetch_code_products(cfg, day)
        print(f"[{day}] CODE maps {gim.name}, biases {osb.name if osb else 'missing'}", flush=True)

    acquire.fetch_tles(cfg, cfg["cygnss_norad"])
    acquire.fetch_kp(cfg)
    print("done", flush=True)


if __name__ == "__main__":
    main()
