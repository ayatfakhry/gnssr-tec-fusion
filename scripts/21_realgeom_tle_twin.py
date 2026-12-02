"""TLE twin of the real-geometry block C (the geometry study).

`scripts/18_realgeom_blocks.py` runs block C with the constant (day-value)
hmF2 truth and an assumed 350 km. The pre-registered sweep has no such row: its
block C uses the measured hmF2 field as truth. So the geometry comparison needs
its own TLE twin, identical in every setting except the geometry, written to
`results/tables/fusion_v2_tle_twin.csv`.

Resumable and chunked like the other sweep drivers.

Usage:  python scripts/21_realgeom_tle_twin.py [--budget-seconds 100] [--realisations 5]
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "fusion_v2_tle_twin.csv"
DAYS = ["2024-05-05", "2024-05-10"]
NETWORKS = ["all", "no_africa_mideast", "sparse6", "sparse3"]
KEY = ["day", "network", "truth", "observable", "track_bias", "weighting",
       "white_tecu", "track_tecu", "assumed_hmf2_km"]


def done_counts() -> dict:
    if not OUT.exists():
        return {}
    return pd.read_csv(OUT).groupby(KEY).size().to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=float, default=100.0)
    ap.add_argument("--realisations", type=int, default=5)
    a = ap.parse_args()
    started = time.time()
    done = done_counts()
    for day in DAYS:
        for net in NETWORKS:
            key = (day, net, "chapman3d", "differential", "none", "sigma", 3.0, 0.0, 350.0)
            if done.get(key, 0) >= a.realisations:
                continue
            if time.time() - started > a.budget_seconds:
                print(f"budget spent after {time.time() - started:.0f} s", flush=True)
                return
            cmd = [sys.executable, "scripts/04_fusion.py", "--day", day, "--network", net,
                   "--truth", "chapman3d", "--observable", "differential",
                   "--track-bias", "none", "--weighting", "sigma",
                   "--white", "3", "--track", "0",
                   "--realisations", str(a.realisations),
                   "--assumed-hmf2", "350",
                   "--block", "C",
                   "--out", OUT.name]
            print("RUN", " ".join(cmd[2:]), flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT)
    print("TLE twin complete", flush=True)


if __name__ == "__main__":
    main()
