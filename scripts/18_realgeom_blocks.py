"""the geometry study: the same fusion settings with the real CYGNSS geometry.

The settings are the ones the pre-registered design uses at white error 3 TECU
(block A, and blocks C and D for every network), for the two days that have
Level 1 files. The only change against `results/tables/fusion_v2_runs.csv` is
the geometry: specular points from the CYGNSS L1 v3.2 files instead of the TLE
propagation. Output goes to `results/tables/fusion_v2_realgeom.csv`, so the TLE
results are kept beside it.

Resumable and chunked like the other sweep drivers.

Usage:  python scripts/18_realgeom_blocks.py [--budget-seconds 100] [--realisations 5]
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "fusion_v2_realgeom.csv"
DAYS = ["2024-05-05", "2024-05-10"]
NETWORKS = ["all", "no_africa_mideast", "sparse6", "sparse3"]
HMF2 = {"2024-05-05": 320.0, "2024-05-10": 380.0}
KEY = ["day", "network", "truth", "observable", "track_bias", "weighting",
       "white_tecu", "track_tecu", "assumed_hmf2_km"]


def settings(day: str) -> list[dict]:
    out = [dict(network="all", truth="thinshell", observable="v1", track_bias="none",
                weighting="equal", track=0.0, assumed=None)]
    for net in NETWORKS:
        out.append(dict(network=net, truth="chapman3d", observable="differential",
                        track_bias="none", weighting="sigma", track=0.0, assumed=None))
        out.append(dict(network=net, truth="chapman3d", observable="differential",
                        track_bias="none", weighting="sigma", track=0.0, assumed=HMF2[day]))
    return out


def done_keys() -> dict:
    if not OUT.exists():
        return {}
    return {k: v for k, v in pd.read_csv(OUT).groupby(KEY).size().items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=float, default=100.0)
    ap.add_argument("--realisations", type=int, default=5)
    a = ap.parse_args()
    started = time.time()
    done = done_keys()
    for day in DAYS:
        geom = f"geometry_cygnss_{day}.parquet"
        for s in settings(day):
            key = (day, s["network"], s["truth"], s["observable"], s["track_bias"],
                   s["weighting"], 3.0, float(s["track"]),
                   float(s["assumed"]) if s["assumed"] else 350.0)
            if done.get(key, 0) >= a.realisations:
                continue
            if time.time() - started > a.budget_seconds:
                print(f"budget spent after {time.time() - started:.0f} s", flush=True)
                return
            cmd = [sys.executable, "scripts/04_fusion.py", "--day", day, "--network", s["network"],
                   "--truth", s["truth"], "--observable", s["observable"],
                   "--track-bias", s["track_bias"], "--weighting", s["weighting"],
                   "--white", "3", "--track", str(s["track"]),
                   "--realisations", str(a.realisations),
                   "--out", OUT.name, "--geometry-file", geom]
            if s["assumed"]:
                cmd += ["--assumed-hmf2", str(s["assumed"])]
            print("RUN", " ".join(cmd[2:]), flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT)
    print("real-geometry blocks complete", flush=True)


if __name__ == "__main__":
    main()
