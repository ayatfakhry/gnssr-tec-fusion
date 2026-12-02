"""the geometry study control: real geometry at the TLE sampling density.

The real L1 files give 67,871 GNSS-R observations per day in 297 tracks; the TLE
propagation gave 8,117 in 557 tracks. Two things therefore differ between the two
runs, the positions and the sampling. This run keeps the real positions and thins
the observations to the TLE density (every 16th sample of the geometry file, about
8,500 observations), so the geometry effect can be read off on its own.

Settings: block A (v1 baseline) and block D (correct hmF2) for all four networks,
both days, five realisations, white 3 TECU. Output
`results/tables/fusion_v2_realgeom_matched.csv`.

Resumable and chunked like the other sweep drivers.

Usage:  python scripts/22_realgeom_matched_density.py [--budget-seconds 700] [--realisations 5]
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "fusion_v2_realgeom_matched.csv"
DAYS = ["2024-05-05", "2024-05-10"]
NETWORKS = ["all", "no_africa_mideast", "sparse6", "sparse3"]
HMF2 = {"2024-05-05": 320.0, "2024-05-10": 380.0}
STRIDE = 16  # 135,742 / 16 ~ 8,500 observations, close to the TLE 8,117
KEY = ["day", "network", "truth", "observable", "track_bias", "weighting",
       "white_tecu", "track_tecu", "assumed_hmf2_km"]


def settings(day: str) -> list[dict]:
    out = [dict(network="all", truth="thinshell", observable="v1", track_bias="none",
                weighting="equal", assumed=None)]
    for net in NETWORKS:
        out.append(dict(network=net, truth="chapman3d", observable="differential",
                        track_bias="none", weighting="sigma", assumed=HMF2[day]))
    return out


def done_counts() -> dict:
    if not OUT.exists():
        return {}
    return pd.read_csv(OUT).groupby(KEY).size().to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=float, default=700.0)
    ap.add_argument("--realisations", type=int, default=5)
    a = ap.parse_args()
    started = time.time()
    done = done_counts()
    for day in DAYS:
        geom = f"geometry_cygnss_{day}.parquet"
        for s in settings(day):
            key = (day, s["network"], s["truth"], s["observable"], s["track_bias"],
                   s["weighting"], 3.0, 0.0, float(s["assumed"]) if s["assumed"] else 350.0)
            if done.get(key, 0) >= a.realisations:
                continue
            if time.time() - started > a.budget_seconds:
                print(f"budget spent after {time.time() - started:.0f} s", flush=True)
                return
            cmd = [sys.executable, "scripts/04_fusion.py", "--day", day, "--network", s["network"],
                   "--truth", s["truth"], "--observable", s["observable"],
                   "--track-bias", s["track_bias"], "--weighting", s["weighting"],
                   "--white", "3", "--track", "0",
                   "--realisations", str(a.realisations),
                   "--gnssr-stride", str(STRIDE),
                   "--out", OUT.name, "--geometry-file", geom]
            if s["assumed"]:
                cmd += ["--assumed-hmf2", str(s["assumed"])]
            print("RUN", " ".join(cmd[2:]), flush=True)
            subprocess.run(cmd, check=True, cwd=ROOT)
    print("matched-density control complete", flush=True)


if __name__ == "__main__":
    main()
