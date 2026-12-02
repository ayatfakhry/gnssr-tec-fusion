"""Block D with measured layer height (the layer-height block).

Two runs per network and noise level, identical in every other respect:

  (a) truth = measured hmF2 field, inversion assumes the climatological 350 km;
  (b) truth = measured hmF2 field, inversion assumes the measured field plus 20 km
      of Gaussian error, which is what an operator would actually have.

The difference between (a) and (b) is the value of knowing the layer height. The
truth is the same in both, so the comparison is clean: only the assumption moves.

Resumable and chunked: rows already in the output CSV are skipped, and the run
stops when its time budget is spent, so a long sweep can be split across calls
without changing what is run. The command for every setting is printed.

Usage:  python scripts/09_hmf2_blockD.py [--budget-seconds 100] [--realisations 5]
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "fusion_v2_hmf2.csv"
WHITES = [1, 3, 10, 30, 100]
NETWORKS = ["all", "no_africa_mideast", "sparse6", "sparse3"]
DAYS = ["2024-05-10", "2024-05-05"]
KEY = ["day", "network", "white_tecu", "assumed_hmf2_source", "assumed_hmf2_noise_km"]

ASSUMPTIONS = [
    dict(label="constant350", assumed_field="none", noise=0.0),
    dict(label="measured+20km", assumed_field="measured", noise=20.0),
]


def done_counts() -> dict:
    if not OUT.exists():
        return {}
    frame = pd.read_csv(OUT)
    return frame.groupby(KEY).size().to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=float, default=100.0)
    ap.add_argument("--realisations", type=int, default=5)
    a = ap.parse_args()
    started = time.time()
    done = done_counts()
    for day in DAYS:
        for net in NETWORKS:
            for asm in ASSUMPTIONS:
                for white in WHITES:
                    key = (day, net, float(white), asm["assumed_field"], asm["noise"])
                    if done.get(key, 0) >= a.realisations:
                        continue
                    if time.time() - started > a.budget_seconds:
                        print(f"budget spent after {time.time() - started:.0f} s", flush=True)
                        return
                    cmd = [sys.executable, "scripts/04_fusion.py", "--day", day, "--network", net,
                           "--truth", "chapman3d", "--observable", "differential",
                           "--track-bias", "none", "--weighting", "sigma",
                           "--white", str(white), "--track", "0",
                           "--realisations", str(a.realisations),
                           "--truth-hmf2-field", "measured",
                           "--assumed-hmf2-field", asm["assumed_field"],
                           "--assumed-hmf2-noise", str(asm["noise"]),
                           "--out", OUT.name]
                    if asm["assumed_field"] == "none":
                        cmd += ["--assumed-hmf2", "350"]
                    print("RUN", " ".join(cmd[2:]), flush=True)
                    subprocess.run(cmd, check=True, cwd=ROOT)
    print("block D complete", flush=True)


if __name__ == "__main__":
    main()
