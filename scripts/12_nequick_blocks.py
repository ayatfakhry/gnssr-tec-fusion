"""Blocks B-D with the NeQuick-G truth (the NeQuick-G truth study).

Same settings as the chapman3d blocks in scripts/run_fusion_sweep.sh, with
truth="nequick": the truth slant TEC comes from the NeQuick-G model driven by the
day's F10.7, integrated along the same ground and GNSS-R rays. CODE stays the
scoring reference, so the metrics are comparable with the chapman3d table.

Block D under a NeQuick truth keeps the config's 350 km assumption on the
inversion side: NeQuick has no single layer height to hand it as an oracle, and
pretending otherwise would be an invented number. That limitation is reported
with the results.

Resumable and chunked, like scripts/09_hmf2_blockD.py.

Usage:  python scripts/12_nequick_blocks.py [--budget-seconds 100] [--realisations 5]
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tables" / "fusion_v2_nequick.csv"
WHITES = [1, 3, 10, 30, 100]
DAYS = ["2024-05-10", "2024-05-05"]
NETWORKS = ["all", "sparse6"]
KEY = ["day", "network", "block", "track_tecu"]


def blocks() -> list[dict]:
    out = []
    for track in (0, 30):  # block B: track bias estimated, sigma weighting
        out.append(dict(block="B", track_bias="estimate", track=track, assumed=None))
    for track in (0, 10, 30):  # block C: no track bias, sigma weighting
        out.append(dict(block="C", track_bias="none", track=track, assumed=None))
    out.append(dict(block="D", track_bias="none", track=0, assumed=350.0))  # block D
    return out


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
    need = a.realisations * len(WHITES)
    for day in DAYS:
        for net in NETWORKS:
            for b in blocks():
                key = (day, net, b["block"], float(b["track"]))
                if done.get(key, 0) >= need:
                    continue
                if time.time() - started > a.budget_seconds:
                    print(f"budget spent after {time.time() - started:.0f} s", flush=True)
                    return
                if True:
                    cmd = [sys.executable, "scripts/04_fusion.py", "--day", day, "--network", net,
                           "--truth", "nequick", "--observable", "differential",
                           "--track-bias", b["track_bias"], "--weighting", "sigma",
                           "--white", *[str(w) for w in WHITES], "--track", str(b["track"]),
                           "--realisations", str(a.realisations), "--block", b["block"],
                           "--out", OUT.name]
                    if b["assumed"] is not None:
                        cmd += ["--assumed-hmf2", str(b["assumed"])]
                    print("RUN", b["block"], " ".join(cmd[2:]), flush=True)
                    subprocess.run(cmd, check=True, cwd=ROOT)
    print("nequick blocks complete", flush=True)


if __name__ == "__main__":
    main()
