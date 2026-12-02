"""Run the v2 sweep in resumable chunks, without changing the design.

`run_fusion_sweep.sh` deletes its output file at the start and runs every block in
one process, so an interrupted run loses everything. This driver issues the same
settings in the same order, skipping the settings whose rows are already in
`results/tables/fusion_v2_runs.csv`, and stops when its time budget is spent.

Usage:  python scripts/run_sweep_resume.py [--budget-seconds 85] [--realisations 5]
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT_DEFAULT = ROOT / "results" / "tables" / "fusion_v2_runs.csv"
OUT = OUT_DEFAULT
WHITES = [1, 3, 10, 30, 100]

KEY = ["day", "network", "truth", "observable", "track_bias", "weighting",
       "white_tecu", "track_tecu", "assumed_hmf2_km"]


def blocks(day: str) -> list[dict]:
    """The command sequence of scripts/run_fusion_sweep.sh, in order."""
    out = [dict(day=day, network="all", truth="thinshell", observable="v1",
                track_bias="none", weighting="equal", whites=WHITES, tracks=[0],
                assumed=None)]
    hmf2 = 380 if day == "2024-05-10" else 320
    for net in ("all", "no_africa_mideast", "sparse6", "sparse3"):
        out.append(dict(day=day, network=net, truth="chapman3d", observable="differential",
                        track_bias="estimate", weighting="sigma", whites=WHITES, tracks=[0, 30],
                        assumed=None))
        out.append(dict(day=day, network=net, truth="chapman3d", observable="differential",
                        track_bias="none", weighting="sigma", whites=WHITES, tracks=[0, 10, 30],
                        assumed=None))
        out.append(dict(day=day, network=net, truth="chapman3d", observable="differential",
                        track_bias="none", weighting="sigma", whites=WHITES, tracks=[0],
                        assumed=hmf2))
    return out


def done_keys() -> dict:
    if not OUT.exists():
        return {}
    frame = pd.read_csv(OUT)
    return {k: v for k, v in frame.groupby(KEY).size().items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=float, default=85.0)
    ap.add_argument("--realisations", type=int, default=5)
    ap.add_argument("--max-whites", type=int, default=3)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()

    global OUT
    if a.shards > 1:
        OUT = ROOT / "results" / "tables" / f"fusion_v2_runs_part{a.shard}.csv"

    started = time.time()
    done = done_keys()
    index = -1
    for day in ("2024-05-10", "2024-05-05"):
        for block in blocks(day):
            for track in block["tracks"]:
                index += 1
                if index % a.shards != a.shard:
                    continue
                missing = []
                for white in block["whites"]:
                    key = (block["day"], block["network"], block["truth"], block["observable"],
                           block["track_bias"], block["weighting"], float(white), float(track),
                           float(block["assumed"]) if block["assumed"] else 350.0)
                    if done.get(key, 0) < a.realisations:
                        missing.append(white)
                if not missing:
                    continue
                missing = missing[: a.max_whites]
                if time.time() - started > a.budget_seconds:
                    print(f"budget spent after {time.time() - started:.0f} s", flush=True)
                    return
                cmd = [sys.executable, "scripts/04_fusion.py", "--day", block["day"],
                       "--network", block["network"], "--truth", block["truth"],
                       "--observable", block["observable"], "--track-bias", block["track_bias"],
                       "--weighting", block["weighting"], "--white", *[str(w) for w in missing],
                       "--track", str(track), "--realisations", str(a.realisations)]
                if a.shards > 1:
                    cmd += ["--out", f"fusion_v2_runs_part{a.shard}.csv"]
                if block["assumed"]:
                    cmd += ["--assumed-hmf2", str(block["assumed"])]
                print("RUN", " ".join(cmd[2:]), flush=True)
                subprocess.run(cmd, check=True, cwd=ROOT)
    print("sweep complete", flush=True)


if __name__ == "__main__":
    main()
