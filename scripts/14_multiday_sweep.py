"""Multi-day extension of the v2 sweep (the multi-day extension, addendum H6).

Same settings, same order and same realisation count as
`scripts/run_sweep_resume.py` (the command sequence of
`scripts/run_fusion_sweep.sh`), for the four days that were already fixed in
`config/config.yaml` and not yet run. Rows go to
`results/tables/fusion_v2_multiday.csv`; the study-day file is never touched.

Block D uses the layer height of the day's class from `config/config.yaml`
(`ionosphere.hmf2_storm_km` 380 for a storm day, `ionosphere.hmf2_km` 320 for a
quiet day), which is how the two study days were treated.

Resumable: settings whose rows are already in the output are skipped, so the
driver can be called repeatedly with a time budget.

Usage:  python scripts/14_multiday_sweep.py [--budget-seconds 100] [--realisations 5]
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_sweep_resume import KEY, WHITES  # noqa: E402

OUT = ROOT / "results" / "tables" / "fusion_v2_multiday.csv"
DAYS = ["2024-05-11", "2024-10-05", "2024-10-10", "2024-10-11"]
HMF2 = {"2024-05-11": 380.0, "2024-10-05": 320.0, "2024-10-10": 380.0, "2024-10-11": 380.0}


def blocks(day: str) -> list[dict]:
    out = [dict(network="all", truth="thinshell", observable="v1", track_bias="none",
                weighting="equal", whites=WHITES, tracks=[0], assumed=None)]
    for net in ("all", "no_africa_mideast", "sparse6", "sparse3"):
        out.append(dict(network=net, truth="chapman3d", observable="differential",
                        track_bias="estimate", weighting="sigma", whites=WHITES,
                        tracks=[0, 30], assumed=None))
        out.append(dict(network=net, truth="chapman3d", observable="differential",
                        track_bias="none", weighting="sigma", whites=WHITES,
                        tracks=[0, 10, 30], assumed=None))
        out.append(dict(network=net, truth="chapman3d", observable="differential",
                        track_bias="none", weighting="sigma", whites=WHITES,
                        tracks=[0], assumed=HMF2[day]))
    return out


def done_keys() -> dict:
    if not OUT.exists():
        return {}
    return {k: v for k, v in pd.read_csv(OUT).groupby(KEY).size().items()}


def priority_blocks(day: str) -> list[dict]:
    """The settings H6 is evaluated on, so a partial run still answers it.

    Same commands as `blocks`, restricted to white 3 TECU: block A (all
    stations), then blocks C and D for every network. Nothing here is outside
    the pre-registered design; it only decides which rows are computed first.
    """
    out = [dict(network="all", truth="thinshell", observable="v1", track_bias="none",
                weighting="equal", whites=[3.0], tracks=[0], assumed=None)]
    for net in ("all", "no_africa_mideast", "sparse6", "sparse3"):
        for track in (0, 10, 30):
            out.append(dict(network=net, truth="chapman3d", observable="differential",
                            track_bias="none", weighting="sigma", whites=[3.0],
                            tracks=[track], assumed=None))
        out.append(dict(network=net, truth="chapman3d", observable="differential",
                        track_bias="none", weighting="sigma", whites=[3.0],
                        tracks=[0], assumed=HMF2[day]))
    return out


def run_block(day, b, track, missing, realisations, out) -> None:
    cmd = [sys.executable, "scripts/04_fusion.py", "--day", day,
           "--network", b["network"], "--truth", b["truth"],
           "--observable", b["observable"], "--track-bias", b["track_bias"],
           "--weighting", b["weighting"],
           "--white", *[str(w) for w in missing],
           "--track", str(track), "--realisations", str(realisations),
           "--out", out.name]
    if b["assumed"]:
        cmd += ["--assumed-hmf2", str(b["assumed"])]
    print("RUN", " ".join(cmd[2:]), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=float, default=100.0)
    ap.add_argument("--realisations", type=int, default=5)
    ap.add_argument("--max-whites", type=int, default=3)
    ap.add_argument("--priority-first", action="store_true",
                    help="run the H6 settings (white 3 TECU) before the rest of the grid")
    a = ap.parse_args()
    started = time.time()
    done = done_keys()
    passes = [priority_blocks, blocks] if a.priority_first else [blocks]
    for make in passes:
      for day in DAYS:
        for b in make(day):
            for track in b["tracks"]:
                missing = []
                for white in b["whites"]:
                    key = (day, b["network"], b["truth"], b["observable"], b["track_bias"],
                           b["weighting"], float(white), float(track),
                           float(b["assumed"]) if b["assumed"] else 350.0)
                    if done.get(key, 0) < a.realisations:
                        missing.append(white)
                if not missing:
                    continue
                missing = missing[: a.max_whites]
                if time.time() - started > a.budget_seconds:
                    print(f"budget spent after {time.time() - started:.0f} s", flush=True)
                    return
                run_block(day, b, track, missing, a.realisations, OUT)
    print("multiday sweep complete", flush=True)


if __name__ == "__main__":
    main()
