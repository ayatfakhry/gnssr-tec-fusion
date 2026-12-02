"""the geometry study control: is the smaller real-geometry gain the geometry or the sampling?

Three configurations per setting, all white 3 TECU, five realisations:

  TLE           8,117 observations in 557 tracks (the propagation)
  REAL-full    67,871 observations in 297 tracks (every 2nd sample of the files)
  REAL-matched  8,484 observations in 306 tracks (every 16th sample)

If REAL-matched sits near REAL-full, the difference against TLE is the geometry.
If it moves toward TLE, the difference is the sampling density.

Writes `results/tables/realgeom_matched_summary.csv`.

Usage:  python scripts/23_matched_compare.py
"""

from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
GROUP = ["day", "network", "assumed_hmf2_km", "block"]
STATS = ["ground_rmse", "fused_rmse", "ground_rmse_gap", "fused_rmse_gap", "n_gnssr", "n_tracks"]


def block_of(truth: str, assumed) -> str:
    if truth == "thinshell":
        return "A"
    return "C" if float(assumed) == 350.0 else "D"


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["block"] = [block_of(t, a) for t, a in zip(df.truth, df.assumed_hmf2_km)]
    g = df.groupby(GROUP, as_index=False)[STATS].mean()
    g["gain_whole"] = 1.0 - g.fused_rmse / g.ground_rmse
    g["gain_gap"] = 1.0 - g.fused_rmse_gap / g.ground_rmse_gap
    return g


def main() -> None:
    runs = pd.read_csv(T / "fusion_v2_runs.csv")
    base = runs[(runs.white_tecu == 3.0) & (runs.track_tecu == 0.0)]
    a = base[base.truth == "thinshell"].copy()
    a["assumed_hmf2_km"] = 350.0
    d = base[(base.truth == "chapman3d") & (base.observable == "differential")
             & (base.track_bias == "none") & (base.weighting == "sigma")].copy()
    d["assumed_hmf2_km"] = d.day.map({"2024-05-05": 320.0, "2024-05-10": 380.0})
    tle = summarise(pd.concat([a, d], ignore_index=True))
    real = summarise(pd.read_csv(T / "fusion_v2_realgeom.csv"))
    matched = summarise(pd.read_csv(T / "fusion_v2_realgeom_matched.csv"))
    for name, frame in (("TLE", tle), ("REAL-full", real), ("REAL-matched", matched)):
        frame["src"] = name
    out = pd.concat([tle, real, matched], ignore_index=True)
    out.to_csv(T / "realgeom_matched_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.pivot_table(index=["day", "block", "network"], columns="src",
                          values=["gain_whole", "gain_gap", "n_gnssr"]).round(3).to_string())


if __name__ == "__main__":
    main()
