"""Summarise the NeQuick blocks and compare them with the chapman3d truth.

Writes
  results/tables/nequick_blocks_summary.csv  per day/network/block/white/track: mean
      ground and fused RMSE over the five realisations, the fused gain and its
      95% interval (t, 4 degrees of freedom).
  results/tables/truth_comparison.csv        the same settings under both truths,
      side by side, for the rows that exist in both.

The two truths are not scored against each other: both are scored against CODE,
which stays the reference map.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
T95_DF4 = 2.776


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["day", "network", "block", "white_tecu", "track_tecu"]
    for key, sub in frame.groupby(keys):
        n = len(sub)
        gain = 1.0 - sub["fused_rmse"].to_numpy() / sub["ground_rmse"].to_numpy()
        half = T95_DF4 * float(np.std(gain, ddof=1)) / np.sqrt(n) if n > 1 else np.nan
        rows.append({"day": key[0], "network": key[1], "block": key[2], "white_tecu": key[3],
                     "track_tecu": key[4], "n_realisations": n,
                     "ground_rmse": sub["ground_rmse"].mean(), "fused_rmse": sub["fused_rmse"].mean(),
                     "gain": float(np.mean(gain)), "gain_ci95": half,
                     "ground_rmse_gap": sub["ground_rmse_gap"].mean(),
                     "fused_rmse_gap": sub["fused_rmse_gap"].mean()})
    return pd.DataFrame(rows).sort_values(["day", "network", "block", "track_tecu", "white_tecu"])


def chapman_reference() -> pd.DataFrame:
    """The chapman3d rows from the v2 sweep, in the same shape as the nequick ones."""
    path = ROOT / "results" / "tables" / "fusion_v2_runs.csv"
    f = pd.read_csv(path)
    f = f[(f.truth == "chapman3d") & (f.observable == "differential") & (f.weighting == "sigma")]
    f = f[f.track_tecu.isin([0.0, 10.0, 30.0])]
    block = np.where(f.track_bias == "estimate", "B", np.where(f.track_tecu > 0, "C", "D"))
    f = f.assign(block=block)
    rows = []
    for key, sub in f.groupby(["day", "network", "block", "white_tecu", "track_tecu"]):
        gain = 1.0 - sub["fused_rmse"].to_numpy() / sub["ground_rmse"].to_numpy()
        rows.append({"day": key[0], "network": key[1], "block": key[2], "white_tecu": key[3],
                     "track_tecu": key[4], "ground_rmse": sub["ground_rmse"].mean(),
                     "fused_rmse": sub["fused_rmse"].mean(), "gain": float(np.mean(gain)),
                     "n_realisations": len(sub)})
    return pd.DataFrame(rows)


def main() -> None:
    frame = pd.read_csv(ROOT / "results" / "tables" / "fusion_v2_nequick.csv")
    summary = summarise(frame)
    summary.to_csv(ROOT / "results" / "tables" / "nequick_blocks_summary.csv", index=False)

    chap = chapman_reference()
    common = summary.merge(chap, on=["day", "network", "block", "white_tecu", "track_tecu"],
                           suffixes=("_nequick", "_chapman"))
    common.to_csv(ROOT / "results" / "tables" / "truth_comparison.csv", index=False)
    cols = ["day", "network", "block", "track_tecu", "white_tecu", "ground_rmse_chapman", "gain_chapman",
            "ground_rmse_nequick", "gain_nequick"]
    for block, track in (("D", 0.0), ("C", 10.0)):
        sel = common[(common.block == block) & (common.track_tecu == track)]
        print(f"\nblock {block}, track {track}:")
        print(sel[cols].to_string(index=False, float_format=lambda v: f"{v:7.3f}"))


if __name__ == "__main__":
    main()
