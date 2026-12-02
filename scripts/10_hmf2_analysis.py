"""Summarise block D with measured layer height: fused gain versus the hmF2 assumption.

Reads results/tables/fusion_v2_hmf2.csv and writes
results/tables/hmf2_blockD_summary.csv with, for every day, network, noise level
and GNSS-R white-noise level, the mean fused and ground RMSE over the five
realisations, the fused gain (1 - fused/ground) and its 95% interval from the
spread across realisations (t distribution, 4 degrees of freedom).

Also writes results/tables/hmf2_field_coverage.csv: per hour of each study day,
how many ionosondes report and how far the farthest domain corner is from the
nearest reporting station, so the extrapolation behind the field is visible.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnssr_tec import ionosonde  # noqa: E402

T95_DF4 = 2.776


def summarise(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    keys = ["day", "network", "assumed_hmf2_source", "assumed_hmf2_noise_km", "white_tecu"]
    for key, sub in frame.groupby(keys):
        n = len(sub)
        gain = 1.0 - sub["fused_rmse"].to_numpy() / sub["ground_rmse"].to_numpy()
        gain_gap = 1.0 - sub["fused_rmse_gap"].to_numpy() / sub["ground_rmse_gap"].to_numpy()
        half = T95_DF4 * float(np.std(gain, ddof=1)) / np.sqrt(n) if n > 1 else np.nan
        half_gap = T95_DF4 * float(np.std(gain_gap, ddof=1)) / np.sqrt(n) if n > 1 else np.nan
        rows.append({
            "day": key[0], "network": key[1], "assumed_hmf2_source": key[2],
            "assumed_hmf2_noise_km": key[3], "white_tecu": key[4], "n_realisations": n,
            "ground_rmse": sub["ground_rmse"].mean(), "fused_rmse": sub["fused_rmse"].mean(),
            "gain": float(np.mean(gain)), "gain_ci95": half,
            "ground_rmse_gap": sub["ground_rmse_gap"].mean(), "fused_rmse_gap": sub["fused_rmse_gap"].mean(),
            "gain_gap": float(np.mean(gain_gap)), "gain_gap_ci95": half_gap,
            "iono_stations": int(sub["iono_stations"].iloc[0]),
        })
    return pd.DataFrame(rows).sort_values(["day", "network", "assumed_hmf2_source", "white_tecu"])


def coverage_table() -> pd.DataFrame:
    out = []
    for day in ("2024-05-05", "2024-05-10"):
        field, info = ionosonde.field_for_day(ROOT / "data" / "raw" / "ionosonde", day)
        cov = field.coverage(pd.Timestamp(day), pd.Timestamp(day) + pd.Timedelta(days=1))
        cov["day"] = day
        out.append(cov)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    frame = pd.read_csv(ROOT / "results" / "tables" / "fusion_v2_hmf2.csv")
    summary = summarise(frame)
    path = ROOT / "results" / "tables" / "hmf2_blockD_summary.csv"
    summary.to_csv(path, index=False)
    cov = coverage_table()
    cov.to_csv(ROOT / "results" / "tables" / "hmf2_field_coverage.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    print("\ncoverage: stations per hour", cov.groupby("day")["stations"].unique().to_dict(),
          "max distance km", cov.groupby("day")["max_distance_km"].max().round(0).to_dict())


if __name__ == "__main__":
    main()
