"""the geometry study comparison: real CYGNSS geometry against the TLE geometry.

Reads `results/tables/fusion_v2_realgeom.csv` and pairs each real-geometry
setting with the same setting computed from the TLE propagation:

  block A  the v1 baseline (thinshell truth, v1 observable, equal weights)
           -> `fusion_v2_runs.csv`, truth == thinshell
  block C  assumed hmF2 fixed at 350 km, i.e. wrong by 30-60 km
           -> `fusion_v2_tle_twin.csv`, the TLE twin run for this comparison
           (the pre-registered block C in `fusion_v2_hmf2.csv` uses the measured
           hmF2 field as truth, so it is not the same setting)
  block D  assumed hmF2 equal to the day's value (the correct one)
           -> `fusion_v2_runs.csv`, truth == chapman3d, differential, sigma weights

Gain is the fractional RMSE reduction of the fused map against the ground-only
map, 1 - fused/ground, whole-domain and in the gap; positive means GNSS-R helps.
Writes `results/tables/realgeom_summary.csv`.
"""

from __future__ import annotations

import pathlib

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
STATS = ["ground_rmse", "fused_rmse", "ground_rmse_gap", "fused_rmse_gap",
         "n_gnssr", "n_tracks", "n_ground"]
GROUP = ["day", "network", "assumed_hmf2_km", "block"]


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby(GROUP, as_index=False)[STATS].mean()
    out["gain_whole"] = 1.0 - out.fused_rmse / out.ground_rmse
    out["gain_gap"] = 1.0 - out.fused_rmse_gap / out.ground_rmse_gap
    return out


def main() -> None:
    real = pd.read_csv(T / "fusion_v2_realgeom.csv")
    runs = pd.read_csv(T / "fusion_v2_runs.csv")

    real["block"] = ["A" if t == "thinshell" else ("C" if a == 350.0 else "D")
                     for t, a in zip(real.truth, real.assumed_hmf2_km)]

    base = runs[(runs.white_tecu == 3.0) & (runs.track_tecu == 0.0)]
    a = base[base.truth == "thinshell"].copy()
    a["assumed_hmf2_km"] = 350.0   # the real-geometry baseline row carries this label
    a["block"] = "A"
    d = base[(base.truth == "chapman3d") & (base.observable == "differential")
             & (base.track_bias == "none") & (base.weighting == "sigma")].copy()
    d["assumed_hmf2_km"] = d["day"].map({"2024-05-05": 320.0, "2024-05-10": 380.0})
    d["block"] = "D"
    twin = pd.read_csv(T / "fusion_v2_tle_twin.csv")
    c = twin[(twin.white_tecu == 3.0) & (twin.track_tecu == 0.0)].copy()
    c["assumed_hmf2_km"] = 350.0
    c["block"] = "C"

    tle = summarise(pd.concat([a, c, d], ignore_index=True))
    tle["assumed_hmf2_km"] = tle["assumed_hmf2_km"].astype(float)
    real["assumed_hmf2_km"] = real["assumed_hmf2_km"].astype(float)
    real_s = summarise(real)

    m = real_s.merge(tle, on=GROUP, how="left", suffixes=("_real", "_tle"))
    m = m.sort_values(["day", "block", "network"])
    keep = ["day", "block", "network", "assumed_hmf2_km",
            "ground_rmse_tle", "fused_rmse_tle", "gain_whole_tle", "gain_gap_tle",
            "ground_rmse_real", "fused_rmse_real", "gain_whole_real", "gain_gap_real",
            "n_gnssr_real", "n_tracks_real", "n_ground_real"]
    out = m[keep]
    out.to_csv(T / "realgeom_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.to_string(index=False, float_format=lambda v: f"{v:8.3f}"))


if __name__ == "__main__":
    main()
