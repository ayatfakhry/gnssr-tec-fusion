"""Observing-system experiment (v2): see src/gnssr_tec/fusion.py for the design.

Usage:
    python scripts/04_fusion.py --day 2024-05-10 --network all \
        [--truth chapman3d] [--observable differential] [--track-bias estimate] \
        [--weighting sigma] [--white 1 3 10 30] [--track 0 10 30] [--realisations 20]

Writes one row per (setting, realisation) to results/tables/fusion_v2_runs.csv.
The v1 experiment is reproduced with
    --truth thinshell --observable v1 --track-bias none --weighting equal
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from gnssr_tec import ionex, ionosonde  # noqa: E402
from gnssr_tec.config import doy, load_config  # noqa: E402
from gnssr_tec.fusion import Prepared, Setting, select_network  # noqa: E402
from gnssr_tec.invert import Grid  # noqa: E402


def attach_nequick(cfg, day, ground, refl):
    """Attach the precomputed NeQuick-G slant TEC to the frames, in their own row order.

    scripts/11_nequick_truth.py wrote one row per observation, ground rows in the
    order the ground parquet files were concatenated and GNSS-R rows in the order
    of the domain-filtered geometry table, which is the order used here.
    """
    path = cfg["data_root"] / "processed" / f"nequick_stec_{day}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run scripts/11_nequick_truth.py first")
    stec = pd.read_parquet(path)
    g = stec[stec.kind == "ground"]["stec_tecu"].to_numpy()
    r = stec[stec.kind == "gnssr"]["stec_tecu"].to_numpy()
    if len(g) != len(ground) or len(r) != len(refl):
        raise ValueError(f"NeQuick row counts ({len(g)} ground, {len(r)} GNSS-R) do not match "
                         f"the frames ({len(ground)}, {len(refl)})")
    ground = ground.copy(); ground["nequick_stec_tecu"] = g
    refl = refl.copy(); refl["nequick_stec_tecu"] = r
    return ground, refl


def load_inputs(cfg, day, network, stride, gnssr_stride, truth="chapman3d", geometry_file=None):
    yyyy, ddd = day[:4], f"{doy(day):03d}"
    gim = ionex.read_ionex(sorted((cfg["data_root"] / "raw" / "code").glob(f"COD0OPSFIN_{yyyy}{ddd}*_GIM.INX.gz"))[0])
    frames = [pd.read_parquet(p) for p in sorted((cfg["data_root"] / "processed" / "ground" / day).glob("*.parquet"))]
    ground = pd.concat(frames, ignore_index=True)
    geom_name = geometry_file or f"geometry_{cfg['geometry_day']}.parquet"
    refl = pd.read_parquet(cfg["data_root"] / "processed" / geom_name)
    refl = refl[cfg["domain_obj"].contains(refl["sp_lat"], refl["sp_lon"])].reset_index(drop=True)
    if truth == "nequick":
        ground, refl = attach_nequick(cfg, day, ground, refl)
    ground = select_network(ground, cfg["fusion"]["networks"][network])
    ground = ground.iloc[::stride].reset_index(drop=True)
    refl = refl.iloc[::gnssr_stride].reset_index(drop=True)
    return gim, ground, refl


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2024-05-10")
    ap.add_argument("--network", default="all")
    ap.add_argument("--truth", default="chapman3d", choices=["chapman3d", "thinshell", "nequick"])
    ap.add_argument("--observable", default="differential", choices=["differential", "v1"])
    ap.add_argument("--track-bias", default="estimate", choices=["estimate", "none"])
    ap.add_argument("--weighting", default="sigma", choices=["sigma", "equal"])
    ap.add_argument("--white", type=float, nargs="*", default=None)
    ap.add_argument("--track", type=float, nargs="*", default=None)
    ap.add_argument("--realisations", type=int, default=None)
    ap.add_argument("--stride", type=int, default=6)
    ap.add_argument("--gnssr-stride", type=int, default=2)
    ap.add_argument("--assumed-hmf2", type=float, default=None,
                    help="layer height the inversion assumes (default from config; 'oracle' runs pass the truth's)")
    ap.add_argument("--truth-hmf2-field", default="none", choices=["none", "measured"],
                    help="use measured ionosonde hmF2 as the truth peak height (default: the config constant)")
    ap.add_argument("--assumed-hmf2-field", default="none", choices=["none", "measured"],
                    help="give the inversion the measured hmF2 field instead of a constant")
    ap.add_argument("--assumed-hmf2-noise", type=float, default=0.0,
                    help="Gaussian error (km) added to the measured field on the assumption side")
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--iono-dir", default=None)
    ap.add_argument("--block", default="", help="block label recorded on every row (B, C, D ...)")
    ap.add_argument("--out", default="fusion_v2_runs.csv")
    ap.add_argument("--geometry-file", default=None,
                    help="geometry parquet in data/processed (default: the TLE geometry)")
    a = ap.parse_args(argv)

    cfg = load_config()
    fc = cfg["fusion"]
    whites = a.white if a.white is not None else fc["white_sweep_tecu"]
    trackss = a.track if a.track is not None else fc["track_sweep_tecu"]
    n_real = a.realisations or fc["n_realisations"]
    grid = Grid(cfg["domain"]["lat_min"], cfg["domain"]["lat_max"], cfg["domain"]["lon_min"],
                cfg["domain"]["lon_max"], cfg["grid"]["dlat"], cfg["grid"]["dlon"])
    storm = a.day in cfg["days"]["storm"]
    t0 = time.time()
    iono_dir = pathlib.Path(a.iono_dir) if a.iono_dir else cfg["data_root"] / "raw" / "ionosonde"
    field, iono_info = None, {}
    if "measured" in (a.truth_hmf2_field, a.assumed_hmf2_field):
        field, iono_info = ionosonde.field_for_day(iono_dir, a.day)
        print(f"[{a.day}] hmF2 field: {iono_info['stations']} {iono_info['hours']} hourly bins "
              f"from {iono_info['measurements']} measurements", flush=True)
    truth_field = field if a.truth_hmf2_field == "measured" else None
    assumed_field = None
    if a.assumed_hmf2_field == "measured":
        assumed_field = (ionosonde.NoisyField(field, a.assumed_hmf2_noise, seed=a.noise_seed)
                         if a.assumed_hmf2_noise > 0 else field)
    gim, ground, refl = load_inputs(cfg, a.day, a.network, a.stride, a.gnssr_stride, truth=a.truth,
                                    geometry_file=a.geometry_file)
    prep = Prepared(a.day, gim, ground, refl, grid, cfg, a.truth, a.observable, storm, a.assumed_hmf2,
                    hmf2_field=truth_field, assumed_hmf2_field=assumed_field)
    print(f"[{a.day} {a.network}] prepared {len(ground)} ground, {len(refl)} GNSS-R observations, "
          f"{prep.reflections['track'].nunique()} tracks in {time.time() - t0:.0f} s", flush=True)

    out = pathlib.Path(cfg["results_root"]) / "tables" / a.out
    for track in trackss:
        for white in whites:
            s = Setting(truth=a.truth, observable=a.observable, white_tecu=white, track_tecu=track,
                        track_bias=a.track_bias, weighting=a.weighting)
            rows = []
            for r in range(n_real):
                row = prep.run(s, r)
                row.update({"day": a.day, "network": a.network, "n_stations": int(ground["station"].nunique()),
                            "truth": a.truth, "observable": a.observable, "track_bias": a.track_bias,
                            "weighting": a.weighting, "white_tecu": white, "track_tecu": track,
                            "truth_hmf2_km": prep.profile.hmf2_km, "assumed_hmf2_km": prep.assumed.hmf2_km,
                            "truth_hmf2_source": a.truth_hmf2_field, "assumed_hmf2_source": a.assumed_hmf2_field,
                            "assumed_hmf2_noise_km": a.assumed_hmf2_noise,
                            "iono_stations": len(iono_info.get("stations", [])), "block": a.block})
                rows.append(row)
            df = pd.DataFrame(rows)
            df.to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"  white {white:6.1f} track {track:6.1f}: ground {df.ground_rmse.mean():.2f}  "
                  f"fused {df.fused_rmse.mean():.2f}  (gap {df.ground_rmse_gap.mean():.2f} -> "
                  f"{df.fused_rmse_gap.mean():.2f})", flush=True)


if __name__ == "__main__":
    main()
