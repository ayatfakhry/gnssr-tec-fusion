"""Evaluate PREREGISTRATION.md from results/tables/fusion_v2_runs.csv."""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
STORM = "2024-05-10"


def block(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if name == "A":
        return df[(df.truth == "thinshell") & (df.observable == "v1")]
    v2 = df[(df.truth == "chapman3d") & (df.observable == "differential")]
    oracle = v2.assumed_hmf2_km == v2.truth_hmf2_km
    if name == "B":
        return v2[v2.track_bias == "estimate"]
    if name == "C":
        return v2[(v2.track_bias == "none") & ~oracle]
    if name == "D":
        return v2[(v2.track_bias == "none") & oracle]
    raise ValueError(name)


def gain(rows: pd.DataFrame, where: str = "") -> float:
    if rows.empty:
        return float("nan")
    s = f"_{where}" if where else ""
    return 1.0 - rows[f"fused_rmse{s}"].mean() / rows[f"ground_rmse{s}"].mean()


def pick(df, day=STORM, network=None, white=None, track=None):
    q = df[df.day == day]
    if network is not None:
        q = q[q.network == network]
    if white is not None:
        q = q[q.white_tecu == white]
    if track is not None:
        q = q[q.track_tecu == track]
    return q


def evaluate(df: pd.DataFrame) -> list[dict]:
    out = []

    def add(i, title, ok, detail):
        status = "not evaluable" if ok is None else ("pass" if ok else "fail")
        out.append({"id": i, "hypothesis": title, "status": status, "detail": detail})

    a = gain(pick(block(df, "A"), network="all", white=3.0, track=0.0))
    c = gain(pick(block(df, "C"), network="all", white=3.0, track=0.0))
    add("H1", "The v1 setup overstated the gain", None if pd.isna(a) or pd.isna(c) else a > c,
        f"gain v1 setup {a:.3f}, v2 calibrated {c:.3f}")

    worst = None
    for name in "BCD":
        b = block(df, name)
        if b.empty:
            continue
        g = b.groupby(["day", "network", "white_tecu", "track_tecu"])[["fused_rmse", "ground_rmse"]].mean()
        r = float((g.fused_rmse / g.ground_rmse).max())
        worst = r if worst is None else max(worst, r)
    a100 = pick(block(df, "A"), network="all", white=100.0)
    hurt = None if a100.empty else bool(a100.fused_rmse.mean() > a100.ground_rmse.mean())
    add("H2", "Weighting by the stated error removes the threshold",
        None if worst is None or hurt is None else (worst <= 1.02 and hurt),
        f"worst fused/ground ratio in B-D {worst if worst is None else round(worst, 3)}; v1 setup worse at 100 TECU: {hurt}")

    g3 = [gain(pick(block(df, "B"), network=n, white=3.0, track=30.0), "gap") for n in ("sparse3", "sparse6")]
    add("H3", "Relative GNSS-R TEC helps where the ground network is sparse",
        None if any(pd.isna(x) for x in g3) else all(x >= 0.10 for x in g3),
        f"gap gain sparse3 {g3[0]:.3f}, sparse6 {g3[1]:.3f}")

    wins, n = 0, 0
    for net in ("all", "no_africa_mideast", "sparse6", "sparse3"):
        d = gain(pick(block(df, "D"), network=net, white=3.0, track=0.0))
        c = gain(pick(block(df, "C"), network=net, white=3.0, track=0.0))
        if not (pd.isna(d) or pd.isna(c)):
            n += 1
            wins += d > c
    add("H4", "The assumed layer height matters", None if n < 4 else wins >= 3, f"oracle better in {wins} of {n} networks")

    g5 = gain(pick(block(df, "B"), network="sparse6", white=3.0, track=30.0))
    add("H5", "The nominal error budget is good enough to help", None if pd.isna(g5) else g5 >= 0.05,
        f"whole-domain gain {g5:.3f}")
    return out


def main(argv=None):
    path = ROOT / "results" / "tables" / "fusion_v2_runs.csv"
    if not path.exists():
        print("results/tables/fusion_v2_runs.csv not found: run scripts/run_fusion_sweep.sh first")
        return 1
    res = pd.DataFrame(evaluate(pd.read_csv(path)))
    res.to_csv(ROOT / "results" / "tables" / "preregistration.csv", index=False)
    print(res.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
