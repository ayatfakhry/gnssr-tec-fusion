"""Evaluate PREREGISTRATION_ADDENDUM.md (H6) from the multi-day sweep.

Per-day rows apply the H1 to H5 formulas of `scripts/07_preregistration.py` to a
day other than the study day; they are reported for completeness and labelled
with a star because the pre-registered H1 to H5 are defined on 2024-05-10 only.
H6 is the hypothesis this file is written to test.

Usage:  python scripts/15_multiday_hypotheses.py
"""

from __future__ import annotations

import pathlib
import sys

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def block(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Same definition as scripts/07_preregistration.py."""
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


def pick(df, day, network=None, white=None, track=None):
    q = df[df.day == day]
    if network is not None:
        q = q[q.network == network]
    if white is not None:
        q = q[q.white_tecu == white]
    if track is not None:
        q = q[q.track_tecu == track]
    return q


DAYS = ["2024-05-11", "2024-10-05", "2024-10-10", "2024-10-11"]
NETWORKS = ("all", "no_africa_mideast", "sparse6", "sparse3")


def evaluate_day(df: pd.DataFrame, day: str) -> list[dict]:
    out = []

    def add(i, title, ok, detail):
        status = "not evaluable" if ok is None else ("pass" if ok else "fail")
        out.append({"day": day, "id": i, "hypothesis": title, "status": status, "detail": detail})

    a = gain(pick(block(df, "A"), day=day, network="all", white=3.0, track=0.0))
    c = gain(pick(block(df, "C"), day=day, network="all", white=3.0, track=0.0))
    add("H1*", "v1 setup gain larger than the calibrated setup",
        None if pd.isna(a) or pd.isna(c) else a > c,
        f"gain v1 setup {a:.3f}, v2 calibrated {c:.3f}")

    worst = None
    for name in "BCD":
        b = block(df, name)
        b = b[b.day == day]
        if b.empty:
            continue
        g = b.groupby(["network", "white_tecu", "track_tecu"])[["fused_rmse", "ground_rmse"]].mean()
        r = float((g.fused_rmse / g.ground_rmse).max())
        worst = r if worst is None else max(worst, r)
    a100 = pick(block(df, "A"), day=day, network="all", white=100.0)
    hurt = None if a100.empty else bool(a100.fused_rmse.mean() > a100.ground_rmse.mean())
    add("H2*", "error weighting removes the threshold",
        None if worst is None or hurt is None else (worst <= 1.02 and hurt),
        f"worst fused/ground ratio in B-D {worst if worst is None else round(worst, 3)}; "
        f"v1 setup worse at 100 TECU: {hurt}")

    g3 = [gain(pick(block(df, "B"), day=day, network=n, white=3.0, track=30.0), "gap")
          for n in ("sparse3", "sparse6")]
    add("H3*", "relative GNSS-R TEC helps a sparse network",
        None if any(pd.isna(x) for x in g3) else all(x >= 0.10 for x in g3),
        f"gap gain sparse3 {g3[0]:.3f}, sparse6 {g3[1]:.3f}")

    wins, n = 0, 0
    parts = []
    for net in NETWORKS:
        d = gain(pick(block(df, "D"), day=day, network=net, white=3.0, track=0.0))
        cc = gain(pick(block(df, "C"), day=day, network=net, white=3.0, track=0.0))
        if not (pd.isna(d) or pd.isna(cc)):
            n += 1
            wins += d > cc
            parts.append(f"{net} D-C {d - cc:+.3f}")
    add("H4*", "the assumed layer height matters",
        None if n < 4 else wins >= 3,
        f"oracle better in {wins} of {n} networks (" + ", ".join(parts) + ")")

    g5 = gain(pick(block(df, "B"), day=day, network="sparse6", white=3.0, track=30.0))
    add("H5*", "the nominal error budget helps",
        None if pd.isna(g5) else g5 >= 0.05, f"whole-domain gain {g5:.3f}")
    return out


def main(argv=None) -> int:
    path = ROOT / "results" / "tables" / "fusion_v2_multiday.csv"
    if not path.exists():
        print("results/tables/fusion_v2_multiday.csv not found: run scripts/14_multiday_sweep.py first")
        return 1
    df = pd.read_csv(path)
    rows = []
    for day in DAYS:
        rows += evaluate_day(df, day)
    frame = pd.DataFrame(rows)

    def passed(day: str, ident: str) -> bool:
        sel = frame[(frame.day == day) & (frame.id == ident)]
        return bool(len(sel)) and sel.status.iloc[0] == "pass"

    part_a = [passed(d, "H1*") for d in DAYS]
    part_b = [passed(d, "H4*") for d in DAYS]
    h6 = {
        "day": "all four",
        "id": "H6",
        "hypothesis": "the v2 conclusions are a property of the method, not of one day",
        "status": "pass" if all(part_a) and all(part_b) else "fail",
        "detail": "(a) A>C on " + ", ".join(d for d, ok in zip(DAYS, part_a) if ok) +
                  f" ({sum(part_a)}/4); (b) D>C for at least three networks on " +
                  ", ".join(d for d, ok in zip(DAYS, part_b) if ok) + f" ({sum(part_b)}/4)",
    }
    frame = pd.concat([frame, pd.DataFrame([h6])], ignore_index=True)
    frame.to_csv(ROOT / "results" / "tables" / "multiday_hypotheses.csv", index=False)
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
