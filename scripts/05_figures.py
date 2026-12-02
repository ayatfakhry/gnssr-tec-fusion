"""Figures and summary tables, drawn only from files the other scripts wrote.

Usage:  python scripts/05_figures.py
Inputs: results/tables/fusion_v2_runs.csv (04_fusion / run_fusion_sweep.sh) and
        results/tables/inversion_score_*.csv (03_invert); missing inputs are skipped.
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from gnssr_tec.config import load_config  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})
NETWORK_COLOURS = {"all": "#1b6ca8", "no_africa_mideast": "#7b5ea7", "sparse6": "#c2571a", "sparse3": "#2e7d32"}


def block_of(df: pd.DataFrame) -> pd.Series:
    from importlib import import_module

    pr = import_module("07_preregistration")
    out = pd.Series("", index=df.index)
    for name in "ABCD":
        out[pr.block(df, name).index] = name
    return out


def summarise(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Gain with a 95 % bootstrap interval over realisations, per setting and region."""
    rng = np.random.default_rng(seed)
    rows = []
    keys = ["block", "day", "network", "white_tecu", "track_tecu"]
    for key, g in df.groupby(keys):
        row = dict(zip(keys, key))
        row["realisations"] = len(g)
        for region in ("", "_gap", "_covered"):
            f, gr = g[f"fused_rmse{region}"].to_numpy(), g[f"ground_rmse{region}"].to_numpy()
            idx = rng.integers(0, len(g), (n_boot, len(g)))
            boot = 1.0 - f[idx].mean(axis=1) / gr[idx].mean(axis=1)
            name = region.strip("_") or "all"
            row[f"ground_rmse_{name}"] = round(float(gr.mean()), 3)
            row[f"fused_rmse_{name}"] = round(float(f.mean()), 3)
            row[f"gain_{name}"] = round(float(1.0 - f.mean() / gr.mean()), 4)
            row[f"gain_{name}_lo"] = round(float(np.percentile(boot, 2.5)), 4)
            row[f"gain_{name}_hi"] = round(float(np.percentile(boot, 97.5)), 4)
        rows.append(row)
    return pd.DataFrame(rows)


def figure_fusion(summary: pd.DataFrame, out: pathlib.Path) -> None:
    days = sorted(summary.day.unique(), reverse=True)
    fig, axes = plt.subplots(len(days), 2, figsize=(9.0, 3.3 * len(days)), squeeze=False, sharex=True)
    styles = {("B", 30.0): ("-", "relative TEC, track bias estimated (track error 30)"),
              ("C", 0.0): ("--", "calibrated, climatological layer height"),
              ("D", 0.0): (":", "calibrated, true layer height")}
    for i, day in enumerate(days):
        for j, region in enumerate(("all", "gap")):
            ax = axes[i, j]
            for (blk, trk), (ls, _label) in styles.items():
                for net, colour in NETWORK_COLOURS.items():
                    q = summary[(summary.day == day) & (summary.block == blk) & (summary.network == net) &
                                (summary.track_tecu == trk)].sort_values("white_tecu")
                    if q.empty:
                        continue
                    ax.plot(q.white_tecu, 100 * q[f"gain_{region}"], ls, color=colour, lw=1.2)
                    ax.fill_between(q.white_tecu, 100 * q[f"gain_{region}_lo"], 100 * q[f"gain_{region}_hi"],
                                    color=colour, alpha=0.08, lw=0)
            ax.axhline(0, color="k", lw=0.7)
            ax.set_xscale("log")
            ax.set_title(f"{day}, {'whole domain' if region == 'all' else 'gap region (> 400 km from ground)'}")
            ax.set_ylabel("gain over ground only (%)")
            if i == len(days) - 1:
                ax.set_xlabel("white GNSS-R error per observation (TECU)")
    handles = [plt.Line2D([], [], color=c, label=n) for n, c in NETWORK_COLOURS.items()]
    handles += [plt.Line2D([], [], color="k", ls=ls, label=lab) for ls, lab in styles.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def figure_diurnal(cfg) -> pathlib.Path | None:
    tables = cfg["results_root"] / "tables"
    paths = sorted(tables.glob("inversion_score_*.csv"))
    if not paths:
        return None
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    for path in paths:
        t = pd.read_csv(path)
        hourly = t.groupby("hour").apply(lambda g: np.sqrt((g.rmse**2 * g.n).sum() / g.n.sum()), include_groups=False)
        ax.plot(hourly.index, hourly.values, "o-", ms=3, lw=1.1, label=path.stem.split("_")[-1])
    ax.set_xlabel("hour of day (UT)")
    ax.set_ylabel("RMSE against CODE (TECU)")
    ax.set_title("Real ground-only inversion against CODE final maps")
    ax.legend(frameon=False)
    out = cfg["results_root"] / "figures" / "fig4_diurnal.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def table_inversion(cfg) -> pathlib.Path | None:
    """Pooled RMSE and bias of the real inversion (v1 averaged per-latitude RMSEs, which understates)."""
    rows = []
    for path in sorted((cfg["results_root"] / "tables").glob("inversion_score_*.csv")):
        t = pd.read_csv(path)
        rows.append({"day": path.stem.split("_")[-1],
                     "rmse_tecu": round(float(np.sqrt((t.rmse**2 * t.n).sum() / t.n.sum())), 2),
                     "bias_tecu": round(float((t.bias * t.n).sum() / t.n.sum()), 2)})
    if not rows:
        return None
    out = cfg["results_root"] / "tables" / "inversion_summary.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def main() -> None:
    cfg = load_config()
    tables, figures = cfg["results_root"] / "tables", cfg["results_root"] / "figures"
    runs = tables / "fusion_v2_runs.csv"
    if runs.exists():
        df = pd.read_csv(runs)
        df["block"] = block_of(df)
        summary = summarise(df)
        summary.to_csv(tables / "fusion_v2_summary.csv", index=False)
        figure_fusion(summary, figures / "fig2_fusion_v2.png")
        print("fusion summary and figure written")
    for fn in (figure_diurnal, table_inversion):
        print(fn.__name__, "->", fn(cfg), flush=True)


if __name__ == "__main__":
    main()
