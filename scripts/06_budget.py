"""Estimator error and error budget of delay-based GNSS-R TEC (no downloaded data needed).

Writes results/tables/estimator_error_v2.csv, results/tables/error_budget.csv and
results/figures/fig3_estimators_v2.png.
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
sys.path.insert(0, str(ROOT / "src"))

from gnssr_tec import budget, ddm  # noqa: E402
from gnssr_tec.config import load_config  # noqa: E402

SNRS = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0)
STEC = (30.0, 60.0, 90.0, 120.0, 200.0)
N_TRIALS = 400


def estimator_table() -> pd.DataFrame:
    rng = np.random.default_rng(2024)
    rows = []
    for snr in SNRS:
        row = {"snr_db": snr}
        for m in ddm.ESTIMATORS:
            e = ddm.estimator_error(STEC, snr, m, n_trials=N_TRIALS, rng=rng)
            row[f"{m}_rms_tecu"] = round(float(np.sqrt(np.mean(e**2))), 1)
            row[f"{m}_bias_tecu"] = round(float(np.mean(e)), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def figure(table: pd.DataFrame, out: pathlib.Path) -> None:
    v1 = pd.read_csv(ROOT / "results" / "v1" / "tables" / "estimator_error.csv")
    fig, ax = plt.subplots(figsize=(5.4, 3.6), dpi=150)
    styles = {"peak": ("o", "#c2571a"), "parabolic": ("s", "#1b6ca8"), "centroid": ("D", "#7b5ea7"),
              "lsfit": ("^", "#2e7d32")}
    for m, (mk, c) in styles.items():
        ax.plot(table["snr_db"], table[f"{m}_rms_tecu"], mk + "-", ms=3.5, lw=1.2, color=c, label=m)
    ax.plot(v1["snr_db"], v1["lsfit_tecu"], "^:", ms=3, lw=1.0, color="#2e7d32", alpha=0.6,
            label="lsfit, v1 noise model")
    ax.axhline(ddm.TECU_PER_DELAY_BIN, color="k", ls=":", lw=0.8)
    ax.text(2.1, ddm.TECU_PER_DELAY_BIN * 1.08, "one 0.25-chip delay bin", fontsize=7)
    ax.set_yscale("log")
    ax.set_xlabel("peak SNR of the 1 s map (dB, power ratio)")
    ax.set_ylabel("STEC error per 1 s observation (TECU)")
    ax.set_title("Delay estimate from a 17-bin map: noise and estimator only", fontsize=9)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    cfg = load_config()
    tables = cfg["results_root"] / "tables"
    est = estimator_table()
    est.to_csv(tables / "estimator_error_v2.csv", index=False)
    print(est.to_string(index=False))
    bud = pd.DataFrame([budget.scenario_budget(s) for s in budget.scenarios_from_config(cfg)])
    bud.to_csv(tables / "error_budget.csv", index=False)
    print(bud.to_string(index=False))
    figure(est, cfg["results_root"] / "figures" / "fig3_estimators_v2.png")


if __name__ == "__main__":
    main()
