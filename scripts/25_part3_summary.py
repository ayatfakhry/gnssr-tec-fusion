"""Assemble the delay-Doppler validation: the real delay-Doppler maps against the simulator.

Inputs
  results/tables/ddm_validation_bins.csv   waveform shape per SNR bin, per satellite
  results/tables/ddm_scatter_by_snr.csv    along-track lsfit delay scatter per SNR bin

Outputs
  results/tables/ddm_validation_summary.csv
  results/figures/fig5_ddm_validation.png

Left panel: the white delay error measured along real tracks against the RMS
error `ddm.estimator_error` predicts for the same SNR. Right panel: the delay spread
fitted to the mean normalised waveform, with the 70 m the budget assumes; points
that sit on the top of the fit grid mean the mean waveform is too flat to
identify a spread, and are drawn open.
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

from gnssr_tec import ddm  # noqa: E402

T = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures" / "fig5_ddm_validation.png"
CEILING = 315.0  # top of the fit grid in 19_validate_ddm.py


def main() -> None:
    bins = pd.read_csv(T / "ddm_validation_bins.csv")
    scat = pd.read_csv(T / "ddm_scatter_by_snr.csv")

    shape = bins.groupby(["snr_lo", "snr_hi"], as_index=False).agg(
        n_ddm=("n_ddm", "sum"),
        delay_spread_m=("delay_spread_m", "median"),
        shape_scatter=("shape_scatter", "median"),
        n_sat=("sat", "nunique"))

    obs = scat.groupby(["day", "snr_lo", "snr_hi"], as_index=False).agg(
        scatter_tecu=("scatter_tecu", "median"), n_windows=("n_windows", "sum"),
        n_sat=("sat", "nunique"))

    pred = []
    for lo in np.arange(2.0, 16.0, 2.0):
        err = ddm.estimator_error(0.0, np.array([lo + 1.0]), "lsfit", n_trials=400,
                                  rng=np.random.default_rng(0))
        pred.append({"snr_lo": lo, "snr_hi": lo + 2.0,
                     "predicted_tecu": float(np.sqrt(np.mean(np.asarray(err) ** 2)))})
    pred = pd.DataFrame(pred)

    out = shape.merge(pred, on=["snr_lo", "snr_hi"], how="left")
    out = out.merge(obs.pivot_table(index=["snr_lo", "snr_hi"], columns="day",
                                    values="scatter_tecu").reset_index(),
                    on=["snr_lo", "snr_hi"], how="left")
    out["ratio_observed_over_predicted"] = out.get("2024-05-10") / out["predicted_tecu"]
    out.to_csv(T / "ddm_validation_summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for day in [c for c in out.columns if str(c).startswith("2024-")]:
        axes[0].plot(out["snr_lo"] + 1.0, out[day], marker="o", label=f"measured, {day}")
    axes[0].plot(pred.snr_lo + 1.0, pred.predicted_tecu, "k--", marker="s",
                 label="simulator, lsfit")
    axes[0].set_xlabel("DDM SNR (dB)")
    axes[0].set_ylabel("white delay error (TECU)")
    axes[0].set_title("Along-track delay scatter against SNR")
    axes[0].legend(fontsize=7)

    identified = out.delay_spread_m < CEILING - 1.0
    axes[1].plot(out.loc[identified, "snr_lo"] + 1.0, out.loc[identified, "delay_spread_m"],
                 marker="o", label="fitted delay spread")
    axes[1].plot(out.loc[~identified, "snr_lo"] + 1.0, out.loc[~identified, "delay_spread_m"],
                 marker="o", linestyle="none", mfc="none", label="not identifiable (grid ceiling)")
    axes[1].axhline(70.0, color="k", linestyle="--", label="budget assumption, 70 m")
    axes[1].set_xlabel("DDM SNR (dB)")
    axes[1].set_ylabel("delay spread (m)")
    axes[1].set_title("Waveform shape: fitted delay spread")
    axes[1].legend(fontsize=7)

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle("The waveform simulator against real CYGNSS delay-Doppler maps")
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    pd.set_option("display.width", 220)
    print(out.round(3).to_string(index=False))
    print(f"wrote {T / 'ddm_validation_summary.csv'} and {FIG}")


if __name__ == "__main__":
    main()
