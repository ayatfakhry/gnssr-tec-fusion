"""Check the waveform simulator against the real CYGNSS delay-Doppler maps (the delay-Doppler validation).

The waveform check was first drafted as `scripts/08_validate_ddm.py`; 08 is the
ionosonde fetch in this repository, so it lives here as 19 and the README says so.

What it does:
 1. takes the zero-Doppler column of the DDM (17 delay bins) from the CYGNSS L1
    v3.2 files, using the calibrated power (`power_analog`, watts) and the
    per-DDM noise floor in the file;
 2. bins the DDMs by `ddm_snr` in 2 dB bins from 2 to 14 dB and, for each bin,
    fits the simulator's `delay_spread_m` to the mean normalised waveform and
    measures the spread of the normalised waveforms around that mean;
 3. estimates the delay with the simulator's `lsfit` estimator along each track,
    removes a quadratic trend over 60 s windows and reports the residual scatter
    as a white error in metres and in TECU;
 4. compares that measured scatter with `ddm.estimator_error`, which is what the
    error budget's 10-21 TECU claim rests on.

Outputs: results/tables/ddm_validation.csv and results/figures/fig5_ddm_validation.png,
built from per-file rows appended to results/tables/ddm_validation_bins.csv and
ddm_validation_scatter.csv as each file is read, so a run killed by the machine
pausing resumes where it stopped instead of starting over.

Usage:  python scripts/19_validate_ddm.py [--days 2024-05-05 2024-05-10] [--limit-files 1]
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4 as nc  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnssr_tec import ddm  # noqa: E402

ZERO_DOPPLER = 5           # the DDM is centred on the specular Doppler (11 columns)
SNR_BINS = np.arange(2.0, 16.0, 2.0)
SPREAD_GRID = np.arange(10.0, 320.0, 5.0)
TREND_WINDOW_S = 60.0
TABLE = ROOT / "results" / "tables" / "ddm_validation.csv"
BINS_RAW = ROOT / "results" / "tables" / "ddm_validation_bins.csv"
SCATTER_RAW = ROOT / "results" / "tables" / "ddm_validation_scatter.csv"
FIGURE = ROOT / "results" / "figures" / "fig5_ddm_validation.png"


def zero_doppler_waveforms(path: pathlib.Path) -> dict:
    """Normalised zero-Doppler waveforms and their metadata for one file."""
    with nc.Dataset(path) as d:
        power = np.ma.filled(d.variables["power_analog"][:, :, :, ZERO_DOPPLER].astype("float32"), np.nan)
        noise = np.ma.filled(d.variables["ddm_noise_floor"][:].astype("float32"), np.nan)
        snr = np.ma.filled(d.variables["ddm_snr"][:].astype("float32"), np.nan)
        prn = np.ma.filled(d.variables["prn_code"][:].astype(int), -1)
        lat = np.ma.filled(d.variables["sp_lat"][:].astype("float32"), np.nan)
        lon = np.ma.filled(d.variables["sp_lon"][:].astype("float32"), np.nan)
        t = np.ma.filled(d.variables["ddm_timestamp_utc"][:].astype(float), np.nan)
    return {"power": power, "noise": noise, "snr": snr, "prn": prn, "lat": lat, "lon": lon, "t": t}


def normalise(power: np.ndarray) -> np.ndarray:
    """Subtract each DDM's own noise floor and scale the waveform to unit peak.

    `ddm_noise_floor` in the L1 files is in counts while `power_analog` is in
    watts, so the two are not subtractable. The noise floor is taken from the
    three delay bins ahead of the leading edge instead, in the waveform's own
    units: the same estimator `ddm.NOISE_BINS` uses.
    """
    noise = np.nanmedian(power[..., : ddm.NOISE_BINS], axis=-1)
    w = power - noise[:, :, None]
    w = np.clip(w, 0.0, None)
    peak = w.max(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = w / peak
    return w


def fit_spread(mean_wave: np.ndarray, delays: np.ndarray) -> tuple[float, float]:
    """Least-squares delay_spread_m and the residual of that fit."""
    best, best_res = float("nan"), np.inf
    for spread in SPREAD_GRID:
        model = ddm.mean_waveform(delays, 0.0, spread)
        res = float(np.nanmean((mean_wave - model) ** 2))
        if res < best_res:
            best, best_res = float(spread), res
    return best, best_res


def track_ids(prn: np.ndarray, t: np.ndarray, max_gap_s: float = 10.0) -> np.ndarray:
    new = np.ones(len(t), dtype=bool)
    new[1:] = (prn[1:] != prn[:-1]) | (np.diff(t) > max_gap_s)
    return np.cumsum(new)


def detrended_scatter(track: np.ndarray, t: np.ndarray, delay_m: np.ndarray) -> list[float]:
    """Residual scatter of the delay estimate after a quadratic over 60 s windows."""
    out = []
    for tid in np.unique(track):
        k = np.flatnonzero(track == tid)
        if k.size < 20:
            continue
        tt, dd = t[k], delay_m[k]
        good = np.isfinite(dd)
        if good.sum() < 20:
            continue
        tt, dd = tt[good], dd[good]
        start = tt[0]
        for w0 in np.arange(tt[0], tt[-1], TREND_WINDOW_S):
            w = (tt >= w0) & (tt < w0 + TREND_WINDOW_S)
            if w.sum() < 20:
                continue
            x = tt[w] - start
            coef = np.polyfit(x, dd[w], 2)
            res = dd[w] - np.polyval(coef, x)
            out.append(float(np.std(res)))
    return out


def flush(rows: list[dict], scatter: list[dict]) -> None:
    for path, data in ((BINS_RAW, rows), (SCATTER_RAW, scatter)):
        if not data:
            continue
        frame = pd.DataFrame(data)
        header = not path.exists()
        frame.to_csv(path, mode="a", header=header, index=False)


def build_outputs() -> None:
    """Assemble the table, the summary and the figure from whatever is done."""
    if not BINS_RAW.exists():
        return
    table = pd.read_csv(BINS_RAW)
    scatter = pd.read_csv(SCATTER_RAW) if SCATTER_RAW.exists() else pd.DataFrame()

    pred = []
    for lo in SNR_BINS[:-1]:
        err = ddm.estimator_error(0.0, np.array([lo + 1.0]), "lsfit", n_trials=400,
                                  rng=np.random.default_rng(0))
        pred.append({"snr_lo": lo, "snr_hi": lo + 2.0, "predicted_tecu": float(np.mean(err))})
    pred = pd.DataFrame(pred)

    observed = table.groupby(["day", "snr_lo", "snr_hi"], as_index=False).agg(
        n_ddm=("n_ddm", "sum"), delay_spread_m=("delay_spread_m", "mean"),
        shape_scatter=("shape_scatter", "mean"), mean_power_w=("mean_power_w", "mean"))
    if not scatter.empty:
        observed = observed.merge(
            scatter.groupby("day", as_index=False).agg(observed_tecu=("scatter_tecu", "median")),
            on="day", how="left")
        observed["observed_tecu"] = observed["observed_tecu"].fillna(
            float(scatter["scatter_tecu"].median()))
    observed = observed.merge(pred, on=["snr_lo", "snr_hi"], how="left")
    observed["ratio_observed_over_predicted"] = observed["observed_tecu"] / observed["predicted_tecu"]
    table.to_csv(TABLE, index=False)
    observed.to_csv(TABLE.with_name("ddm_validation_summary.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for day, sub in observed.groupby("day"):
        mid = 0.5 * (sub.snr_lo + sub.snr_hi)
        axes[0].plot(mid, sub.shape_scatter, marker="o", label=f"CYGNSS {day}")
        axes[1].plot(mid, sub.delay_spread_m, marker="s", label=f"fitted spread {day}")
    axes[1].plot(0.5 * (pred.snr_lo + pred.snr_hi), pred.predicted_tecu, "k--",
                 label="simulator lsfit error (TECU)")
    axes[0].set_xlabel("DDM SNR (dB)")
    axes[0].set_ylabel("scatter of the normalised waveform")
    axes[0].set_title("Observed waveform scatter by SNR")
    axes[1].set_xlabel("DDM SNR (dB)")
    axes[1].set_ylabel("delay spread (m) / predicted error (TECU)")
    axes[1].set_title("Fitted delay spread, and the simulator's predicted error")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Real CYGNSS delay-Doppler maps against the simulator")
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE, dpi=150)
    pd.set_option("display.width", 200)
    print(observed.to_string(index=False))
    print(f"wrote {TABLE} and {FIGURE}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="*", default=["2024-05-05", "2024-05-10"])
    ap.add_argument("--limit-files", type=int, default=0)
    ap.add_argument("--budget-seconds", type=float, default=600.0)
    args = ap.parse_args()
    delays = ddm.delay_axis(17)
    metres_per_tecu = float(ddm.excess_delay_m(1.0))
    started = time.time()
    done = set(pd.read_csv(BINS_RAW).sat.unique()) if BINS_RAW.exists() else set()

    for day in args.days:
        files = sorted((ROOT / "data" / "raw" / "cygnss" / day).glob("*.nc"))
        if args.limit_files:
            files = files[: args.limit_files]
        for path in files:
            sat = f"{day}-{path.name[:5]}"
            if sat in done:
                continue
            if time.time() - started > args.budget_seconds:
                print(f"budget spent after {time.time() - started:.0f} s", flush=True)
                build_outputs()
                return
            w = zero_doppler_waveforms(path)
            norm = normalise(w["power"])
            flat_norm = norm.reshape(-1, norm.shape[-1])
            flat_snr = w["snr"].reshape(-1)
            flat_power = w["power"].reshape(-1, w["power"].shape[-1]).max(axis=-1)
            ok = np.isfinite(flat_snr) & np.isfinite(flat_power) & (flat_power > 0)
            ok &= np.isfinite(flat_norm).all(axis=1) & (flat_norm.max(axis=1) > 0.5)

            rows, scatter = [], []
            for lo in SNR_BINS[:-1]:
                hi = lo + 2.0
                sel = ok & (flat_snr >= lo) & (flat_snr < hi)
                if sel.sum() < 50:
                    continue
                mean_wave = np.nanmean(flat_norm[sel], axis=0)
                spread, res = fit_spread(mean_wave, delays)
                residual = flat_norm[sel] - mean_wave
                rows.append({"day": day, "sat": sat, "snr_lo": lo, "snr_hi": hi,
                             "n_ddm": int(sel.sum()),
                             "mean_power_w": float(np.mean(flat_power[sel])),
                             "shape_scatter": float(np.nanstd(residual)),
                             "shape_residual": res,
                             "delay_spread_m": spread})

            est = ddm.estimate_delays(np.nan_to_num(flat_norm, nan=0.0), delays, "lsfit", 70.0)
            est = est.reshape(norm.shape[0], norm.shape[1])
            for ch in range(norm.shape[1]):
                tr = track_ids(w["prn"][:, ch], w["t"])
                scat = detrended_scatter(tr, w["t"], est[:, ch])
                if scat:
                    scatter.append({"day": day, "sat": sat, "channel": ch,
                                    "n_windows": len(scat),
                                    "scatter_m": float(np.median(scat)),
                                    "scatter_tecu": float(np.median(scat) / metres_per_tecu)})
            flush(rows, scatter)
            print(f"[{sat}] done: {len(rows)} SNR bins, {len(scatter)} channels", flush=True)
    build_outputs()


if __name__ == "__main__":
    main()
