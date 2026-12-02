"""Along-track delay scatter against DDM SNR, from the real maps (the delay-Doppler validation).

`19_validate_ddm.py` measures the waveform shape per SNR bin. This companion
measures the *white delay error* per SNR bin, which is the number the error
budget uses: the lsfit delay estimate along each track, detrended with a
quadratic over 60 s windows, and the residual standard deviation converted to
TECU. Binned by DDM SNR so it can be compared with `ddm.estimator_error`, which
predicts 21 TECU at 2 dB down to 10 TECU at 14 dB.

Rows are appended per file to `results/tables/ddm_scatter_by_snr.csv`, so a run
killed by the machine pausing resumes where it stopped.

Usage:  python scripts/24_validate_scatter_by_snr.py [--budget-seconds 900]
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import netCDF4 as nc
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gnssr_tec import ddm  # noqa: E402

ZERO_DOPPLER = 5
SNR_BINS = np.arange(2.0, 16.0, 2.0)
TREND_WINDOW_S = 60.0
OUT = ROOT / "results" / "tables" / "ddm_scatter_by_snr.csv"


def load(path: pathlib.Path) -> dict:
    with nc.Dataset(path) as d:
        power = np.ma.filled(d.variables["power_analog"][:, :, :, ZERO_DOPPLER].astype("float32"), np.nan)
        snr = np.ma.filled(d.variables["ddm_snr"][:].astype("float32"), np.nan)
        prn = np.ma.filled(d.variables["prn_code"][:].astype(int), -1)
        t = np.ma.filled(d.variables["ddm_timestamp_utc"][:].astype(float), np.nan)
    return {"power": power, "snr": snr, "prn": prn, "t": t}


def normalise(power: np.ndarray) -> np.ndarray:
    noise = np.nanmedian(power[..., : ddm.NOISE_BINS], axis=-1)
    w = np.clip(power - noise[:, :, None], 0.0, None)
    peak = w.max(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return w / peak


def track_ids(prn: np.ndarray, t: np.ndarray, max_gap_s: float = 10.0) -> np.ndarray:
    new = np.ones(len(t), dtype=bool)
    new[1:] = (prn[1:] != prn[:-1]) | (np.diff(t) > max_gap_s)
    return np.cumsum(new)


def window_scatter(t: np.ndarray, delay_m: np.ndarray) -> list[float]:
    """Residual std of the delay after a quadratic over each 60 s window."""
    out = []
    good = np.isfinite(delay_m) & np.isfinite(t)
    t, delay_m = t[good], delay_m[good]
    if t.size < 20:
        return out
    start = t[0]
    bucket = ((t - start) // TREND_WINDOW_S).astype(int)
    order = np.argsort(bucket, kind="stable")
    bucket_sorted = bucket[order]
    bounds = np.flatnonzero(np.diff(bucket_sorted)) + 1
    for group in np.split(order, bounds):
        if group.size < 20:
            continue
        x = t[group] - start
        coef = np.polyfit(x, delay_m[group], 2)
        out.append(float(np.std(delay_m[group] - np.polyval(coef, x))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-seconds", type=float, default=900.0)
    ap.add_argument("--stride", type=int, default=1,
                    help="keep every Nth sample; 2 halves the cost with a 2 s cadence")
    a = ap.parse_args()
    delays = ddm.delay_axis(17)
    metres_per_tecu = float(ddm.excess_delay_m(1.0))
    done = set(pd.read_csv(OUT).sat.unique()) if OUT.exists() else set()
    started = time.time()
    for day in ("2024-05-05", "2024-05-10"):
        for path in sorted((ROOT / "data" / "raw" / "cygnss" / day).glob("*.nc")):
            sat = f"{day}-{path.name[:5]}"
            if sat in done:
                continue
            if time.time() - started > a.budget_seconds:
                print(f"budget spent after {time.time() - started:.0f} s", flush=True)
                return
            t0 = time.time()
            w = load(path)
            if a.stride > 1:
                for k in ("power", "snr", "prn", "t"):
                    w[k] = w[k][:: a.stride]
            norm = normalise(w["power"])
            flat = np.nan_to_num(norm.reshape(-1, norm.shape[-1]), nan=0.0)
            est = ddm.estimate_delays(flat, delays, "lsfit", 70.0).reshape(norm.shape[0], norm.shape[1])
            rows = []
            for ch in range(norm.shape[1]):
                tr = track_ids(w["prn"][:, ch], w["t"])
                snr = w["snr"][:, ch]
                for lo in SNR_BINS[:-1]:
                    hi = lo + 2.0
                    idx = np.flatnonzero((snr >= lo) & (snr < hi) & np.isfinite(snr))
                    if idx.size < 50:
                        continue
                    scat = []
                    order = np.argsort(tr[idx], kind="stable")
                    idx_sorted = idx[order]
                    bounds = np.flatnonzero(np.diff(tr[idx_sorted])) + 1
                    for group in np.split(idx_sorted, bounds):
                        if group.size < 20:
                            continue
                        scat += window_scatter(w["t"][group], est[group, ch])
                    if not scat:
                        continue
                    rows.append({"day": day, "sat": sat, "channel": ch, "snr_lo": lo, "snr_hi": hi,
                                 "n_ddm": int(idx.size), "n_windows": len(scat),
                                 "scatter_m": float(np.median(scat)),
                                 "scatter_tecu": float(np.median(scat) / metres_per_tecu)})
            if rows:
                frame = pd.DataFrame(rows)
                frame.to_csv(OUT, mode="a", header=not OUT.exists(), index=False)
            print(f"[{sat}] done: {len(rows)} bin rows in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
