"""Delay waveform forward model and delay estimators for a CYGNSS-class instrument.

The GNSS-R leg of this study is a forward model, not a retrieval from measured
delay-Doppler maps: a true excess delay is placed on the instrument's delay axis,
noise is added, and the delay is estimated back. The spread between estimate and
truth is the per-observation error caused by noise and by the estimator.

Instrument facts (CYGNSS Level 1 documentation, UM 148-0397-01): the compressed
delay-Doppler map has 17 delay bins at 0.25 C/A chip with the specular point
near bin 9, and is an incoherent average of 1 ms coherent looks over 1 s.

Noise model (changed in 2.0.0). Each bin of a 1 s map is the average of
``n_looks`` = 1000 incoherent looks. Thermal noise and speckle are both
exponentially distributed per look, so after averaging a bin with mean power
``P = S * m(tau) + N`` fluctuates with standard deviation ``P / sqrt(n_looks)``.
The peak signal-to-noise ratio is the power ratio ``S / N``, as in the CYGNSS
``ddm_snr`` variable. The noise floor is estimated from the bins ahead of the
leading edge and subtracted.

Version 1.0.0 used a standard deviation of ``S / 10**(snr/20)``, which treats a
power ratio as an amplitude ratio and ignores the 1000 looks (the variable was
defined but never used). It overstated the noise six to fourteen times. Its
peak, parabolic and centroid estimators were also not calibrated for the known
offset between the waveform maximum and the specular delay (about half a chip),
so their errors were mostly that constant offset. Both are fixed here.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf

C_LIGHT = 299792458.0
F_L1 = 1575.42e6
CHIP_SECONDS = 1.0 / 1.023e6
CHIP_METRES = C_LIGHT * CHIP_SECONDS  # 293.05 m

#: metres of L1 group delay produced by one TECU
METRES_PER_TECU = 40.308e16 / F_L1**2  # 0.1624 m

#: TECU represented by one delay bin of the standard product
TECU_PER_DELAY_BIN = 0.25 * CHIP_METRES / METRES_PER_TECU  # ~451 TECU

N_LOOKS = 1000
NOISE_BINS = 3  # bins ahead of the leading edge used to estimate the noise floor
ESTIMATORS = ("peak", "parabolic", "centroid", "lsfit")


def delay_axis(n_bins: int = 17, bin_chips: float = 0.25, centre: int = 9) -> np.ndarray:
    """Delay of each map bin relative to the specular point, in metres."""
    offsets = np.arange(n_bins) - (centre - 1)
    return offsets * bin_chips * CHIP_METRES


def excess_delay_m(stec_tecu):
    """Excess path delay of a total slant TEC, in metres."""
    return np.asarray(stec_tecu) * METRES_PER_TECU


def mean_waveform(delays_m, tau_m=0.0, delay_spread_m: float = 70.0, coherence: float = 0.0) -> np.ndarray:
    """Noise-free waveform shape with unit peak.

    The incoherent part is a leading edge set by the surface delay spread (an
    error function of standard deviation ``delay_spread_m``/2) times a C/A
    correlation triangle; ``coherence`` blends in a one-chip coherent peak.
    This is a simplified shape, not a full Zavorotny-Voronovich model.
    """
    lag = (np.asarray(delays_m, dtype=float) - np.asarray(tau_m, dtype=float)[..., None]) / CHIP_METRES \
        if np.ndim(tau_m) else (np.asarray(delays_m, dtype=float) - float(tau_m)) / CHIP_METRES
    sigma = max(delay_spread_m / 2.0 / CHIP_METRES, 1e-3)
    edge = 0.5 * (1.0 + erf(lag / (np.sqrt(2.0) * sigma)))
    triangle = np.clip(1.0 - np.abs(lag - 0.5), 0.0, 1.0)
    coherent = np.clip(1.0 - np.abs(lag), 0.0, 1.0) ** 2
    shape = (1.0 - coherence) * edge * triangle + coherence * coherent
    peak = _peak(delay_spread_m, coherence)
    return shape / peak


def _peak(delay_spread_m, coherence):
    fine = np.linspace(-3.0, 3.0, 6001) * CHIP_METRES
    lag = fine / CHIP_METRES
    sigma = max(delay_spread_m / 2.0 / CHIP_METRES, 1e-3)
    edge = 0.5 * (1.0 + erf(lag / (np.sqrt(2.0) * sigma)))
    shape = (1.0 - coherence) * edge * np.clip(1.0 - np.abs(lag - 0.5), 0.0, 1.0) + \
        coherence * np.clip(1.0 - np.abs(lag), 0.0, 1.0) ** 2
    return float(shape.max())


def noisy_waveforms(delays_m, tau_m, snr_db, rng, n_looks: int = N_LOOKS,
                    delay_spread_m: float = 70.0, coherence: float = 0.0) -> np.ndarray:
    """Floor-subtracted noisy 1 s waveforms, one row per value of ``tau_m``.

    Power per bin is ``S * m + 1`` (noise floor 1, ``S = 10**(snr/10)``), with
    standard deviation ``(S * m + 1) / sqrt(n_looks)``. The floor is then
    estimated from the first ``NOISE_BINS`` bins and subtracted, as a processor
    would do with the noise-only part of the map.
    """
    tau = np.atleast_1d(np.asarray(tau_m, dtype=float))
    snr = np.broadcast_to(np.atleast_1d(np.asarray(snr_db, dtype=float)), tau.shape)
    d = np.asarray(delays_m, dtype=float)
    shape = np.vstack([mean_waveform(d, t, delay_spread_m, coherence) for t in tau])
    power = 10.0 ** (snr[:, None] / 10.0) * shape + 1.0
    obs = power + rng.normal(0.0, 1.0, power.shape) * power / np.sqrt(n_looks)
    floor = obs[:, :NOISE_BINS].mean(axis=1, keepdims=True)
    return obs - floor


def _lsfit(w, d, delay_spread_m, coarse_half_chips=1.5, fine_half_chips=0.03):
    """Least-squares fit of the known shape, amplitude free, delay by grid search."""
    grid = np.arange(-6.0, 6.0 + 0.002, 0.002) * CHIP_METRES
    table = mean_waveform(grid, 0.0, delay_spread_m)
    n = w.shape[0]

    def search(centres, half_m, steps):
        shifts = centres[:, None] + np.linspace(-half_m, half_m, steps)[None, :]
        cost = np.empty(shifts.shape)
        for j in range(steps):
            m = np.interp((d[None, :] - shifts[:, j][:, None]).ravel(), grid, table,
                          left=0.0, right=0.0).reshape(n, -1)
            mm = np.sum(m * m, axis=1)
            a = np.where(mm > 0, np.sum(w * m, axis=1) / np.where(mm > 0, mm, 1.0), 0.0)
            cost[:, j] = np.sum((w - a[:, None] * m) ** 2, axis=1)
        best = np.argmin(cost, axis=1)
        out = shifts[np.arange(n), best]
        inner = (best > 0) & (best < steps - 1)
        k = np.flatnonzero(inner)
        if k.size:
            y0, y1, y2 = cost[k, best[k] - 1], cost[k, best[k]], cost[k, best[k] + 1]
            den = y0 - 2 * y1 + y2
            delta = np.where(den > 0, 0.5 * (y0 - y2) / np.where(den > 0, den, 1.0), 0.0)
            out[k] = shifts[k, best[k]] + np.clip(delta, -1, 1) * (2 * half_m / (steps - 1))
        return out

    coarse = search(np.zeros(n), coarse_half_chips * CHIP_METRES, 61)
    return search(coarse, fine_half_chips * CHIP_METRES, 31)


def _raw_estimate(w, d, method, delay_spread_m):
    if method == "peak":
        return d[np.argmax(w, axis=1)].astype(float)
    if method == "parabolic":
        k = np.argmax(w, axis=1)
        out = d[k].astype(float)
        inner = (k > 0) & (k < len(d) - 1)
        idx = np.flatnonzero(inner)
        if idx.size:
            y0, y1, y2 = w[idx, k[idx] - 1], w[idx, k[idx]], w[idx, k[idx] + 1]
            den = y0 - 2 * y1 + y2
            delta = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den != 0, den, 1.0), 0.0)
            out[idx] = d[k[idx]] + np.clip(delta, -0.5, 0.5) * (d[1] - d[0])
        return out
    if method == "centroid":
        # centroid of the part of the waveform above half its maximum
        peak = w.max(axis=1, keepdims=True)
        win = np.clip(w - 0.5 * peak, 0.0, None)
        tot = win.sum(axis=1)
        out = d[np.argmax(w, axis=1)].astype(float)
        ok = tot > 0
        out[ok] = (win[ok] @ d) / tot[ok]
        return out
    if method == "lsfit":
        return _lsfit(w, d, delay_spread_m)
    raise ValueError(f"unknown estimator {method}")


def estimator_offset(method: str, delays_m=None, delay_spread_m: float = 70.0) -> float:
    """Delay that an estimator returns for a noise-free waveform at zero delay.

    Peak-type estimators locate the waveform maximum, which lies about half a
    chip after the specular delay; a processor removes this known offset. It is
    averaged over sub-bin positions so that it does not depend on where the
    specular point falls between bins.
    """
    d = delay_axis() if delays_m is None else np.asarray(delays_m, dtype=float)
    taus = np.linspace(-0.5, 0.5, 41) * (d[1] - d[0])
    w = np.vstack([mean_waveform(d, t, delay_spread_m) for t in taus])
    return float(np.mean(_raw_estimate(w, d, method, delay_spread_m) - taus))


def estimate_delays(waveforms, delays_m, method: str, delay_spread_m: float = 70.0,
                    calibrate: bool = True) -> np.ndarray:
    """Estimated excess delay (m) for each row of ``waveforms``."""
    w = np.atleast_2d(np.asarray(waveforms, dtype=float))
    d = np.asarray(delays_m, dtype=float)
    est = _raw_estimate(w, d, method, delay_spread_m)
    if calibrate:
        est = est - estimator_offset(method, d, delay_spread_m)
    return est


def estimator_error(stec_true_tecu, snr_db, method, n_trials: int = 200, rng=None,
                    n_looks: int = N_LOOKS, true_spread_m: float = 70.0,
                    template_spread_m: float = 70.0) -> np.ndarray:
    """Per-observation STEC error (TECU) of one estimator, ``n_trials`` per input value.

    ``true_spread_m`` is the surface delay spread that generated the waveform and
    ``template_spread_m`` the one the estimator assumes; a difference between
    them produces a bias, the main waveform-shape systematic.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    d = delay_axis()
    stec = np.repeat(np.atleast_1d(np.asarray(stec_true_tecu, dtype=float)), n_trials)
    tau = excess_delay_m(stec)
    w = noisy_waveforms(d, tau, snr_db, rng, n_looks, true_spread_m)
    est = estimate_delays(w, d, method, template_spread_m)
    return (est - tau) / METRES_PER_TECU
