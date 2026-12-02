"""Waveform noise model and delay estimators."""
import numpy as np
import pytest

from gnssr_tec import ddm


def test_tecu_per_bin():
    assert ddm.TECU_PER_DELAY_BIN == pytest.approx(451.0, abs=1.0)
    assert ddm.METRES_PER_TECU == pytest.approx(0.1624, abs=1e-4)


def test_noise_follows_looks_and_power_snr():
    """Std of a bin is (S m + N) / sqrt(looks), S/N the power ratio (v1 used S/10**(snr/20), no looks)."""
    rng = np.random.default_rng(0)
    d = ddm.delay_axis()
    snr = 10.0
    w = ddm.noisy_waveforms(d, np.zeros(20000), snr, rng)
    m = ddm.mean_waveform(d, 0.0) * 10 ** (snr / 10)
    k = int(np.argmax(m))
    assert w[:, k].mean() == pytest.approx(m[k] - m[: ddm.NOISE_BINS].mean(), rel=0.01)
    # floor bins: noise plus whatever signal leaks into them (the leading edge is an erf)
    floor_bins = m[: ddm.NOISE_BINS] + 1.0
    floor_err = np.sqrt(np.sum(floor_bins**2)) / ddm.NOISE_BINS / np.sqrt(ddm.N_LOOKS)
    expected = np.hypot((m[k] + 1) / np.sqrt(ddm.N_LOOKS), floor_err)
    assert w[:, k].std() == pytest.approx(expected, rel=0.03)
    v1_sigma = 10 ** (snr / 10) / 10 ** (snr / 20)
    assert v1_sigma / expected > 5  # six to fourteen times between 14 and 4 dB


@pytest.mark.parametrize("method", ddm.ESTIMATORS)
def test_calibrated_estimators_have_small_bias(method):
    rng = np.random.default_rng(1)
    e = ddm.estimator_error([40.0, 120.0], 10.0, method, n_trials=300, rng=rng)
    limit = 100.0 if method == "peak" else 25.0  # peak picking is quantised to a 451 TECU bin
    assert abs(e.mean()) < limit


def test_uncalibrated_peak_is_dominated_by_the_known_offset():
    """The v1 failure: without removing the half-chip offset, the error is mostly a constant."""
    rng = np.random.default_rng(2)
    d = ddm.delay_axis()
    w = ddm.noisy_waveforms(d, np.full(200, ddm.excess_delay_m(100.0)), 14.0, rng)
    raw = ddm.estimate_delays(w, d, "centroid", calibrate=False)
    err = (raw - ddm.excess_delay_m(100.0)) / ddm.METRES_PER_TECU
    assert abs(err.mean()) > 5 * err.std()


def test_lsfit_improves_with_snr_and_beats_peak():
    rng = np.random.default_rng(3)
    rms = {s: float(np.sqrt(np.mean(ddm.estimator_error([60.0, 150.0], s, "lsfit", n_trials=300, rng=rng) ** 2)))
           for s in (2.0, 8.0, 14.0)}
    assert rms[2.0] > rms[8.0] > rms[14.0]
    peak = np.sqrt(np.mean(ddm.estimator_error([60.0, 150.0], 14.0, "peak", n_trials=300, rng=rng) ** 2))
    assert peak > 5 * rms[14.0]


def test_template_mismatch_biases_the_fit():
    rng = np.random.default_rng(4)
    same = ddm.estimator_error([100.0], 14.0, "lsfit", n_trials=200, rng=rng)
    wrong = ddm.estimator_error([100.0], 14.0, "lsfit", n_trials=200, rng=rng, true_spread_m=150.0)
    assert abs(wrong.mean()) > abs(same.mean()) + 10.0


def test_rng_argument_is_used():
    a = ddm.estimator_error([100.0], 8.0, "centroid", n_trials=20, rng=np.random.default_rng(5))
    b = ddm.estimator_error([100.0], 8.0, "centroid", n_trials=20, rng=np.random.default_rng(5))
    c = ddm.estimator_error([100.0], 8.0, "centroid", n_trials=20, rng=np.random.default_rng(6))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
