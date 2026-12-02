"""README numbers come from the result tables."""
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()


def test_estimator_rows():
    e = pd.read_csv(ROOT / "results/tables/estimator_error_v2.csv").set_index("snr_db")
    for snr in (2.0, 4.0, 8.0, 10.0, 14.0):
        r = e.loc[snr]
        cells = f"| {snr:.0f} | {r.peak_rms_tecu:.0f} | {r.parabolic_rms_tecu:.0f} | {r.centroid_rms_tecu:.0f} | {r.lsfit_rms_tecu:.0f} |"
        assert cells in README, snr


def test_budget_rows():
    b = pd.read_csv(ROOT / "results/tables/error_budget.csv")
    for r in b.itertuples():
        assert f"| {r.scenario} | {r.snr_db:.0f} | {r.seconds_per_obs} | {r.white_tecu:.1f} |" in README


def test_pooled_v1_inversion_rmse():
    for day in ("2024-05-10", "2024-05-05"):
        t = pd.read_csv(ROOT / f"results/v1/tables/inversion_score_{day}.csv")
        pooled = np.sqrt((t.rmse**2 * t.n).sum() / t.n.sum())
        assert f"{pooled:.2f} TECU" in README or f"{pooled:.2f} and" in README


def test_v1_estimator_claim_was_mostly_bias():
    """The README's statement that 92-96 % of the v1 peak-type error at 14 dB was a constant."""
    import sys

    sys.path.insert(0, str(ROOT / "src"))
    from gnssr_tec import ddm

    rng = np.random.default_rng(0)
    d = ddm.delay_axis()
    tau = ddm.excess_delay_m(np.array([60.0, 120.0, 30.0, 200.0, 90.0] * 40))
    snr = 14.0
    amp = 10 ** (snr / 10)
    w = np.vstack([ddm.mean_waveform(d, t) * amp for t in tau])  # v1-style noise:
    w = np.clip(w + rng.normal(0, amp / 10 ** (snr / 20), w.shape), 0, None)
    for m in ("peak", "parabolic", "centroid"):
        e = (ddm.estimate_delays(w, d, m, calibrate=False) - tau) / ddm.METRES_PER_TECU
        assert abs(e.mean()) / np.sqrt(np.mean(e**2)) > 0.85, m
