"""Error budget of a delay-based GNSS-R slant TEC observation.

Two kinds of error are kept apart because they behave differently in a map
inversion:

* white error, independent from one 1 s map to the next: thermal noise and
  speckle through the delay estimator (measured with ``ddm.estimator_error``).
  Averaging ``k`` consecutive maps divides it by ``sqrt(k)``.
* track error, constant along one receiver-transmitter track: anything that
  shifts the whole delay of a track, so that averaging does not remove it.
  Three sources are modelled: the mismatch between the true and the assumed
  waveform shape (surface roughness), the residual surface height after
  models (mean sea surface, tides, waves) and the receiver radial orbit error.

A delay is only a TEC once the geometric path is known: one metre of
unmodelled path is 6.2 TECU at L1. That conversion, not the delay grid, is what
makes delay-based TEC hard.

The parameter values for the track terms are assumptions, given as scenarios in
``config/config.yaml`` (``budget``), not measurements; the budget table shows
how the conclusion moves with them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import ddm


@dataclass(frozen=True)
class Scenario:
    name: str
    snr_db: float
    seconds_per_obs: int
    orbit_radial_m: float
    surface_height_m: float
    roughness_log_sigma: float  # standard deviation of ln(true delay spread / assumed)
    estimator: str = "lsfit"


def white_tecu(snr_db: float, method: str = "lsfit", seconds: int = 1, n_trials: int = 400,
               rng=None) -> float:
    """RMS white error of one observation built from ``seconds`` independent 1 s maps."""
    rng = np.random.default_rng(11) if rng is None else rng
    err = ddm.estimator_error([30.0, 80.0, 150.0], snr_db, method, n_trials=n_trials, rng=rng)
    err = err - err.mean()  # the constant part is a bias, counted under track errors
    return float(np.sqrt(np.mean(err**2)) / np.sqrt(seconds))


def shape_tecu(snr_db: float, log_sigma: float, method: str = "lsfit", n_draws: int = 41) -> float:
    """RMS bias from a wrong waveform template, the roughness varying from track to track."""
    if log_sigma <= 0:
        return 0.0
    q = np.linspace(-2.5, 2.5, n_draws)
    weights = np.exp(-0.5 * q**2)
    weights /= weights.sum()
    d = ddm.delay_axis()
    biases = []
    for z in q:
        spread = 70.0 * float(np.exp(log_sigma * z))
        w = ddm.mean_waveform(d, ddm.excess_delay_m(100.0), spread)[None, :] * 10 ** (snr_db / 10)
        est = ddm.estimate_delays(w, d, method, delay_spread_m=70.0)[0]
        biases.append((est - ddm.excess_delay_m(100.0)) / ddm.METRES_PER_TECU)
    b = np.asarray(biases)
    return float(np.sqrt(np.sum(weights * (b - np.sum(weights * b)) ** 2)))


def geometry_tecu(surface_height_m: float, orbit_radial_m: float, incidence_deg: float = 40.0) -> float:
    """Track error (TECU) from unmodelled surface height and receiver radial orbit error.

    A surface displaced by ``h`` changes the reflected path by ``2 h cos(i)``;
    a radial receiver error ``r`` changes it by about ``r cos(i)``.
    """
    c = np.cos(np.radians(incidence_deg))
    path = np.hypot(2.0 * surface_height_m * c, orbit_radial_m * c)
    return float(path / ddm.METRES_PER_TECU)


def scenario_budget(s: Scenario) -> dict:
    white = white_tecu(s.snr_db, s.estimator, s.seconds_per_obs)
    shape = shape_tecu(s.snr_db, s.roughness_log_sigma, s.estimator)
    geom = geometry_tecu(s.surface_height_m, s.orbit_radial_m)
    return {
        "scenario": s.name,
        "snr_db": s.snr_db,
        "seconds_per_obs": s.seconds_per_obs,
        "white_tecu": round(white, 2),
        "track_shape_tecu": round(shape, 2),
        "track_geometry_tecu": round(geom, 2),
        "track_total_tecu": round(float(np.hypot(shape, geom)), 2),
    }


def scenarios_from_config(cfg: dict) -> list[Scenario]:
    return [Scenario(name=name, **vals) for name, vals in cfg["budget"]["scenarios"].items()]
