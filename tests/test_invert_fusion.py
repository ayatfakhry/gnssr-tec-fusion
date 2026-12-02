"""Inversion and the observing-system experiment on synthetic inputs."""
import numpy as np
import pandas as pd
import pytest

from conftest import DAY, AnalyticGim, make_ground, make_reflections
from gnssr_tec.fusion import Prepared, Setting, select_network, tracks
from gnssr_tec.geom import mapping_function
from gnssr_tec.invert import Grid, invert, observation_weights

SPARSE = {"AAA1": (36.0, 2.0), "BBB1": (40.0, 8.0)}


def _linear_obs(n=6000, seed=0, with_bias=True):
    rng = np.random.default_rng(seed)
    h = rng.integers(0, 4, n)
    lat, lon, el = rng.uniform(30, 40, n), rng.uniform(0, 20, n), rng.uniform(15, 90, n)
    mf = mapping_function(el)
    st = rng.choice(["A", "B", "C"], n)
    bias = {"A": 5.0, "B": -3.0, "C": 1.0} if with_bias else {"A": 0.0, "B": 0.0, "C": 0.0}
    truth = 20 + 0.5 * (lat - 30) + 0.3 * lon + 2 * np.sin(h / 24 * 2 * np.pi)
    return pd.DataFrame({"time": pd.Timestamp(DAY) + pd.to_timedelta(h, unit="h"), "station": st,
                         "ipp_lat": lat, "ipp_lon": lon, "mapping": mf, "elev_deg": el,
                         "stec_tecu": truth * mf + pd.Series(st).map(bias).to_numpy() + rng.normal(0, 0.3, n)}), bias


def test_inversion_recovers_field_and_receiver_biases():
    g = Grid(30, 40, 0, 20, 2, 2)
    obs, bias = _linear_obs()
    m = invert(obs, g, 4, ["A", "B", "C"], laplacian_weight=0.01, time_weight=0.01)
    lat, lon = np.meshgrid(g.lats, g.lons, indexing="ij")
    truth = np.stack([20 + 0.5 * (lat - 30) + 0.3 * lon + 2 * np.sin(h / 24 * 2 * np.pi) for h in range(4)])
    assert np.sqrt(np.mean((m["vtec"] - truth) ** 2)) < 0.3
    for k, v in bias.items():
        assert m["receiver_bias_tecu"][k] == pytest.approx(v, abs=0.3)


def test_low_rays_weigh_least():
    """v1 weighted by cos(elevation): low rays most, zenith rays almost nothing."""
    w = observation_weights(pd.DataFrame({"elev_deg": [15.0, 45.0, 90.0]}), elevation_power=2.0)
    assert w[0] < w[1] < w[2]
    ws = observation_weights(pd.DataFrame({"elev_deg": [45.0, 45.0], "sigma": [1.0, 10.0]}), 2.0)
    assert ws[0] == pytest.approx(100 * ws[1])


def test_second_leg_and_scale_enter_the_model():
    g = Grid(30, 40, 0, 20, 2, 2)
    obs, _ = _linear_obs(with_bias=False)
    lat2 = obs["ipp_lat"].to_numpy()[::-1]
    lon2 = obs["ipp_lon"].to_numpy()[::-1]
    h = pd.to_datetime(obs["time"]).dt.hour.to_numpy()
    f = lambda la, lo: 20 + 0.5 * (la - 30) + 0.3 * lo + 2 * np.sin(h / 24 * 2 * np.pi)  # noqa: E731
    obs2 = obs.assign(ipp2_lat=lat2, ipp2_lon=lon2, mapping2=1.2, scale=0.5,
                      stec_tecu=0.5 * (f(obs["ipp_lat"], obs["ipp_lon"]) * obs["mapping"] + f(lat2, lon2) * 1.2))
    m = invert(obs2.drop(columns=["station"]).assign(bias_id=""), g, 4, laplacian_weight=0.01, time_weight=0.01)
    la, lo = np.meshgrid(g.lats, g.lons, indexing="ij")
    truth = np.stack([20 + 0.5 * (la - 30) + 0.3 * lo + 2 * np.sin(k / 24 * 2 * np.pi) for k in range(4)])
    assert np.sqrt(np.mean((m["vtec"] - truth) ** 2)) < 0.3


def test_tracks_split_on_receiver_transmitter_and_gaps():
    r = pd.DataFrame({"receiver": ["R1"] * 4 + ["R2"], "gps_prn": ["G01"] * 4 + ["G01"],
                      "time": pd.to_datetime(["2026-11-15 00:00:00", "2026-11-15 00:00:20", "2026-11-15 00:05:00",
                                              "2026-11-15 00:05:20", "2026-11-15 00:00:00"])})
    t = tracks(r)
    assert t[0] == t[1] and t[1] != t[2] and t[2] == t[3] and t[4] not in t[:4]


@pytest.fixture(scope="module")
def prepared(cfg, grid):
    out = {}
    for truth, obs in (("thinshell", "v1"), ("chapman3d", "differential")):
        out[truth] = Prepared(DAY, AnalyticGim(), make_ground(stations=SPARSE), make_reflections(), grid, cfg,
                              truth, obs, storm=True)
    return out


def _mean(p, s, n=3):
    rows = [p.run(s, r) for r in range(n)]
    return {k: float(np.mean([x[k] for x in rows])) for k in rows[0] if isinstance(rows[0][k], float)}


def test_thin_shell_truth_reproduces_a_large_v1_style_gain(prepared):
    p = prepared["thinshell"]
    r = _mean(p, Setting(truth="thinshell", observable="v1", white_tecu=1.0, track_bias="none"))
    assert r["fused_rmse"] < 0.7 * r["ground_rmse"]
    assert r["fused_rmse_gap"] < r["ground_rmse_gap"]


def test_equal_weighting_makes_noisy_gnssr_hurt_but_sigma_weighting_does_not(prepared):
    p = prepared["thinshell"]
    eq = _mean(p, Setting(truth="thinshell", observable="v1", white_tecu=100.0, track_bias="none",
                          weighting="equal"))
    sg = _mean(p, Setting(truth="thinshell", observable="v1", white_tecu=100.0, track_bias="none"))
    assert eq["fused_rmse"] > eq["ground_rmse"]
    assert sg["fused_rmse"] <= sg["ground_rmse"] * 1.02


def test_estimating_track_biases_absorbs_track_errors(prepared):
    p = prepared["thinshell"]
    big = _mean(p, Setting(truth="thinshell", observable="v1", white_tecu=1.0, track_tecu=50.0, track_bias="estimate"))
    none = _mean(p, Setting(truth="thinshell", observable="v1", white_tecu=1.0, track_tecu=0.0, track_bias="estimate"))
    assert big["fused_rmse"] == pytest.approx(none["fused_rmse"], rel=0.05)


def test_paired_design_shares_the_ground_map(prepared):
    p = prepared["chapman3d"]
    a = p.run(Setting(white_tecu=1.0), 0)
    b = p.run(Setting(white_tecu=30.0), 0)
    assert a["ground_rmse"] == b["ground_rmse"] and a["fused_rmse"] != b["fused_rmse"]


def test_three_d_truth_and_layer_assumption_matter(prepared, cfg, grid):
    """With a 3D truth and a wrong layer height, an absolutely calibrated GNSS-R leg can make the map worse;
    with the true layer height (oracle) it helps. The inversion's thin shell is no longer the truth."""
    wrong = _mean(prepared["chapman3d"], Setting(white_tecu=1.0, track_bias="none"))
    oracle = Prepared(DAY, AnalyticGim(), make_ground(stations=SPARSE), make_reflections(), grid, cfg,
                      "chapman3d", "differential", storm=True, assumed_hmf2_km=cfg["truth3d"]["hmf2_storm_km"])
    good = _mean(oracle, Setting(white_tecu=1.0, track_bias="none"))
    assert good["fused_rmse"] < wrong["fused_rmse"]
    assert good["fused_rmse_gap"] < good["ground_rmse_gap"]


def test_v1_observable_needs_thin_shell_truth(cfg, grid):
    with pytest.raises(ValueError):
        Prepared(DAY, AnalyticGim(), make_ground(n_per_station=50, stations=SPARSE), make_reflections(n_tracks=2),
                 grid, cfg, "chapman3d", "v1", storm=False)


def test_select_network():
    g = make_ground(n_per_station=5)
    assert set(select_network(g, ["AAA1"])["station"]) == {"AAA1"}
    assert len(select_network(g, [])) == len(g)
