"""Summary, figures and the pre-registration check, on a runs table made by the real experiment code."""
import importlib
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

from conftest import DAY, AnalyticGim, make_ground, make_reflections
from gnssr_tec.fusion import Prepared, Setting

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pr = importlib.import_module("07_preregistration")
figs = importlib.import_module("05_figures")


@pytest.fixture(scope="module")
def runs(cfg, grid):
    st = {"AAA1": (36.0, 2.0), "BBB1": (40.0, 8.0)}
    rows = []
    for net, stations in (("all", st), ("no_africa_mideast", st), ("sparse6", st), ("sparse3", st)):
        def add(truth, obs, tb, wt, assumed, whites, trackss):
            p = Prepared(DAY, AnalyticGim(), make_ground(n_per_station=300, stations=stations),
                         make_reflections(n_tracks=30), grid, cfg, truth, obs, True, assumed)
            for w in whites:
                for t in trackss:
                    for r in range(2):
                        row = p.run(Setting(truth=truth, observable=obs, white_tecu=w, track_tecu=t,
                                            track_bias=tb, weighting=wt), r)
                        row.update(day=DAY, network=net, truth=truth, observable=obs, track_bias=tb, weighting=wt,
                                   white_tecu=w, track_tecu=t, truth_hmf2_km=p.profile.hmf2_km,
                                   assumed_hmf2_km=p.assumed.hmf2_km)
                        rows.append(row)
        if net == "all":
            add("thinshell", "v1", "none", "equal", None, (3.0, 100.0), (0.0,))
        add("chapman3d", "differential", "estimate", "sigma", None, (3.0,), (30.0,))
        add("chapman3d", "differential", "none", "sigma", None, (3.0,), (0.0,))
        add("chapman3d", "differential", "none", "sigma", cfg["truth3d"]["hmf2_storm_km"], (3.0,), (0.0,))
    return pd.DataFrame(rows)


def test_blocks_are_identified(runs):
    for name in "ABCD":
        assert not pr.block(runs, name).empty


def test_every_hypothesis_is_evaluated(runs):
    res = pr.evaluate(runs)
    assert [r["id"] for r in res] == ["H1", "H2", "H3", "H4", "H5"]
    assert all(r["status"] in ("pass", "fail") for r in res)


def test_missing_blocks_are_not_evaluable(runs):
    res = {r["id"]: r["status"] for r in pr.evaluate(runs[runs.truth == "thinshell"])}
    assert res["H3"] == "not evaluable" and res["H5"] == "not evaluable"


def test_document_lists_the_same_hypotheses():
    text = (ROOT / "PREREGISTRATION.md").read_text()
    ids = [line.split("|")[1].strip() for line in text.splitlines() if line.startswith("| H")]
    assert ids == ["H1", "H2", "H3", "H4", "H5"]


def test_summary_and_figure(runs, tmp_path):
    df = runs.copy()
    df["block"] = figs.block_of(df)
    s = figs.summarise(df, n_boot=200)
    assert {"gain_all", "gain_gap_lo", "gain_gap_hi"} <= set(s.columns)
    assert np.all(s.gain_all_lo <= s.gain_all_hi)
    figs.figure_fusion(s, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 10_000
