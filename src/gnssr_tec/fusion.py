"""Observing-system experiment: what does a GNSS-R leg add to a ground TEC map?

Version 2.0.0 changes the experiment in five ways, each of which removes a
reason a reviewer would give for not believing v1:

1. Truth. ``truth="chapman3d"`` integrates a three-dimensional ionosphere
   (truth3d.py) along the real rays, while the inversion keeps its thin shell.
   ``truth="thinshell"`` reproduces v1, where the observations were made with
   the inversion's own model.
2. Observable. ``observable="differential"`` models what a delay-based GNSS-R
   measurement sees: both legs of the reflection below the receiver.
   ``observable="v1"`` keeps the v1 reflected-leg-only value.
3. Error. The GNSS-R error is split into a white part and a part constant
   along each receiver-transmitter track, with sizes from the error budget
   (budget.py) instead of a free 50 % knob. With ``track_bias="estimate"`` the
   inversion solves for one bias per track, so the GNSS-R leg contributes only
   relative TEC, which is what an uncalibrated delay measurement can give.
4. Weighting. Observations are weighted by their stated error
   (``weighting="sigma"``); v1 gave a GNSS-R value the weight of a ground one
   whatever its error (``weighting="equal"``), which by itself makes a fused
   map worse than the ground map once the GNSS-R error is large.
5. Statistics. Several noise realisations per setting, networks chosen by
   geography, and errors scored separately where the ground network sees the
   ionosphere and where it does not.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import truth3d
from .invert import Grid, invert

HOURS = 24


@dataclass
class Setting:
    truth: str = "chapman3d"           # chapman3d | thinshell
    observable: str = "differential"   # differential | v1
    white_tecu: float = 3.0
    track_tecu: float = 0.0
    track_bias: str = "estimate"       # estimate | none
    weighting: str = "sigma"           # sigma | equal
    ground_white_tecu: float = 1.0
    ground_arc_tecu: float = 2.0       # leveling error, constant along a ground arc
    station_bias_tecu: float = 8.0
    use_gnssr: bool = True
    extra: dict = field(default_factory=dict)


def tracks(reflections: pd.DataFrame, max_gap_s: float = 60.0) -> np.ndarray:
    """Track id per reflection: same receiver and transmitter, no gap above ``max_gap_s``."""
    r = reflections.sort_values(["receiver", "gps_prn", "time"])
    tt = pd.to_datetime(r["time"])
    t = (tt - tt.min()).dt.total_seconds()  # unit-safe (pandas 3 stores microseconds)
    new = (r["receiver"] != r["receiver"].shift()) | (r["gps_prn"] != r["gps_prn"].shift()) | \
        (t.diff().fillna(np.inf) > max_gap_s)
    ids = pd.Series(np.cumsum(new.to_numpy()), index=r.index)
    return ids.reindex(reflections.index).to_numpy()


class Prepared:
    """Noise-free observations of one day and network, reused by every realisation."""

    def __init__(self, day, gim, ground, reflections, grid: Grid, cfg: dict, truth: str, observable: str,
                 storm: bool, assumed_hmf2_km: float | None = None, hmf2_field=None,
                 assumed_hmf2_field=None):
        self.day, self.grid, self.cfg = day, grid, cfg
        self.start = pd.Timestamp(day)
        tcfg = cfg["truth3d"]
        self.profile = truth3d.Profile(
            hmf2_km=tcfg["hmf2_storm_km"] if storm else tcfg["hmf2_km"],
            scale_height_km=tcfg["scale_height_km"],
            plasmasphere_fraction=tcfg["plasmasphere_fraction"],
            plasmasphere_scale_km=tcfg["plasmasphere_scale_km"], hmf2_field=hmf2_field)
        # What the inversion assumes about the layer height. ``assumed_hmf2_km`` set to the
        # truth's value gives an oracle run that isolates everything except that assumption.
        assumed = tcfg["assumed_hmf2_km"] if assumed_hmf2_km is None else assumed_hmf2_km
        self.assumed = truth3d.Profile(hmf2_km=assumed, scale_height_km=tcfg["scale_height_km"],
                                       plasmasphere_fraction=tcfg["plasmasphere_fraction"],
                                       plasmasphere_scale_km=tcfg["plasmasphere_scale_km"],
                                       hmf2_field=assumed_hmf2_field)
        self.hmf2_field, self.assumed_hmf2_field = hmf2_field, assumed_hmf2_field
        self.gim = gim

        g = ground.copy()
        g["time"] = pd.to_datetime(g["time"])
        g["hour"] = np.clip(((g["time"] - self.start).dt.total_seconds() // 3600).astype(int), 0, HOURS - 1)
        g["clean"] = self._ground_truth(g, truth)
        self.ground = g

        r = reflections.copy().reset_index(drop=True)
        sec = (pd.to_datetime(r["time"]) - pd.to_datetime(r["time"]).dt.floor("D")).dt.total_seconds()
        r["time"] = self.start + pd.to_timedelta(sec, unit="s")  # geometry day mapped onto the study day
        r["hour"] = np.clip((sec // 3600).astype(int), 0, HOURS - 1).to_numpy()
        r["track"] = tracks(r)
        r["clean"] = self._gnssr_truth(r, truth, observable)
        self.reflections, self.observable = r, observable

        lat_g, lon_g = np.meshgrid(grid.lats, grid.lons, indexing="ij")
        self.truth_grid = np.stack([np.asarray(gim.at(self._epoch(h), lat_g, lon_g), float) for h in range(HOURS)])
        self.covered = self._coverage(cfg["fusion"]["coverage_radius_km"])

    def _epoch(self, h):
        return (self.start + pd.Timedelta(hours=h) + pd.Timedelta(minutes=30)).to_pydatetime()

    def _hour_ts(self, h):
        return self.start + pd.Timedelta(hours=h)

    def _vtec_fn(self, h):
        epoch = self._epoch(h)
        return lambda lat, lon: self.gim.at(epoch, lat, lon)

    def _ground_truth(self, g, truth):
        if truth == "nequick":
            return g["nequick_stec_tecu"].to_numpy(dtype=float)
        out = np.empty(len(g))
        for h in range(HOURS):
            k = np.flatnonzero(g["hour"].to_numpy() == h)
            if not k.size:
                continue
            f = self._vtec_fn(h)
            sub = g.iloc[k]
            if truth == "thinshell":
                out[k] = f(sub["ipp_lat"].to_numpy(), sub["ipp_lon"].to_numpy()) * sub["mapping"].to_numpy()
            else:
                out[k] = truth3d.ground_stec(sub, f, self.profile.with_hour(self._hour_ts(h)))
        return out

    def _gnssr_truth(self, r, truth, observable):
        if truth == "nequick":
            return r["nequick_stec_tecu"].to_numpy(dtype=float)
        out = np.empty(len(r))
        for h in range(HOURS):
            k = np.flatnonzero(r["hour"].to_numpy() == h)
            if not k.size:
                continue
            f = self._vtec_fn(h)
            sub = r.iloc[k]
            ref = f(sub["ipp_ref_lat"].to_numpy(), sub["ipp_ref_lon"].to_numpy()) * sub["mf_ref"].to_numpy()
            if observable == "v1":
                if truth != "thinshell":
                    raise ValueError("the v1 observable is only defined for the thin-shell truth")
                out[k] = ref
                continue
            if truth == "thinshell":
                inc = f(sub["ipp_inc_lat"].to_numpy(), sub["ipp_inc_lon"].to_numpy()) * sub["mf_inc"].to_numpy()
                prof = self.profile.with_hour(self._hour_ts(h))
                frac = np.array([prof.fraction_below(2 * s, la, lo) for s, la, lo in
                                 zip(sub["shell_ref_km"].to_numpy(), sub["ipp_ref_lat"].to_numpy(),
                                     sub["ipp_ref_lon"].to_numpy())])
                out[k] = frac * (inc + ref)
            else:
                out[k] = truth3d.gnssr_stec(sub, f, self.profile.with_hour(self._hour_ts(h)),
                                            self.cfg["iono_shell_height_km"])
        return out

    def _coverage(self, radius_km):
        """Grid nodes within ``radius_km`` of a ground pierce point (any hour)."""
        lat_g, lon_g = np.meshgrid(self.grid.lats, self.grid.lons, indexing="ij")
        pts = self.ground[["ipp_lat", "ipp_lon"]].drop_duplicates().to_numpy()
        pts = pts[:: max(1, len(pts) // 4000)]
        la1, lo1 = np.radians(lat_g.ravel())[:, None], np.radians(lon_g.ravel())[:, None]
        la2, lo2 = np.radians(pts[:, 0])[None, :], np.radians(pts[:, 1])[None, :]
        a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
        dist = 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        return (dist.min(axis=1) <= radius_km).reshape(lat_g.shape)

    # ------------------------------------------------------------------ run
    def ground_observations(self, s: Setting, rng) -> pd.DataFrame:
        g = self.ground
        stations = sorted(g["station"].unique())
        sb = dict(zip(stations, rng.normal(0.0, s.station_bias_tecu, len(stations))))
        arc_key = g["station"].astype(str) + ":" + g["prn"].astype(str) + ":" + g["arc"].astype(str)
        arcs = arc_key.unique()
        ab = dict(zip(arcs, rng.normal(0.0, s.ground_arc_tecu, len(arcs))))
        ground = pd.DataFrame({
            "time": g["time"], "station": g["station"], "bias_id": g["station"],
            "ipp_lat": g["ipp_lat"], "ipp_lon": g["ipp_lon"], "mapping": g["mapping"], "elev_deg": g["elev_deg"],
            "sigma": float(np.hypot(s.ground_white_tecu, s.ground_arc_tecu)),
            "stec_tecu": g["clean"].to_numpy() + g["station"].map(sb).to_numpy() + arc_key.map(ab).to_numpy()
            + rng.normal(0.0, s.ground_white_tecu, len(g)),
        })
        return ground

    def gnssr_observations(self, s: Setting, rng) -> pd.DataFrame:
        r = self.reflections
        tids = np.unique(r["track"])
        tb = dict(zip(tids, rng.normal(0.0, s.track_tecu, len(tids)) if s.track_tecu > 0 else np.zeros(len(tids))))
        two_legs = self.observable == "differential"
        if two_legs:
            frac = np.empty(len(r))
            for h in range(HOURS):
                k = np.flatnonzero(r["hour"].to_numpy() == h)
                if not k.size:
                    continue
                prof = self.assumed.with_hour(self._hour_ts(h))
                sub = r.iloc[k]
                frac[k] = [prof.fraction_below(2 * v, la, lo) for v, la, lo in
                           zip(sub["shell_ref_km"].to_numpy(), sub["ipp_ref_lat"].to_numpy(),
                               sub["ipp_ref_lon"].to_numpy())]
        else:
            frac = np.ones(len(r))
        gnssr = pd.DataFrame({
            "time": r["time"], "station": "",
            "bias_id": ("trk" + r["track"].astype(str)) if s.track_bias == "estimate" else "",
            "ipp_lat": r["ipp_ref_lat"], "ipp_lon": r["ipp_ref_lon"], "mapping": r["mf_ref"],
            "ipp2_lat": r["ipp_inc_lat"] if two_legs else np.nan,
            "ipp2_lon": r["ipp_inc_lon"] if two_legs else np.nan,
            "mapping2": r["mf_inc"] if two_legs else np.nan,
            "scale": frac,
            "elev_deg": r["elev_ref_deg"],
            "sigma": float(np.hypot(s.white_tecu, 0.0 if s.track_bias == "estimate" else s.track_tecu)),
            "stec_tecu": r["clean"].to_numpy() + r["track"].map(tb).to_numpy()
            + rng.normal(0.0, s.white_tecu, len(r)),
        })
        return gnssr

    def score(self, vtec) -> dict:
        d = vtec - self.truth_grid
        cov = np.broadcast_to(self.covered, d.shape)

        def rms(x):
            return float(np.sqrt(np.mean(x**2))) if x.size else float("nan")
        return {"rmse": rms(d), "rmse_covered": rms(d[cov]), "rmse_gap": rms(d[~cov]),
                "bias": float(np.mean(d))}

    def solve(self, obs: pd.DataFrame, s: Setting) -> np.ndarray:
        inv = self.cfg["inversion"]
        w = None
        if s.weighting == "equal":
            w = np.maximum(np.sin(np.radians(obs["elev_deg"].to_numpy(float))), 0.05) ** inv["elevation_weight_power"]
        model = invert(obs, self.grid, hours=HOURS, laplacian_weight=inv["laplacian_weight"],
                       time_weight=inv["time_smooth_weight"], elevation_power=inv["elevation_weight_power"],
                       weights=w, start=self.start)
        return model["vtec"]

    def run(self, s: Setting, realisation: int, seed_base: int = 0) -> dict:
        """One realisation. Ground noise depends only on the realisation, so every
        GNSS-R setting is compared with the same ground map (a paired design)."""
        key = (realisation, seed_base, s.ground_white_tecu, s.ground_arc_tecu, s.station_bias_tecu, s.weighting)
        if not hasattr(self, "_ground_cache"):
            self._ground_cache = {}
        if key not in self._ground_cache:
            ground = self.ground_observations(s, np.random.default_rng([seed_base, realisation, 0]))
            self._ground_cache[key] = (ground, self.score(self.solve(ground, s)))
        ground, gscore = self._ground_cache[key]
        out = {"realisation": realisation, "n_ground": len(ground),
               "n_tracks": int(self.reflections["track"].nunique()),
               "covered_share": float(self.covered.mean())}
        out.update({f"ground_{k}": v for k, v in gscore.items()})
        if s.use_gnssr:
            setting_seed = int(round(1000 * s.white_tecu)) * 7919 + int(round(1000 * s.track_tecu))
            gnssr = self.gnssr_observations(s, np.random.default_rng([seed_base, realisation, 1, setting_seed]))
            out["n_gnssr"] = len(gnssr)
            f = self.score(self.solve(pd.concat([ground, gnssr], ignore_index=True), s))
            out.update({f"fused_{k}": v for k, v in f.items()})
        return out


def select_network(ground: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Keep the named stations (all when ``names`` is empty)."""
    if not names:
        return ground
    return ground[ground["station"].isin(names)]
