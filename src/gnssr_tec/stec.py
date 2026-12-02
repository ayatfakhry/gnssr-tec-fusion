"""Ground-based slant TEC from dual-frequency GPS observations.

The observable is the geometry-free combination of the two GPS carriers,
leveled from carrier phase to code over each continuous arc.  The result still
contains the receiver and satellite differential code biases; the satellite
part is removed with CODE observable-specific biases and the receiver part is
estimated inside the map inversion.
"""

from __future__ import annotations


import numpy as np

from .rinex import RinexObs, pick_obs

C_LIGHT = 299792458.0
F1 = 1575.42e6
F2 = 1227.60e6
LAMBDA1 = C_LIGHT / F1
LAMBDA2 = C_LIGHT / F2

# Metres of differential group delay per TECU.
_K = 40.308e16 * (1.0 / F2**2 - 1.0 / F1**2)


def geometry_free_stec(obs: RinexObs) -> dict[str, dict[str, np.ndarray]]:
    """Per-satellite geometry-free STEC, code and phase, before leveling.

    Returns a dict keyed by PRN with arrays ``stec_code`` and ``stec_phase``
    (TECU) on the file's time axis.  Both still contain the differential code
    biases.
    """
    i_c1 = pick_obs(obs.obs_types, "C1")
    i_c2 = pick_obs(obs.obs_types, "C2")
    i_l1 = pick_obs(obs.obs_types, "L1")
    i_l2 = pick_obs(obs.obs_types, "L2")
    if None in (i_c1, i_c2, i_l1, i_l2):
        raise ValueError(f"{obs.marker}: missing a dual-frequency GPS observable")

    out: dict[str, dict[str, np.ndarray]] = {}
    for prn, arr in obs.values.items():
        p1 = arr[:, i_c1]
        p2 = arr[:, i_c2]
        l1 = arr[:, i_l1] * LAMBDA1
        l2 = arr[:, i_l2] * LAMBDA2
        stec_code = (p2 - p1) / _K
        stec_phase = (l1 - l2) / _K
        good = np.isfinite(stec_code) & np.isfinite(stec_phase)
        if good.sum() < 10:
            continue
        out[prn] = {
            "stec_code": np.where(good, stec_code, np.nan),
            "stec_phase": np.where(good, stec_phase, np.nan),
            "good": good,
        }
    return out


def split_arcs(
    times: np.ndarray,
    good: np.ndarray,
    stec_phase: np.ndarray,
    max_gap_s: float = 180.0,
    min_jump_tecu: float = 0.3,
    robust_sigmas: float = 10.0,
) -> list[np.ndarray]:
    """Indices of continuous arcs, splitting on data gaps and phase jumps.

    The jump threshold adapts to the arc's own epoch-to-epoch variability: the
    ionosphere changes smoothly, so a cycle slip stands out as a change far
    larger than the robust scatter of the differences.
    """
    idx = np.flatnonzero(good)
    if idx.size == 0:
        return []
    t = times.astype("datetime64[s]").astype(np.int64)
    phase = stec_phase[idx]
    diffs = np.diff(phase)
    finite = diffs[np.isfinite(diffs)]
    if finite.size:
        centre = np.median(finite)
        sigma = 1.4826 * np.median(np.abs(finite - centre))
        threshold = max(robust_sigmas * sigma, min_jump_tecu)
    else:
        threshold = min_jump_tecu
    arcs: list[list[int]] = [[idx[0]]]
    for k in range(1, idx.size):
        gap = t[idx[k]] - t[idx[k - 1]]
        jump = abs(diffs[k - 1])
        if gap > max_gap_s or (np.isfinite(jump) and jump > threshold):
            arcs.append([idx[k]])
        else:
            arcs[-1].append(idx[k])
    return [np.array(a, dtype=int) for a in arcs]


def leveled_stec(
    obs: RinexObs, min_arc_points: int = 20
) -> dict[str, dict[str, np.ndarray]]:
    """Carrier-leveled absolute slant TEC per satellite, split into arcs.

    Returns ``{prn: {"index": int array, "stec": float array, "arc": int array}}``
    where ``index`` indexes the observation file's time axis.
    """
    gf = geometry_free_stec(obs)
    out: dict[str, dict[str, np.ndarray]] = {}
    for prn, data in gf.items():
        arcs = split_arcs(obs.times, data["good"], data["stec_phase"])
        keep_index: list[int] = []
        keep_stec: list[float] = []
        keep_arc: list[int] = []
        for arc_id, arc in enumerate(arcs):
            if arc.size < min_arc_points:
                continue
            phase = data["stec_phase"][arc]
            code = data["stec_code"][arc]
            offset = np.nanmean(phase - code)
            leveled = phase - offset
            keep_index.extend(arc.tolist())
            keep_stec.extend(leveled.tolist())
            keep_arc.extend([arc_id] * arc.size)
        if keep_index:
            order = np.argsort(keep_index)
            out[prn] = {
                "index": np.asarray(keep_index)[order],
                "stec": np.asarray(keep_stec)[order],
                "arc": np.asarray(keep_arc)[order],
            }
    return out
