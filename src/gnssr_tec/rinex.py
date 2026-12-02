"""RINEX 3 observation and navigation readers (the subset this study needs).

Only what the pipeline uses is implemented: header metadata, GPS observations,
and broadcast ephemerides.  Missing values are returned as NaN rather than
being silently dropped.
"""

from __future__ import annotations

import datetime as dt
import gzip
import pathlib
import re
from dataclasses import dataclass, field

import numpy as np

GPS_OBS_PREFERENCE = {
    "C1": ("C1C", "C1W", "C1P", "C1X"),
    "C2": ("C2W", "C2S", "C2L", "C2X", "C2C"),
    "L1": ("L1C", "L1W", "L1X"),
    "L2": ("L2W", "L2S", "L2L", "L2X"),
}


def open_text(path: str | pathlib.Path):
    path = pathlib.Path(path)
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", errors="replace")
    return open(path, "r", errors="replace")


@dataclass
class RinexObs:
    marker: str
    approx_xyz: np.ndarray
    times: np.ndarray  # datetime64[s]
    prns: list[str]
    values: dict[str, np.ndarray]  # prn -> (n_epoch, n_obs_type) float array
    obs_types: list[str] = field(default_factory=list)


def _header_obs_types(lines: list[str]):
    """Return the GPS observation types declared in the header."""
    types: list[str] = []
    reading = False
    for line in lines:
        label = line[60:].strip()
        if label == "SYS / # / OBS TYPES":
            system = line[0]
            reading = system == "G"
            if reading:
                types.extend(line[7:60].split())
        elif reading and label == "SYS / # / OBS TYPES":
            types.extend(line[7:60].split())
        elif reading and not label and line[0] == " ":
            types.extend(line[7:60].split())
        elif reading and label not in ("SYS / # / OBS TYPES", ""):
            reading = False
    return types


def read_rinex3_obs(path: str | pathlib.Path, system: str = "G") -> RinexObs:
    """Read a RINEX 3 observation file for one constellation."""
    with open_text(path) as handle:
        lines = handle.read().splitlines()

    header_end = next(i for i, line in enumerate(lines) if line[60:].strip() == "END OF HEADER")
    header = lines[: header_end + 1]
    marker = ""
    approx = np.full(3, np.nan)
    obs_types: list[str] = []
    reading = False
    for line in header:
        label = line[60:].strip()
        if label == "MARKER NAME":
            marker = line[:60].strip()
        elif label == "APPROX POSITION XYZ":
            approx = np.array([float(v) for v in line[:60].split()])
        elif label == "SYS / # / OBS TYPES":
            if reading:
                reading = False
            if line[0] == system:
                obs_types.extend(line[7:60].split())
                reading = True
        elif reading and label == "":
            obs_types.extend(line[7:60].split())
        elif label not in ("SYS / # / OBS TYPES", ""):
            reading = False

    if not obs_types:
        raise ValueError(f"{path}: no {system} observation types in header")

    n_obs = len(obs_types)
    times: list[dt.datetime] = []
    records: dict[str, list[tuple[int, np.ndarray]]] = {}

    i = header_end + 1
    n_lines = len(lines)
    while i < n_lines:
        line = lines[i]
        if not line.startswith(">"):
            i += 1
            continue
        parts = line[1:].split()
        if len(parts) < 6:
            i += 1
            continue
        year, month, day, hour, minute = (int(v) for v in parts[:5])
        second = float(parts[5])
        epoch = dt.datetime(year, month, day, hour, minute, int(second), int((second % 1) * 1e6))
        flag = int(parts[6]) if len(parts) > 6 else 0
        n_sat = int(parts[7]) if len(parts) > 7 else 0
        i += 1
        if flag > 1:  # event records: skip their payload
            i += n_sat
            continue
        times.append(epoch)
        for _ in range(n_sat):
            if i >= n_lines:
                break
            sat_line = lines[i]
            i += 1
            prn = sat_line[:3].strip()
            if not prn.startswith(system):
                continue
            row = np.full(n_obs, np.nan)
            for k in range(n_obs):
                field = sat_line[3 + 16 * k : 3 + 16 * (k + 1)]
                text = field.strip()
                if text:
                    # RINEX 3 appends LLI and SNR indicators to the value; keep
                    # only the leading numeric field.
                    try:
                        row[k] = float(text.split()[0])
                    except (ValueError, IndexError):
                        row[k] = np.nan
            records.setdefault(prn, []).append((len(times) - 1, row))

    prns = sorted(records)
    values = {}
    for prn in prns:
        full = np.full((len(times), n_obs), np.nan)
        for epoch_index, row in records[prn]:
            full[epoch_index, :] = row
        values[prn] = full

    return RinexObs(
        marker=marker,
        approx_xyz=approx,
        times=np.array(times, dtype="datetime64[s]"),
        prns=prns,
        values=values,
        obs_types=obs_types,
    )


def pick_obs(obs_types: list[str], key: str) -> int | None:
    """Index of the preferred observation type for ``key`` (e.g. 'C1')."""
    for candidate in GPS_OBS_PREFERENCE[key]:
        if candidate in obs_types:
            return obs_types.index(candidate)
    return None


# ------------------------------------------------------------- navigation
@dataclass
class BroadcastEphemeris:
    prn: str
    toc: dt.datetime
    af0: float
    af1: float
    af2: float
    crs: float
    delta_n: float
    m0: float
    cuc: float
    ecc: float
    cus: float
    sqrt_a: float
    toe: dt.datetime
    cic: float
    omega0: float
    cis: float
    i0: float
    crc: float
    omega: float
    omega_dot: float
    idot: float
    week: int
    toe_seconds: float
    tgd: float


def _float(text: str) -> float:
    text = text.strip()
    if not text:
        return float("nan")
    return float(text.replace("D", "E").replace("d", "e"))


def read_rinex3_nav(path: str | pathlib.Path) -> dict[str, list[BroadcastEphemeris]]:
    """Read GPS broadcast ephemerides from a RINEX 3 mixed navigation file.

    Record starts are detected by pattern rather than by fixed eight-line
    stepping, so files that mix systems or carry blank lines are read safely.
    """
    with open_text(path) as handle:
        lines = handle.read().splitlines()
    start = next(i for i, line in enumerate(lines) if line[60:].strip() == "END OF HEADER") + 1

    record_start = re.compile(r"^([A-Z])(\d{2})\s+(\d{4})\s+(\d{1,2})\s+(\d{1,2})\s+(\d{1,2})\s+(\d{1,2})\s+(\d{1,2})")
    gps_epoch = dt.datetime(1980, 1, 6)

    eph: dict[str, list[BroadcastEphemeris]] = {}
    i = start
    while i < len(lines) - 7:
        match = record_start.match(lines[i])
        if match is None:
            i += 1
            continue
        system = match.group(1)
        prn = f"{system}{match.group(2)}"
        if system != "G":
            i += 8
            continue
        try:
            year, month, day, hour, minute, second = (int(match.group(k)) for k in range(3, 9))
            head = lines[i]
            vals = [_float(head[23 + 19 * k : 23 + 19 * (k + 1)]) for k in range(3)]
            body: list[float] = []
            for j in range(1, 8):
                line = lines[i + j].ljust(80)
                body.extend(_float(line[4 + 19 * k : 4 + 19 * (k + 1)]) for k in range(4))
        except (ValueError, IndexError):
            i += 1
            continue
        toc = dt.datetime(year, month, day, hour, minute, second)
        week = int(body[18])
        toe = gps_epoch + dt.timedelta(weeks=week, seconds=body[8])
        eph.setdefault(prn, []).append(
            BroadcastEphemeris(
                prn=prn,
                toc=toc,
                af0=vals[0],
                af1=vals[1],
                af2=vals[2],
                crs=body[1],
                delta_n=body[2],
                m0=body[3],
                cuc=body[4],
                ecc=body[5],
                cus=body[6],
                sqrt_a=body[7],
                toe=toe,
                cic=body[9],
                omega0=body[10],
                cis=body[11],
                i0=body[12],
                crc=body[13],
                omega=body[14],
                omega_dot=body[15],
                idot=body[16],
                week=week,
                toe_seconds=body[8],
                tgd=body[22],
            )
        )
        i += 8
    return eph
