"""Download helpers for the study's open data sources.

Every file is cached under ``data/raw`` so that the pipeline is restartable and
so that the repository can state exactly which inputs produced a result.
"""

from __future__ import annotations

import gzip
import pathlib
import re
import shutil
import subprocess
import urllib.error
import urllib.request

from .config import doy

USER_AGENT = "gnssr-tec-fusion/1.0 (research data pipeline)"


def _fetch(url: str, target: pathlib.Path, timeout: int = 120) -> pathlib.Path:
    """Download ``url`` to ``target`` unless it is already cached."""
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response, open(
        target, "wb"
    ) as handle:
        shutil.copyfileobj(response, handle)
    return target


def list_archive(url: str, timeout: int = 120) -> list[str]:
    """File names listed in an Apache-style directory index."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        html = response.read().decode("utf-8", errors="replace")
    return re.findall(r'href="([^"/?][^"]*)"', html)


def station_obs_files(cfg, day: str) -> dict[str, tuple[str, str]]:
    """Map 4-character station name to (url, file name) for one day.

    Both the IGS and EUREF archives are scanned; a station present in both is
    taken from IGS.
    """
    found: dict[str, tuple[str, str]] = {}
    yyyy, ddd = day[:4], f"{doy(day):03d}"
    for key in ("euref_obs", "igs_obs"):
        base = cfg["archives"][key].format(yyyy=yyyy, doy=ddd)
        try:
            names = list_archive(base)
        except (urllib.error.URLError, TimeoutError):
            continue
        for name in names:
            if not name.endswith("_30S_MO.crx.gz"):
                continue
            station = name[:4]
            found[station] = (f"{base}/{name}", name)
    return found


def fetch_station_day(cfg, day: str, station: str, available: dict | None = None):
    """Download the observation and navigation files for one station-day.

    Returns ``(obs_path, nav_path)`` or ``None`` when the station is absent.
    """
    available = available if available is not None else station_obs_files(cfg, day)
    if station not in available:
        return None
    url, name = available[station]
    raw = cfg["data_root"] / "raw" / "rinex" / day
    obs_gz = _fetch(url, raw / name)
    nav_name = name.replace("_30S_MO.crx.gz", "_MN.rnx.gz")
    nav_gz = _fetch(url.replace(name, nav_name), raw / nav_name)
    return obs_gz, nav_gz


def decompress_obs(obs_gz: pathlib.Path) -> pathlib.Path:
    """Hatanaka-decompress a CRINEX observation file to RINEX."""
    rnx = obs_gz.with_name(obs_gz.name.replace(".crx.gz", ".rnx"))
    if rnx.exists() and rnx.stat().st_size > 0:
        return rnx
    crx = obs_gz.with_name(obs_gz.name.replace(".gz", ""))
    with gzip.open(obs_gz, "rb") as src, open(crx, "wb") as dst:
        shutil.copyfileobj(src, dst)
    binary = shutil.which("crx2rnx") or str(pathlib.Path.home() / ".local/bin/crx2rnx")
    subprocess.run([binary, "-f", str(crx)], check=True, capture_output=True)
    return rnx


def fetch_code_products(cfg, day: str) -> tuple[pathlib.Path, pathlib.Path | None]:
    """CODE final ionosphere maps and observable-specific biases for one day."""
    yyyy, ddd = day[:4], f"{doy(day):03d}"
    raw = cfg["data_root"] / "raw" / "code"
    gim = _fetch(
        cfg["archives"]["code_gim"].format(yyyy=yyyy, doy=ddd),
        raw / f"COD0OPSFIN_{yyyy}{ddd}0000_01D_01H_GIM.INX.gz",
    )
    osb_path = None
    try:
        osb_path = _fetch(
            cfg["archives"]["code_osb"].format(yyyy=yyyy, doy=ddd),
            raw / f"COD0OPSFIN_{yyyy}{ddd}0000_01D_01D_OSB.BIA.gz",
        )
    except (urllib.error.URLError, TimeoutError):
        osb_path = None
    return gim, osb_path


def fetch_tles(cfg, norad_ids: list[int]) -> pathlib.Path:
    """Two-line elements for the CYGNSS observatories."""
    raw = cfg["data_root"] / "raw" / "tle"
    raw.mkdir(parents=True, exist_ok=True)
    out = raw / "cygnss.tle"
    if out.exists() and out.stat().st_size > 0:
        return out
    lines: list[str] = []
    for norad in norad_ids:
        url = cfg["archives"]["celestrak_tle"].format(norad=norad)
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                text = response.read().decode("utf-8", errors="replace").strip()
        except urllib.error.HTTPError:
            continue
        if text:
            lines.append(text)
    out.write_text("\n".join(lines) + "\n")
    return out


def fetch_kp(cfg) -> pathlib.Path:
    return _fetch(cfg["archives"]["kp_ap"], cfg["data_root"] / "raw" / "indices" / "Kp_ap.txt")
