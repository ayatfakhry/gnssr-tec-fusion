"""Download the CYGNSS L1 science-record granules the fusion needs (the geometry study and the delay-Doppler validation).

The granules live in PO.DAAC's protected S3 bucket and are served through the
archive endpoint only to an authenticated request. Authentication is an Earthdata
Login bearer token, read from a file so it never appears on a command line:

    EARTHDATA_TOKEN_FILE=$HOME/.earthdata_token python scripts/16_fetch_cygnss.py

For each configured study day the script asks CMR (open, no login) for the
granules of the collection, downloads each one with curl, checks it against the
public .md5 sidecar, and appends a row to data/raw/cygnss/manifest.csv recording
the URL, byte size, md5 and outcome. It skips a file that is already present and
matches its sidecar, so a re-run resumes.

Usage:  python scripts/16_fetch_cygnss.py [--days 2024-05-05 2024-05-10]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
COLLECTION = "C2832195379-POCLOUD"  # CYGNSS_L1_V3.2
CMR = "https://cmr.earthdata.nasa.gov/search/granules.json"
MANIFEST = ROOT / "data" / "raw" / "cygnss" / "manifest.csv"
FIELDS = ["day", "granule", "url", "bytes", "md5", "status"]


def token() -> str:
    path = os.environ.get("EARTHDATA_TOKEN_FILE")
    if not path or not pathlib.Path(path).exists():
        sys.exit("set EARTHDATA_TOKEN_FILE to a file holding an Earthdata bearer token")
    return pathlib.Path(path).read_text().strip()


def granules(day: str) -> list[dict]:
    url = (f"{CMR}?collection_concept_id={COLLECTION}"
           f"&temporal={day}T00:00:00Z,{day}T23:59:59Z&page_size=50")
    with urllib.request.urlopen(url, timeout=60) as response:
        feed = json.load(response)["feed"]["entry"]
    out = []
    for entry in feed:
        data = [l["href"] for l in entry.get("links", []) if "data#" in (l.get("rel") or "")
                and l["href"].endswith(".nc")]
        if data:
            out.append({"granule": entry["title"], "url": data[0],
                        "bytes": float(entry.get("granule_size") or 0)})
    return sorted(out, key=lambda g: g["granule"])


def md5_of(path: pathlib.Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_md5(url: str) -> str:
    """The published md5 sidecar, from the public bucket (curl handles its redirect)."""
    md5_url = url.replace("cumulus-protected", "cumulus-public") + ".md5"
    out = subprocess.run(["curl", "-sS", "-L", "--fail", "--max-time", "60", md5_url],
                         check=True, capture_output=True, text=True).stdout
    return out.split()[0].strip()


def download(url: str, target: pathlib.Path, bearer: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-sS", "-L", "--fail", "--retry", "3", "-H", f"Authorization: Bearer {bearer}",
                    "-o", str(target), url], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", nargs="*", default=["2024-05-05", "2024-05-10"])
    args = ap.parse_args()
    bearer = token()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    new_file = not MANIFEST.exists()
    with open(MANIFEST, "a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for day in args.days:
            for g in granules(day):
                target = MANIFEST.parent / day / f"{g['granule']}.nc"
                if target.exists():
                    status = "cached"
                else:
                    print(f"[{day}] downloading {g['granule']} ({g['bytes']:.0f} MB)", flush=True)
                    download(g["url"], target, bearer)
                    status = "downloaded"
                want = expected_md5(g["url"])
                got = md5_of(target)
                if got != want:
                    status = "md5_mismatch"
                print(f"[{day}] {g['granule']}: {status}", flush=True)
                writer.writerow({"day": day, "granule": g["granule"], "url": g["url"],
                                 "bytes": target.stat().st_size, "md5": got, "status": status})
                handle.flush()
    print("cygnss download complete", flush=True)


if __name__ == "__main__":
    main()
