"""Verification of the NeQuick-G implementation against its own reference values.

The JRC/ESA NeQuick-G library is installed in a separate virtualenv (it pins
numpy below 2), so this test runs the package's shipped benchmark files through
that interpreter and checks the worst deviation. It skips when the virtualenv is
absent, so the suite still runs on a machine without NeQuick.

The benchmark files are the published reference cases that ship with the
implementation (github.com/mgfernan/NeQuickJRC, test/benchmark): for each case
the file gives the three broadcast coefficients and, per line, the month, UT
hour, receiver longitude/latitude/height, satellite longitude/latitude/height
and the expected slant TEC. The package's own tolerance is 0.2 TECU.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "raw" / "nequick_benchmark"
_nequick_python = os.environ.get("NEQUICK_PYTHON")
VENV_PY = pathlib.Path(_nequick_python) if _nequick_python else None

CODE = r"""
import datetime as dt, glob, json, os, sys
from nequick import NeQuick
folder = sys.argv[1]
worst, n = 0.0, 0
for f in sorted(glob.glob(os.path.join(folder, "*"))):
    lines = [ln for ln in open(f).read().splitlines() if ln.strip()]
    nq = NeQuick(*[float(x) for x in lines[0].split()])
    for case in lines[1:]:
        month, ut, slon, slat, shgt, tlon, tlat, thgt, exp = map(float, case.split())
        epoch = dt.datetime(2025, int(month), 21, int(ut), 0, 0)
        got = nq.compute_stec(epoch, slon, slat, shgt, tlon, tlat, thgt)
        worst = max(worst, abs(got - exp)); n += 1
print(json.dumps({"cases": n, "worst_tecu": worst}))
"""


@pytest.mark.skipif(
    VENV_PY is None or not VENV_PY.exists() or not BENCH.exists(),
    reason="set NEQUICK_PYTHON to an interpreter with numpy<2 and nequick installed, "
    "and fetch data/raw/nequick_benchmark (see README)",
)
def test_nequick_matches_reference_values():
    assert BENCH.exists(), f"benchmark files missing from {BENCH}"
    out = subprocess.run([str(VENV_PY), "-c", CODE, str(BENCH)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    result = json.loads(out.stdout.strip().splitlines()[-1])
    assert result["cases"] > 500, result
    assert result["worst_tecu"] < 0.2, result
