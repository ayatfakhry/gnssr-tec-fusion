"""Reader for CODE observable-specific bias (OSB) solutions.

The satellite differential code bias between the two GPS carriers is what the
ground slant TEC needs: it is the difference between the pseudo-absolute code
biases of C1W and C2W, in nanoseconds.
"""

from __future__ import annotations

import gzip
import pathlib
import re

C_LIGHT = 299792458.0

_LINE = re.compile(
    r"^\s*OSB\s+(?P<svn>\S+)\s+(?P<prn>[GRECJ]\d{2})\s+(?P<obs>\S+)\s+"
    r"(?P<start>\S+)\s+(?P<end>\S+)\s+(?P<unit>\S+)\s+(?P<value>[-\d.]+)\s+(?P<sigma>[-\d.]+)"
)


def read_osb(path: str | pathlib.Path) -> dict[str, dict[str, float]]:
    """Parse an OSB file into ``{prn: {observable: bias_ns}}``."""
    path = pathlib.Path(path)
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as handle:
        text = handle.read()

    table: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        match = _LINE.match(line)
        if not match:
            continue
        table.setdefault(match.group("prn"), {})[match.group("obs")] = float(match.group("value"))
    return table


def satellite_dcb_tecu(table: dict[str, dict[str, float]], k_metres_per_tecu: float) -> dict[str, float]:
    """Satellite P1-P2 differential code bias in TECU.

    The bias enters the code geometry-free combination ``P2 - P1`` as the
    difference of the hardware delays of the two observables.
    """
    out: dict[str, float] = {}
    for prn, biases in table.items():
        if not prn.startswith("G"):
            continue
        b1 = biases.get("C1W", biases.get("C1C"))
        b2 = biases.get("C2W", biases.get("C2S"))
        if b1 is None or b2 is None:
            continue
        metres = (b2 - b1) * 1e-9 * C_LIGHT
        out[prn] = metres / k_metres_per_tecu
    return out
