"""Number and interval formatting (decision D1 is Manuscript_2's; one format table switches it).

Rounding is half-up on the decimal text of the float (``repr``), so 0.8125 prints 0.813 at 3 decimals; a value that
rounds to zero never prints a minus sign. ``minus`` is the text that replaces a leading minus in LaTeX output.
"""

from __future__ import annotations

import json
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

from .common import RefuseError, parse_json_bytes

DEFAULT_FORMAT: dict[str, Any] = {
    "decimals": {"prob": 3, "rho": 3, "delta": 3, "calib": 3, "share": 3, "hours": 1, "count": 0},
    "interval": "{est} ({lo} to {hi})",
    "interval_ne": "{est} (interval NE)",
    "range": "{lo} to {hi}",
    "list_sep": ", ",
    "minus": "$-$",
    "ne": "NE",
    "not_run": "not run",
    "source_needed": "\\textbf{[SOURCE NEEDED]}",
    "seed_marked": "{text} ({notes})",           # an ISIC seeds 1-3 range with seeds that have no value
}


def load_format(path: str | Path | None) -> dict[str, Any]:
    """The default table, with the overrides of a JSON file (only known keys; decimals merged per kind). Any problem
    with the file (unreadable, a link, not JSON, unknown key, bad value) is a refusal (review M5: exit 2)."""
    if path is None:
        return json.loads(json.dumps(DEFAULT_FORMAT))
    p = Path(path)
    if p.is_symlink() or os.path.isjunction(p):
        raise RefuseError(f"--format-json {p.name}: a link is refused")
    try:
        return _load_overrides(p)
    except (OSError, UnicodeDecodeError, ValueError, TypeError) as exc:
        raise RefuseError(f"--format-json {p.name}: {exc}") from None


def _load_overrides(path: Path) -> dict[str, Any]:
    fmt = json.loads(json.dumps(DEFAULT_FORMAT))
    over = parse_json_bytes(path.read_bytes(), allow_nan=False)
    if not isinstance(over, dict):
        raise TypeError("format file: top level must be an object")
    for k, v in over.items():
        if k not in DEFAULT_FORMAT:
            raise ValueError(f"format file: unknown key {k!r}")
        if k == "decimals":
            if not isinstance(v, dict) or not set(v) <= set(DEFAULT_FORMAT["decimals"]):
                raise ValueError("format file: decimals must map known kinds to integers")
            for kk, dv in v.items():
                if not isinstance(dv, int) or isinstance(dv, bool) or not 0 <= dv <= 6:
                    raise ValueError(f"format file: decimals.{kk} must be an integer 0-6")
            fmt["decimals"].update(v)
        else:
            if not isinstance(v, str) or not v.isascii():
                raise ValueError(f"format file: {k} must be an ASCII string")
            fmt[k] = v
    for k in ("interval", "interval_ne", "range", "seed_marked"):
        probe = {"est": "1", "lo": "0", "hi": "2", "text": "1 to 2", "notes": "seed 3: not run"}
        try:
            fmt[k].format(**probe)
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"format file: {k} template invalid ({exc})") from None
    return fmt


def number(x: float, kind: str, fmt: dict[str, Any]) -> str:
    d = int(fmt["decimals"][kind])
    q = Decimal(1).scaleb(-d)
    v = Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)
    if v == 0:
        v = abs(v)
    text = f"{v:.{d}f}"
    if text.startswith("-"):
        text = fmt["minus"] + text[1:]
    return text


def integer(n: int, fmt: dict[str, Any]) -> str:
    text = str(int(n))
    if text.startswith("-"):
        text = fmt["minus"] + text[1:]
    return text


def estimate(point: float, lo: float | None, hi: float | None, interval_ne: bool, kind: str,
             fmt: dict[str, Any], want_interval: bool) -> str:
    est = number(point, kind, fmt)
    if not want_interval:
        return est
    if interval_ne or lo is None or hi is None:
        return fmt["interval_ne"].format(est=est)
    return fmt["interval"].format(est=est, lo=number(lo, kind, fmt), hi=number(hi, kind, fmt))


def value_range(lo: float, hi: float, kind: str, fmt: dict[str, Any]) -> str:
    a, b = (number(lo, kind, fmt), number(hi, kind, fmt)) if kind != "count" else (
        integer(int(lo), fmt), integer(int(hi), fmt))
    return a if a == b else fmt["range"].format(lo=a, hi=b)
