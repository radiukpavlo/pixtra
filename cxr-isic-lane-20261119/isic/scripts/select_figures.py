#!/usr/bin/env python3
"""Runs the A.8 figure selection once, on the PC, before the first fit, and writes the figure-selection record
(schema ``isic2017.figure_selection/2``; producer :mod:`isic2017.figure_select`, validator
:mod:`isic2017.figures`). Integrator instruction 20261119-111950Z section 6 (option a). The record is then admitted
on the cluster, before any fit step runs, by ``isic/steps/figure_admission.py`` (review R-M1a).

It reads ONLY the train Part 2 ZIP and the train Part 3 CSV of ``--raw`` (pinned sha256 and bytes checked first; a
null pin refuses), in memory, and queries the ISIC Archive API v2 licence of the walked images one at a time with the
lane's own User-Agent. A refusal or error makes that stratum UNREACHABLE; it is never worked around.

Usage::

    python isic/scripts/select_figures.py --config isic/configs/isic2017.yaml --raw <raw folder> \\
        --out <records folder>/figure_selection.json --log <records folder>/figure_selection_queries.jsonl

``--out`` and ``--log`` must not exist (never overwritten). Exit 0 with ``FIGURE_SELECT_OK sha256 <hex>`` when the
record is written; exit 2 with ``FIGURE_SELECT_STOP <reason>`` otherwise. Exploratory, not pre-registered.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
if str(ISIC) not in sys.path:
    sys.path.insert(0, str(ISIC))

from isic2017 import figure_select as FS
from isic2017.common import load_config


def main(argv: list[str] | None = None, fetch: FS.Fetch | None = None, sleep=None) -> int:
    ap = argparse.ArgumentParser(description="A.8 figure-selection record producer (runs once, before any fit)")
    ap.add_argument("--config", required=True, help="the study config (isic/configs/isic2017.yaml)")
    ap.add_argument("--raw", required=True, help="the folder holding the downloaded raw files")
    ap.add_argument("--out", required=True, help="the record path (must not exist)")
    ap.add_argument("--log", default=None, help="optional JSONL log of the queries (must not exist)")
    ap.add_argument("--interval", type=float, default=FS.MIN_INTERVAL_S,
                    help=f"seconds between requests (at least {FS.MIN_INTERVAL_S})")
    a = ap.parse_args(argv)
    kw = {} if sleep is None else {"sleep": sleep}
    try:
        cfg = load_config(a.config)
        data, _, summary = FS.select(cfg, a.raw, a.out, log=a.log, interval=a.interval,
                                     fetch=fetch or FS.urllib_fetch, **kw)
    except FS.FigureSelectStop as exc:
        print(f"FIGURE_SELECT_STOP {exc}")
        return 2
    for name, s in summary.items():
        print(f"FIGURE_SELECT_STRATUM {name} {s['disposition']} main {s['n_main']} supplement {s['n_supplement']} "
              f"n_eligible {s['n_eligible']}")
    print(f"FIGURE_SELECT_OK {Path(a.out).name} sha256 {hashlib.sha256(data).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
