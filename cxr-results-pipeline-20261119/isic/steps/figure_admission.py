#!/usr/bin/env python3
"""ISIC A.8 figure-record admission (review R-M1a; module ``isic2017.fit_admission``). Run ONCE on the cluster after
the train cache and the label-free validation audit and BEFORE any fit step (memory probe, smoke fit, study fits):
it refuses when any fit trace exists, validates the record produced on the PC (``isic/scripts/select_figures.py``)
against the verified train Part 2 / Part 3 bytes (in memory) and the verified train cache index, and writes the
exclusive, timestamped admission witness ``<artifacts>/sealing/FIGURE_ADMISSION.json`` with the record's SHA-256.
Every fit job then starts through ``isic/steps/fit_start.py``, which requires that witness.

    python isic/steps/figure_admission.py --config isic/configs/isic2017.yaml --record <figure_selection.json>

Exit 0 with ``FIGURE_ADMISSION_OK witness <sha256> record <sha256> utc <time>``; exit 2 with
``FIGURE_ADMISSION_STOP <reason>`` (nothing written). Exploratory, not pre-registered.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
if str(ISIC) not in sys.path:
    sys.path.insert(0, str(ISIC))

from isic2017 import adapter as AD
from isic2017 import fit_admission as FA
from isic2017.common import load_config
from isic2017.sealing import SealStop


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="A.8 figure-record admission (once, before any fit step)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--record", required=True, help="the figure-selection record written by select_figures.py")
    a = ap.parse_args(argv)
    try:
        out = FA.admit(load_config(a.config), a.record)
    except (FA.AdmissionStop, SealStop, AD.AdapterError) as exc:
        print(f"FIGURE_ADMISSION_STOP {exc}")
        return 2
    for name, s in out["strata"].items():
        print(f"FIGURE_ADMISSION_STRATUM {name} {s['disposition']} main {s['n_main']} supplement {s['n_supplement']} "
              f"walk {s['walk_end']} queried {s['n_queried']} of {s['n_candidates']}")
    print(f"FIGURE_ADMISSION_OK witness {out['witness_sha256']} record {out['figure_record_sha256']} utc {out['utc']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
