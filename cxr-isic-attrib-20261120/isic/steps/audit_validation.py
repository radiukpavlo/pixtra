#!/usr/bin/env python3
"""Label-free train-validation duplicate audit (design plan 4 and 10 stage 4; review H1/M7). Runs BEFORE the fits,
after the train cache: only the validation images are decoded and hashed; no validation label, mask, superpixel map
or feature file is opened. Exploratory, not pre-registered.

    python isic/steps/audit_validation.py --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
if str(ISIC) not in sys.path:
    sys.path.insert(0, str(ISIC))

import yaml
from isic2017 import cache as C
from isic2017.common import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    run = yaml.safe_load(Path(a.run_config).read_text(encoding="utf-8"))["run"]
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    rec = C.audit_validation_links(cfg, p["extracted"], p["cache"], int(run["cache_workers"]))
    print("AUDIT_OK " + json.dumps({k: rec[k] for k in ("n_validation_images", "n_pairs",
                                                         "n_linked_validation_images")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
