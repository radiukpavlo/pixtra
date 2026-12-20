#!/usr/bin/env python3
"""ISIC cache step (CPU): index, groups, folds (train only), RGB canvases, coverage maps, targets B and the receipt for
one official split. TRAIN any time after the download; VALIDATION only after the full completion verifier of the 24
study fits passes (steps/fit.verify_study_complete), checked before any validation file is listed; TEST refused (it
is opened once by the later test-opening step). Exploratory, not pre-registered.

    python isic/steps/cache.py --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml \
        --split train
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(ISIC), str(ISIC / "steps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import yaml
from isic2017 import cache as C
from isic2017.common import code_sha256, get_logger, load_config

CODE_FILES = ["isic/steps/cache.py", "isic/isic2017/cache.py", "isic/isic2017/adapter.py", "isic/isic2017/common.py",
              "isic/steps/fit.py"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-config", required=True)
    ap.add_argument("--split", required=True, choices=("train", "validation", "test"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--fit-device", choices=("cuda", "cpu"), default="cuda",
                    help="the device the 24 study fits ran on (cpu: synthetic tests only)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    run = yaml.safe_load(Path(a.run_config).read_text(encoding="utf-8"))["run"]
    p = {k: Path(v) for k, v in cfg["paths"].items()}

    def completion() -> dict:
        import fit as FIT  # isic/steps/fit.py (the verifier needs the fit identities)
        import torch
        return FIT.verify_study_complete(FIT.load_all(a.config, a.run_config), torch.device(a.fit_device))

    # before any file of the split is listed or opened (reviews M7, B-M1)
    admission = C.check_partition(a.split, p["artifacts"], completion if a.split == "validation" else None)
    log = get_logger(f"isic_cache_{a.split}", p["cache"] / f"cache_{a.split}.log")
    inputs = C.split_inputs(p["extracted"], a.split)
    rec = C.build_cache(cfg, a.split, inputs, p["cache"], int(a.workers or run["cache_workers"]), p["artifacts"],
                        code_sha256(CODE_FILES), log, admission)
    log.info("cache %s done: %d images, %d groups, receipt written", a.split, rec["aggregates"]["n_images"],
             rec["aggregates"]["n_groups"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
