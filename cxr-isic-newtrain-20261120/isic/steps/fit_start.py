#!/usr/bin/env python3
"""Reviewed start wrapper of every ISIC fit job (review R-M1a): the Slurm job files run THIS step (through
``slurm/run_step.sh``) with exactly the arguments of ``steps/fit.py``. Before handing over it

1. verifies the A.8 figure-admission witness and the admitted record bytes (``fit_admission.verify_witness``): a
   missing, stale or altered admission refuses the memory probe, the smoke fit and every study fit (exit 2, nothing
   started, no fit folder created);
2. refuses every fit kind once the validation pass has a STARTED record (PI FINAL 20261119-1526: the validation and
   test openings come after all fits that run, so no fit of any seed starts after the opening; exit 2);
3. writes one exclusive fit start record binding the witness's and the record's SHA-256 (``fit_admission.write_start``;
   kind ``memprobe``, ``smoke`` or ``study``, and the seed, 1 unless ``--seed`` says 2 or 3; one per launch, requeued
   reruns included);

then runs ``fit.main`` in this same process with the same arguments and returns its exit code unchanged (99 still
means "requeue me" to ``run_step.sh``; 0, 3 and every other code pass through). The seed reaches ``steps/fit.py``
through the same ``--seed`` argument (fit.py's own change for the seeds; its bytes are in every fit identity).

Exploratory, not pre-registered.

    python isic/steps/fit_start.py --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml \
        --cell cnxt_grid --fold 0 [--seed 2]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit as FIT  # isic/steps/fit.py
from isic2017 import fit_admission as FA
from isic2017 import sealing as SE

REFUSED = 2


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    for flag in ("--config", "--run-config", "--cell", "--fold"):
        ap.add_argument(flag)
    ap.add_argument("--memprobe", type=int, default=0)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--seed", default=str(FIT.PRIMARY_SEED))
    a, _ = ap.parse_known_args(argv)
    if not (a.config and a.run_config and a.cell):
        print("FIT_START_STOP --config, --run-config and --cell are required")
        return REFUSED
    kind = "memprobe" if a.memprobe else "smoke" if a.smoke else "study"
    if kind != "memprobe" and a.fold not in FIT.FITS:
        print(f"FIT_START_STOP --fold must be one of {list(FIT.FITS)}")
        return REFUSED
    if a.seed not in [str(s) for s in FIT.SEEDS] or (kind != "study" and a.seed != str(FIT.PRIMARY_SEED)):
        print(f"FIT_START_STOP --seed must be one of {list(FIT.SEEDS)} (the memory probe and the smoke fit: 1)")
        return REFUSED
    seed = int(a.seed)
    cfg = FIT.load_all(a.config, a.run_config)
    if any(p.exists() for p in SE.records(cfg, SE.VALIDATION_PASS)):
        print("FIT_START_STOP the validation pass has started: no fit of any seed starts after the opening")
        return REFUSED
    try:
        witness = FA.verify_witness(cfg)
        path, sha = FA.write_start(cfg, witness, kind, a.cell, None if kind == "memprobe" else a.fold, argv, seed)
    except FA.AdmissionStop as exc:
        print(f"FIT_START_STOP {exc}")
        return REFUSED
    print(f"FIT_START {kind} {a.cell} {a.fold} seed {seed} witness {witness['witness_sha256']} record "
          f"{witness['figure_record_sha256']} start {path.name} {sha}")
    return FIT.main(argv)


if __name__ == "__main__":
    sys.exit(main())
