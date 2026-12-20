#!/usr/bin/env python3
"""Start wrapper of every ISIC new-training fit (PI FINAL 20261120-1655): the Slurm job file
(``isic/slurm/newtrain_pack.sbatch``, through ``slurm/run_step.sh``) runs THIS step with exactly the arguments of
``steps/newtrain_fit.py``. It

1. loads the main config, the run config and the new config (bound to the main config by its SHA-256);
2. activates the read guard (``isic/newtrain/guard.py``) of the fit's seed BEFORE any data file is touched: from
   here on every path inside a study data root that is not on the allowlist (any test or validation file among them,
   and for seeds 2-3 any new-tree path outside attempt 2's tree) refuses;
3. writes one exclusive start record per launch in the new tree;

then runs ``newtrain_fit.main`` in this process with the same arguments and returns its exit code unchanged.

The main study's ``fit_start.py`` is not used: it refuses every fit once the validation pass has a STARTED record,
which is right for the main study and does not concern this separate, post hoc training. Exploratory, post hoc.
"""
from __future__ import annotations

import sys
from pathlib import Path

ISIC = Path(__file__).resolve().parents[1]
REPO = ISIC.parent
for _p in (str(REPO / "src"), str(ISIC), str(ISIC / "steps")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fit as FIT  # isic/steps/fit.py (frozen)
import newtrain_fit as NF
from newtrain import guard as G


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    a = NF.parser().parse_args(argv)
    cfg = FIT.load_all(a.config, a.run_config)
    ncfg = NF.load_newtrain(a.newtrain_config, cfg)
    with G.activated(G.build_guard(cfg, ncfg, a.seed)):
        NF.write_start(ncfg, a.cell, a.fold, a.seed)
        return NF.main(argv)


if __name__ == "__main__":
    sys.exit(main())
