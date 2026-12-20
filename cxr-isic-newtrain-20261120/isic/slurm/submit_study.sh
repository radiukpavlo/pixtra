#!/bin/bash
# Submit the ISIC fits packed 4 per node (PI FINAL 20261119-1526 decision 2; MeluXina plan 5.4): seed 1 first (24 fits
# in 6 node jobs of isic/slurm/fit_pack.sbatch; the full-train job waits afterok for the five fold jobs), seeds 2-3
# only with --include-seeds-2-3 and only when the projection file shows every job of all seeds within the 96
# node-hour cap. The checks, the order and the per-seed submission records are in isic/scripts/submit_packed.py.
# NOT RUN in phase 1; run on the login node only after the integrator's go for the first study fit.
# Usage: bash submit_study.sh <ISIC_ROOT> <COMMIT> <PROJECTION_JSON> [--include-seeds-2-3] [--dry-run]
# A call that submits seed 1 needs ISIC_MAX_RESTARTS=0 in the environment (option A: no requeue on MeluXina).
set -euo pipefail
ROOT=${1:?usage: submit_study.sh ISIC_ROOT COMMIT PROJECTION_JSON [--include-seeds-2-3] [--dry-run]}
COMMIT=${2:?usage: submit_study.sh ISIC_ROOT COMMIT PROJECTION_JSON [--include-seeds-2-3] [--dry-run]}
PROJ=${3:?usage: submit_study.sh ISIC_ROOT COMMIT PROJECTION_JSON [--include-seeds-2-3] [--dry-run]}
shift 3
CODE="$ROOT/code/$COMMIT"
cd "$CODE"
.venv/bin/python -I -B isic/scripts/code_archive.py verify --code-dir "$CODE" \
    --manifest "$ROOT/code/isic-code-${COMMIT:0:12}.tar.manifest.json"
mkdir -p "$ROOT/logs"
exec .venv/bin/python -I -B isic/scripts/submit_packed.py --root "$ROOT" --commit "$COMMIT" --projection "$PROJ" "$@"
