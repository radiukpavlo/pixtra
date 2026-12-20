#!/bin/bash
# Submit the 24 ISIC fits (MeluXina plan 5.4): per cell one fold array (folds 0-4) and one full-train fit that waits
# for it (afterok). NOT RUN in phase 1; run only after the integrator's go for the first study fit.
# Usage: bash submit_study.sh <ISIC_ROOT> <COMMIT>   (from the code folder's isic/slurm)
set -euo pipefail
ROOT=${1:?usage: submit_study.sh ISIC_ROOT COMMIT}
COMMIT=${2:?usage: submit_study.sh ISIC_ROOT COMMIT}
HERE="$ROOT/code/$COMMIT/isic/slurm"
LOGS="$ROOT/logs"
mkdir -p "$LOGS"
declare -A FOLD_TIME=([cnxt_grid]=08:00:00 [cnxt_gap]=08:00:00 [rn50_grid]=03:00:00 [rn50_gap]=03:00:00)
declare -A FULL_TIME=([cnxt_grid]=10:00:00 [cnxt_gap]=10:00:00 [rn50_grid]=03:00:00 [rn50_gap]=03:00:00)
for CELL in cnxt_grid cnxt_gap rn50_grid rn50_gap; do
    EXP="ALL,ISIC_ROOT=$ROOT,ISIC_COMMIT=$COMMIT,CELL=$CELL"
    A=$(sbatch --parsable --export="$EXP" --job-name="isic-$CELL-fold" --time="${FOLD_TIME[$CELL]}" \
        --chdir="$LOGS" "$HERE/fit_fold.sbatch")
    F=$(sbatch --parsable --export="$EXP" --job-name="isic-$CELL-full" --time="${FULL_TIME[$CELL]}" \
        --dependency="afterok:${A%%;*}" --chdir="$LOGS" "$HERE/fit_full.sbatch")
    echo "SUBMITTED cell=$CELL fold_array=${A%%;*} full=${F%%;*}"
done
