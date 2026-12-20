#!/bin/bash -l
# ISIC full-train fit of one cell (MeluXina plan 5.3); submitted with --dependency=afterok:<that cell's fold array>.
# NOT RUN in phase 1. The step itself refuses unless all five fold receipts verify.
#SBATCH --job-name=isic-full
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --output=%x_%j.out
set -euo pipefail
: "${ISIC_ROOT:?}" "${ISIC_COMMIT:?}" "${CELL:?}"
# fit_start.py (review R-M1a): requires the figure-admission witness, writes a start record, then runs fit.py as is
exec bash "$ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh" isic/steps/fit_start.py \
    --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml --cell "$CELL" --fold full
