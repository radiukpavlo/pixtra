#!/bin/bash -l
# ISIC fold fits of one cell: a job array over the outer folds 0-4, one fit and one GPU per job (MeluXina plan 5.2).
# NOT RUN in phase 1. Submitted by submit_study.sh, which sets --time per backbone and exports CELL.
# Pre-emption / time limit: USR1 600 s before the end; the step abandons its epoch, exits 99 and run_step.sh requeues.
#SBATCH --job-name=isic-fold
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-4
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --output=%x_%A_%a.out
set -euo pipefail
: "${ISIC_ROOT:?}" "${ISIC_COMMIT:?}" "${CELL:?}"
# fit_start.py (review R-M1a): requires the figure-admission witness, writes a start record, then runs fit.py as is
exec bash "$ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh" isic/steps/fit_start.py \
    --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml \
    --cell "$CELL" --fold "$SLURM_ARRAY_TASK_ID"
