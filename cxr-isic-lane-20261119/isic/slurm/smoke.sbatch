#!/bin/bash -l
# ISIC smoke job (MeluXina plan 5.3): the A100 memory probe of both backbones, then a cnxt_grid fold-0 smoke fit on a
# small subset in the separate smoke tree, then the same command again (must report "already complete").
# NOT RUN in phase 1. Submit: sbatch --export=ALL,ISIC_ROOT=...,ISIC_COMMIT=... smoke.sbatch
#SBATCH --job-name=isic-smoke
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=%x_%j.out
set -euo pipefail
: "${ISIC_ROOT:?}" "${ISIC_COMMIT:?}"
RUN="bash $ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh"
CFG="--config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml"
# fit_start.py (review R-M1a): every probe and fit needs the figure-admission witness (figure_admission.sbatch first)
$RUN isic/steps/fit_start.py $CFG --cell cnxt_grid --memprobe 4 --probe-mb 16
$RUN isic/steps/fit_start.py $CFG --cell rn50_grid --memprobe 4 --probe-mb 16
$RUN isic/steps/fit_start.py $CFG --cell cnxt_grid --fold 0 --smoke 64 --smoke-epochs 2
$RUN isic/steps/fit_start.py $CFG --cell cnxt_grid --fold 0 --smoke 64 --smoke-epochs 2
