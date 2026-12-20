#!/bin/bash -l
# ISIC cache job for one split (CPU work; MeluXina plan 5.3). NOT RUN in phase 1.
# Submit: sbatch --export=ALL,ISIC_ROOT=...,ISIC_COMMIT=...,SPLIT=train cache.sbatch
# The partition is [VERIFY]: `cpu` if the project holds CPU hours, else a GPU node without using its GPU.
#SBATCH --job-name=isic-cache
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=cpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
set -euo pipefail
: "${ISIC_ROOT:?}" "${ISIC_COMMIT:?}" "${SPLIT:?}"
exec bash "$ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh" isic/steps/cache.py \
    --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml --split "$SPLIT" --workers 16
