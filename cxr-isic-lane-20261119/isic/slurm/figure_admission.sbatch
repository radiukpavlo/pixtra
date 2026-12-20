#!/bin/bash -l
# ISIC A.8 figure-record admission (review R-M1a; CPU, once). NOT RUN in phase 1. After the train cache and the
# label-free validation audit, BEFORE smoke.sbatch and any other fit job: refuses if any fit trace exists.
# Submit: sbatch --export=ALL,ISIC_ROOT=...,ISIC_COMMIT=...,RECORD=<figure_selection.json> figure_admission.sbatch
#SBATCH --job-name=isic-figadmit
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=cpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:20:00
#SBATCH --output=%x_%j.out
set -euo pipefail
: "${ISIC_ROOT:?}" "${ISIC_COMMIT:?}" "${RECORD:?}"
exec bash "$ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh" isic/steps/figure_admission.py \
    --config isic/configs/isic2017.yaml --record "$RECORD"
