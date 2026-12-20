#!/bin/bash -l
# HAM10000 J1, LABEL-FREE (isic/steps/ham_audit.py; plan 20261121-181816Z section 2 with addendum 1; PI FINAL 2038).
# Extract, HAM cache, the D4 audit against the label-free ISIC hash arrays, DHASH_AUDIT_SUMMARY.json. Runs once.
# Submit: sbatch --export=ALL,ISIC_ROOT=...,ISIC_COMMIT=... ham_audit.sbatch
# CPU work on a GPU node (the project holds no CPU allocation); one GPU is requested and not used.
# No requeue and no signal (addendum 1 MEDIUM-3/MEDIUM-4): a job that does not end COMPLETED 0:0 is a STOP to Claude
# main, never resubmitted; ISIC_MAX_RESTARTS=0 makes run_step.sh refuse any scheduler restart (97).
#SBATCH --job-name=isic-ham-audit
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --output=%x_%j.out
set -euo pipefail
: "${ISIC_ROOT:?}" "${ISIC_COMMIT:?}"
export ISIC_MAX_RESTARTS=0
exec bash "$ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh" isic/steps/ham_audit.py \
    --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml \
    --ham-config isic/configs/isic2017_ham10000.yaml --workers 16
