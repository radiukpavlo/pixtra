#!/bin/bash -l
# HAM10000 J2 (isic/steps/ham_external.py; plan 20261121-181816Z section 2 with addendum 1; PI FINAL 2038): admission,
# STARTED, labels, the four frozen seed 1 full-train models (one per GPU), the estimates, HAM_RESULTS.json,
# HAM_RECEIPT.json, COMPLETED. Runs once, under its own go with the audit summary hash pinned.
# Submit: sbatch --export=ALL,ISIC_ROOT=...,ISIC_COMMIT=...,HAM_AUDIT_SHA256=<sha256>,HAM_ROW=<row>,HAM_PLAN=<plan> \
#         ham_external.sbatch
# No requeue and no signal (addendum 1 MEDIUM-3/MEDIUM-4): a job that does not end COMPLETED 0:0 is a STOP to Claude
# main, never resubmitted; ISIC_MAX_RESTARTS=0 makes run_step.sh refuse any scheduler restart (97).
#SBATCH --job-name=isic-ham-external
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --time=06:00:00
#SBATCH --no-requeue
#SBATCH --output=%x_%j.out
set -euo pipefail
: "${ISIC_ROOT:?}" "${ISIC_COMMIT:?}" "${HAM_AUDIT_SHA256:?}" "${HAM_ROW:?}" "${HAM_PLAN:?}"
export ISIC_MAX_RESTARTS=0
exec bash "$ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh" isic/steps/ham_external.py \
    --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml \
    --ham-config isic/configs/isic2017_ham10000.yaml --audit-summary-sha256 "$HAM_AUDIT_SHA256" \
    --amendment-row "$HAM_ROW" --plan "$HAM_PLAN"
