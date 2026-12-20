#!/bin/bash -l
# ISIC new-training analyses of ONE seed (PI FINAL 20261120-1655; plan 20261120-150815Z section 8, job A1): CPU work on
# a GPU-partition node (MeluXina grants no CPU allocation to the project). NOT RUN until Claude main's go. Submitted
# only by isic/scripts/submit_newtrain.py with --time, --nice=10000, --no-requeue, --dependency=afterok on the seed's
# fit jobs, --chdir and --output in <root>/newtrain1655/logs/jobs (never the code folder), and exports
# NEWTRAIN_SEED=<n> and ISIC_MAX_RESTARTS=0. Exit: run_step.sh's (0 done; any other: STOP).
#SBATCH --job-name=isic-newtrain-analyze
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --no-requeue
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${ISIC_ROOT:?}" "${ISIC_COMMIT:?}" "${NEWTRAIN_SEED:?}"
if [ "${ISIC_MAX_RESTARTS:-unset}" != "0" ]; then
    echo "ANALYZE_STOP the analysis job runs with ISIC_MAX_RESTARTS=0, not ${ISIC_MAX_RESTARTS:-unset}"
    exit 95
fi
case "$NEWTRAIN_SEED" in 1|2|3) ;; *) echo "ANALYZE_STOP seed '$NEWTRAIN_SEED' is not 1, 2 or 3"; exit 95 ;; esac
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
exec bash "$ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh" isic/steps/newtrain_analyze.py \
    --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml \
    --newtrain-config isic/configs/isic2017_newtrain.yaml --seed "$NEWTRAIN_SEED" --fit-device cuda
