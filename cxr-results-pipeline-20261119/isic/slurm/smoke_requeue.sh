#!/bin/bash
# Requeue and dependency test of the gated smoke stage (MeluXina plan 5.1; review M3). NOT RUN in phase 1.
# 1. submits a smoke fit (cnxt_grid fold 1, 3 epochs, separate smoke tree) with --requeue and the same signal setting
#    as the study jobs, and a dummy job that depends on it with afterok;
# 2. waits for the fit's first epoch line, then sends USR1 to its batch shell (scancel --signal=USR1 --batch);
# 3. waits for both jobs and prints the sacct records. PASS needs: the fit requeued once (restart count 1), the
#    fit finally COMPLETED, and the dummy job started only after that completion. The lane reports the records to the
#    integrator; nothing here is judged automatically.
# Usage: bash smoke_requeue.sh <ISIC_ROOT> <COMMIT>
set -euo pipefail
ROOT=${1:?usage: smoke_requeue.sh ISIC_ROOT COMMIT}
COMMIT=${2:?usage: smoke_requeue.sh ISIC_ROOT COMMIT}
LOGS="$ROOT/logs/smoke_requeue"
mkdir -p "$LOGS"
EXP="ALL,ISIC_ROOT=$ROOT,ISIC_COMMIT=$COMMIT"
FIT=$(sbatch --parsable --export="$EXP" --job-name=isic-smoke-requeue --time=00:45:00 --chdir="$LOGS" \
    --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__ --partition=gpu --qos=default --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=16 \
    --requeue --signal=B:USR1@600 --wrap="exec bash $ROOT/code/$COMMIT/isic/slurm/run_step.sh isic/steps/fit_start.py \
--config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml --cell cnxt_grid --fold 1 \
--smoke 64 --smoke-epochs 3")
DEP=$(sbatch --parsable --dependency="afterok:$FIT" --job-name=isic-smoke-dep --time=00:02:00 --chdir="$LOGS" \
    --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__ --partition=cpu --qos=default --nodes=1 --ntasks=1 --wrap='date -u +%FT%TZ')
echo "SUBMITTED fit=$FIT dependent=$DEP"
LOG="$ROOT/artifacts/smoke/cnxt_grid/fold1/fit.log"
for _ in $(seq 1 120); do                     # up to 60 minutes, polling every 30 s
    if [ -f "$LOG" ] && grep -q "epoch  0" "$LOG"; then
        scancel --signal=USR1 --batch "$FIT"
        echo "USR1 sent to $FIT at $(date -u +%FT%TZ)"
        break
    fi
    sleep 30
done
for _ in $(seq 1 240); do                     # up to 2 hours
    st=$(sacct -n -X -j "$DEP" -o State | head -1 | tr -d ' ')
    case "$st" in COMPLETED|FAILED|CANCELLED*|TIMEOUT) break ;; esac
    sleep 30
done
scontrol show job "$FIT" 2>/dev/null | grep -o "Restarts=[0-9]*" || echo "Restarts: job record no longer in memory"
sacct -D -j "$FIT,$DEP" -o JobID,JobName,State,ExitCode,Start,End -P
