#!/bin/bash
# Wrapper of every ISIC Slurm job (MeluXina plan 5.1). NOT RUN in phase 1.
# 0. ADMISSION (review 080333Z M3/B-M4): a rerun whose SLURM_RESTART_COUNT exceeds the bound (default 3) stops with
#    97 BEFORE any Python starts, whether the restart was cooperative (our requeue) or scheduler-driven (node
#    failure, preemption). Counts 0..bound are admitted.
# 1. verifies the code folder against its manifest; 2. runs one Python step in the background and forwards SIGUSR1
# (sbatch --signal=B:USR1@...: the sbatch files `exec` this wrapper, so it IS the batch shell) and SIGTERM to it;
# 3. exit 99 from the step means "requeue me" (it abandoned its epoch; last.pt holds the previous one): the wrapper
# checks the restart bound again (a count AT the bound gets no further cooperative restart: 97), requests
# `scontrol requeue $SLURM_JOB_ID` (the array task's own id) and exits NON-ZERO, so an incomplete fit is never
# COMPLETED and never releases an afterok dependency. Exit 99 is a safe non-success fallback only: Slurm does not
# revive a dependency that was already evaluated as failed, so the gated smoke (smoke_requeue.sh) must show the
# requeue state, the restart count and the afterok timing on the site before any study submission relies on them.
# If the requeue took effect the job's final state comes from its rerun; otherwise the job fails: a STOP (98). Any
# other non-zero exit is passed on unchanged: a STOP reported to the integrator before any resubmission.
# Packed jobs (fit_pack.sbatch, PI FINAL 20261119-1526): with ISIC_REQUEUE_BY_PARENT=1 an exit 99 below the bound
# returns 99 WITHOUT `scontrol requeue`; the packing launcher requeues the whole job once, after all its fits ended.
# With ISIC_EXIT_FILE set, this wrapper's own exit code is written to that file on every exit path (the launcher's
# record of the slot; a shell `wait` interrupted by a trapped signal does not reliably return it).
# Usage (last line of an sbatch file): exec bash "$ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh" STEP ARGS
# Test-only overrides (synthetic shell tests): ISIC_PYTHON (default .venv/bin/python), ISIC_SCONTROL (default scontrol).
set -uo pipefail
if [ -n "${ISIC_EXIT_FILE:-}" ]; then
    trap 'echo "$?" > "$ISIC_EXIT_FILE"' EXIT
fi
: "${ISIC_ROOT:?ISIC_ROOT not set}" "${ISIC_COMMIT:?ISIC_COMMIT not set}"
MAX_RESTARTS=${ISIC_MAX_RESTARTS:-3}
COUNT=${SLURM_RESTART_COUNT:-0}
case "$COUNT$MAX_RESTARTS" in *[!0-9]*) echo "RUN_STOP restart count or bound is not a number"; exit 97 ;; esac
if [ "$COUNT" -gt "$MAX_RESTARTS" ]; then
    echo "RUN_STOP restart count $COUNT exceeds the bound $MAX_RESTARTS; nothing started"
    exit 97
fi
PY=${ISIC_PYTHON:-.venv/bin/python}
SCONTROL=${ISIC_SCONTROL:-scontrol}
CODE="$ISIC_ROOT/code/$ISIC_COMMIT"
cd "$CODE" || exit 2
"$PY" -I -B isic/scripts/code_archive.py verify --code-dir "$CODE" \
    --manifest "$ISIC_ROOT/code/isic-code-${ISIC_COMMIT:0:12}.tar.manifest.json" || { echo "RUN_STOP code"; exit 2; }
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP PYTHONUSERBASE   # no site Python path reaches a step (integrator 174330Z)
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
echo "job ${SLURM_JOB_ID:-none} array ${SLURM_ARRAY_TASK_ID:-none} restart $COUNT host $(hostname) gpu ${CUDA_VISIBLE_DEVICES:-unset} start $(date -u +%FT%TZ)"
"$PY" -B "$@" &
PID=$!
trap 'kill -USR1 "$PID" 2>/dev/null' USR1
trap 'kill -TERM "$PID" 2>/dev/null' TERM
wait "$PID"
rc=$?
while kill -0 "$PID" 2>/dev/null; do     # a trapped signal interrupts `wait`; wait for the real exit status
    wait "$PID"
    rc=$?
done
echo "step exit $rc at $(date -u +%FT%TZ)"
if [ "$rc" -eq 99 ]; then
    if [ "$COUNT" -ge "$MAX_RESTARTS" ]; then
        echo "RUN_STOP restart bound reached ($COUNT >= $MAX_RESTARTS); no further requeue"
        exit 97
    fi
    if [ "${ISIC_REQUEUE_BY_PARENT:-0}" = "1" ]; then
        echo "requeue wanted; deferred to the packing launcher (fit_pack.sbatch); exiting 99"
        exit 99
    fi
    if "$SCONTROL" requeue "${SLURM_JOB_ID:?}"; then
        echo "requeue requested for job $SLURM_JOB_ID; exiting non-zero until the rerun completes the fit"
        exit 99
    fi
    echo "RUN_STOP requeue failed"
    exit 98
fi
exit "$rc"
