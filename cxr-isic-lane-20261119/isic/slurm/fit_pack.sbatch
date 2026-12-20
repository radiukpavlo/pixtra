#!/bin/bash -l
# ISIC packed fit job (PI FINAL 20261119-1526 decision 2; MeluXina plan 5.2): 1-4 fits in one node allocation, ONE
# PROCESS PER GPU. NOT RUN in phase 1. Submitted only by isic/scripts/submit_packed.py (via submit_study.sh), which
# sets --time and --dependency and exports PACK_FITS="<cell>:<fold>:<seed>+..." (1-4 slots, no fit twice).
# 0. ADMISSION before any Python: SLURM_RESTART_COUNT above the bound (default 3) stops the job with 97, whatever
#    caused the restart (as run_step.sh, which repeats the check per fit).
# 1. Slot i runs with CUDA_VISIBLE_DEVICES set to the i-th entry of the job's own list (one device per process) and
#    ISIC_PACK_SLOT=i, through run_step.sh (code check, signal forwarding, restart bound per fit) and
#    steps/fit_start.py (figure-admission witness, one start record per fit and launch) into steps/fit.py, unchanged
#    per fit: its own folders, last.pt, stage receipts and fit.log. ISIC_REQUEUE_BY_PARENT=1 makes run_step.sh return
#    99 without requesting the requeue itself, so the job is requeued at most once, here, after every slot ended.
# 2. USR1 (--signal=B:USR1@600) and TERM reach this batch shell and are forwarded to every slot; each fit abandons its
#    epoch and exits 99 (last.pt keeps the previous epoch). No slot is killed or cut short otherwise.
# 3. Job exit, decided only after EVERY slot has ended (per-slot lines "PACK_SLOT i cell:fold:seed gpu g exit rc"):
#      0   every slot exited 0: each fit is complete (its receipts verified by fit.py);
#      96  STOP: at least one slot failed hard (any exit other than 0, 97, 99, or no exit record). No requeue, so
#          the failure is never masked by a rerun; the job FAILS and releases no afterok dependant; the other slots
#          ran to their own end
#          and keep their receipts (complete fits) or last.pt (requeue-wanted fits) for the resubmission after the
#          integrator's decision;
#      97  STOP: the restart bound (before any Python, or a slot asked for a requeue at the bound);
#      99  no hard failure and at least one slot exited 99, and (seed 1 only) the cap check allows it:
#          `scontrol requeue` of this job. On the rerun every slot
#          runs again: a completed fit verifies its complete receipt and exits 0 at once ("already complete"), the
#          others resume from last.pt. Exit 99 keeps the job non-COMPLETED (no afterok release before the rerun);
#      98  STOP: the requeue request failed;
#      95  STOP before any slot started: PACK_FITS malformed, slots of more than one seed, a seed 2-3 job whose
#          restart bound is not 0, or fewer visible GPUs than slots.
# 4. The 96 node-hour cap (integrator 20261119-144500Z ruling 1(2); review 20261119-143820Z H1): seed 2-3 jobs run
#    with ISIC_MAX_RESTARTS=0 (submit_packed.py), so a time-limit or pre-emption ends them as 97 (reported as not
#    run) and their ceiling is exact. Before a seed 1 requeue, `isic/scripts/cap_monitor.py requeue-check` compares
#    the used node-hours plus every remaining ceiling plus a fresh run of this job with 96; above it, it cancels every
#    active seed 2-3 job first (with a not-run declaration). If it then fits, the requeue proceeds; otherwise, or if
#    the check cannot run, the job ends 97 (no requeue) and is reported. Once THE not-run declaration exists
#    (<root>/logs/declarations/NOT_RUN_DECLARATION.json; row l.144 allows one; addendum 20261119-144800Z), a seed 2-3
#    job stops with 97 before any slot starts, so no seed 2-3 fit starts, resumes or reruns after it.
#    Every RERUN of a seed 1 job (SLURM_RESTART_COUNT > 0: our requeue, or one Slurm made by itself after a node
#    failure or pre-emption) runs the same `requeue-check` before any slot, counting this run as a fresh run of its
#    whole --time; on any non-zero result the job ends 97 before any slot, reported at once: going past 96 for the
#    primary seed is the PI's decision (integrator 20261119-155600Z ruling 1; fix-check 20261119-155030Z N-H1).
# Test-only overrides (synthetic shell tests): ISIC_PYTHON and ISIC_SCONTROL as in run_step.sh; ISIC_CAP_PYTHON (the
# interpreter of the cap check; default the code folder's .venv/bin/python).
#SBATCH --job-name=isic-pack
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${ISIC_ROOT:?}" "${ISIC_COMMIT:?}" "${PACK_FITS:?}"
MAX_RESTARTS=${ISIC_MAX_RESTARTS:-3}
COUNT=${SLURM_RESTART_COUNT:-0}
case "$COUNT$MAX_RESTARTS" in *[!0-9]*) echo "PACK_STOP restart count or bound is not a number"; exit 97 ;; esac
if [ "$COUNT" -gt "$MAX_RESTARTS" ]; then
    echo "PACK_STOP restart count $COUNT exceeds the bound $MAX_RESTARTS; nothing started"
    exit 97
fi
SCONTROL=${ISIC_SCONTROL:-scontrol}
RUN_STEP="$ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh"
IFS='+' read -r -a SLOTS <<< "$PACK_FITS"
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
N=${#SLOTS[@]}
if [ "$N" -lt 1 ] || [ "$N" -gt 4 ]; then
    echo "PACK_STOP a packed job holds 1-4 fits, not $N"
    exit 95
fi
if [ "${#GPUS[@]}" -lt "$N" ]; then
    echo "PACK_STOP $N fits but ${#GPUS[@]} visible GPUs (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset})"
    exit 95
fi
SEEN=" "
for s in "${SLOTS[@]}"; do
    if ! [[ "$s" =~ ^(cnxt_grid|cnxt_gap|rn50_grid|rn50_gap):([0-4]|full):[123]$ ]]; then
        echo "PACK_STOP malformed slot '$s' (cell:fold:seed)"
        exit 95
    fi
    case "$SEEN" in *" $s "*) echo "PACK_STOP slot '$s' appears twice"; exit 95 ;; esac
    SEEN="$SEEN$s "
done
JOB_SEED=${SLOTS[0]##*:}
for s in "${SLOTS[@]}"; do
    if [ "${s##*:}" != "$JOB_SEED" ]; then
        echo "PACK_STOP a packed job holds the fits of one seed only ($PACK_FITS)"
        exit 95
    fi
done
if [ "$JOB_SEED" != "1" ] && [ -e "$ISIC_ROOT/logs/declarations/NOT_RUN_DECLARATION.json" ]; then
    echo "PACK_STOP the not-run declaration exists: no seed $JOB_SEED fit starts after it (row l.144); nothing started"
    exit 97
fi
if [ "$JOB_SEED" != "1" ] && [ "$MAX_RESTARTS" != "0" ]; then
    echo "PACK_STOP a seed $JOB_SEED job runs with ISIC_MAX_RESTARTS=0 (cap: no requeue of seeds 2-3), not $MAX_RESTARTS"
    exit 95
fi
CAP_PY=${ISIC_CAP_PYTHON:-$ISIC_ROOT/code/$ISIC_COMMIT/.venv/bin/python}
if [ "$JOB_SEED" = "1" ] && [ "$COUNT" -gt 0 ]; then    # section 4: a seed 1 rerun passes the cap check first
    "$CAP_PY" -I -B "$ISIC_ROOT/code/$ISIC_COMMIT/isic/scripts/cap_monitor.py" requeue-check \
        --root "$ISIC_ROOT" --job "${SLURM_JOB_ID:?}"
    cap_rc=$?
    if [ "$cap_rc" -ne 0 ]; then
        echo "PACK_STOP the cap check refused this seed 1 rerun (exit $cap_rc); nothing started; report to the integrator"
        exit 97
    fi
fi
echo "PACK job ${SLURM_JOB_ID:-none} restart $COUNT host $(hostname) start $(date -u +%FT%TZ) slots $PACK_FITS"
# Each slot's run_step.sh writes its own exit code to EXITS/<i> (ISIC_EXIT_FILE) on every exit path; a shell `wait`
# interrupted by a trapped signal does not reliably return a child's status, so that file is the slot's record. A
# slot without it (killed outright) counts as a hard failure.
EXITS="pack_${SLURM_JOB_ID:-none}_r${COUNT}.exit"
mkdir -p "$EXITS" && rm -f "$EXITS"/* || { echo "PACK_STOP cannot prepare $EXITS"; exit 95; }
PIDS=()
trap 'for p in ${PIDS[@]+"${PIDS[@]}"}; do kill -USR1 "$p" 2>/dev/null; done' USR1
trap 'for p in ${PIDS[@]+"${PIDS[@]}"}; do kill -TERM "$p" 2>/dev/null; done' TERM
for i in "${!SLOTS[@]}"; do
    IFS=':' read -r cell fold seed <<< "${SLOTS[$i]}"
    log="slot_${SLURM_JOB_ID:-none}_r${COUNT}_${i}_${cell}_${fold}_seed${seed}.out"
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" ISIC_PACK_SLOT="$i" ISIC_REQUEUE_BY_PARENT=1 ISIC_EXIT_FILE="$PWD/$EXITS/$i" \
        bash "$RUN_STEP" isic/steps/fit_start.py \
        --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml \
        --cell "$cell" --fold "$fold" --seed "$seed" > "$log" 2>&1 &
    PIDS[i]=$!
done
RCS=()
for i in "${!PIDS[@]}"; do
    p=${PIDS[$i]}
    wait "$p"
    while kill -0 "$p" 2>/dev/null; do     # a trapped signal interrupts `wait`; wait until the slot has ended
        wait "$p"
    done
    for _ in $(seq 1 120); do              # the record is written as the slot exits; allow it up to 60 s
        [ -s "$EXITS/$i" ] && break
        sleep 0.5
    done
    rc=$(cat "$EXITS/$i" 2>/dev/null)
    case "$rc" in ''|*[!0-9]*) rc="none" ;; esac
    RCS[i]=$rc
    echo "PACK_SLOT $i ${SLOTS[$i]} gpu ${GPUS[$i]} exit $rc"
done
HARD=""
BOUND=""
REQ=""
for i in "${!RCS[@]}"; do
    case "${RCS[$i]}" in
        0) ;;
        99) REQ="$REQ $i" ;;
        97) BOUND="$BOUND $i" ;;
        *) HARD="$HARD $i" ;;
    esac
done
if [ -n "$HARD" ]; then
    echo "PACK_STOP hard failure in slot(s)$HARD; no requeue (requeue wanted:${REQ:- none}); report before any rerun"
    exit 96
fi
if [ -n "$BOUND" ]; then
    echo "PACK_STOP restart bound reached in slot(s)$BOUND; no further requeue"
    exit 97
fi
if [ -n "$REQ" ]; then
    if [ "$COUNT" -ge "$MAX_RESTARTS" ]; then
        echo "PACK_STOP restart bound reached ($COUNT >= $MAX_RESTARTS); no further requeue"
        exit 97
    fi
    if [ "$JOB_SEED" = "1" ]; then             # section 4: the cap check before every seed 1 requeue
        "$CAP_PY" -I -B "$ISIC_ROOT/code/$ISIC_COMMIT/isic/scripts/cap_monitor.py" requeue-check \
            --root "$ISIC_ROOT" --job "${SLURM_JOB_ID:?}"
        cap_rc=$?
        if [ "$cap_rc" -ne 0 ]; then
            echo "PACK_STOP the cap check refused the requeue (exit $cap_rc): no requeue; report to the integrator"
            exit 97
        fi
    fi
    if "$SCONTROL" requeue "${SLURM_JOB_ID:?}"; then
        echo "PACK_REQUEUE slot(s)$REQ want a requeue; job $SLURM_JOB_ID requeued; completed fits verify on the rerun"
        exit 99
    fi
    echo "PACK_STOP requeue failed"
    exit 98
fi
echo "PACK_DONE all $N fits exited 0 at $(date -u +%FT%TZ)"
exit 0
