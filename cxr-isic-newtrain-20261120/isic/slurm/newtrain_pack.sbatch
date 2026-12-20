#!/bin/bash -l
# ISIC new-training packed fit job (PI FINAL 20261120-1655 items 17, 28; plan 20261120-150815Z section 8; integrator
# 20261120-153530Z Q3, Q5): 1-4 fits of ONE seed in one node allocation, one process per GPU. NOT RUN until Claude
# main's go. Submitted only by isic/scripts/submit_newtrain.py, which sets --time, --nice=10000, --no-requeue and
# --dependency and exports PACK_FITS="<cell>:<fold>:<seed>+..." and ISIC_MAX_RESTARTS=0. It also sets --chdir and
# --output to <root>/newtrain1655/logs/jobs, so this job's output, exit folder and slot logs never land in the code
# folder (run_step.sh's code check refuses files beyond the manifest there).
# 0. ADMISSION before any Python: ISIC_MAX_RESTARTS must be 0 and SLURM_RESTART_COUNT 0 (a new-training job never
#    reruns; a pre-emption or time limit ends it: seed 2-3 "not run", seed 1 a STOP to the PI, no retry).
# 1. Slot i runs with CUDA_VISIBLE_DEVICES = the i-th entry of the job's list, through run_step.sh (frozen: code
#    check, signal forwarding, restart bound) and steps/newtrain_fit_start.py (read guard, start record) into
#    steps/newtrain_fit.py. ISIC_REQUEUE_BY_PARENT=1, so run_step.sh never calls `scontrol requeue` itself; with the
#    bound 0 an exit 99 becomes 97 there.
# 2. USR1/TERM reach this batch shell and are forwarded to every slot.
# 3. Job exit, decided after EVERY slot ended (lines "PACK_SLOT i cell:fold:seed gpu g exit rc"):
#      0  every slot exited 0 (each fit complete, its receipts verified by newtrain_fit.py);
#      96 STOP: at least one slot failed (any exit other than 0, or no exit record); no requeue;
#      97 STOP: the restart bound (a slot was stopped by a signal or time limit), or a rerun;
#      95 STOP before any slot: PACK_FITS malformed, more than one seed, a restart bound other than 0, too few GPUs,
#         or a seed 2-3 job after the new training's not-run declaration.
# Test-only overrides (synthetic shell tests): ISIC_PYTHON as in run_step.sh.
#SBATCH --job-name=isic-newtrain
#SBATCH --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__
#SBATCH --partition=gpu
#SBATCH --qos=default
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=64
#SBATCH --no-requeue
#SBATCH --signal=B:USR1@600
#SBATCH --output=%x_%j.out
set -uo pipefail
: "${ISIC_ROOT:?}" "${ISIC_COMMIT:?}" "${PACK_FITS:?}"
if [ "${ISIC_MAX_RESTARTS:-unset}" != "0" ]; then
    echo "PACK_STOP every new-training job runs with ISIC_MAX_RESTARTS=0, not ${ISIC_MAX_RESTARTS:-unset}"
    exit 95
fi
COUNT=${SLURM_RESTART_COUNT:-0}
if [ "$COUNT" != "0" ]; then
    echo "PACK_STOP restart count $COUNT: a new-training job never reruns; nothing started"
    exit 97
fi
RUN_STEP="$ISIC_ROOT/code/$ISIC_COMMIT/isic/slurm/run_step.sh"
IFS='+' read -r -a SLOTS <<< "$PACK_FITS"
IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-}"
N=${#SLOTS[@]}
if [ "$N" -lt 1 ] || [ "$N" -gt 4 ]; then
    echo "PACK_STOP a packed job holds 1-4 fits, not $N"
    exit 95
fi
if [ "${#GPUS[@]}" -lt "$N" ]; then
    echo "PACK_STOP $N fits but ${#GPUS[@]} visible GPUs"
    exit 95
fi
SEEN=" "
for s in "${SLOTS[@]}"; do
    if ! [[ "$s" =~ ^(cnxt_grid2|cnxt_grid8|rn50_grid2|rn50_grid8|cnxt_cbm|rn50_cbm):([0-4]|full):[123]$ ]]; then
        echo "PACK_STOP malformed slot '$s' (new cell:fold:seed)"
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
if [ "$JOB_SEED" != "1" ] && [ -e "$ISIC_ROOT/newtrain1655/logs/declarations/NOT_RUN_DECLARATION.json" ]; then
    echo "PACK_STOP the new training's not-run declaration exists: no seed $JOB_SEED fit starts; nothing started"
    exit 95
fi
echo "PACK job ${SLURM_JOB_ID:-none} host $(hostname) start $(date -u +%FT%TZ) slots $PACK_FITS"
EXITS="newtrain_pack_${SLURM_JOB_ID:-none}.exit"
mkdir -p "$EXITS" && rm -f "$EXITS"/* || { echo "PACK_STOP cannot prepare $EXITS"; exit 95; }
PIDS=()
trap 'for p in ${PIDS[@]+"${PIDS[@]}"}; do kill -USR1 "$p" 2>/dev/null; done' USR1
trap 'for p in ${PIDS[@]+"${PIDS[@]}"}; do kill -TERM "$p" 2>/dev/null; done' TERM
for i in "${!SLOTS[@]}"; do
    IFS=':' read -r cell fold seed <<< "${SLOTS[$i]}"
    log="newtrain_slot_${SLURM_JOB_ID:-none}_${i}_${cell}_${fold}_seed${seed}.out"
    CUDA_VISIBLE_DEVICES="${GPUS[$i]}" ISIC_PACK_SLOT="$i" ISIC_REQUEUE_BY_PARENT=1 ISIC_EXIT_FILE="$PWD/$EXITS/$i" \
        bash "$RUN_STEP" isic/steps/newtrain_fit_start.py \
        --config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml \
        --newtrain-config isic/configs/isic2017_newtrain.yaml \
        --cell "$cell" --fold "$fold" --seed "$seed" > "$log" 2>&1 &
    PIDS[i]=$!
done
HARD=""
BOUND=""
for i in "${!PIDS[@]}"; do
    p=${PIDS[$i]}
    wait "$p"
    while kill -0 "$p" 2>/dev/null; do
        wait "$p"
    done
    for _ in $(seq 1 120); do
        [ -s "$EXITS/$i" ] && break
        sleep 0.5
    done
    rc=$(cat "$EXITS/$i" 2>/dev/null)
    case "$rc" in ''|*[!0-9]*) rc="none" ;; esac
    echo "PACK_SLOT $i ${SLOTS[$i]} gpu ${GPUS[$i]} exit $rc"
    case "$rc" in
        0) ;;
        97|99) BOUND="$BOUND $i" ;;
        *) HARD="$HARD $i" ;;
    esac
done
if [ -n "$HARD" ]; then
    echo "PACK_STOP hard failure in slot(s)$HARD; no requeue; report before any resubmission"
    exit 96
fi
if [ -n "$BOUND" ]; then
    echo "PACK_STOP slot(s)$BOUND stopped (signal or time limit); no requeue; report"
    exit 97
fi
echo "PACK_DONE all $N fits exited 0 at $(date -u +%FT%TZ)"
exit 0
