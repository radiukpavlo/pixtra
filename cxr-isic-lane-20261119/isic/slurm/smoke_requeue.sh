#!/bin/bash
# Requeue and dependency test of the gated smoke stage (MeluXina plan 5.1; review M3), in two short modes with no sleep
# loop (integrator 20261119-183700Z option iv): each call is a login-node command of a few seconds; the lane calls
# `check` from the PC until it prints REQUEUE_TEST_OK or REQUEUE_TEST_FAIL, at least every 2 minutes while the fit
# is RUNNING and not yet signalled (185300Z F2).
# submit: submits a smoke fit (cnxt_grid fold 1, ISIC_SMOKE_N fit images, default 64, ISIC_SMOKE_EPOCHS epochs,
#         default 3, separate smoke tree) with --requeue and the same signal setting as the study jobs, and a dummy
#         job that depends on it with afterok (gpu partition, test QoS, 2 min: the project has no CPU allocation).
#         FIT=, EPOCHS= and N= go to the state file right after the fit's sbatch; if
#         the dummy's sbatch fails, the fit is cancelled and it STOPs (185300Z F3). Refuses a second time.
# check:  reads the state file and the sacct records once. Before the signal: when the fit is RUNNING and its first
#         epoch line is logged, it sends USR1 to the fit's batch shell (scancel --signal=USR1 --batch), the cooperative
#         path the study uses (fit.py exits 99; run_step.sh then runs `scontrol requeue`), and records it. After the
#         signal: once the dummy job has ended it judges, printing REQUEUE_TEST_OK only if the fit was requeued (a
#         REQUEUED record), run_step.sh logged restart 0 and restart 1, the rerun resumed from last.pt, the fit finally
#         COMPLETED and the dummy started at or after the fit's end; any other ending is REQUEUE_TEST_FAIL.
# Exit codes: 0 OK, 1 FAIL, 3 PENDING (call check again later), 2 STOP (usage, state file).
# Usage: [ISIC_SMOKE_N=n] [ISIC_SMOKE_EPOCHS=e] bash smoke_requeue.sh submit|check <ISIC_ROOT> <COMMIT>
# Test-only overrides (synthetic shell tests): ISIC_SBATCH, ISIC_SACCT, ISIC_SCANCEL (default sbatch, sacct, scancel).
set -euo pipefail
MODE=${1:?usage: smoke_requeue.sh submit|check ISIC_ROOT COMMIT}
ROOT=${2:?usage: smoke_requeue.sh submit|check ISIC_ROOT COMMIT}
COMMIT=${3:?usage: smoke_requeue.sh submit|check ISIC_ROOT COMMIT}
SBATCH=${ISIC_SBATCH:-sbatch}
SACCT=${ISIC_SACCT:-sacct}
SCANCEL=${ISIC_SCANCEL:-scancel}
DIR="$ROOT/records/smoke_requeue"
STATE="$DIR/state.txt"
LOG="$ROOT/artifacts/smoke/cnxt_grid/fold1/fit.log"
EPOCHS=${ISIC_SMOKE_EPOCHS:-3}    # chosen from the smoke timing so the epochs after epoch 0 last >= 10 min (185300Z F2)
N=${ISIC_SMOKE_N:-64}             # fit images; 1277 = the whole fold-1 fit set (patience 6 ends a smoke fit; 190730Z)
now() { date -u +%FT%TZ; }

submit() {
    [ ! -e "$STATE" ] || { echo "REQUEUE_TEST_STOP $STATE exists: the test is submitted once"; exit 2; }
    case "$N" in ''|*[!0-9]*|[0-9]|1[0-5]) echo "REQUEUE_TEST_STOP ISIC_SMOKE_N must be an integer >= 16"; exit 2 ;; esac
    case "$EPOCHS" in ''|*[!0-9]*|0|1) echo "REQUEUE_TEST_STOP ISIC_SMOKE_EPOCHS must be an integer >= 2"; exit 2 ;; esac
    mkdir -p "$DIR"
    local exp="ALL,ISIC_ROOT=$ROOT,ISIC_COMMIT=$COMMIT" fit dep
    if ! fit=$($SBATCH --parsable --export="$exp" --job-name=isic-smoke-requeue --time=00:45:00 --chdir="$DIR" \
        --output="$DIR/fit_%j.out" --open-mode=append \
        --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__ --partition=gpu --qos=default --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=16 \
        --requeue --signal=B:USR1@600 --wrap="exec bash $ROOT/code/$COMMIT/isic/slurm/run_step.sh isic/steps/fit_start.py \
--config isic/configs/isic2017.yaml --run-config isic/configs/isic2017_run.yaml --cell cnxt_grid --fold 1 \
--smoke $N --smoke-epochs $EPOCHS"); then
        echo "REQUEUE_TEST_STOP the test fit's sbatch failed; nothing submitted"; exit 2
    fi
    printf 'FIT=%s\nEPOCHS=%s\nN=%s\n' "$fit" "$EPOCHS" "$N" > "$STATE"     # recorded at once: the fit is never untracked
    if ! dep=$($SBATCH --parsable --dependency="afterok:$fit" --job-name=isic-smoke-dep --time=00:02:00 --chdir="$DIR" \
        --output="$DIR/dep_%j.out" \
        --account=__PIXTRA_HPC_ACCOUNT_965B93152EC6__ --partition=gpu --qos=test --nodes=1 --ntasks=1 --wrap='date -u +%FT%TZ'); then
        $SCANCEL "$fit" || true
        echo "CANCELLED_FIT=$(now)" >> "$STATE"
        echo "REQUEUE_TEST_STOP the dependent job's sbatch failed; fit $fit cancelled; no resubmit without a go"; exit 2
    fi
    printf 'DEP=%s\nSUBMITTED=%s\n' "$dep" "$(now)" >> "$STATE"
    echo "SUBMITTED fit=$fit dependent=$dep epochs=$EPOCHS n=$N"
}

# final_field <rows> <job id> <field>: that field of the job's last record that is not REQUEUED (else its last one)
final_field() {
    printf '%s\n' "$1" | awk -F'|' -v j="$2" -v f="$3" '
        $1 == j { any = $f; if ($2 !~ /^REQUEUED/) fin = $f }
        END { print (fin != "" ? fin : any) }'
}

check() {
    [ -f "$STATE" ] || { echo "REQUEUE_TEST_STOP no state file $STATE: run submit first"; exit 2; }
    local fit dep signalled rows fit_state dep_state
    fit=$(sed -n 's/^FIT=//p' "$STATE")
    dep=$(sed -n 's/^DEP=//p' "$STATE")
    signalled=$(sed -n 's/^SIGNALLED=//p' "$STATE")
    rows=$($SACCT -D -X -n -P -j "$fit,$dep" -o JobID,State,ExitCode,Start,End)
    printf '%s\n' "$rows"
    fit_state=$(final_field "$rows" "$fit" 2 | cut -d' ' -f1)
    dep_state=$(final_field "$rows" "$dep" 2 | cut -d' ' -f1)
    if [ -z "$signalled" ]; then
        case "$fit_state" in
            RUNNING)
                if [ -f "$LOG" ] && grep -q "epoch  0" "$LOG"; then
                    $SCANCEL --signal=USR1 --batch "$fit"
                    echo "SIGNALLED=$(now)" >> "$STATE"
                    echo "USR1 sent to $fit"
                fi
                echo "REQUEUE_TEST_PENDING fit $fit RUNNING"; exit 3 ;;
            ""|PENDING|REQUEUED|CONFIGURING)
                echo "REQUEUE_TEST_PENDING fit $fit ${fit_state:-not listed}"; exit 3 ;;
            *)
                echo "REQUEUE_TEST_FAIL the fit ended ($fit_state) before the USR1 signal"; exit 1 ;;
        esac
    fi
    case "$dep_state" in
        COMPLETED) ;;
        FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED|BOOT_FAIL|DEADLINE)
            echo "REQUEUE_TEST_FAIL the dependent job ended $dep_state (fit $fit_state)"; exit 1 ;;
        *)
            case "$fit_state" in
                FAILED|CANCELLED|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL|DEADLINE)
                    echo "REQUEUE_TEST_FAIL the fit ended $fit_state"; exit 1 ;;
            esac
            echo "REQUEUE_TEST_PENDING fit ${fit_state:-not listed} dependent ${dep_state:-not listed}"; exit 3 ;;
    esac
    local requeued r0 r1 resumed fit_end dep_start out="$DIR/fit_$fit.out" bad=()
    requeued=$(printf '%s\n' "$rows" | awk -F'|' -v j="$fit" '$1 == j && $2 ~ /^REQUEUED/ { n++ } END { print n + 0 }')
    r0=$(grep -c " restart 0 " "$out" 2>/dev/null || true)
    r1=$(grep -c " restart 1 " "$out" 2>/dev/null || true)
    resumed=$(grep -c "resumed cnxt_grid 1 at epoch" "$LOG" 2>/dev/null || true)   # fit.py: "resumed %s %s at epoch %d"
    fit_end=$(final_field "$rows" "$fit" 5)
    dep_start=$(final_field "$rows" "$dep" 4)
    echo "requeued_records=$requeued run_step_restart0=${r0:-0} run_step_restart1=${r1:-0} resumed=${resumed:-0} fit_end=$fit_end dependent_start=$dep_start"
    [ "$fit_state" = COMPLETED ] || bad+=("fit final state $fit_state")
    [ "$requeued" -ge 1 ] || bad+=("no REQUEUED record")
    [ "${r0:-0}" -ge 1 ] && [ "${r1:-0}" -ge 1 ] || bad+=("run_step.sh restart 0 and 1 not both logged")
    [ "${resumed:-0}" -ge 1 ] || bad+=("no resume from last.pt logged")
    [[ "$dep_start" > "$fit_end" || "$dep_start" == "$fit_end" ]] || bad+=("dependent started before the fit ended")
    if [ ${#bad[@]} -eq 0 ]; then
        echo "REQUEUE_TEST_OK fit $fit dependent $dep"; exit 0
    fi
    printf 'REQUEUE_TEST_FAIL %s\n' "${bad[@]}"; exit 1
}

case "$MODE" in
    submit) submit ;;
    check) check ;;
    *) echo "REQUEUE_TEST_STOP unknown mode $MODE"; exit 2 ;;
esac
