#!/usr/bin/env bash
# GPU chain of the preliminary 2x2 run (PI FINALs 20261118-1041 and -1059), ONE container (rule R1).
# Launch only after the host pre-launch steps of the command file (docker ps empty, F: floor, GPU memory admission,
# scripts/host/gpu_isolation_check.ps1 ISOLATED with exit 0, its output saved to /ckpt/prelim01/isolation_*.txt).
# Resumable: s03_prelim_fold.py skips a fit only when its completion receipt verifies, and resumes training from the
# last epoch checkpoint; rerunning the identical command after a power cut continues where it stopped.
#   bash pilot/run_prelim_gpu.sh [--memprobe N] (--only CELL:FIT | --order CELL:A-B,CELL:full,...)
# FIT is an outer fold 0-4, a range A-B of folds (A <= B), or "full" (the full-train fit, after the cell's 5 folds).
# Power-cut proof (N4): every run first removes (and logs) any old $CK/chain_exit; after argument parsing a background
# loop writes "<epoch_seconds> <hostname>" to $CK/heartbeat every 30 s (temp file in $CK, then mv); on exit a trap stops
# the loop and writes "<epoch_seconds> <hostname> <exit_code>" to $CK/chain_exit the same way, without changing the
# exit status. Inside a container the hostname is the container ID prefix. A fresh heartbeat with no chain_exit means
# the chain did not exit by itself (power cut, kernel stop or SIGKILL of this shell); an OOM kill of a step leaves a
# chain_exit with that step's status. The loop also stops by itself once this shell is gone.
set -euo pipefail
CFG=pilot/configs/prelim01.yaml
CK=/ckpt/prelim01
MEMPROBE=0
LIST=""
HOST="$(cat /proc/sys/kernel/hostname 2>/dev/null || hostname 2>/dev/null || echo unknown)"
HB_PID=""
die() { echo "run_prelim_gpu.sh: $*" >&2; exit 2; }
stamp_atomic() {  # stamp_atomic NAME TEXT: write TEXT to $CK/NAME through a temp file in $CK
  local t="$CK/.$1.$$.tmp"
  printf '%s\n' "$2" > "$t" && mv -f "$t" "$CK/$1"
}
on_exit() {
  local rc=$?
  set +e
  if [ -n "$HB_PID" ]; then kill "$HB_PID" 2>/dev/null; wait "$HB_PID" 2>/dev/null; fi
  [ -d "$CK" ] && stamp_atomic chain_exit "$(date +%s) $HOST $rc"
  exit "$rc"
}
if [ -d "$CK" ] && { [ -e "$CK/chain_exit" ] || [ -L "$CK/chain_exit" ]; }; then
  old="$(head -c 200 "$CK/chain_exit" 2>/dev/null | tr -d '\r\n' || true)"
  rm -f "$CK/chain_exit"
  [ ! -e "$CK/chain_exit" ] || die "cannot remove the previous $CK/chain_exit"
  echo "$(date -u +%FT%TZ) removed the previous chain_exit marker ($old) before this run" | tee -a "$CK/gpu_chain.log"
fi
trap on_exit EXIT
while [ $# -gt 0 ]; do
  case "$1" in
    --memprobe) [ $# -ge 2 ] || die "--memprobe needs a value"; [[ "$2" =~ ^[1-9][0-9]*$ ]] || die "bad --memprobe $2"; MEMPROBE="$2"; shift 2 ;;
    --only|--order) [ $# -ge 2 ] || die "$1 needs a value"; [ -z "$LIST" ] || die "give exactly one of --only / --order"; LIST="$2"; shift 2 ;;
    *) die "unknown argument $1" ;;
  esac
done
[ -n "$LIST" ] || die "no fit list (--only or --order)"
[ -d "$CK" ] || die "$CK is missing (the host creates it before the first launch)"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$CK/gpu_chain.log"; }

FITS=()
IFS=',' read -r -a ITEMS <<< "$LIST"
for it in "${ITEMS[@]}"; do
  [[ "$it" == *:* ]] || die "bad item $it"
  cell="${it%%:*}"; spec="${it#*:}"
  case "$cell" in cnxt_grid|cnxt_gap|rn50_grid|rn50_gap) ;; *) die "unknown cell $cell" ;; esac
  if [[ "$spec" =~ ^([0-4])-([0-4])$ ]]; then
    [ "${BASH_REMATCH[1]}" -le "${BASH_REMATCH[2]}" ] || die "reversed fold range $spec"
    for ((f=BASH_REMATCH[1]; f<=BASH_REMATCH[2]; f++)); do FITS+=("$cell:$f"); done
  elif [[ "$spec" =~ ^[0-4]$ || "$spec" == "full" ]]; then
    FITS+=("$cell:$spec")
  else
    die "bad fit $spec"
  fi
done
[ "${#FITS[@]}" -gt 0 ] || die "empty fit list"

stamp_atomic heartbeat "$(date +%s) $HOST" || die "cannot write $CK/heartbeat"
( trap - EXIT; while sleep 30; do kill -0 $$ 2>/dev/null || exit 0; stamp_atomic heartbeat "$(date +%s) $HOST" || true; done ) &
HB_PID=$!
log "heartbeat started: $CK/heartbeat every 30 s (host $HOST)"

if [ "$MEMPROBE" != "0" ]; then
  for mb in 8 4; do
    log "memory probe start (cnxt_grid, $MEMPROBE microbatches at $mb, eval and attribution batch)"
    set +e
    python -B pilot/steps/s03_prelim_fold.py --config "$CFG" --cell cnxt_grid --fold 0 --memprobe "$MEMPROBE" --probe-mb "$mb" 2>&1 | tee -a "$CK/memprobe_stdout.log"
    ps=("${PIPESTATUS[@]}")
    set -e
    rc=${ps[0]}
    if [ "${ps[1]}" -ne 0 ]; then log "tee failed with exit ${ps[1]} during the memory probe"; exit 4; fi
    if [ "$rc" -eq 0 ]; then log "memory probe passed at microbatch $mb (or a choice already existed)"; break; fi
    if [ "$rc" -ne 3 ]; then log "memory probe failed with exit $rc"; exit "$rc"; fi
    if [ "$mb" -eq 4 ]; then log "memory probe failed at microbatch 4 too; stopping (report before any retry)"; exit 3; fi
  done
fi

for fit in "${FITS[@]}"; do
  cell="${fit%%:*}"; f="${fit#*:}"
  tag="fold$f"; [ "$f" = "full" ] && tag="full"
  mkdir -p "/artifacts/prelim01/$cell/$tag"
  log "$cell $tag start"
  python -B pilot/steps/s03_prelim_fold.py --config "$CFG" --cell "$cell" --fold "$f" 2>&1 | tee -a "/artifacts/prelim01/$cell/$tag/stdout.log"
  log "$cell $tag done"
done
log "list done: $LIST"
