#!/usr/bin/env bash
# Host-side runner for the execution-environment stress suite (docs/STRESS_TEST_AGENTS_PROMPT.md 1.0.0).
# Runs the measurement phases strictly one after another (Section 2, step 4) and performs the steps that must
# happen on Windows: host GPU telemetry and the 85 C abort, cool-downs, docker kill fault injection, fresh-container
# health checks, detached and concurrent runs, the gated disruption tests and the final regression.
#
# Usage (Git Bash, repository root):
#   scripts/stress/run_stress.sh <run_id> <phase...> [--soak-ok] [--mem-ok] [--disrupt-a] [--disrupt-b] [--tdr-ok]
#   phases: s2 s3 s4 s5 s6 regression all   (all = s2 s3 s4 s5 s6 regression)
#   gates:  --soak-ok (9b: G04, P08)  --mem-ok (9c: P06)  --disrupt-a / --disrupt-b (9d: E07 a, b)  --tdr-ok (9e: G10)
set -uo pipefail
export PATH="/c/Program Files/Docker/Docker/resources/bin:$PATH"
export MSYS_NO_PATHCONV=1

RID=${1:?run_id}; shift
PHASES=(); SOAK=0; MEM=0; DISA=0; DISB=0; TDR=0
for arg in "$@"; do
  case $arg in
    --soak-ok) SOAK=1 ;; --mem-ok) MEM=1 ;; --disrupt-a) DISA=1 ;; --disrupt-b) DISB=1 ;; --tdr-ok) TDR=1 ;;
    all) PHASES+=(s2 s3 s4 s5 s6 regression) ;;
    *) PHASES+=("$arg") ;;
  esac
done

OUT=artifacts/stress/$RID                                   # inside the container (artifacts volume)
HOSTDIR=/c/cxr-archive/environment/stress_$RID              # host-side JSON and telemetry CSVs
LOG=/c/cxr-archive/environment/stress-log.md
mkdir -p "$HOSTDIR" "/c/cxr-archive/stress/$RID"

log() { printf '%s | S0-runner | %s | %s\n' "$(date -u +%FT%TZ)" "$1" "$2" >> "$LOG"; echo "[$(date -u +%T)] $1 -> $2"; }
dc() { docker compose run --rm -T -e STRESS_RUN_ID="$RID" cxr "$@"; }
py() { local module=$1; shift; dc python "scripts/stress/$module.py" --out "$OUT" --run-id "$RID" "$@"; }
detached() { local name=$1; shift; docker compose run -d --name "$name" -e STRESS_RUN_ID="$RID" cxr "$@" > /dev/null; }
gpu_temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | tr -d '\r '; }
free_gb() { powershell.exe -NoProfile -Command "[int][math]::Floor((Get-Volume -DriveLetter $1).SizeRemaining/1GB)" | tr -d '\r'; }  # whole GB: locale-proof

# Host-side result file in the Section 5 spirit (flat string values; the report merges it with the container JSON).
hostjson() {
  local id=$1; shift
  local body="\"test_id\": \"$id\", \"agent\": \"S0-runner\", \"run_id\": \"$RID\", \"recorded_utc\": \"$(date -u +%FT%TZ)\""
  for kv in "$@"; do local k=${kv%%=*} v=${kv#*=}; v=${v//\\/\\\\}; v=${v//\"/\\\"}; body+=", \"$k\": \"$v\""; done
  printf '{%s}\n' "$body" > "$HOSTDIR/host_$id.json"
  echo "[host] $id -> $HOSTDIR/host_$id.json"
}

cool() {  # rule 6: cool to <= 60 C before the next GPU measurement (10-min limit)
  local t
  for _ in $(seq 1 60); do t=$(gpu_temp); [ "${t:-99}" -le 60 ] && return 0; sleep 10; done
  log "cool-down" "still ${t} C after 10 min; continuing"
}

TELEM_PID=""
telemetry_start() {  # rule 6: 5-s host samples; kill any cxr-stress-* container at >= 85 C
  local csv="$HOSTDIR/telemetry_$1.csv"
  echo "timestamp, temperature.gpu, clocks.sm [MHz], power.draw [W], clocks_event_reasons.active, memory.used [MiB]" > "$csv"
  ( while :; do
      nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,clocks_event_reasons.active,memory.used \
        --format=csv,noheader,nounits | tr -d '\r' >> "$csv"
      t=$(gpu_temp)
      if [ "${t:-0}" -ge 85 ]; then
        echo "ABORT at ${t} C" >> "$csv"
        docker ps -q --filter name=cxr-stress | xargs -r docker kill > /dev/null
      fi
      sleep 5
    done ) &
  TELEM_PID=$!
}
telemetry_stop() { [ -n "$TELEM_PID" ] && kill "$TELEM_PID" 2> /dev/null; wait "$TELEM_PID" 2> /dev/null; TELEM_PID=""; }

health() {  # G03-short in a fresh container (rule 10)
  local line; line=$(dc python scripts/stress/common.py --health --run-id "$RID" 2> /dev/null | tail -1)
  echo "$line"
}

wait_exit() { docker wait "$1" 2> /dev/null | tr -d '\r'; }

display_events() {  # the last 5 Windows Display-driver events (TDR resets log here); a .ps1 avoids PS 5.1 quoting
  local ps1="$HOSTDIR/display_events.ps1"
  cat > "$ps1" <<'EOF'
Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Display'} -MaxEvents 5 -ErrorAction SilentlyContinue |
  ForEach-Object { '{0:o} {1} {2}' -f $_.TimeCreated, $_.Id, $_.LevelDisplayName }
EOF
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$(cygpath -w "$ps1")" | tr -d '\r' | tr '\n' ';'
}

disk_guard() {  # rule 7: F: >= 350 GB and C: >= 400 GB free before and after each phase
  local f c; f=$(free_gb F); c=$(free_gb C)
  log "disk $1" "F: ${f} GB free, C: ${c} GB free"
  awk -v f="$f" -v c="$c" 'BEGIN { exit !(f >= 350 && c >= 400) }' || { log "disk $1" "BELOW GUARD - stopping"; exit 3; }
}

phase_s2() {
  log "S2 start" "GPU compute; $(gpu_temp) C"
  cool; py gpu_gemm --tests G01,G02,G03; py gpu_gemm --tests G03; py gpu_gemm --tests G03
  if [ $SOAK = 1 ]; then
    cool; telemetry_start g04
    docker compose run --rm -T --name cxr-stress-g04 -e STRESS_RUN_ID="$RID" cxr \
      python scripts/stress/gpu_soak.py --out "$OUT" --run-id "$RID" --minutes 20
    telemetry_stop
  else log "G04" "skipped: gate 9b not given"; fi
  cool; py gpu_memory
  cool; py gpu_cudnn --tests G07
  for i in 1 2 3 4 5; do py gpu_cudnn --tests G07D; done
  cool; py gpu_linalg
  cool; py gpu_faults --tests G09; log "G09 health (a,c,d,e)" "$(health)"
  # G09b: docker kill in the middle of a GEMM loop, then a fresh-container health check.
  detached cxr-stress-g09b python scripts/stress/gpu_faults.py --out "$OUT" --run-id "$RID" --gemm-loop 90 --tag b
  sleep 20; docker kill cxr-stress-g09b > /dev/null; local code; code=$(wait_exit cxr-stress-g09b)
  docker rm cxr-stress-g09b > /dev/null
  hostjson G09b fault="docker kill mid-GEMM" container_exit="$code" health_after="$(health)"
  # G09f: two containers multiply concurrently; each writes G09_loop_f1/f2.json with TFLOPS and correctness.
  detached cxr-stress-g09f1 python scripts/stress/gpu_faults.py --out "$OUT" --run-id "$RID" --gemm-loop 45 --tag f1
  detached cxr-stress-g09f2 python scripts/stress/gpu_faults.py --out "$OUT" --run-id "$RID" --gemm-loop 45 --tag f2
  local c1 c2; c1=$(wait_exit cxr-stress-g09f1); c2=$(wait_exit cxr-stress-g09f2)
  docker rm cxr-stress-g09f1 cxr-stress-g09f2 > /dev/null
  hostjson G09f fault="two concurrent GEMM containers" exit_f1="$c1" exit_f2="$c2" health_after="$(health)"
  if [ $TDR = 1 ]; then
    local before after; before=$(display_events)
    cool; py gpu_tdr --i-have-human-approval
    after=$(display_events)
    hostjson G10_host display_events_before="$before" display_events_after="$after" health_after="$(health)"
  else log "G10" "skipped: optional, gate 9e not given"; fi
  log "S2 end" "$(gpu_temp) C"
}

phase_s3() {
  log "S3 start" "CPU and numerical libraries"
  py cpu_blas; py cpu_ml
  if [ $MEM = 1 ]; then
    log "P06 before" "$(docker info --format '{{.ServerVersion}} {{.MemTotal}}' 2>&1 | tr -d '\r')"
    py cpu_memory --tests P06
    hostjson P06_host docker_info_after="$(docker info --format '{{.ServerVersion}}' 2>&1 | tr -d '\r')" health_after="$(health)"
  else log "P06" "skipped: gate 9c not given"; fi
  py cpu_memory --tests P07
  if [ $SOAK = 1 ]; then py cpu_soak --minutes 20; else log "P08" "skipped: gate 9b not given"; fi
  log "S3 end" "done"
}

phase_s4() {
  log "S4 start" "data, I/O and formats"
  py io_bench; py formats
  log "S4 end" "done"
}

phase_s5() {
  log "S5 start" "integration and resilience"
  # E01, host half: Windows -> container marker, container -> Windows marker, GPU identity, Git, ports, wake-up.
  local token; token="host-$(date -u +%s)"; echo "$token" > "/c/cxr-archive/stress/$RID/from_host.txt"
  py integration_checks --phase write; py integration_checks --phase read
  local seen="missing"; [ -f "/c/cxr-archive/stress/$RID/from_container.txt" ] && seen="present"
  sleep 60; local t0 t1; t0=$(date +%s.%N); dc true; t1=$(date +%s.%N)
  hostjson E01_host from_host_token="$token" from_container_marker_on_windows="$seen" \
    host_gpu="$(nvidia-smi -L | tr -d '\r')" host_git_head="$(git rev-parse HEAD)" \
    host_git_porcelain_lines="$(git status --porcelain | wc -l | tr -d ' ')" \
    published_ports="$(docker ps --format '{{.Names}} {{.Ports}}' | tr -d '\r' | tr '\n' ';')" \
    wake_after_60s_idle_s="$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.2f", b - a }')"
  # E02: the full synthetic pipeline twice, in fresh containers; run2 writes E02.json with the replay criteria.
  cool; py e2e_pipeline --tag run1 --phase full
  cool; py e2e_pipeline --tag run2 --phase full
  # E03: start training detached, docker kill it after the epoch-1 checkpoint, then resume to the end.
  cool; detached cxr-stress-e03 python scripts/stress/e2e_pipeline.py --out "$OUT" --run-id "$RID" \
    --tag resume --phase train
  local ck="/workspace/artifacts/stress/$RID/e2e/resume/ckpt_epoch1.pt" waited=0
  until docker exec cxr-stress-e03 test -f "$ck" 2> /dev/null || [ $waited -ge 1800 ] \
        || [ "$(docker inspect -f '{{.State.Running}}' cxr-stress-e03 2> /dev/null | tr -d '\r')" != "true" ]; do
    sleep 10; waited=$((waited + 10))
  done
  sleep 30; docker kill cxr-stress-e03 > /dev/null; local ecode; ecode=$(wait_exit cxr-stress-e03)
  docker rm cxr-stress-e03 > /dev/null
  hostjson E03_host killed_after_checkpoint_s="$waited" kill_exit="$ecode"
  py e2e_pipeline --tag resume --resume --phase train
  # E04: detector feasibility under determinism.
  cool; py detector
  # E05: 30-minute detached run with rolling checkpoints, followed through docker logs.
  cool; telemetry_start e05
  detached cxr-stress-e05 python scripts/stress/e2e_pipeline.py --out "$OUT" --run-id "$RID" \
    --tag e05 --phase train --minutes 30 --epochs 999 --keep-checkpoints 2
  local e5; e5=$(wait_exit cxr-stress-e05); telemetry_stop
  docker logs cxr-stress-e05 > "$HOSTDIR/E05_docker.log" 2>&1; docker rm cxr-stress-e05 > /dev/null
  hostjson E05_host exit="$e5" log_lines="$(wc -l < "$HOSTDIR/E05_docker.log" | tr -d ' ')" \
    last_log_line="$(tail -1 "$HOSTDIR/E05_docker.log" | tr -d '\r')"
  # E06: training and an 8-worker CPU bootstrap at the same time.
  cool
  detached cxr-stress-e06a python scripts/stress/e2e_pipeline.py --out "$OUT" --run-id "$RID" \
    --tag e06 --phase train --epochs 1
  detached cxr-stress-e06b python scripts/stress/cpu_ml.py --out "$OUT" --run-id "$RID" --tests P05 --tag e06
  local a b; a=$(wait_exit cxr-stress-e06a); b=$(wait_exit cxr-stress-e06b)
  docker rm cxr-stress-e06a cxr-stress-e06b > /dev/null
  hostjson E06_host train_exit="$a" bootstrap_exit="$b"
  # E08: the library crash matrix.
  py libs_matrix; log "E08 health" "$(health)"
  # Rule 10.3: after the fault rows, every library's smoke check must pass in a fresh container.
  dc python scripts/stress/libs_matrix.py --out "$OUT/post_fault_smoke" --run-id "$RID" --smoke > /dev/null 2>&1
  log "E08 post-fault smoke" "exit $?"
  # E07: disruption tests, only with separate human approval (gate 9d) and with nothing else running.
  if [ $DISA = 1 ]; then e07 a "docker desktop restart"; else log "E07a" "skipped: gate 9d not given"; fi
  if [ $DISB = 1 ]; then e07 b "wsl.exe --shutdown"; else log "E07b" "skipped: gate 9d not given"; fi
  log "S5 end" "done"
}

e07() {
  local tag=$1 cmd=$2 t0 waited=0
  t0=$(date +%s); log "E07$tag" "running: $cmd"; $cmd > "$HOSTDIR/E07${tag}.log" 2>&1
  sleep 15
  until docker info > /dev/null 2>&1 || [ $waited -ge 300 ]; do sleep 10; waited=$((waited + 10)); done
  if ! docker info > /dev/null 2>&1; then
    hostjson "E07$tag" disruption="$cmd" recovered="no within 5 min" action="human must restart Docker Desktop"
    log "E07$tag" "Docker did not recover within 5 min - stopping"; exit 4
  fi
  local verify; verify=$(docker compose run --rm -T cxr sh -c \
    "python scripts/verify_environment.py --out /tmp/v.json --workers 6 > /dev/null; python -c \"import json; d=json.load(open('/tmp/v.json')); print(d['passed'], d['determinism_digest'])\"" 2> /dev/null | tail -1)
  hostjson "E07$tag" disruption="$cmd" recovery_s="$(( $(date +%s) - t0 ))" \
    images="$(docker images --format '{{.Repository}}:{{.Tag}}' | tr -d '\r' | tr '\n' ' ')" \
    volumes="$(docker volume ls --format '{{.Name}}' | tr -d '\r' | grep cxr-audit | tr '\n' ' ')" verify="$verify"
}

phase_s6() {  # T01-T03 read every result JSON in $OUT; no GPU load
  log "S6 start" "time model"
  py timemodel
  log "S6 end" "done"
}

phase_regression() {
  log "regression start" "verify + pytest"
  dc > "$HOSTDIR/regression_verify.log" 2>&1; local vcode=$?
  local summary; summary=$(dc python -c "import json; d=json.load(open('artifacts/environment/verify.json')); print(d['passed'], d['git']['dirty'], d['determinism_digest'])" 2> /dev/null | tail -1)
  local tests; tests=$(dc python -m pytest -q 2> /dev/null | tail -1 | tr -d '\r')
  hostjson E09 verify_exit="$vcode" passed_dirty_digest="$summary" pytest="$tests" \
    install_digest="f61706aea8fb19fe11e88e92eb824d4b1d8406e9ee1359c1ca0713d28f6168f0"
  log "regression end" "$summary | $tests"
}

disk_guard start
for phase in "${PHASES[@]}"; do
  case $phase in
    s2) phase_s2 ;; s3) phase_s3 ;; s4) phase_s4 ;; s5) phase_s5 ;; s6) phase_s6 ;; regression) phase_regression ;;
    *) echo "unknown phase $phase"; exit 2 ;;
  esac
  disk_guard "after $phase"
done
log "runner end" "phases: ${PHASES[*]}"
