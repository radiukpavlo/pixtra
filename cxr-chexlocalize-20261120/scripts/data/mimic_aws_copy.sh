#!/usr/bin/env bash
# Amazon aws-cli image only. Never invoke with study data until the PI's separate transfer go.
# All payloads and receipts stay on cxr_data. Raw AWS/tool output is never emitted.
set -euo pipefail
exec 3>&1
exec >/dev/null 2>&1
reason=operation_failed; locked=0; copied=0; skipped=0; bytes=0
finish() {
  rc=$?
  if [ "$locked" = 1 ]; then rmdir "$lock" || true; fi
  printf 'MIMIC_AWS copied=%s skipped=%s bytes=%s exit=%s category=%s\n' \
    "$copied" "$skipped" "$bytes" "$rc" "$reason" >&3
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
[ "${MIMIC_AWS_TRANSFER_GO:-}" = yes ] || { reason=separate_transfer_go_required; exit 4; }
[ "$#" = 6 ] || { reason=invalid_arguments; exit 4; }
phase=$1; kind=$2; binding=$3; jobs_sha=$4; checks_sha=$5; gate_sha=$6
case "$phase:$kind" in index:bootstrap|index:payload|labels:bootstrap|labels:payload|jpg:payload) ;;
  *) reason=invalid_phase; exit 4;; esac
for sha in "$binding" "$jobs_sha" "$checks_sha" "$gate_sha"; do
  [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || { reason=invalid_binding; exit 4; }
done
root=/workspace/data
awk '$5=="/workspace/data" {found=1} END {exit !found}' /proc/self/mountinfo || { reason=data_volume_required; exit 4; }
plan="$root/manifests/acquisition/aws/$phase-$kind"
lock="$root/manifests/acquisition/.mimic-aws.lock"
mkdir "$lock" || { reason=writer_lock_busy; exit 4; }
locked=1
for pair in "$binding:plan.json" "$jobs_sha:jobs.tsv" "$checks_sha:checks.tsv" "$gate_sha:gate-checks.tsv"; do
  [ "$(sha256sum "$plan/${pair#*:}" | cut -d' ' -f1)" = "${pair%%:*}" ] || { reason=plan_drift; exit 4; }
done
sha256sum -c "$plan/checks.tsv" || { reason=input_drift; exit 4; }
umask 077
staging="$root/restricted/mimic/_aws_staging"
mkdir -p "$staging"
[ "$(readlink -f "$staging")" = "$staging" ] || { reason=unsafe_staging; exit 4; }
# Ignore host configuration, endpoints and transfer preferences. Credentials remain read-only.
cfg=$(mktemp)
cat > "$cfg" <<'CONFIG'
[default]
region = us-east-1
s3 =
    preferred_transfer_client = classic
    max_concurrent_requests = 1
    use_accelerate_endpoint = false
CONFIG
export AWS_CONFIG_FILE="$cfg" AWS_SHARED_CREDENTIALS_FILE=/root/.aws/credentials AWS_PAGER=""
export AWS_EC2_METADATA_DISABLED=true AWS_RETRY_MODE=standard AWS_MAX_ATTEMPTS=5
unset AWS_ENDPOINT_URL AWS_ENDPOINT_URL_S3 AWS_PROFILE AWS_DEFAULT_PROFILE AWS_REQUEST_PAYER
# First measure all explicitly selected objects; fail the 60-GB guard before any payload GET.
total=0
while IFS=$'\t' read -r src target sha; do
  [ -n "$src" ] || continue
  case "$src" in s3://arn:aws:s3:us-east-1:724665945834:accesspoint/*) ;; *) reason=invalid_source; exit 4;; esac
  [[ "$target" =~ ^/workspace/data/restricted/mimic/_aws_staging/[0-9a-f]{64}$ ]] || { reason=unsafe_destination; exit 4; }
  [ ! -L "$target" ] && [ ! -L "$target.ok" ] && [ ! -L "$target.size" ] && [ ! -L "$target.result" ] || { reason=unsafe_destination; exit 4; }
  [ "$sha" = - ] || [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || { reason=invalid_checksum; exit 4; }
  tail=${src#s3://}; bucket=${tail%%/*}; tail=${tail#*/}; bucket="$bucket/${tail%%/*}"; key=${tail#*/}
  n=$(aws s3api head-object --bucket "$bucket" --key "$key" --region us-east-1 --query ContentLength --output text) \
    || { reason=source_access_or_requester_pays_refused; exit 4; }
  [[ "$n" =~ ^[0-9]{1,12}$ ]] || { reason=invalid_source_size; exit 4; }
  printf '%s\n' "$n" > "$target.size"
  total=$((total + n))
  [ "$total" -le 60000000000 ] || { reason=selected_objects_exceed_60gb; exit 4; }
done < "$plan/jobs.tsv"

copy_one() {
  local src=$1 target=$2 want=$3 n got old_n old_sha old_utc old_binding
  n=$(cat "$target.size")
  if [ -s "$plan/gate-checks.tsv" ]; then sha256sum -c "$plan/gate-checks.tsv" || return 1; fi
  if [ -f "$target" ] && [ -f "$target.ok" ]; then
    IFS=$'\t' read -r old_n old_sha old_utc old_binding < "$target.ok"
    got=$(sha256sum "$target" | cut -d' ' -f1)
    if [ "$old_binding" = "$binding" ] && [ "$old_n" = "$n" ] && [ "$old_sha" = "$got" ] \
        && { [ "$want" = - ] || [ "$want" = "$got" ]; }; then
      printf skipped > "$target.result"; return 0
    fi
  fi
  [ ! -L "$target.partial" ] && [ ! -L "$target.ok.tmp" ] || return 1
  aws s3 cp --region us-east-1 --only-show-errors "$src" "$target.partial" || return 1
  [ "$(stat -c %s "$target.partial")" = "$n" ] || return 1
  got=$(sha256sum "$target.partial" | cut -d' ' -f1)
  [ "$want" = - ] || [ "$want" = "$got" ] || return 1
  sync -f "$target.partial"
  mv "$target.partial" "$target"
  printf '%s\t%s\t%s\t%s\n' "$n" "$got" "$(date -u +%FT%TZ)" "$binding" > "$target.ok.tmp"
  sync -f "$target.ok.tmp"
  mv "$target.ok.tmp" "$target.ok"
  sync -f "$staging"
  printf copied > "$target.result"
}
pids=(); failed=0
while IFS=$'\t' read -r src target sha; do
  [ -n "$src" ] || continue
  copy_one "$src" "$target" "$sha" &
  pids+=("$!")
  if [ "${#pids[@]}" -ge 4 ]; then
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    pids=()
    [ "$failed" = 0 ] || break
  fi
done < "$plan/jobs.tsv"
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[ "$failed" = 0 ] || { reason=copy_or_integrity_failed; exit 1; }
while IFS=$'\t' read -r src target sha; do
  [ -n "$src" ] || continue
  case "$(cat "$target.result")" in
    copied) copied=$((copied + 1));;
    skipped) skipped=$((skipped + 1));;
    *) reason=missing_worker_result; exit 1;;
  esac
  bytes=$((bytes + $(stat -c %s "$target")))
done < "$plan/jobs.tsv"
reason=complete
