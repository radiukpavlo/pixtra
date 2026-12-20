#!/usr/bin/env bash
# Resumable, parallel, checksum-verifying downloader for cohort data (docs/DATA_ACQUISITION_AGENTS_PROMPT.md).
# Runs inside the cxr container:  bash scripts/data/fetch.sh <list.tsv> [--jobs N] [--split N] [--name NAME]
#
# <list.tsv>: one file per line, tab-separated:  url  dest  sha256|-  auth  [bytes|-]
#   dest   absolute path under /workspace/data/restricted/ or /archive/
#   sha256 64 hex characters, or "-" when the release publishes no checksum (the hash is then recorded)
#   auth   none | netrc  (netrc = credentials from /cache/secrets/netrc, sent preemptively; never printed)
#   bytes  optional expected size, checked after the download
# Completed files are appended to <ledger dir>/<name>.done.tsv (dest, bytes, sha256, utc) and skipped on re-runs.
# Output names destinations only, never URLs, so share tokens in URLs stay out of transcripts.
set -euo pipefail
# Bash reads a script as it runs: re-execute from a private copy, so editing this file cannot disturb a run.
if [ -z "${CXR_FETCH_COPY:-}" ]; then
  _copy="$(mktemp /tmp/fetch.XXXXXX)"; cp "$0" "$_copy"
  CXR_FETCH_COPY="$_copy" exec bash "$_copy" "$@"
fi

_original_args=("$@")
LIST=""; JOBS=3; SPLIT=1; NAME=""
while [ $# -gt 0 ]; do
  case "$1" in
    --jobs) JOBS="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) LIST="$1"; shift ;;
  esac
done
[ -n "$LIST" ] && [ -r "$LIST" ] || { echo "usage: fetch.sh <list.tsv> [--jobs N] [--split N] [--name NAME]" >&2; exit 2; }
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "REFUSED: --jobs must be a positive integer" >&2; exit 2; }
NAME="${NAME:-$(basename "$LIST" .tsv)}"
# Future MIMIC HTTP fallback must not echo patient/study paths on failure.
# Existing running fetch processes execute their own private script copies.
if [ -z "${CXR_FETCH_PRIVATE:-}" ]; then
  case "$NAME" in physionet_index|mimic*|sums_mimic*|sums_chest-imagenome*|sums_ms-cxr*)
    rc=0
    CXR_FETCH_PRIVATE=1 bash "$0" "${_original_args[@]}" >/dev/null 2>&1 || rc=$?
    if [ "$rc" -eq 4 ]; then
      printf 'MIMIC_HTTP exit=4 category=writer_lock_busy; if no MIMIC writer is running, see SOP-03A step 10 (RecoverLock).\n'
    else
      printf 'MIMIC_HTTP exit=%s (private diagnostics withheld)\n' "$rc"
    fi
    exit "$rc" ;;
  esac
fi
NETRC="${CXR_NETRC:-/cache/secrets/netrc}"
LEDGER_DIR="${CXR_LEDGER_DIR:-/workspace/data/manifests/acquisition}"
LOG_DIR="${CXR_LOG_DIR:-/archive/acquisition/logs}"
DATA_ROOT="${CXR_DATA_ROOT:-/workspace/data/restricted}"
ARCHIVE_ROOT="${CXR_ARCHIVE_ROOT:-/archive}"

if [ -z "${CXR_ALLOW_UNMOUNTED:-}" ]; then
  for m in /workspace/data /archive /cache; do
    mountpoint -q "$m" || { echo "REFUSED: $m is not a mount point (env spec C13); restricted data must stay in volumes" >&2; exit 3; }
  done
fi
mkdir -p "$LEDGER_DIR" "$LOG_DIR"
LEDGER="$LEDGER_DIR/$NAME.done.tsv"; touch "$LEDGER"
_own_mimic_lock=0
case "$NAME" in physionet_index|mimic*|sums_mimic*|sums_chest-imagenome*|sums_ms-cxr*)
  if [ "${CXR_MIMIC_LOCK_HELD:-}" != 1 ]; then
    mkdir "$LEDGER_DIR/.mimic-aws.lock" || { echo "REFUSED: another MIMIC writer holds the lock; if no MIMIC writer is running, see SOP-03A step 10 (RecoverLock)." >&2; exit 4; }
    _own_mimic_lock=1
  fi ;;
esac
WORK="$(mktemp -d)"
cleanup() {
  rm -rf "$WORK"
  if [ "$_own_mimic_lock" = 1 ]; then rmdir "$LEDGER_DIR/.mimic-aws.lock"; fi
}
trap cleanup EXIT
INPUT="$WORK/aria2.input"; PENDING="$WORK/pending.tsv"; URLS="$WORK/urls.nul"; : > "$INPUT"; : > "$PENDING"; : > "$URLS"

declare -A DONE_BYTES DONE_SHA   # last ledger record per destination
while IFS=$'\t' read -r d b s _; do DONE_BYTES["$d"]="$b"; DONE_SHA["$d"]="$s"; done < "$LEDGER"

need_netrc=0; n_total=0; n_skip=0
while IFS=$'\t' read -r url dest sha auth bytes || [ -n "${url:-}" ]; do
  case "$url" in ''|'#'*) continue ;; esac
  n_total=$((n_total + 1))
  case "$dest" in
    "$DATA_ROOT"/*|"$ARCHIVE_ROOT"/*) ;;
    *) echo "REFUSED: destination outside $DATA_ROOT and $ARCHIVE_ROOT: $dest" >&2; exit 3 ;;
  esac
  case "$dest" in *'/../'*|*'/..') echo "REFUSED: '..' in destination: $dest" >&2; exit 3 ;; esac
  [ "$sha" = "-" ] || [[ "$sha" =~ ^[0-9a-f]{64}$ ]] || { echo "BAD sha256 for $dest" >&2; exit 2; }
  [ "$auth" = "none" ] || [ "$auth" = "netrc" ] || { echo "BAD auth '$auth' for $dest" >&2; exit 2; }
  [ "$auth" = "netrc" ] && need_netrc=1
  bytes="${bytes:--}"; [ "$bytes" = "-" ] || [[ "$bytes" =~ ^[0-9]+$ ]] || { echo "BAD bytes for $dest" >&2; exit 2; }
  # Skip only files recorded as complete whose size still matches and whose hash matches any expected one.
  if [ -n "${DONE_BYTES[$dest]:-}" ] && [ -f "$dest" ] && [ ! -e "$dest.aria2" ] && [ ! -e "$dest.part" ]; then
    if [ "$(stat -c %s "$dest")" = "${DONE_BYTES[$dest]}" ] && { [ "$sha" = "-" ] || [ "$sha" = "${DONE_SHA[$dest]}" ]; }; then
      n_skip=$((n_skip + 1)); continue
    fi
  fi
  if [ -f "$dest" ] && [ ! -e "$dest.aria2" ] && [ ! -e "$dest.part" ]; then
    # Present but unrecorded: an interrupted run completed it (the ledger is written when aria2 exits), or it was
    # copied in. Accept it only on its published check, continue it if it is shorter, and never overwrite silently.
    have="$(stat -c %s "$dest")"
    if [ "$sha" != "-" ] && [ "$(sha256sum "$dest" | cut -d' ' -f1)" = "$sha" ]; then
      printf '%s\t%s\t%s\t%s\n' "$dest" "$have" "$sha" "$(date -u +%FT%TZ)" >> "$LEDGER"
      n_skip=$((n_skip + 1)); continue
    elif [ "$sha" = "-" ] && [ "$bytes" != "-" ] && [ "$have" = "$bytes" ]; then
      printf '%s\t%s\t%s\t%s\n' "$dest" "$have" "$(sha256sum "$dest" | cut -d' ' -f1)" "$(date -u +%FT%TZ)" >> "$LEDGER"
      n_skip=$((n_skip + 1)); continue   # the size is the only check this source publishes
    elif [ "$bytes" != "-" ] && [ "$have" -lt "$bytes" ]; then
      :   # a partial file: aria2 continues it, and the size and hash checks below still apply
    else
      aside="$dest.unverified-$(date -u +%Y%m%dT%H%M%SZ)"; mv "$dest" "$aside"
      echo "MOVED-ASIDE $dest -> $(basename "$aside") (could not be verified; fetching it again)"
    fi
  fi
  mkdir -p "$(dirname "$dest")"
  printf '%s\n dir=%s\n out=%s\n' "$url" "$(dirname "$dest")" "$(basename "$dest")" >> "$INPUT"
  [ "$sha" = "-" ] || printf ' checksum=sha-256=%s\n' "$sha" >> "$INPUT"
  printf '%s\t%s\t%s\n' "$dest" "$sha" "$bytes" >> "$PENDING"
  printf '%s\0%s\0' "$url" "$dest" >> "$URLS"
done < "$LIST"

n_pending="$(wc -l < "$PENDING")"
echo "[$NAME] listed=$n_total already_complete=$n_skip to_fetch=$n_pending"
if [ "$n_pending" -gt 0 ]; then
  if [ "$need_netrc" = 1 ]; then
    [ -s "$NETRC" ] || { echo "BLOCKED: $NETRC missing; the human runs scripts/data/set_secret.sh first" >&2; exit 5; }
    [ "$(stat -c %a "$NETRC")" = "600" ] || { echo "BLOCKED: $NETRC must have mode 600" >&2; exit 5; }
    # PhysioNet credentialed requests require GNU Wget (20 October 2026).
    # Use the real client, one connection per file; --split applies only to aria2.
    mkdir -m 700 "$WORK/home"; ln -s "$NETRC" "$WORK/home/.netrc"
    set +e
    HOME="$WORK/home" LOGF="$LOG_DIR/$NAME.wget.log" xargs -0 -n 2 -P "$JOBS" sh -c '
      url=$1; dest=$2
      if [ -e "$dest.aria2" ]; then
        # aria2 partials may have noncontiguous chunks. Preserve both old files,
        # never resume them as a Wget byte prefix or silently delete their state.
        suffix="pre-wget-$(date -u +%Y%m%dT%H%M%SZ)-$$"
        if [ -e "$dest" ]; then mv "$dest" "$dest.$suffix" || exit 1; fi
        mv "$dest.aria2" "$dest.aria2.$suffix" || exit 1
      fi
      wget -nv -a "$LOGF" -c --auth-no-challenge --tries=20 --waitretry=30 --timeout=60 \
        --retry-connrefused --retry-on-http-error=429,500,502,503,504 \
        -O "$dest.part" "$url" >/dev/null 2>&1 && mv "$dest.part" "$dest"
    ' _ < "$URLS"
    rc=$?; set -e
    echo "[$NAME] wget exit code $rc"
  else
    set +e
    aria2c --input-file="$INPUT" --no-netrc=true \
      --max-concurrent-downloads="$JOBS" --split="$SPLIT" --max-connection-per-server="$SPLIT" --min-split-size=64M \
      --continue=true --auto-file-renaming=false --allow-overwrite=false --remote-time=false \
      --file-allocation=none --check-integrity=true \
      --max-tries=20 --retry-wait=30 --timeout=60 --connect-timeout=30 \
      --summary-interval=0 --console-log-level=error --download-result=hide \
      --log="$LOG_DIR/$NAME.aria2.log" --log-level=notice
    rc=$?; set -e
    echo "[$NAME] aria2c exit code $rc"
  fi
fi

n_ok=0; n_bad=0
while IFS=$'\t' read -r dest sha bytes; do
  if [ ! -f "$dest" ] || [ -e "$dest.aria2" ] || [ -e "$dest.part" ]; then echo "INCOMPLETE $dest"; n_bad=$((n_bad + 1)); continue; fi
  if [ "$bytes" != "-" ] && [ "$(stat -c %s "$dest")" != "$bytes" ]; then echo "SIZE-MISMATCH $dest"; n_bad=$((n_bad + 1)); continue; fi
  got="$(sha256sum "$dest" | cut -d' ' -f1)"
  if [ "$sha" != "-" ] && [ "$got" != "$sha" ]; then echo "HASH-MISMATCH $dest"; n_bad=$((n_bad + 1)); continue; fi
  printf '%s\t%s\t%s\t%s\n' "$dest" "$(stat -c %s "$dest")" "$got" "$(date -u +%FT%TZ)" >> "$LEDGER"
  n_ok=$((n_ok + 1))
done < "$PENDING"

echo "[$NAME] fetched_ok=$n_ok failed=$n_bad ledger=$LEDGER"
[ "$n_bad" -eq 0 ] || exit 1
