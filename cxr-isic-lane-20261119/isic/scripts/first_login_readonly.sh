#!/bin/bash
# Read-only first-login checks on MeluXina (MeluXina plan 4.2; checklist isic/MELUXINA_FIRST_LOGIN_CHECKLIST.md).
# NOT RUN yet. Runs on the login node through ONE ssh call after the integrator names the agent key path:
#   ssh -F <lane>/ssh_config -i <key path> -o IdentitiesOnly=yes -o UserKnownHostsFile=<lane>/known_hosts \
#       -o StrictHostKeyChecking=yes -p <port> <user>@<host> 'bash -s' < isic/scripts/first_login_readonly.sh
# It only reads: no job is submitted, no file is written on the cluster, no file is downloaded (curl sends
# HEAD requests and prints the HTTP status code only), no environment variable or secret is printed.
#
# Failure status (review 095604Z M1):
# - Every check runs its command in full; its output is captured and only then trimmed for display, so a long
#   output can never fail a check through SIGPIPE, and the check's status is the producer's own exit status.
# - Pipelines inside a check run with pipefail, so a failing producer is not masked by a later grep.
# - REQUIRED checks settle [VERIFY] items of the plan; any failure is recorded. OPTIONAL checks (site helpers that
#   may not exist) only keep their [VERIFY] item open.
# - The last line is FIRST_LOGIN_READONLY_PASS (exit 0) when every required check passed, otherwise
#   FIRST_LOGIN_READONLY_INCOMPLETE with the failed checks listed (exit 1).
# Test-only override: ISIC_PROJECT_BASE (default /project) for the synthetic stub test.
set -u -o pipefail
PROJECT=${ISIC_PROJECT:-__PIXTRA_HPC_ACCOUNT_965B93152EC6__}
BASE=${ISIC_PROJECT_BASE:-/project}
LIMIT=${LIMIT:-40}
FAILED=()
OPEN=()

section() { printf '\n== %s ==\n' "$1"; }

# check <required|optional> <label> <command...>: runs the command, shows at most LIMIT lines, records failures.
check() {
    local kind=$1 label=$2 out rc
    shift 2
    out=$("$@" 2>&1)
    rc=$?
    printf '%s\n' "$out" | sed -n "1,${LIMIT}p"
    if [ "$rc" -ne 0 ]; then
        echo "(exit $rc: $label)"
        if [ "$kind" = required ]; then FAILED+=("$label"); else OPEN+=("$label"); fi
    fi
    return 0
}

sched_settings() {
    scontrol show config | grep -E -i '^(PreemptMode|PreemptType|JobRequeue|DependencyParameters|SchedulerParameters|MaxArraySize|KillWait|MaxJobCount|AccountingStorageTRES|PriorityWeightTRES) '
}
partition_details() {
    scontrol show partition | grep -E -i 'PartitionName|MaxTime|DefaultTime|TRESBillingWeights|DefMemPer|MaxMemPer|QoS|PreemptMode|OverSubscribe'
}
https_head() {   # the route works when curl itself succeeds; the HTTP code is printed for the record
    local code rc
    code=$(curl -sS -I --max-time 20 -o /dev/null -w '%{http_code}' "$1")
    rc=$?
    echo "$1 -> HTTP $code (curl exit $rc)"
    return "$rc"
}

section "identity"
check required "hostname" hostname
check required "user" id -un
check optional "group" id -gn
check required "utc time" date -u +%FT%TZ
check optional "kernel" uname -sr
section "slurm version and scheduler settings"
check required "sinfo version" sinfo --version
LIMIT=60 check required "scheduler settings" sched_settings
section "partitions"
check required "sinfo summary" sinfo -s
check required "sinfo partitions" sinfo -o '%P %a %l %D %G %c %m'
LIMIT=80 check required "partition details" partition_details
section "associations and QoS"
check required "associations" sacctmgr -nP show assoc user="$(id -un)" format=account,partition,qos,grptres,maxtres,maxjobs,maxsubmit
check required "qos" sacctmgr -nP show qos format=name,priority,maxwall,maxtrespu,maxjobspu,maxsubmitpu,preempt,preemptmode,flags
section "storage paths and quotas"
check required "project paths" ls -ld "$BASE/home/$PROJECT" "$BASE/scratch/$PROJECT"
check required "project space" df -h "$BASE/home/$PROJECT" "$BASE/scratch/$PROJECT"
quota_seen=0
for q in myquota quota; do
    if command -v "$q" >/dev/null 2>&1; then check optional "quota tool $q" "$q"; quota_seen=1; fi
done
if command -v lfs >/dev/null 2>&1; then
    check optional "lfs quota home" lfs quota -h -u "$(id -un)" "$BASE/home"
    check optional "lfs quota scratch" lfs quota -h -u "$(id -un)" "$BASE/scratch"
    quota_seen=1
fi
[ "$quota_seen" -eq 1 ] || { echo "(no quota tool found)"; OPEN+=("quota tool"); }
check optional "login message" cat /etc/motd
section "software"
for t in module git python3 curl uv apptainer singularity; do
    if command -v "$t" >/dev/null 2>&1; then echo "$t: present"; else echo "$t: absent"; OPEN+=("tool $t"); fi
done
check optional "module env/release" bash -lc "module avail env/release 2>&1"
check optional "module Apptainer" bash -lc "module avail Apptainer 2>&1"
check optional "module Python" bash -lc "module avail Python 2>&1"
section "outbound HTTPS (HEAD only; status code only)"
for u in https://pypi.org/simple/ https://files.pythonhosted.org/ https://download.pytorch.org/whl/ \
         https://isic-archive.s3.amazonaws.com/challenges/2017/ISIC-2017_Training_Part3_GroundTruth.csv \
         https://api.isic-archive.com/api/v2/; do
    check required "https $u" https_head "$u"
done
section "accounting of this user today (no job submitted here)"
check required "accounting" sacct -X -u "$(id -un)" -S "$(date -u +%F)" -o JobID,Partition,AllocTRES%60,Elapsed,State

echo
if [ "${#OPEN[@]}" -gt 0 ]; then
    printf 'OPTIONAL_UNRESOLVED (their [VERIFY] items stay open): %s\n' "$(IFS=';'; echo "${OPEN[*]}")"
fi
if [ "${#FAILED[@]}" -eq 0 ]; then
    echo "FIRST_LOGIN_READONLY_PASS $(date -u +%FT%TZ)"
    exit 0
fi
printf 'FIRST_LOGIN_READONLY_INCOMPLETE %s failed: %s\n' "$(date -u +%FT%TZ)" "$(IFS=';'; echo "${FAILED[*]}")"
exit 1
