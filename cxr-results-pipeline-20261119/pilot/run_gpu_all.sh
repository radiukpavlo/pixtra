#!/usr/bin/env bash
# GPU chain for pilot01: the five outer folds, one after another, in ONE container (rule R1: one GPU job at a time).
# Launch only after scripts/host/gpu_isolation_check.ps1 exited 0 (its output is copied into every fold directory):
#   docker compose run -d --name cxr-pilot-gpu cxr bash pilot/run_gpu_all.sh
# Resumable: rerunning skips finished stages and resumes training from the last epoch checkpoint.
set -euo pipefail
ART=/workspace/artifacts/pilot01
mkdir -p "$ART"
for f in 0 1 2 3 4; do
  mkdir -p "$ART/fold$f"
  if [ -f /workspace/pilot/results/pilot01/isolation_check.txt ] && [ ! -f "$ART/fold$f/isolation_check.txt" ]; then
    cp /workspace/pilot/results/pilot01/isolation_check.txt "$ART/fold$f/isolation_check.txt"
  fi
  echo "$(date -u +%FT%TZ) fold $f start" | tee -a "$ART/gpu_chain.log"
  python pilot/steps/s03_gpu_fold.py --fold "$f" 2>&1 | tee -a "$ART/fold$f/stdout.log"
  echo "$(date -u +%FT%TZ) fold $f done" | tee -a "$ART/gpu_chain.log"
done
echo "$(date -u +%FT%TZ) all folds done" | tee -a "$ART/gpu_chain.log"
