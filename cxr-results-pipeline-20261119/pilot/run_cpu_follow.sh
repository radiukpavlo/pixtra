#!/usr/bin/env bash
# CPU follower for pilot01 (rule R2: start only AFTER the GPU chain has started, in a GPU-less container):
#   docker compose run -d --name cxr-pilot-cpu -e CUDA_VISIBLE_DEVICES= cxr bash pilot/run_cpu_follow.sh
# Waits for each fold's GPU outputs, fits that fold's transition (s05) and symbolic audit (s06), then pools all
# folds (s05, s06), runs the localisation comparison (s07) and exits. Resumable: finished folds are cached.
set -euo pipefail
ART=/workspace/artifacts/pilot01
LOG=$ART/cpu_follow.log
for f in 0 1 2 3 4; do
  until [ -f "$ART/fold$f/MANIFEST.s03.json" ]; do sleep 60; done
  echo "$(date -u +%FT%TZ) fold $f: GPU outputs present; s05/s06 start" | tee -a "$LOG"
  python pilot/steps/s05_transition.py --folds "$f" 2>&1 | grep -v -i warning | tee -a "$LOG"
  python pilot/steps/s06_semtra.py --folds "$f" 2>&1 | grep -v -i warning | tee -a "$LOG"
done
echo "$(date -u +%FT%TZ) pooling" | tee -a "$LOG"
python pilot/steps/s05_transition.py 2>&1 | grep -v -i warning | tee -a "$LOG"
python pilot/steps/s06_semtra.py 2>&1 | grep -v -i warning | tee -a "$LOG"
python pilot/steps/s07_localization.py 2>&1 | grep -v -i warning | tee -a "$LOG"
echo "$(date -u +%FT%TZ) CPU follower done" | tee -a "$LOG"
