#!/usr/bin/env bash
# CPU steps of the preliminary 2x2 run (PI FINAL 20261118-1041), in a GPU-less container (command file C3):
#   bash pilot/run_prelim_cpu.sh CELL [CELL ...]               per-cell steps for each CELL, then s12/s13 over them
#   bash pilot/run_prelim_cpu.sh --aggregate CELL [CELL ...]   s12/s13 only, over CELLs whose per-cell steps are sealed
# CELL in cnxt_grid cnxt_gap rn50_grid rn50_gap. The CELLs named are the explicit scope: s12 and s13 read only them,
# and every one of them must be admitted (a missing or unverified input exits non-zero; nothing is skipped).
#
# (0) Before any step: the train-only extract (pilot/steps/s14_trainonly_extract.py, written once by the integrator
#     from the restricted release) is verified: MANIFEST.json hashes and sizes, every split value of the extracted
#     master table equal to train, and the counts against pilot/results/pilot01/cohort_summary.json. C3 never reads the
#     original release files: release_json, master_table and projection point at the extract
#     (PRELIM_RELEASE_TRAIN_DIR, default /artifacts/prelim01/release_train). PRELIM_RELEASE_JSON, PRELIM_MASTER_TABLE
#     and PRELIM_PROJECTION are refused.
# Per cell: (a) copy the C0-rebuilt cohort into /artifacts/prelim01/<cell>/cohort and verify it against
#     /artifacts/prelim01/cohort/MANIFEST.s01.json; (b) write /artifacts/prelim01/<cell>/config.yaml (create-only: an
#     existing one must be byte-identical); (c) preflight with cxr_pilot.prelim_admit: every fold 0-4 admitted (s03's
#     identity rebuilt from pilot/configs/prelim01.yaml, the C0 receipt and the exact stage_complete.json member
#     inventory; needs /ckpt/prelim01 and /artifacts/prelim01/cache mounted, read-only is enough), the Y/B/heads.json
#     copies equal to the C0_RECEIPT.json digests, and no CPU output, CPU receipt or seal that is not bound to the
#     current fold receipts and CPU identity (Codex re-check N2, below); (d) run the pilot 01 CPU steps s04, s05,
#     s06, s07, s07b, s09, s10, which write their raw JSON to the internal <cell>/raw_results/; right after s05 and
#     after s06, bind each fold's transition/ resp. semtra/ files to the fold's complete receipt and the CPU identity
#     (create-only <cell>/fold<k>/C3_CPU_s05.json, C3_CPU_s06.json); (e) seal the cell (create-only C3_CELL_SEAL.json);
#     (f) s15 writes the reported per-cell results (no p-value, no criterion, no key containing "gate") to
#     /artifacts/prelim01/results/<cell>/.
# Stale CPU caches (N2): s05/s06 reuse a fold's transition/ and semtra/ when present. A per-cell run therefore stops
#     (exit 1, fixed code from the preflight) when such a cache, a CPU receipt or a seal exists that is not bound to
#     the current receipts: a GPU fold re-run, a changed config/registry/extract/CheXmask subset/CPU code, or outputs
#     written before CPU receipts existed. Nothing is overwritten or deleted, and a stale seal is kept. Recovery is
#     an explicit fresh C3 state of the cell made by the operator (under a PI go): move <cell>/fold*/transition,
#     <cell>/fold*/semtra, <cell>/fold*/C3_CPU_*.json, <cell>/raw_results, <cell>/config.yaml and
#     <cell>/C3_CELL_SEAL.json into a new quarantine directory, then re-run the cell. A cell whose seal is current
#     skips (d) and (e) and only re-runs (f).
# Then s12 (factorial) and s13 (grid versus Grad-CAM) over the named cells, and a key check of the whole results tree.
# Every write goes under /artifacts/prelim01; /artifacts/prelim01/{release_train,cohort,cache} and /ckpt/prelim01 are only read.
# Only fold0..fold4 are used; a full-train fit under <cell>/full is never read here.
#
# Results are "preliminary, single seed, development-stage".
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_CFG="$REPO/pilot/configs/prelim01.yaml"      # the config s03 ran with (its SHA-256 is part of each fold identity)
SRC_COHORT=/artifacts/prelim01/cohort   # the train cohort rebuilt from source by C0 (PI FINAL 20261118-1137)
ROOT=/artifacts/prelim01
EXTRACT="${PRELIM_RELEASE_TRAIN_DIR:-$ROOT/release_train}"
PY=(python -B)
STEPS="$REPO/pilot/steps"

die() { echo "ERROR: $*" >&2; exit 1; }
log() { echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $*"; }
admit() { PYTHONPATH="$REPO/pilot" "${PY[@]}" -m cxr_pilot.prelim_admit "$@"; }

AGG_ONLY=0
if [ "${1:-}" = "--aggregate" ]; then AGG_ONLY=1; shift; fi
[ "$#" -ge 1 ] || die "usage: bash pilot/run_prelim_cpu.sh [--aggregate] CELL [CELL ...]"
CELLS=()
for cell in "$@"; do
  case "$cell" in
    cnxt_grid|cnxt_gap|rn50_grid|rn50_gap) ;;
    *) die "unknown cell '$cell'" ;;
  esac
  for seen in ${CELLS[@]+"${CELLS[@]}"}; do [ "$seen" != "$cell" ] || die "cell '$cell' named twice"; done
  CELLS+=("$cell")
done
for v in PRELIM_RELEASE_JSON PRELIM_MASTER_TABLE PRELIM_PROJECTION; do
  [ -z "${!v:-}" ] || die "$v is refused: C3 reads only the train-only extract (set PRELIM_RELEASE_TRAIN_DIR)"
done
[ -f "$SRC_COHORT/MANIFEST.s01.json" ] || die "missing $SRC_COHORT/MANIFEST.s01.json"

# (0) the train-only extract, verified before any step
"${PY[@]}" "$STEPS/s14_trainonly_extract.py" --verify "$EXTRACT" || die "train-only extract fails verification"
log "train-only extract verified"
mkdir -p "$ROOT/results"
# PI FINAL 20261118-1337 item 2: information-only CheXmask subset comparison, once, in the first per-cell C3 container
case "${PRELIM_CHEXMASK_COMPARE:-0}" in
  0) ;;
  1) [ "$AGG_ONLY" -eq 0 ] || die "PRELIM_CHEXMASK_COMPARE=1 is for a per-cell run"
     "${PY[@]}" "$STEPS/s14b_chexmask_subset_compare.py" --s03-config "$BASE_CFG" || die "CheXmask subset comparison did not run" ;;
  *) die "PRELIM_CHEXMASK_COMPARE must be 0 or 1" ;;
esac

# write_config OUT RUN_ID ARTIFACTS RESULTS: base config with the load_release paths on the extract (atomic write)
write_config() {
  "${PY[@]}" - "$BASE_CFG" "$EXTRACT" "$1" "$2" "$3" "$4" <<'PYEOF'
import os
import sys

import yaml

base, extract, out, run_id, artifacts, results = sys.argv[1:7]
with open(base, encoding="utf-8") as fh:
    cfg = yaml.safe_load(fh)
cfg["run_id"] = run_id
cfg["paths"]["artifacts"] = artifacts
cfg["paths"]["results"] = results
for key, name in (("release_json", "grounded_reports_train.json"), ("master_table", "master_table_train.csv"),
                  ("projection", "projection_train.csv")):
    cfg["paths"][key] = os.path.join(extract, name)
tmp = out + ".tmp"
with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
    yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=False)
os.replace(tmp, out)
PYEOF
}

if [ "$AGG_ONLY" -eq 0 ]; then
  for cell in "${CELLS[@]}"; do
    CD="$ROOT/$cell"
    [ -d "$CD" ] || die "$cell: no GPU outputs at $CD"
    log "== $cell =="

    # (a) cohort copy and verification (no CPU step writes under cohort/)
    if [ ! -d "$CD/cohort" ]; then
      rm -rf "$CD/cohort.tmp"
      cp -a "$SRC_COHORT" "$CD/cohort.tmp"
      mv "$CD/cohort.tmp" "$CD/cohort"
      log "$cell: cohort copied"
    fi
    "${PY[@]}" - "$SRC_COHORT/MANIFEST.s01.json" > "$CD/cohort_sha256.txt" <<'PYEOF'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    outputs = json.load(fh)["outputs"]
if not outputs:
    sys.exit("MANIFEST.s01.json lists no outputs")
for name, digest in outputs.items():
    print(f"{digest}  {name}")
PYEOF
    (cd "$CD/cohort" && sha256sum --check --strict --quiet "$CD/cohort_sha256.txt") || die "$cell: cohort copy fails MANIFEST.s01.json"
    cmp -s "$SRC_COHORT/heads.json" "$CD/cohort/heads.json" || die "$cell: heads.json differs from the C0 cohort"
    log "$cell: cohort verified against MANIFEST.s01.json"

    # (b) per-cell config (the workspace is read-only); raw step results stay internal. Create-only: the config is
    #     part of the CPU identity, so an existing one must be byte-identical (never rewritten under a seal).
    CFG="$CD/config.yaml"
    rm -f "$CFG.new"
    write_config "$CFG.new" "prelim01_$cell" "$CD" "$CD/raw_results"
    if [ -e "$CFG" ]; then
      cmp -s "$CFG.new" "$CFG" \
        || { rm -f "$CFG.new"; die "$cell: CPU_CONFIG_CHANGED: config.yaml differs from the one this run would write (fresh C3 state needed)"; }
      rm -f "$CFG.new"
    else
      mv "$CFG.new" "$CFG"
    fi

    # (c) preflight: folds 0-4 admitted (exact identity and member inventory), cohort copies C0-bound, and every
    #     existing CPU output/receipt/seal bound to the current receipts; no partial or stale cell is processed
    STATE="$(admit preflight --s03-config "$BASE_CFG" --cell "$cell")" \
      || die "$cell: preflight refused (code above); nothing was changed. Recovery: move the cell's C3 outputs into a new quarantine directory (see the header), then re-run"
    log "$cell: preflight $STATE"
    case "$STATE" in
      CPU_FRESH|CPU_BOUND_REUSE)
        # (d) pilot 01 CPU steps (any non-zero exit stops the run); s05 and s06 outputs are bound right after each
        for s in s04_predictive s05_transition s06_semtra s07_localization s07b_gradcam_diagnostics s09_review_checks \
                 s10_review_controls; do
          "${PY[@]}" "$STEPS/$s.py" "$CFG"
          case "$s" in
            s05_transition) admit bind --stage s05 --s03-config "$BASE_CFG" --cell "$cell" || die "$cell: s05 outputs not bound" ;;
            s06_semtra) admit bind --stage s06 --s03-config "$BASE_CFG" --cell "$cell" || die "$cell: s06 outputs not bound" ;;
          esac
        done
        # (e) seal (create-only)
        admit seal --s03-config "$BASE_CFG" --cell "$cell" || die "$cell: not sealed"
        ;;
      CELL_SEALED_CURRENT)
        log "$cell: current seal kept; CPU steps skipped" ;;
      *) die "$cell: unexpected preflight state '$STATE'" ;;
    esac

    # (f) reported per-cell results
    "${PY[@]}" "$STEPS/s15_prelim_cell_results.py" --s03-config "$BASE_CFG" --cell "$cell" --root "$ROOT"
    log "$cell: per-cell steps done and sealed"
  done
fi

# s12 and s13 over the named cells (each re-admits every cell: folds, cohort copies against the C0 receipt, CPU
# receipts and the seal; non-zero exit stops the run)
AGG_CFG="$ROOT/config_aggregate.yaml"
write_config "$AGG_CFG" prelim01 "$ROOT" "$ROOT/results"
"${PY[@]}" "$STEPS/s12_factorial.py" "$AGG_CFG" --s03-config "$BASE_CFG" --cells "${CELLS[@]}"
"${PY[@]}" "$STEPS/s13_grid_vs_gradcam.py" "$AGG_CFG" --s03-config "$BASE_CFG" --cells "${CELLS[@]}"
"${PY[@]}" "$STEPS/s15_prelim_cell_results.py" --validate-tree "$ROOT/results"
log "done: results under $ROOT/results (cells: ${CELLS[*]})"
