# Pilot batch 01 — preliminary experiments for CXR-TRANS-AUDIT

First computational batch of the transition-matrix audit (SPECIFICATION.md 3.0.0), run on 2026-09-28/29 on the
execution host (Windows 11, GTX 1080, Docker Desktop container `cxr-audit-env:local`). It feeds the BAITmp-2026
CEUR conference paper in `manuscript/conference/`.

**Data scope (PI decision, 2026-09-28).** Only the official PadChest-GR `train` split (3,185 studies, 3,123
patients) is read. The PadChest-GR validation (455 studies) and test (915 studies) splits, the RSNA external
cohort and MIMIC-CXR remain sealed; no finding, box, label, mask or pixel of a sealed study is processed.
Estimates come from **5-fold patient-grouped cross-fitting**: in fold *f* the held-out 20 % of patients are never
used for any fitting, selection or calibration of that fold's classifier, transition, thresholds or rules.

| Role in fold *f* | Share of train patients | Used for |
|---|---|---|
| `fit` | ≈ 64 % (80 % of the development part) | classifier training, transition fit and inner-fold λ selection, WEDD, rule discovery |
| `select` | ≈ 8 % | early stopping, temperature scaling, `t_model`, Boolean state thresholds (mirrors `validation_select`) |
| `gate` | ≈ 8 % | one-time rule eligibility gate (mirrors `validation_gate`) |
| `heldout` | 20 % | every reported estimate (each study is held out exactly once) |

## How to run (from the repository root, PowerShell or Git Bash)

CPU steps must not run while the GPU isolation check runs (rule R2). Use Git Bash with `MSYS_NO_PATHCONV=1`.

1. Cohort, labels, folds, CheXmask join and reference table **B** (CPU, ≈ 7 min):
   `docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s01_build_cohort.py`
2. 512-pixel canvas cache in the `cxr_cache` volume (CPU, ≈ 5 min):
   `docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s02_build_cache.py`
3. Optional CPU smoke test of the GPU job (tiny subset, output in `fold0_smoke`):
   `docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/s03_gpu_fold.py --fold 0 --smoke`
4. GPU isolation (PI): close copilotapp, minimise the Claude window and Docker Desktop, then run
   `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/host/gpu_isolation_check.ps1 > pilot/results/pilot01/isolation_check.txt`;
   continue only if it exits 0 (last line starts with `ISOLATED:`).
5. The five GPU folds in one detached container (≈ 2.5–4 h):
   `docker compose run -d --name cxr-pilot-gpu cxr bash pilot/run_gpu_all.sh` — follow with `docker logs -f cxr-pilot-gpu`.
   It is resumable: rerun the same command after any interruption.
6. Steps 5–7 run automatically beside the GPU chain in a GPU-less follower container (start it after the GPU chain):
   `docker compose run -d --name cxr-pilot-cpu -e CUDA_VISIBLE_DEVICES= cxr bash pilot/run_cpu_follow.sh`.
   Individually: `s05_transition.py [--folds k]` (transition, comparators, reconstruction metrics),
   `s06_semtra.py [--folds k]` (WEDD, rough-set rules, gate, routes), `s07_localization.py` (Grad-CAM comparison).
7. Base-classifier metrics and the support-device confounder audit: `s04_predictive.py`.
8. Post hoc analyses: `s05b_optimism.py` (encoder-training optimism), `s07b_gradcam_diagnostics.py` (saliency mass),
   `s09_review_checks.py` (aggregates requested by the internal manuscript review).
   Review follow-up of 2026-09-30 (post hoc; see `NOTES.md` §7): `s06_semtra.py --gate-replay` (select-based reconstruction
   gate, run `pilot01_gate_replay`), `s10_review_controls.py` (geometry baselines, positive-only extent, tier split,
   Grad-CAM controls, rule accounting) and `s11_case_traces.py` (six ID-free case traces without pixels).
9. Aggregate figures and table snippets for the paper, on the host venv:
   `__PIXTRA_USER_PROFILE_CA8E13924EE1__\.venvs\cxr-paper\Scripts\python.exe pilot/steps/s08_report.py`.

Container steps run as `docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python pilot/steps/<step>.py`.
Results are summarised in `pilot/RESULTS.md`; `pilot/tests/fake_fold_artifacts.py` builds a separate synthetic run
(`pilot01_fake`) for dry runs of steps 5–7 without a GPU.

## Where things are

| Location | Content | In git |
|---|---|---|
| `pilot/configs/pilot01.yaml` | every pilot setting, including the pilot negative-sentence whitelist | yes |
| `pilot/configs/registry_pilot01.yaml` | executed semantic registry (commit dc875bb; hash matches `cohort/MANIFEST.s01.json`) | yes |
| `pilot/cxr_pilot/` | library: cohort, semantics (B), geometry, CheXmask, imaging, model, transition, SEMTRA, evaluation | yes |
| `pilot/steps/` | the numbered pipeline steps | yes |
| `pilot/tests/` | synthetic controls (`pytest pilot/tests`) | yes |
| `pilot/results/pilot01/` | **aggregate** results only (JSON/CSV summaries, figures) — no per-image rows | yes |
| `cxr_artifacts:/workspace/artifacts/pilot01/` | per-image artifacts: cohort/B/Y tables, checkpoints, A matrices, predictions, traces | no (restricted, PadChest RUA) |
| `cxr_cache:/cache/pilot01/` | canvas cache and the CheXmask train subset | no |
| `pilot/NOTES.md` | design decisions, deviations from the protocol, known limitations | yes |
| `pilot/RESULTS.md` | results summary and implications for the definitive study | yes |
| `pilot/RUNLOG.md` | dated execution log (commands, durations, isolation checks, failures) | yes |

Every step writes a `MANIFEST.*.json` with the config hash, the SHA-256 of every pilot source file, the git state,
the environment and input/output hashes, so uncommitted runs remain traceable.
