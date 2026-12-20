# Pilot 01 — design notes, deviations from the protocol, and known limitations

Status: preliminary, development-stage batch. Nothing here is a frozen-protocol result. The protocol
(`SPECIFICATION.md` 3.0.0) is not yet frozen by the `protocol-v3.0.0` tag; this pilot changes no protocol value.

## 1. Decisions taken by the PI (2026-09-28)

1. **Data scope:** official PadChest-GR `train` split only (3,185 studies, 3,123 patients). Validation (455),
   test (915), RSNA and MIMIC stay sealed. Code firewall: `cxr_pilot.cohort.load_release` reads the whole master
   table, the whole grounded-report JSON and the whole projection table, then drops every non-train row before any
   use (no sealed finding, box, label or pixel enters a computation), and `assert_train_only` guards every table.
   load_release ran this way in pilot 01 on 28-30 Sep 2026 in s01, s07, s07b, s10 and s11; only per-split study
   counts of the sealed splits were kept. Likewise s01's CheXmask join (`cxr_pilot.chexmask.extract_subset`) streamed
   the whole public CheXmask CSV in chunks, validation and test images' masks included, and kept the records of
   train image IDs only. (Disclosed in the OSF foreknowledge text under PI FINALs 20261118-1139 and -1322.)
   The preliminary 2x2 run (2026-11-18) does not give load_release the original files: C0 builds a train-only
   extract (`cxr_pilot.release_trainonly`, called by `cxr_pilot.prelim_rebuild`; split and ID columns first, then
   train rows only; sealed grounded-report records are never decoded; CheXmask by its ImageID column first).
2. **Authors of the conference paper:** Pavlo Radiuk, Oleksander Barmak, Iurii Krak.
3. **GPU isolation:** the PI closes GPU-using applications and minimises windows before the GPU chain; the chain
   starts only after `scripts/host/gpu_isolation_check.ps1` exits 0.

## 2. How the pilot maps onto the protocol partitions

| Protocol partition (§12.2) | Pilot analogue inside fold *f* | Consequence |
|---|---|---|
| `train` | `fit` (≈ 64 % of train patients) | classifier, transition, WEDD, discovery |
| `validation_select` | `select` (≈ 8 %) | early stopping, temperature, `t_model`, Boolean thresholds |
| `validation_gate` | `gate` (≈ 8 %) | one-time rule gate |
| `test` | `heldout` (20 %, every study exactly once over the 5 folds) | all reported estimates |
| `external_rsna`, `external_mimic` | none | no external claim |

Because each fold trains its own classifier, the pilot estimates the performance of the **whole procedure**
(classifier + transition + symbolic audit), not of one frozen bundle. The transition's inner folds are
out-of-fold conditional on that fold's encoder, exactly as in §9.3.

## 3. Deviations from SPECIFICATION.md 3.0.0 (all pilot-only)

| # | Protocol | Pilot | Reason |
|---|---|---|---|
| D-1 | Classifier: max 40 epochs, patience 8 | max 30 epochs, patience 6 | GPU budget for five fold models |
| D-2 | One frozen classifier (seed 17) | five fold classifiers (seed 17 each) | cross-fitting inside `train` |
| D-3 | Nested ridge: 5 outer × 4 inner folds inside `train` | 4 inner folds inside each fold's `fit` part | the pilot's outer folds are the cross-fitting folds |
| D-4 | Reconstruction gate: improvement in ≥ 4 of 5 outer folds | improvement in ≥ 3 of 4 inner folds | D-3 |
| D-5 | Per-object stability: ≥ 4 of 5 outer-fold mappers agree | ≥ 3 of 4 inner-fold mappers agree | D-3 |
| D-6 | E2L negatives from the frozen whitelist written at M2 | pilot whitelist `pilot01-negwl-v0` (33 exact TRAIN sentences, in the config) | the frozen whitelist does not exist yet |
| D-7 | Detector (Faster R-CNN) required | not run | GPU budget; Grad-CAM is the localisation comparator |
| D-8 | Seeds 23 and 42, DenseNet-121, ETM, 200-replicate downstream refits | not run | first batch |
| D-9 | Per-cell provenance parquet | per-feature state and tier counts only | pilot scope |
| D-10 | MLP: 5 seeds with inner-fold early stopping | hyper-parameters and epoch count chosen on inner folds with seed 0; final 5-seed ensemble with the chosen epoch count | CPU budget |
| D-11 | Primary estimand (§3.3): relative MAE reduction aggregated over the primary targets that pass the development gates, per estimable family | `s05_transition.py` (written before the run) aggregates over all six primary targets and all three families, without the gate restriction | recorded 2026-09-30 after the manuscript review; the pre-run all-six analysis is reported as the headline, the protocol-aligned version (targets eligible in every fold: union area and middle band) as a post hoc sensitivity (`review_checks.json`) |
| D-12 | Registry = live `registry/semantic_registry.yaml` | executed registry = `pilot/configs/registry_pilot01.yaml` (the registry at commit dc875bb, SHA-256 13d8860c…, identical to the hash in `cohort/MANIFEST.s01.json`); the live registry was amended afterwards (R2 side tokens) | reproducibility of the reported laterality population (120 observed studies); `pilot01.yaml` now points to the snapshot |

## 4. Observations recorded during construction (train split only)

- 224 core-positive studies (alveolar pattern 96, consolidation 32, infiltrates 106); 216 have official boxes for
  every core finding (8 `NOT_LOCALIZABLE`).
- Core laterality from exact location tokens (`left`, `right`, `bilateral`) is observed in only 120 of 224
  core-positive studies; lobe tokens such as "left lower lobe" do not count as side information under the
  registry's exact-token rule. Mask-assigned side (tier E3M) is available for more boxed positives.
- CheXmask: 3,023 of 3,185 train images have a record, 3,022 pass Dice-RCA ≥ 0.70, 7 fail the orientation
  contract (heart not on the side of the mask labelled left) and are side-blocked.
- 17 classifier heads: the core union plus 16 auxiliary label groups with ≥ 100 positive train studies
  (the release's `Other Entities` group is one of them).

## 5. Transparency notes

- During reconnaissance on 2026-09-28, before the pilot code existed, a release-level count of master-table
  `label_group` rows over **all** splits was printed once (the kind of aggregate reported in the dataset paper).
  No per-study label, box, image or model output of a sealed split was inspected, and nothing was fitted on it.
  (Disclosed in the OSF foreknowledge text under PI FINAL 20261118-1322.)
- Runs are uncommitted at execution time; every manifest stores the SHA-256 of all pilot source files.

## 6. Post hoc analyses (added after the primary result was seen, 2026-09-29)

- `s07b_gradcam_diagnostics.py`: the pointing rate of Grad-CAM (3.8 %) was below that of a random point, so the saliency
  mass was characterised numerically (no patient image was displayed or sent anywhere).
- `s04_predictive.py` confounder audit: support devices among core-negative studies (normal-study contrast and the
  stricter abnormal-only contrast).
- `s05b_optimism.py`: inner out-of-fold estimates on encoder-training (`fit`) rows versus held-out patients.

## 7. Post hoc analyses requested by the manuscript review (2026-09-30)

- `s06_semtra.py --gate-replay` (run `pilot01_gate_replay`, criteria frozen in `pilot01.yaml: gate_replay` before it ran): the amended reconstruction gate on each fold's `select` rows; outputs in `results/pilot01/gate_replay/` and `fold*/semtra_gate_replay/`. The original `pilot01` results are unchanged.
- `s10_review_controls.py`: median/zero and same-PCA least-squares geometry baselines, extent on boxed positives only, Block-A AUROC by negative tier, Grad-CAM centre/uniform/mean-point controls and code audit, rule accounting with image- and patient-weighted intervals (`review_controls.json`).
- `s11_case_traces.py` (config `visual_cases`, frozen before selection): six ID-free per-case traces without pixels (`visual_cases.json`; private mapping in the artifacts volume). PI decision of 2026-09-30, SPECIFICATION.md §14.5.
  Since the third revision (2026-09-30) the export also holds each case's CheXmask lung and heart masks downsampled to a 64-cell grid (CC BY 4.0, Dice-RCA ≥ 0.70), used only as outlines for anatomical context in Figure 4.
- Conditioning of the cross-fitted evaluation: the list of auxiliary heads (label counts) and the negative-sentence whitelist were fixed on the whole train split before the outer folds were drawn; bootstrap intervals resample saved predictions and are conditional on the five fitted bundles, the fold split and the seed.

These are reported as post hoc in the paper and in `RESULTS.md`; they change no protocol value.
