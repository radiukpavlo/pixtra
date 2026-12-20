# SOP-06: Readiness-gated execution sequence (S00–S20)

**Scope.** The order of the v4 work, from environment verification to the manuscript bundle: for each stage, its purpose, where it runs, its inputs and outputs, its acceptance check, any human gate and its approximate compute. **Authority:** the stage graph of the [ADR-0004](../adr/0004-v4-semantic-ready-network-and-cloud-compute.md) Annex, decisions 18–21 (D36–D39, the production rulebook), and decision 16 (D34) as amended by decisions 27–28: readiness-gated stages toward a submission target of 30 November 2026 (§2.1). Decisions 31–32 place S05 on the workstation and pay Modal from credits only. Decision 35 (D53) originally capped Modal at $100 and moved S08 to Colab. The late-18-October PI decision returns S08 to Modal L40S and strikes the bridge; A7-BG drafts a $200 cap for PI confirmation. Decision 36 (D54) lets S05 start before Freeze 1 under a recipe lock, splits it into S05a and S05b, makes every workstation job outage-proof, lets X-ray jobs use the GPU at any hour with power, and replaces "Colab's generative AI features hidden" with a use rule.

**The goal the sequence serves.** For every in-scope head, the study must end with a legible **production rulebook**: an ordered list of at most 12 IF–THEN rules plus an explicit default rule, each rule with a certification tier (CERTIFIED, PROVISIONAL or UNCERTIFIED) assigned on the pooled validation split [ADR decision 18]. An empty rulebook is not an acceptable final deliverable for an in-scope head; `BLOCKED_DATA_ACCESS` and `NE` still apply only when the inputs do not exist. Each stage starts as soon as its predecessors' acceptance checks pass. The stored dates are the submission target (**30 November 2026**; scope takes precedence over it), the MIMIC access cut-off (**6 November 2026**) and the Special Issue deadline (**29 June 2027**, the outer bound).

This SOP supersedes the v3 execution plan, now `docs/history/EXPERIMENT_EXECUTION_PLAN_v3.md`. Its workstation operating rules carry over in [SOP-01](SOP-01_COMPUTE.md) §5.4.

**Commands** follow the CLI contract `python -m cxr_audit.cli <stage> [options]`; `python -m cxr_audit.cli stages` lists the graph. Options are provisional until each stage exists; `--help` governs. Labels: [MEASURED], [PROJECTED] and [TO VERIFY] as in SOP-01.

## 1. The graph at a glance

```text
S00 env-verify ─┬─ S01 cohort-build ── S02 canvas-cache ── S03 cloud-stage ─┐
                └─ S04 qualify ─┬───────────────────────────────────────────┤
                                ▼                                           ▼
                     S05 recipe lock (HG-8a)          Freeze 1: signed tag protocol-v4.0.0
                                ▼                              + OSF registration
                     S05a pretrain-chexpert                        │
                     (workstation: the two        ┌────────────────┴────────────────┐
                     seed-17 trunks; may          │                                 │
                     start before Freeze 1)       │                                 │
                                ├─────────────────┤                                 │
                                ▼                 ▼                                 ▼
                     S05b pretrain-chexpert  S06 lr-select (Modal)         S09 detector-train
                     (ConvNeXt-T seeds 23         ├─ S07 finetune-full (Modal)   (Modal)
                     and 42; beside S06–S08)      │  W2b waits for S05b             │
                                                  └─ S08 finetune-crossfit          │
                                                     (Modal L40S)                     │
                                                       ▼                            ▼
                    S10 checkpoint-pull + cross-hardware check
                                         ▼
                    Freeze 2: FROZEN_ENCODERS.json
                                         ▼
                    S11 extract-latents (workstation GPU, any hour with power, resumable units)
                       ┌─────────────────┴───────────────────────────┐
                       ▼                                             ▼
     S12 transition-fit → S13 semantic-gate → S14 rule-discovery   S15 etm
                                                      ▼              │
                                             FROZEN_RULES.json       │
                                                      ▼              │
                                   S16 rule-certify (opens           │
                                   validation_gate)                  │
                                                      ▼              ▼
                    Freeze 3: FROZEN.json (after S12–S16 all pass)
                       ┌─────────────────┴──────────────┐
                       ▼                                ▼
             S17 evaluate (test, RSNA)        S18 mimic (only with MIMIC access
                       │                      by 6 November 2026) 
                       └───────────────┬────────────────┘
                                       ▼
                              S19 results-freeze → S20 manuscript-bundle
```

**Parallel work.** S05 needs only S04 and its recipe lock (HG-8a), so S05a may run before Freeze 1, beside the A7 review (decision 36). S06 needs Freeze 1 and the two S05a trunks. S05b runs on the workstation beside S06–S08; only wave W2b (the four pretraining-sensitivity fine-tunes in S07) waits for it. S09 needs only Freeze 1, so it runs beside S05–S08. S15 needs only S11, so it runs beside S12–S14. CPU stages may run beside a workstation GPU job only under rule R2 (`-e CUDA_VISIBLE_DEVICES=`). Modal waves run while the workstation does CPU work. S07 and S08 both depend only on S06, so they run at the same time (decision 35).

## 2. Stages

### S00 `env-verify`

- **Purpose:** prove that the single locked environment (CPython 3.12, `torch 2.14.0+cu126`) runs on all three devices.
- **Where:** workstation container and Modal L40S, synthetic qualification only; no Colab study use.
- **Inputs → outputs:** `uv.lock`, `Dockerfile`, `configs/runtime.env` → `verify.json` per device, host facts, `uv pip freeze` hashes; the CLI test and disconnect-test results.
- **Accept when:** the existing-image environment verification and full container suite pass; Modal imports the locked torch and sees L40S, and its dependency hash matches the local one. No Colab CLI or disconnect test remains required.
- **Human gate:** none.
- **Compute:** minutes; under $1 on Modal [PROJECTED].

### S01 `cohort-build`

- **Purpose:** the PadChest-GR cohort, splits and reference tables B, with every sealed value replaced by a sentinel.
- **Where:** workstation, CPU.
- **Inputs → outputs:** PadChest-GR release and CheXmask (`cxr_data`), `registry/`, `configs/` → split manifest, outer-fold assignment, B tables, QC tables and hashes.
- **Accept when:** schema, row-alignment and leakage tests pass; counts match the release documentation; sealed outcome columns hold only sentinels; no sealed value appears in any log.
- **Human gate:** none.
- **Compute:** the pilot's train-split build took about 9 minutes [MEASURED, `pilot/RUNLOG.md`]; the full cohort takes somewhat longer.

### S02 `canvas-cache`

- **Purpose:** 512² letterboxed float32 canvases of every PadChest-GR partition; 384² CheXpert canvases (frontal AP/PA, train split) for pretraining, built with the same pipeline from the full-resolution CheXpert-v1.0 release (four batch zips, 471 GB, read in place from `__PIXTRA_DRIVE_ROOT_4EAC808749FA__\cxr-chexpert`, container path `/chexpert`, read-only and never unpacked; ADR-0004 decisions 31 and 33).
- **Where:** workstation (`/cache`), the CheXpert part included. CheXpert images and canvases never leave the workstation. Runs as resumable units: each canvas shard is written atomically and skipped once complete, so a power cut costs one shard (SOP-01 §5.6; decision 36).
- **Inputs → outputs:** the S01 manifest and release images → canvas shards, manifests and SHA-256 lists.
- **Accept when:** zero decode failures (or each failure listed); 20 cached images equal on-the-fly preprocessing; manifests hashed; the SHA-256 of each release file equals the value pinned in `configs/v4/pretraining.yaml` (`source.archive_sha256`) and the image and label counts equal `source.expected_counts`; free space for the CheXpert canvases (about 113 GB at 384² float32 for 191,212 frontal images; `F:` had 280 GB free on 2026-10-15) is checked before they are built.
- **Human gate:** **HG-1** (CheXpert agreement) before any CheXpert work.
- **Compute:** 3,185 canvases took about 4.5 minutes with 8 processes [MEASURED]; CheXpert is I/O-bound: large sequential reads ran at 37.5 MB/s through the `/chexpert` mount and about 154 MB/s on the host [MEASURED 2026-10-15], so one container pass over the 471 GB takes about 3.5 hours; S02 reads each zip once, in member order, never in label-table order [ESTIMATED; measured at this stage].

### S03 `cloud-stage`

- **Purpose:** upload the CPE-CXR-1 data: PadChest-GR `train` canvases, keys and labels; `validation_select` canvases and keys (no labels). No CheXpert data (decision 31).
- **Where:** workstation → Modal `cxr-canvases` only.
- **Inputs → outputs:** S01 and S02 outputs → remote shards, ledger rows in `cloud/modal_ledger.csv` (SOP-02 §4).
- **Accept when:** every remote shard is re-listed with the right size and its SHA-256 verified by a read-back; the Modal ledger is complete; the allowlist refused nothing unexpected; no `validation_select` label left the workstation.
- **Human gates:** **HG-7** (the CPE-CXR-1 amendment row), **HG-2** (Modal limit and members), **HG-9** (approval of the dry run).
- **Compute:** transfer-bound; storage accrues at $0.09 per GiB-month.

### S04 `qualify`

- **Purpose:** synthetic determinism, throughput, fine-tuning microbatch and cross-hardware checks on Modal L40S and workstation GTX 1080.
- **Outputs:** Modal and local qualification receipts, one fine-tuning microbatch per backbone for every fine-tune, measured per-fit cost and cross-hardware tolerance. No Colab test, compute-unit rate or bridge qualification.
- **Acceptance:** every check passes, including ConvNeXt determinism and L40S-to-GTX-1080 consistency. Preserve already completed S05 qualification and its recipe lock. New workstation GPU checks wait for both S05b completions/backups and the deferred idle volume export, then a fresh isolation check.
- **Human gates:** HG-10 standing workstation grant; applicable Modal operational/cost authorization. This draft grants neither.
- **Compute:** a short L40S qualification and under one GTX-1080 hour [PROJECTED; replace by measurements].

### Freeze 1 (human gate)

Signed annotated tag `protocol-v4.0.0` plus the embargoed OSF registration; marker `PROTOCOL_TAG.json`. Pre-freeze checklist and steps: [SOP-04](SOP-04_FREEZE_AND_PREREGISTRATION.md) §1. Requires S00–S04 to pass and HG-1, HG-2, HG-4, HG-5, HG-6 and HG-8 closed, and every interim label in the frozen documents resolved into its final form as approved by the PI (SOP-04 §1.1). If S05 has started, the registration discloses that it began before the registration under the locked hashes (SOP-04 §1.0). After it, `validation_select` may be used and S06–S09 may start. S05 does not wait for it (decision 36).

### S05 `pretrain-chexpert`

- **Purpose:** the four CheXpert pretraining runs: ResNet-50 seed 17; ConvNeXt-T seeds 17, 23 and 42. GAP + linear head on 14 labels, the CheXbert labels (`train_cheXbert.csv`), U-Ignore with blank labels as negatives, 384², strict FP32 [ADR decisions 31, 33 and 34]. Raw release: 191,010 frontal AP/PA train images and 202 frontal validation images; S05 uses the QC-eligible subsets, with one confirmed, hashed exclusion ledger for all four runs (PI clarification, 17 October 2026); label columns are read by name [MEASURED 2026-10-15].
- **Two parts [ADR decision 36]:** **S05a** (ResNet-50 seed 17 and ConvNeXt-T seed 17) runs first, because S06 and every main fine-tune need only these two trunks. **S05b** (ConvNeXt-T seeds 23 and 42, the pretraining-variance sensitivity) follows and may run beside S06–S08; only wave W2b waits for it.
- **Where:** workstation GTX 1080, at any hour the PC has power (HG-10 standing grant), isolation check first (SOP-01 §5.3 and §5.5). A checkpoint every 15 minutes of training and at every epoch end, on the host folder `/ckpt`; after a power cut the PI runs `scripts/host/resume.ps1` (SOP-01 §5.6).
- **Inputs → outputs:** local CheXpert canvases → four verified trunk files, fit records and hashes. Each completed fit is backed up to F: with SHA-256 verification. Only trunks may later go to Modal through a separately approved HG-9 package; no Drive transfer.
- **Accept when:** per part, both fits pass exit-0/completed, three epochs and 8,955 steps, strict FP32, final monitoring mean AUROC >=0.80, recipe/cache identity, checkpoint/trunk/fit/archive hashes and F: backup checks. Upload is a separate held S03 action and is not required to mark the local fit complete.
- **Human gates:** the S05 recipe lock (HG-8a; SOP-04 §1.0), which may precede Freeze 1: the S04 probe values entered in `configs/v4/pretraining.yaml`, the PI's approval of the recipe, and `protocol/S05_RECIPE_LOCK.json` with its amendment row; S05 refuses without the marker or when a hash in it no longer matches. HG-1; HG-10 (the standing GPU grant).
- **Compute:** **42.17 GTX-1080 hours plus loading, monitoring and checkpoint overhead** for the four runs: S05a 16.46, S05b 25.71 [PROJECTED from the synthetic S04 measurements, 17 October 2026; replaces the earlier 20–25-hour estimate]. Both backbones use microbatch 16, accumulation 4.

**Local commands (implemented 17 October 2026).** After the host GPU-isolation check passes, the S05-specific synthetic probe is `python -m cxr_audit.cli S04 --pretraining --gpu-isolation-checked --out dist/s04/s04_pretraining_gtx1080_20261017.json` inside the workstation container. Start from a clean commit, then copy completed evidence to `cloud/qualification/` and commit it. This qualifies S05 only; it does not complete the other S04 devices or fine-tuning checks. Once reviewed code/config are committed and S02 acceptance passes, `python -m cxr_audit.cli recipe-lock --report <report> --approval-text <verbatim approvals> --approval-date 2026-10-17` creates the marker; record its hash in the amendment row, commit, then run `recipe-lock --verify`.

After the lock, `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/host/resume.ps1` starts or resumes the next unfinished S05a fit. It starts one fit per invocation; rerun after a fit finishes. Use `-Part S05b` only after both S05a fits complete. Before a cut, run `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/host/safe_stop.ps1`; this targets only named CXR jobs. A nonzero container exit does not confirm a saved checkpoint. Resume verifies hashes and refuses a failed sanity floor. Exact training time lost after an abrupt cut is unknown; the record reports a lower bound from durable progress rather than inventing a number. These scripts perform no uploads.

### S06 `lr-select`

- **Purpose:** pick each cell's learning rate from {3e-5, 1e-4, 3e-4} by `validation_select` core-head AP, seed 17, full train split.
- **Where:** Modal, wave W1 (12 fits).
- **Inputs → outputs:** the S05a weights (hashed), the uploaded canvases and labels; `validation_select` labels uploaded now (post Freeze 1) → 12 fit records; the selected learning rate per cell in the stage record.
- **Accept when:** 12 records with verified checkpoints; the selection rule applied exactly as specified; the guard and ledger rows present.
- **Human gate:** none beyond Freeze 1 and the two seed-17 (S05a) hashes (decision 36); it does not wait for S05b.
- **Compute:** about 3.6 L40S-hours, about $8 before the rerun allowance [PROJECTED from ADR-0004's 0.3 L40S-h per fine-tune].

### S07 `finetune-full`

- **Purpose:** full-train fine-tunes after S06's frozen learning-rate choices: 16 remaining factorial fits, four W2b pretraining-sensitivity fits and one ImageNet v3-reference full fit. S06's four winning seed-17 fits are retained as the main seed-17 bundles. No hardware-bridge fits.
- **Where:** Modal L40S, strict FP32; same per-backbone microbatch, image and recipe as S08.
- **Acceptance:** complete hash-verified fit records, selected checkpoints, resume evidence and reconciled guard/ledger. W2b waits for both verified S05b trunks and is the only deferrable wave under SPEC §15 (D55).
- **Operation:** detached bounded functions, reconcile saved call IDs after client interruption; latest verified resume only during training, selected weights/fit record/metrics on completion. S10 verifies and backs up each wave to F: before deletion.
- **Compute:** replace per-fit projection with S04 timing. No Colab requirement or HG-11.

### S08 `finetune-crossfit`

- **Purpose:** 100 factorial cross-fitted fits plus five v3-reference folds, wave W3, with frozen patient folds and S06 learning rates. Outer held-out rows never enter that fold's fit or selection.
- **Where:** Modal L40S alongside S07; pinned, strict FP32, TF32 off, deterministic, same image/recipe and one microbatch per backbone.
- **Inputs → outputs:** verified S05a trunks and allowed inputs on `cxr-canvases` → 105 fit records and selected checkpoints on `cxr-runs`, ledgered in `cloud/modal_ledger.csv`.
- **Acceptance:** all 105 fits complete with valid frozen folds, output hashes and fit records. No bridge encoder and no cross-platform substrate/full-train limitation.
- **Operation:** `modal run --detach`, bounded function timeouts, call-ID reconciliation rather than duplicate submission, and SOP-01 §3.10 retention. Each subwave passes the cumulative cap and credit guard.
- **Human gate:** Freeze 1 and the applicable upload/operational authorization; HG-11 lapsed.
- **Compute:** about 32–54 L40S-hours, roughly half a day elapsed with up to 10 approved, available containers [PROJECTED; S04 training-step qualification replaces this range].

### S09 `detector-train`

- **Purpose:** the required Faster R-CNN detector, seed 17.
- **Where:** Modal (wave W4), with the sorted-accumulation RoIAlign backward.
- **Human gate:** Freeze 1.
- **Accept when:** a complete record and a verified checkpoint.
- **Compute:** 2.6–3.2 hours on the GTX 1080 [MEASURED rate 10.2 img/s, projected]; much less on the L40S [PROJECTED].

### S10 `checkpoint-pull`

- **Purpose:** download every checkpoint and fit record, verify the hashes, and run the cross-hardware check on `validation_select` (SOP-01 §6).
- **Where:** Modal → workstation; GTX 1080 at any hour with power for the check (SOP-01 §5.3).
- **Accept when:** every hash matches; the cross-hardware check passes within the tolerance frozen at Freeze 1; both the local archive copy and the independent F: backup are hash-verified.
- **Human gate:** HG-10.
- **Output:** **Freeze 2**, `FROZEN_ENCODERS.json`, written automatically (SOP-04 §2).
- **Then:** delete only each completed wave's cloud files after SHA-verified local and F: copies; delete both study volumes after Freeze 2 and record zero-volume listings in main/cxr. No Drive transfer.
- **Compute:** current Modal checkpoint egress about 5 GB, under $1 at the snapshot $0.04/GiB; the older 50 GB/$2 projection is superseded (A7-EC-20261018). Measure actual Modal bytes in S10 manifests; a short GPU slot [PROJECTED].


**Late-18-Oct retention (A7-BG-20261018):** after each wave, verify fit-record/checkpoint hashes and the F: backup, then delete wave files. After Freeze 2 remove `cxr-canvases` and `cxr-runs`, recording zero-volume listings in both environments. No Drive pull. S11 still starts only after Freeze 2.

### S11 `extract-latents`

- **Purpose:** A for every encoder and every row, on one device. Sealed outcomes stay sealed.
- **Where:** workstation GTX 1080, at any hour with power, isolation check first; in resumable units (one encoder × one partition), each written atomically and skipped once complete (SOP-01 §5.6; decision 36).
- **Inputs → outputs:** `FROZEN_ENCODERS.json`, the canvases (PadChest-GR) and streamed RSNA images → A matrices with row manifests; core-head logits, including each cross-fit encoder's `validation_select` logits for its own decision threshold (S12).
- **Accept when:** checkpoint hashes match the marker; row alignment holds; a re-extracted sample is bitwise equal; no outcome of `validation_gate`, `test` or RSNA was read.
- **Human gate:** HG-10.
- **Compute:** about 10–20 GTX-1080 hours for S11 extraction, within the 15–25-hour total non-S05 workstation budget (also ETM, attribution, cross-hardware checks and controls; A7-EC-20261018); ResNet-50 extraction runs at 78.6 img/s [MEASURED], ConvNeXt-T at the S04 rate.

### S12 `transition-fit`

- **Purpose:** per cell and seed, the full-train transition T, and the cross-fitted T_k that give **one out-of-fold B̂ for every train study** [ADR decision 19]. For fold k, encoder E_k never saw fold k; T_k is fitted on E_k's latents of its own training rows and applied to fold k. Each E_k's out-of-fold core-head decision uses E_k's own max-F1 threshold on `validation_select`.
- **Where:** workstation CPU (Float64; one SVD per fold reused).
- **Inputs → outputs:** train-row A of the full-train and cross-fit encoders → T, T_k, the out-of-fold B̂ and decisions (the rule substrate), and the B-space ensemble average for the sensitivity analysis.
- **Accept when:** every train study has exactly one out-of-fold B̂; the estimator-to-partition registry test confirms that no T_k saw its own fold and that nothing was fitted on a validation or test row.
- **Compute:** a nested fit took 103 s for a 2048-d latent [MEASURED, stress test]; the 512-d grid latents are smaller; a few CPU hours in total [PROJECTED].
- **Comparator runtime (RQ2):** the §9.4(d) comparator receipt (`cxr_audit.nonlinear_comparator/7`) carries its unit's runtime accounting, prepared before the receipt is published and bound by SHA-256 to the unit's fit records, started markers, timing sidecars and attempt-start witnesses. Every attempt writes its start witness (`nonlinear_fits/attempt_starts/<attempt>.json`) before its first timed ridge fit or network set-up, so an attempt lost during that work leaves evidence. A unit with any reused or restarted fit, an earlier attempt's start witness, or evidence that cannot show it ran in one uninterrupted attempt has RQ2 runtime `NE`: its ordinary `runtime_seconds` are null and the final call's seconds survive only as `diagnostic_final_call_seconds`. A unit is `MEASURED` only when the accounting binds every fit the receipt's own folds, selection and full-train block establish as performed; a missing performed fit refuses the accounting, and an inner fold whose performance the receipt cannot establish makes the unit `NE`. Do not refit, replay or estimate to replace that `NE`; error, parameter-count and H4 results stay. Read RQ2 runtime only through `cxr_audit.stageio.nonlinear.rq2_runtime`, never from the receipt's fields: it returns the status, the value (null when `NE`) and the reason, and refuses a missing or unreadable receipt, a `/5` or `/6` receipt, or a missing, changed, incomplete or unbound accounting. The fit-record folder is read only through bounded, held-descriptor ingress (Linux only; see "Off Linux" below), reached from the run root without following a link: an inadmissible name, a link (also in `crossfit/<cell>/seed<s>`), FIFO or other special file, an oversized file, a JSON document nested deeper than 64 levels (`MAX_EVIDENCE_DEPTH`), or too many entries or bytes refuses the runtime before any such body is used, and the refused file is kept. These are engineering limits, not physical durability or race-freedom guarantees. The freeze closure refuses a `/7` receipt whose accounting does not re-derive from its bound evidence or cannot be checked on the host that runs it (fail closed); the only exception is the withheld form below, which binds no evidence. Operating rule: once the comparator receipt is published, keep `crossfit/<cell>/seed<s>/nonlinear_fits/` intact until the freeze; retiring a failure record or partial, moving the folder or adding any file to it (a host-written `desktop.ini` included) makes `check_report` and the freeze refuse the unit, unless its receipt carries the withheld form (see "Withheld form" below). Recovery is limited. Restoring the verified original bytes may repair a missing-evidence refusal. Deliberately retiring the comparator receipt (recorded outside the stage) and rerunning it reuses every fit only if every required completed record, its identity and its runtime evidence remain valid; a missing or corrupt record may instead be refused or refitted, and the new receipt is `NE` either way. No general retire, rerun or refit operation is provided, and no timing replay may replace an `NE` value. Retiring failure records or partials is admissible only before publication.
  - **Withheld runtime and operator action:** before publication, an entry in `nonlinear_fits/` that the ingress
    refuses or cannot read (for example a host-written `desktop.ini` or `Thumbs.db`, a link, an oversized or too
    deeply nested file, an unreadable folder, a `MemoryError`) withholds only the runtime: the stage publishes every
    non-runtime value with RQ2 runtime `NE` (`RUNTIME_EVIDENCE_WITHHELD`, the reason kept in the accounting's
    diagnostic; with several such entries it names the first in sorted order) and keeps the entry. So does evidence
    that does not cover every performed fit, but only after the attempt's ledger, unit identity and start witness
    are established; a failure of those still refuses publication (`FitEvidenceRefused`).
    A published unit is final, so that runtime stays `NE`; do not delete the entry and rerun for a number. Do not
    open, preview or index `nonlinear_fits/` from the host while a unit runs. A stray top-level file found before any
    fit still refuses the attempt (`FitRecordRefused`, before its start witness): record its removal outside the stage
    and rerun; the rerun is `NE` if it reuses any fit.
  - **Off Linux:** the ingress needs held, no-follow descriptor reads (`O_NOFOLLOW`, `O_NONBLOCK`, `O_DIRECTORY`,
    `dir_fd`, `scandir` of a descriptor), which Windows lacks. There the stage still publishes every unit, each with
    the withheld runtime above, and `check_report`, the freeze closure and `rq2_runtime` accept that exact form (`NE`)
    on any host. Any other `/7` receipt carries an accounting that must be re-read and re-derived: off Linux, with an
    unreadable folder or run root, or under a `MemoryError`, `check_report` and the freeze closure refuse it (fail
    closed) and `rq2_runtime` raises `RuntimeAdmissionRefused`. Run `check_report`, the freeze and `rq2_runtime` for
    such receipts in the Linux container. The comparator suite's runtime-accounting controls run only there.
  - **Withheld form (disclosed, put to the integrator):** a receipt whose accounting is exactly the withheld form
    binds nothing in `nonlinear_fits/`, and no reader checks that folder for it, before or after the freeze. The form
    proves nothing about why the runtime was withheld: rewriting only a receipt's accounting into it (for example to
    hide a refused or tampered accounting) is accepted as `NE`. This can only downgrade a runtime, never produce a
    number; every non-runtime value is still checked.
  - **Real-use prerequisite (unqualified):** the held reads compare each file's device and inode numbers (`st_dev`,
    `st_ino`) between its listing and its read. They are stable on the container's own file systems; that they are
    stable on a Docker Desktop host bind mount (NTFS through the Linux VM) is not established and must be qualified
    before real use. An unstable number fails closed: the producer withholds the runtime, and `check_report` and the
    freeze refuse a receipt whose bound evidence then cannot be re-read.
  - **Start witnesses:** any earlier attempt's start witness, also one left by an attempt refused before its first
    timer (a validation error inside the comparator, a reuse, identity or input refusal), makes every later attempt of
    that unit `NE` (`EARLIER_ATTEMPT_STARTED`), whatever that attempt's unit identity. A witness-named file that does
    not verify as an earlier attempt's witness is kept as other evidence (`EARLIER_ATTEMPT_EVIDENCE`, `NE`).

### S13 `semantic-gate`

- **Purpose:** the reconstruction gate on the cross-fitted **out-of-fold train rows** [ADR decision 19, which amends the v3 R1 gate on `validation_select`]. It decides which semantic features may become rule predicates.
- **Where:** workstation CPU.
- **Accept when:** the gate outcome of every feature, per cell and seed, is recorded with its bootstrap bounds.
- **Compute:** minutes to an hour [PROJECTED].

### S14 `rule-discovery`

- **Purpose:** build the ordered production rulebooks [ADR decisions 18–21].
  - **Scope:** the core head in all four cells (seed 17), and each auxiliary head in `cnxt_grid` (seed 17). Companions for the primary cell's core head: the v3 label rulebook and the measured-B oracle rulebook, in the same ordered-list form. Seeds 23, 42, 101 and 202 rebuild the rulebooks for stability only.
  - **Substrate:** the out-of-fold B̂ and decisions of S12, restricted to the features that passed S13. No antecedent may define or restate its consequent.
  - **Cut-points:** WEDD on the out-of-fold rows, then **snapped before certification** to 2 significant figures in natural units or to the registered named level, so the printed rule is the tested rule.
  - **Candidates:** variable-precision rough-set discovery (β = 0.10) on the ladder L1 (confidence ≥ 0.90, support ≥ 30), L2 (≥ 0.80, ≥ 30), L3 (≥ 0.70, ≥ 20), separately for each consequent class.
  - **List learner:** deterministic sequential covering with the prespecified tie-breaks; at most 12 rules plus the default, at most 3 conditions per rule, positive-form predicates with registered display names; the class-coverage guarantee; the default rule is the majority consequent of the uncovered rows (ties to the negative class).
  - **Cross-validated certification:** the learner on 4 folds' rows, evaluated on the 5th; rule-set Jaccard across folds and seeds. Baselines on the same predicates: CART with ≤ 12 leaves, 1R and the majority class.
- **Where:** workstation CPU.
- **Outputs:** per head, the ordered rulebook in `rulebook.json` (canonical), `rulebook.md`, a LaTeX table and a one-page rulebook card, without tiers yet; then the marker **`FROZEN_RULES.json`** (encoders, transitions, cut-points, ordered rulebooks, tier criteria; SOP-04 §3).
- **Accept when:** every in-scope head has an ordered rulebook ending in a default rule; the caps hold; no antecedent restates its consequent; a rerun gives byte-identical rulebook files; `FROZEN_RULES.json` is written. If no candidate qualifies at any level, the rulebook is the default rule alone, as required by SPEC §11; report its honest certification tier. It cannot satisfy adequacy criterion 1 (SPEC §3.3), requiring at least one CERTIFIED rule for each consequent class. Report the other adequacy measures independently, with NE where undefined (A7-EC-20261018).
- **Compute:** a few CPU hours including the cross-validation and the stability seeds [PROJECTED].

### S15 `etm`

- **Purpose:** the required ETM branch for seed 17 of each cell: translation, small rotation, generator residuals, finite-action defect and the flip-consistency diagnostic.
- **Where:** workstation GTX 1080 for the perturbation passes (any hour with power, in resumable units; SOP-01 §5.6), CPU for the solver.
- **Accept when:** operators and diagnostics are written for all four cells.
- **Human gate:** HG-10.
- **Compute:** part of the workstation GPU budget; the solver is sub-second [PROJECTED].

### S16 `rule-certify`

- **Purpose:** assign each frozen rule its certification tier on the **pooled validation split** (`validation_select` ∪ `validation_gate`, 455 studies), with the full-train seed-17 bundle and its decisions `d_model`. `validation_gate` opens only now, after `FROZEN_RULES.json` exists.
  - **CERTIFIED:** ≥ 30 matched cases and Wilson 95 % lower bound of precision ≥ 0.75.
  - **PROVISIONAL:** not CERTIFIED, ≥ 10 matched cases and point precision ≥ 0.75.
  - **UNCERTIFIED:** everything else, including the default rule unless it meets a criterion above.
- **Where:** workstation CPU.
- **Never:** change, reorder, re-snap or drop a rule, or tune a tier criterion. The criteria come from `configs/v4/rules.yaml`, frozen at Freeze 1.
- **Outputs:** the final per-head files with tiers, ladder levels, support, confidence and Wilson CIs on the discovery, cross-validated and validation rows, coverage, fidelity and one ID-free example trace per rule.
- **Accept when:** every hash inside `FROZEN_RULES.json` still matches; every rule has a tier; a rerun gives byte-identical files.
- **Before the freeze:** `python -m cxr_audit.cli S16 --crosswalk-snapshot --run-id <id>` writes the MIMIC crosswalk snapshot `mimic/MIMIC_CROSSWALK.json` once from the approved `configs/v4/mimic_crosswalk.yaml` (kit K46, Q-XW-14). The step is held today: a real S16 stops at the S16 sensitivity hold, and the approval table `stageio.mimic.APPROVED_CROSSWALK_CONFIGS` is empty. `--freeze` refuses a run root without the snapshot (`PENDING_MIMIC_CROSSWALK`; a missing crosswalk is never `BLOCKED_DATA_ACCESS`) once the crosswalk is activated, whatever any record says, and once the approval table holds an entry while MIMIC is in the bundle's expected scope, also when the current configuration is not the approved one. Omission is allowed only before any approval entry (with the crosswalk not activated), or, under an approval entry, when the bundle's own `results/MIMIC_ACCESS_STATUS.json` records `BLOCKED_DATA_ACCESS` under the decision `A7-SCI-20261020-1521` **and** an independently reviewed deferral record and producer/evidence contract admit that record for this bundle (`mimic_crosswalk.deferral_admitted`). The record alone never authorizes omission (review R6 of `dd444bb`): its four fields name no bundle, and its bytes prove no SPEC §4.6/D46 decision. No such contract is accepted yet, so nothing is admitted: once an approval entry exists, a deferring bundle without the snapshot holds at `PENDING_MIMIC_DEFERRAL_ADMISSION`. **Warning:** once admitted, the record defers MIMIC for this bundle: `FROZEN.json` then binds the record, and the frozen bundle can no longer take MIMIC in.
- **Output:** **Freeze 3**, `FROZEN.json`, written automatically once S12–S16 have passed (SOP-04 §4).

### S17 `evaluate`

- **Purpose:** unblind `test` and RSNA; test H1, then H2 only if H1 holds; **rulebook adequacy and route metrics**; secondary estimands under Benjamini–Hochberg within their families; the decision-span audit; exact grid attribution against Grad-CAM for all four cells; the randomization and permutation controls; detector inference.
  - **Routes:** a case's route is the tier of the first rule it fires (`certified`, `provisional`, `uncertified` or `default`); coverage, fidelity and balanced fidelity are reported per tier and overall; the v3 reason codes are kept for accounting, and the default route counts as "no certified rule evidence".
  - **Adequacy criteria** (reported as met or not met; not hypothesis tests): at least one CERTIFIED rule per consequent class; test balanced fidelity to `d_model` with a 95 % lower bound ≥ 0.70; certified coverage with its CI; and the named sensitivity criterion 1-minority, in which a positive rule labelled CERTIFIED-minority (SPEC E34: m ≥ 15, Wilson lower bound ≥ 0.60) counts for the positive class (D55). Baselines: CART (≤ 12 leaves), 1R and the majority class.
- **Where:** workstation (CPU; GTX 1080 for attribution, the random-init encoder's A and detector inference, at any hour with power, in resumable units; SOP-01 §5.6).
- **Accept when:** every estimand has a value with its interval, or `NE` with a reason; every output is traceable to `FROZEN.json`.
- **Human gate:** HG-10.
- **Compute:** fixed-model bootstraps were at most about 6 CPU hours per pass in v3 terms [PROJECTED]; GPU work within the workstation budget.

### S18 `mimic`

- **Purpose:** the frozen bundles of all 20 full-train encoders on the MIMIC sample, as a dated, unpooled extension.
- **Where:** workstation only.
- **Gate:** Freeze 3, plus MIMIC access by **6 November 2026** (HG-12; ADR-0004 decision 28), and S18 must finish before S19; otherwise MIMIC is recorded as `BLOCKED_DATA_ACCESS` and moves to a follow-up paper. Full procedure: [SOP-03](SOP-03_MIMIC_ACTIVATION.md).
- **Status 18 October 2026 (D55; SPEC §4.6):** MIMIC has moved to the follow-up paper now (`BLOCKED_DATA_ACCESS`; the PI's PhysioNet application is under review). S18 code is not written, and S18 does not run, unless the PI returns MIMIC to this paper by a dated amendment after access by 6 November 2026 with S18 able to finish before S19.

### S19 `results-freeze`

- **Purpose:** the results freeze record: every number the paper may use, with its source artifact and hash.
- **Where:** workstation.
- **Gate:** S17 done, and S18 done or MIMIC recorded as `BLOCKED_DATA_ACCESS` (the default since D55). The record states whether W2b was completed or deferred under the SPEC §15 deferral rule (check on 20 November 2026).
- **Accept when:** the record is complete, hashed and backed up; the PI approves it (HG-13).

### S20 `manuscript-bundle`

- **Purpose:** tables, figures, the CLAIM and STARD-AI crosswalks and the MDPI submission bundle, built immediately after S19.
- **Where:** workstation. Full procedure: [SOP-07](SOP-07_MANUSCRIPT_BUNDLE.md).

### 2.1 Target windows for the 30 November 2026 submission (ADR-0004 decisions 27 and 36)

The windows are targets, not gates: a stage still starts only when its predecessors' checks pass, and the full scope takes precedence over the dates. If a window slips, the later windows move with it; the outer bound is the Special Issue deadline (29 June 2027). The targets of decision 27 stand; the days gained by starting S05a before Freeze 1 become outage buffers (decision 36), not an earlier date.

| Target window | Stages | Needs from the PI |
|---|---|---|
| 18-21 Oct | S05b continues under the lock; S01/S02/S03 code, source receipts and reviews proceed on CPU | Existing S05 authorization; no new study stage launched by the S05 heartbeat |
| 19-24 Oct, conditional | Complete source/stage acceptance and S04; final A7 and HG-9 in one sitting; PadChest inputs first and S05a trunks last; signed tag and OSF | HG-2, HG-5, HG-6, HG-7, HG-8, HG-9; HG-10 standing grant |
| 24-26 Oct, conditional on Freeze 1 | S06 alongside S09; then S07 alongside S08 on Modal L40S; W2b after S05b and S06 selection | HG-16 for every guarded wave |
| 26-28 Oct | S10 pull/hash verification/F: backup per wave; final cross-hardware checks, Freeze 2 and deletion of both Modal volumes | HG-10 |
| 28 Oct-4 Nov | S11 after Freeze 2, S12-S14 and FROZEN_RULES | HG-10 |
| 5-13 Nov | Required ETM, certification, Freeze 3, final evaluation and S19 | HG-10, HG-13 |
| 6 Nov | MIMIC access cut-off; MIMIC remains BLOCKED_DATA_ACCESS unless returned by dated amendment and S18 can finish before S19 (D55) | HG-12 |
| 14-19 Nov | Contingency for power cuts, code and acceptance failures; no reduction of scope | Gates as applicable |
| 20 Nov | W2b deferral check: if S19 for H1, H2 and the other key secondary estimands is incomplete, only W2b moves to the first revision (D55) | — |
| by 30 Nov | S20 manuscript/submission bundle and submission | PI submits |

**Critical path (late PI decision, 18 October; A7 draft).** S05a is already verified. S05b seed 23 has passed completion and F: backup. At 11:57 Kyiv on 19 October, seed 42 had reached 1,150/8,955 steps at about 4.88 training seconds/step; its conditional fit finish is around 23:00 Kyiv, with acceptance/backup possibly reaching midnight if power is uninterrupted; source binding, implementation reviews and stage I/O now dominate the uncertainty ahead of Freeze 1. S08 runs on Modal L40S: about 32-54 L40S-hours, about half a day elapsed with up to 10 approved, available containers, superseded by the S04 training-step qualification. There is no Colab week or fine-tuning hardware bridge. S09 may overlap S06; S07 and S08 may overlap after S06 selection, within account concurrency and the wave guard. Per-wave S10 pulls do not authorize S11 before Freeze 2. The required L40S-to-GTX check remains. Full experiments through S19 are provisionally targeted for 5-13 November, with 14-19 November contingency; see EXPERIMENT_ETA_2026-10-18.md. MIMIC is BLOCKED_DATA_ACCESS for the follow-up paper. All dates are conditional, not approvals; full scope takes precedence.

## 3. Human-gate checklist

Every gate was open at the start of v4; HG-4 and HG-11 lapsed with ADR-0004 decision 31 and returned with decision 35. Decision 36 added HG-8a, closes HG-4 under the use rule, and makes HG-10 a standing grant. The current status is kept in `docs/knowledge_base/00_SESSION_START.md`.

| ID | Gate | Needed before | How |
|---|---|---|---|
| HG-1 | CheXpert registration (Stanford AIMI), the agreement saved to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\licenses_and_access\chexpert\`, and the full CheXpert-v1.0 release downloaded to the workstation. The agreement was read on 2026-10-14 (decision 31): images stay local; the trunk weights may go to Modal after HG-9 and are never published; Drive is prohibited by the late-18-October decision. The email to __PIXTRA_CONTACT_C38CB8335607__ asking for written confirmation is for the record and does not block | S02 (CheXpert part) | PI registers, downloads and archives |
| HG-2 | Modal: credits and limits read (2026-10-14: $120.00 credits, usage limit $120, spend limit $0; decision 32), spend limit kept at $0, single member confirmed | S03 | SOP-01 §7, steps 1–4 |
| HG-3 | Lapsed: no Colab study qualification or compute-unit balance is required | — | — |
| HG-4 | Historical Google use-rule approval; lapsed for study execution. No Colab/Drive study data or jobs; no required Drive folder | — | SOP-02 |
| HG-5 | OSF account | Freeze 1 | sign up at https://osf.io |
| HG-6 | Signing key that `git tag -v` verifies | Freeze 1 | SOP-04 §1.2 |
| HG-7 | Final consolidated CPE-CXR-1 amendment: permitted Modal destinations only, exclusions, retention and deletion | S03 | approve once in A7 |
| HG-8 | Final SPEC/ADR text and every A7 row, including S08 on Modal and the struck bridge; resolve interim decisions only after approval | Freeze 1 | final A7 approval |
| HG-8a | PI approval of the S05 recipe: ADR-0004 decisions 5, 25, 31, 33, 34 and 36, SPEC §8.1.3 and `configs/v4/pretraining.yaml` with the S04 probe values; the agent then writes `protocol/S05_RECIPE_LOCK.json` and its amendment row (decision 36) | S05 (may precede Freeze 1) | SOP-04 §1.0 |
| HG-9 | Approval of the first upload's dry-run output | S03 | SOP-02 §4.2, step 5 |
| HG-10 | Standing GPU grant (decision 36): until the X-ray workstation GPU work is done, X-ray jobs may use the GTX 1080 at any hour the PC has power, unless the PI says the MRI project needs it; the PI can withdraw the grant. The isolation check still runs before every job and refuses while any other container runs. (Before decision 36: night or weekend slots granted per job) | S04, S05, S10, S11, S15, S17, S18 | SOP-01 §5.3 |
| HG-11 | Lapsed: no Colab study use; S08 on Modal L40S | — | — |
| HG-12 | PhysioNet credential and the four DUAs (MIMIC-IV only if age is linked), by 6 November 2026; since D55 (18 October 2026) MIMIC is in the follow-up paper, and this gate only lets the PI return it by a dated amendment | S18 | SOP-03 §2 |
| HG-13 | Results-freeze approval | S20 | review the S19 record |
| HG-14 | Code licence (DEC-8) | S20 | done 2026-10-14: MIT |
| HG-15 | Signing every later `protocol-v4.0.x` tag | each post-freeze amendment | SOP-04 §5 |
| HG-16 | Credits remaining read before each Modal wave and entered in the ledger; cost reconciliation after it (ledger against the usage page) [decision 32] | each wave; the next wave | SOP-01 §3.8 |
