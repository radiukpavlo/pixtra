# SOP-01: Compute operating procedure (Modal, Colab, workstation)

**Scope.** Where every stage of the v4 pipeline runs, how each compute tier is configured and paid for, and how results come home. **Authority:** `SPECIFICATION.md` 4.0.0 and [ADR-0004](../adr/0004-v4-semantic-ready-network-and-cloud-compute.md) (decisions 10–12, 31–32, 35–36 and the Annex). This procedure changes no protocol value. Protocol values live in `configs/v4/` (`cloud.yaml`, `finetune.yaml`, `pretraining.yaml`) and change only through `protocol/amendments.md`. Where this text and those files disagree, the files win. Data rules are in [SOP-02](SOP-02_DATA_GOVERNANCE.md); the stage order is in [SOP-06](SOP-06_EXECUTION_SEQUENCE.md).

**Labels.** **[ADR]** binding decision of ADR-0004. **[OBSERVED 2026-10-14]** read from the accounts or the PC on that date. **[MEASURED]** from the pilot run log (`pilot/RUNLOG.md`) or the September stress test (`docs/EXECUTION_ENVIRONMENT_SPEC.md` §4). **[PROJECTED]** a planning estimate, replaced by the S04 qualification. **[PROPOSED]** an engineering default, fixed in `configs/v4/cloud.yaml` before Freeze 1. **[TO VERIFY]** unknown; listed in the human-gate checklist of SOP-06.

**Late-18-October PI allocation, draft for the single A7 approval (A7-BG-20261018).** All study cloud work uses Modal L40S, including S08; the hardware bridge is removed. Colab and Drive hold no study data and run no study work; HG-11 lapses and HG-9 covers Modal only. The proposed $200 cumulative cap awaits explicit PI confirmation at HG-8. No upload, gate approval or billing-limit change is implied. Earlier platform statements below are superseded where they conflict; stream 3 is supplying the matching hardware amendment.

---

## 1. The three tiers

| Tier | Hardware | Runs | May hold | Numerics |
|---|---|---|---|---|
| **Modal** (`radiukp`, `cxr`) | NVIDIA L40S, pinned | S04 qualification; S06, S07, S08 and S09 | CPE-CXR-1 permitted training-side derivatives and verified trunks/fit outputs | Strict IEEE FP32, TF32 disabled, deterministic |
| **Colab/Drive** | — | No study work; HG-11 lapsed | No study data | — |
| **Workstation** (GTX 1080 in the Docker Desktop container) | GTX 1080 8 GB; Ryzen 7 2700 | Every row the encoder never saw; **all** A extraction (train rows included); every CPU stage; S05 CheXpert pretraining; ETM; attribution; MIMIC; the cross-hardware check | Everything, including the sealed partitions, RSNA, MIMIC and CheXpert | IEEE FP32 (Pascal has no TF32), deterministic algorithms |

**Why L40S and not A100 for fine-tuning.** Strict FP32 without TF32 gives about 91 TFLOPS on the L40S against about 19.5 TFLOPS on the A100, at $1.95/h against $2.10/h [ADR decision 11]. No study run uses an A100, and no bf16 is used anywhere (decision 31).

**Why S08 is on the L40S too (late-18-Oct PI).** Full-train and cross-fitted encoders share one GPU type, image, recipe and strict FP32. The proposed four-fit bridge is removed and the hardware-split limitation withdrawn. The L40S-to-GTX-1080 check remains required; the draft budget is §3.8.

**One environment.** The same pinned `uv.lock` and image define workstation and Modal execution; strict FP32 throughout. The S05b freeze prohibits any image rebuild/pull or lock-bound change until both fits pass.

## 2. Stage placement (S00–S20)

| Stage | Name | Tier | Device | Data class (SOP-02) |
|---|---|---|---|---|
| S00 | `env-verify` | workstation, Modal | each device | none (synthetic) |
| S01 | `cohort-build` | workstation | CPU | restricted; sealed values replaced by sentinels |
| S02 | `canvas-cache` | workstation (CheXpert included) | CPU, in resumable shards (§5.6) | restricted (PadChest-GR); CheXpert, workstation only |
| S03 | `cloud-stage` | workstation → Modal | CPU, network | CPE-CXR-1 uploads only |
| S04 | `qualify` | Modal and workstation | L40S, GTX 1080 | synthetic tensors only |
| — | S05 recipe lock | human gate (HG-8a; decision 36) | — | — |
| S05 | `pretrain-chexpert`, as S05a then S05b; may start before Freeze 1 under the recipe lock (§5.5) | workstation | GTX 1080, FP32, any hour with power (§5.3), checkpoints every 15 minutes (§5.6) | CheXpert (local); each part's trunk weights then go to Modal |
| — | Freeze 1 | human gate | — | — |
| S06 | `lr-select` | Modal | L40S | PadChest-GR `train`, `validation_select` |
| S07 | `finetune-full` | Modal | L40S | as S06 |
| S08 | `finetune-crossfit` | Modal (late-18-Oct PI) | L40S, pinned | PadChest-GR `train` (outer folds), `validation_select` |
| S09 | `detector-train` | Modal | L40S | as S06 |
| S10 | `checkpoint-pull` | Modal → workstation → F: | network; GTX 1080 cross-hardware check | Per-wave verify/back up/delete; after Freeze 2 remove both volumes (§3.10) |
| — | Freeze 2 | automatic | — | — |
| S11 | `extract-latents` | workstation | GTX 1080, any hour with power, in resumable units (one encoder × one partition; §5.6) | all partitions; sealed outcomes stay sealed |
| S12 | `transition-fit` | workstation | CPU | train-row latents; out-of-fold B̂ for every train study |
| S13 | `semantic-gate` | workstation | CPU | out-of-fold train rows |
| S14 | `rule-discovery` | workstation | CPU | out-of-fold train rows; ends with `FROZEN_RULES.json` |
| — | Rules freeze | automatic, end of S14 | — | — |
| S15 | `etm` | workstation | GTX 1080 (perturbation passes, in resumable units) + CPU | seed 17 of each cell |
| S16 | `rule-certify` | workstation | CPU | pooled validation split (`validation_select` ∪ `validation_gate`) |
| — | Freeze 3 | automatic | — | — |
| S17 | `evaluate` | workstation | CPU; GTX 1080 for attribution (in resumable units) | `test`, RSNA |
| S18 | `mimic` | workstation only | GTX 1080 + CPU | MIMIC sample |
| S19 | `results-freeze` | workstation | CPU | aggregates |
| S20 | `manuscript-bundle` | workstation | CPU | aggregates |

The cloud tiers hold no `validation_gate`, `test`, RSNA, MIMIC or CheXpert image data at any time (SOP-02).

Since decision 36, every workstation GPU stage runs at any hour the PC has power and survives a sudden power cut: S05 through frequent verified checkpoints, and S02, S11, S15 and S17 as resumable units (§5.6). S05 is the only stage that may start before Freeze 1; it reads only CheXpert and needs the recipe lock (§5.5).

---

## 3. Modal

### 3.1 Account facts [OBSERVED 2026-10-18]

The PI dashboard snapshot is recorded in stream 2's `cloud/qualification/modal_account_snapshot_20261018.json`; integration of that source remains subject to review. Workspace `radiukp`, owner PI; commands name `--env cxr`. The Starter plan includes $30 monthly credit. October usage before S04 was $81.48: L40S $48.09, CPU $4.67, memory $3.16 and net volume storage $25.56 (= $38.14 less $12.58 free storage); card billed $0. The additional S04 charge is $0.03102188, reconciled separately by stream 2.

Grants received were $150.00 plus $21.48, so the previously expected $4.08 never arrived. Remaining grants at the snapshot were $98.52 (expires 30 April 2027) and $21.48 (expires 31 October 2026). The usage-cycle ceiling was $120; the maximum selectable value was $226.48. The PI raises the usage ceiling to the then-current maximum and records the value; this document does not claim that action happened. Read current credit before every wave; never assume a future monthly grant or use expiring credit merely to consume it.

The default spend limit stays $0. When estimated charges exceed that limit and credits are exhausted, compute workloads stop, **but volume storage charges continue accruing**. The $0 setting is not a guarantee against storage charges. A named-wave spending exception requires a recorded PI decision, compatible amended guards and a reset afterwards; none is authorized here. No Modal credit is reserved for MRI. Workstation GPU priority is separate and unchanged.

The A7 cloud-config candidate refreshes credits_snapshot to the 18-October pre-S04 dashboard observation ($120), with the separately reconciled S04 charge $0.0310. This is not a live balance or evidence that the usage limit was changed. Rates remain the dated config snapshot, checked before each wave; no new rate observation is claimed. The previously deleted MRI volumes and their verified local copies remain recorded in the historical account evidence.

### 3.2 Fixed settings

| Setting | Value | Source |
|---|---|---|
| Workspace / environment | `radiukp` / `cxr` | [ADR] |
| App | `cxr-train` | [ADR] |
| Volumes | `cxr-canvases` (CPE-CXR-1 inputs: canvases, labels, manifests, pretrained weights); `cxr-runs` (checkpoints, fit records) | [ADR] |
| GPU | `L40S`, pinned, **no fallback list** | [ADR] |
| CPU / memory per container | 4.0 cores / 16 GiB | [PI-confirmed 2026-10-14] from the MRI project's CPE-1 configuration; the S04 benchmark may raise it if the data loader stalls the GPU |
| Timeout per input | **6,844 s** = ceil(2.5 × 2,737.4857 s), the longest of the three fits measured by S04 attempt 3 (ConvNeXt-T; record `cloud/qualification/S04-train-qualify-20261020T151228Z/record.json`, SHA-256 `4f31ca9a…ba02bc`). It retires the 7,200 s provisional ceiling, which had replaced 21,600 s. Retries are included in the cost guard: one fit's worst case, (3 + 1) × 6,844 s × the L40S container rate, must stay within the per-fit bound of USD 17.25 (USD 17.2408 at the 14-October rate snapshot). The S05 locked microbatch is unchanged | [PI-confirmed 2026-10-22, A7-CFG-20261023-S04; the record's acceptance is pending its review, and fit waves stay refused until then; not launch approval] |
| Fine-tuning microbatch (L40S) | 16 for ConvNeXt-T, 16 for ResNet-50 and 8 for the detector, as measured by the same S04 record. Every wave spec must use its entry's qualified microbatch (`wave_journal.require_qualified_microbatch`); the values live in the record, not in the hashed configs | [PI-confirmed 2026-10-22, A7-CFG-20261023-S04] |
| Retries | 3, backoff coefficient 2.0, initial delay 10 s | [PI-confirmed 2026-10-14] |
| Concurrency | `max_containers` 10 | [PI-confirmed 2026-10-14]; the actual plan limit is [TO VERIFY] in the dashboard |
| Preemption | preemptible (default); resume from the last epoch checkpoint; non-preemptible execution is not used | [PI-confirmed 2026-10-14] |
| Runs volume version | Volumes v2 (many containers commit distinct files), as in the MRI project | [PI-confirmed 2026-10-14]; checked at S04 |
| Client pin | `modal==1.6.1`, run through `uvx --from modal==1.6.1 modal ...` | [OBSERVED 2026-10-14]; recorded in `configs/v4/cloud.yaml` |
| Budget | The guard uses the draft $200 cumulative cap as instructed by the PI; A7 confirms it, and no fit wave above S04 qualification is authorized before Freeze 1; every wave passes the projection and current-credit guards; default spend limit $0, $10 storage reserve, storage-accrual caveat in §3.1 | A7-BG-20261018; HG-8 pending |

### 3.3 Numerics on the L40S [ADR decisions 6 and 35]

The training code sets, and every fit record reads back and stores:

- `torch.backends.cuda.matmul.allow_tf32 = False` and `torch.backends.cudnn.allow_tf32 = False`, plus the torch 2.14 `fp32_precision = "ieee"` settings (the MRI project's pattern); `torch.set_float32_matmul_precision("highest")`;
- `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic = True`, `cudnn.benchmark = False`;
- `CUBLAS_WORKSPACE_CONFIG=:4096:8` set before CUDA initializes; eager execution (no `torch.compile`);
- no AMP, no bf16, no FP16 in fine-tuning or detector training.

**ConvNeXt-T risk [ADR Consequences].** The depthwise-convolution and LayerNorm backward passes must pass the deterministic-algorithms qualification on the L40S (S04) before Freeze 1. A failure is an amendment, never a silent switch to `warn_only=True` or to another GPU.

Determinism holds only on one GPU model and one software stack, so the GTX 1080 cannot reproduce Modal fits bit for bit. That is why every A is extracted on the workstation (decision 12) and why the cross-hardware check of §6 exists.

### 3.4 Image

- Built from the same digest-pinned `UBUNTU_IMAGE` and `UV_IMAGE` as the `Dockerfile`, the same apt packages, CPython 3.12 installed by `uv`, and `uv sync --locked` from the committed `uv.lock`. The `cxr_audit` package is added from the checkout at the run's commit.
- The `uv pip freeze` hash is written at build time and must equal the local image's hash; both go into every fit record, together with the Modal image id.
- `configs/runtime.env` thread and seed variables are set in the image.
- [TO VERIFY at S04] that Modal's builder accepts the Dockerfile's `COPY --from=<digest>` form and runs the uv-managed interpreter; the MRI project's app is the working pattern.

### 3.5 Using the CLI

Run from the repository root, in PowerShell or Git Bash. Never omit `--env cxr`.

```powershell
uvx --from modal==1.6.1 modal volume list --env cxr
```

```powershell
uvx --from modal==1.6.1 modal app list --env cxr
```

```powershell
uvx --from modal==1.6.1 modal volume ls --env cxr cxr-runs /
```

The wave runner and the upload stage call the same pinned client. They refuse to run if the installed client version differs from the pin in `configs/v4/cloud.yaml`. The token stays in `__PIXTRA_USER_PROFILE_VARIABLE_649FF648DD2E__\.modal.toml`, or in `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` passed at run time; it never goes into the repository, `configs/runtime.env` or a tracked file.

### 3.6 Qualification on synthetic tensors (S04, Modal part)

No real data leave the PC for S04. The qualification run uses synthetic 512² tensors with the real shapes and label layout, and costs a few dollars [PROJECTED]. It must show:

1. the image builds from the pinned digests and `uv.lock`, and its `uv pip freeze` hash equals the local image's;
2. `torch 2.14.0+cu126`, the device is an L40S (sm_89), and the read-back TF32 state is off;
3. a FP32 matmul test against a Float64 reference shows IEEE-FP32-level error, not TF32-level error;
4. two identical short synthetic fine-tunes per cell (`cnxt_grid`, `cnxt_gap`, `rn50_grid`, `rn50_gap`) end with bitwise-identical checkpoints, with no determinism `RuntimeError`;
5. an interrupted-and-resumed fit equals an uninterrupted one bit for bit;
6. throughput (images/s at 512², effective batch 32) per cell, which replaces the 0.3 L40S-hour projection per fine-tune used below;
7. volume writes, commits after each epoch, retries and the fit-record download all work;
8. the qualification's own cost is written to the ledger.

The result is `artifacts/<run_id>/qualify_modal.json` (run ids: SOP-05).

### 3.7 Waves

A **wave** is one batch of fit specifications submitted to `cxr-train` together. Each fit runs as one Modal input; the app maps over the wave's spec file.

| Wave | Stage | Fits | Notes |
|---|---|---|---|
| Q | S04 | synthetic only | qualification |
| W1 | S06 `lr-select` | 12 (4 cells × 3 learning rates {3e-5, 1e-4, 3e-4}, seed 17, full train split) | the run at each cell's selected learning rate **is** that cell's seed-17 full-train fit |
| W2 | S07 `finetune-full` | 16 (4 cells × seeds 23, 42, 101, 202) | with W1's 4 selected runs, gives the 20 full-train encoders |
| W2b | S07 `finetune-full` | 4 pretraining-sensitivity fine-tunes (`cnxt_grid` and `cnxt_gap`, seed 17, from ConvNeXt-T pretraining seeds 23 and 42) | waits for S05b (§5.5; decision 36) |
| W3 | S08 `finetune-crossfit` | 100 (4 cells × 5 seeds × 5 outer folds) | on Modal L40S in bounded detached sub-waves, under the cost guard (late-18-Oct PI) |
| W4 | S09 `detector-train` | 1 (Faster R-CNN, seed 17) | |

12 + 16 + 100 = 128 fine-tunes, as counted by ADR-0004 decision 7 (120 + 8), plus 4 pretraining-sensitivity fine-tunes (the two ConvNeXt-T cells from pretraining seeds 23 and 42): 132, plus the 6 fits of the v3 reference cell `rn50_gap_v3ref` (seed 17; 1 full-train in W2 and 5 cross-fitted in W3; ADR-0004 decision 22): 138 in total. Since the late-18-October PI decision, Modal runs W1, W2, W2b, W3 and W4: all 138 fine-tunes and the detector. The four hardware-bridge fits are struck. The reading that each cell's selected-learning-rate run doubles as its seed-17 full-train fit is how the two counts agree; SPEC 4.0.0 confirms it.

**A wave spec** (`<run_root>/cloud/wave_<id>_specs.json`) lists, per fit: fit id, cell, seed, fold (`full` or 0–4), learning rate, purpose, the SHA-256 of the canvas manifest, labels, fold assignment and pretrained weights, the hashes of the `configs/v4/` sections it uses, and the maximum epochs. It carries no row keys.

**Wave procedure.**

1. Plan: write the spec file on the workstation (`python -m cxr_audit.cli <stage> --plan`; options are provisional until the stage exists, and `--help` governs).
2. Guard (§3.8): print the projection; refuse if it breaches the cap.
3. Launch: the stage calls `modal run --env cxr` on the `cxr-train` app with the spec file, detached, and writes a `wave_start` ledger row.
4. Monitor through the stage's own progress output and `modal app list --env cxr`. Dashboard logs are never evidence.
5. Pull (S10, or at the end of each wave for selection): download the fit records and checkpoints from `cxr-runs`, verify every SHA-256, and import them into `artifacts/<run_id>/`.
6. Ledger: one `fit` row per completed fit and a `wave_end` row with the wave's measured cost.

### 3.8 Projected-cost guard [A7-BG-20261018, pending HG-8]

The configured guard uses the draft cumulative Modal cap of **$200**, replacing $100 in the draft as the PI instructed. The PI confirms the value in A7; this does not authorize a fit wave before Freeze 1 or an upload before HG-9. Before Freeze 1 only the separately authorized synthetic S04 qualification may run. All Modal credit is allocated to this project; there is **no MRI reservation** and no calendar- or HG-13-based exception. This supersedes both earlier MRI clauses. Workstation GPU priority remains unchanged.

For each wave, define the unguarded projection as fits × measured hours per fit × (GPU hourly rate + allocated CPU and memory rates). Require both `committed + $10 reserve + 1.5 × projection <= cap` and `$10 reserve + 1.5 × projection <= current credits remaining`. Apply the 1.5 factor once. Committed includes actual charges and unreconciled submitted-wave commitments. A refused wave is `BLOCKED_COMPUTE`; never drop scope or bypass the guard. The PI decides any shortfall before the wave.

[PROJECTED] S08 requires 32–54 L40S-hours (roughly $72–123 with CPU/memory at the snapshot rates); the current whole-Modal planning range is roughly $110–186 before a fresh guard calculation, not a measured cost or spending authorization. These conversational estimates do not replace per-wave reservations, the 1.5 factor, storage reserve or S04 timing. The earlier $150 compute/$160 total estimate described the older 0.3-hour-per-fit scenario; the earlier ~$51 Modal subtotal excluded S08 and is superseded.

The spend limit remains the default $0, subject to the storage caveat in §3.1. The usage limit is a billing-cycle ceiling, not the project cap; increasing it does not authorize exceeding the cumulative guard. The PI records dashboard headroom before each wave.

### 3.9 Ledger `cloud/modal_ledger.csv`

One CSV for every Modal event of this project, committed to the repository (it holds hashes, sizes and costs, never row keys or data). Rows are appended by code, never edited; corrections are new rows.

| Field | Meaning |
|---|---|
| `utc_time` | ISO 8601, UTC |
| `event` | `upload`, `volume_create`, `volume_delete`, `file_delete`, `wave_start`, `fit`, `wave_end`, `guard_refusal`, `download`, `storage_accrual`, `reconciliation`, `incident` |
| `run_id` | the run that performed the event (SOP-05) |
| `wave_id`, `fit_id` | when applicable |
| `volume`, `remote_path`, `local_path` | for data events; paths name shards and records, never row keys |
| `bytes`, `sha256` | for data events |
| `data_class` | the SOP-02 class of the uploaded content (for example `padchest_gr_train_canvases`) |
| `gpu_type`, `gpu_seconds`, `cpu_cores`, `memory_gib`, `wall_seconds` | for fit and wave events |
| `retries` | for fit events |
| `projected_usd`, `actual_usd`, `cumulative_usd` | cost columns; `actual_usd` = measured seconds × the rate snapshot |
| `rates_snapshot_sha256` | hash of the rates block of `configs/v4/cloud.yaml` |
| `code_commit` | commit of the code that wrote the row |
| `operator` | `agent` or `PI` |
| `notes` | free text, no data |

### 3.10 Retention and deletion [A7-BG-20261018]

1. During a fit, keep only the latest verified resume checkpoint on `cxr-runs`. Atomic replacement may retain the previous file until the new file has been verified, then removes it; no older checkpoint history remains.
2. At completion, retain only selected early-stopping weights, the fit record and metrics.
3. After each wave, S10 pulls every required output, verifies SHA-256 against the fit records, and verifies its second copy on the separate F: SSD. Only then delete that wave's files and ledger the deletions. C: and E: share a physical disk and are not a second copy.
4. After Freeze 2, delete `cxr-canvases` and `cxr-runs`; save volume listings from both `main` and `cxr` proving zero volumes. Never delete unrelated data without its owner-approved verified backup.
5. Prohibit cache volumes, deployed apps, schedules, `min_containers`/keep-warm containers, Modal Dicts and Queues. Run waves with `modal run --detach`; every function has a finite timeout. An interrupted client reconciles existing call IDs and ambiguous submissions instead of resubmitting a wave. A durable atomic reservation must precede spawning; absent call IDs are not proof that no paid call exists. Concurrent wave budget reservations must be serialized.
6. Storage continues accruing even when compute stops at exhausted credits. Daily ledger reconciliation, the $10 reserve and prompt verified deletion are the controls. Deletion receipts include timestamp, bytes, hashes and backup reference; aggregate evidence only.

## 4. Colab and Drive: no study use [A7-BG-20261018]

Colab runs no study jobs, holds no study data, and has no required qualification or CLI disconnect test. HG-11 lapses. No Drive study folder is needed or created. If the existing `MyDrive/cxr-audit/` folder is confirmed empty, delete that folder only and record the deletion; if it is nonempty, stop and bring its aggregate inventory to the PI. The old use-rule acceptance is historical, not current upload permission. Retain `cloud/colab_ledger.csv` as history without new study sessions. The blanket ban on sending restricted material to Gemini or any LLM service remains.

## 5. Workstation

### 5.1 Facts

[OBSERVED 2026-10-14]

| Item | Value |
|---|---|
| CPU / RAM | AMD Ryzen 7 2700 (8 cores, 16 threads); 31.9 GB |
| GPU | GTX 1080 8 GB, driver 582.66 |
| Docker Desktop | 29.8.0; engine limits 16 CPUs, about 19.5 GiB |
| Free disk | C 299 GB, D 499 GB, E 57 GB, F 280 GB (Docker data), G 211 GB, H 284 GB |
| Docker volumes | `cxr-audit_cxr_data` 64.8 GB (PadChest-GR, RSNA, CheXmask); `cxr-audit_cxr_artifacts` 5.9 GB; `cxr-audit_cxr_cache` 3.75 GB |
| Archive | `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`, 47 GB |

`E:` has 57 GB free and holds only the code checkout. No data, canvases or checkpoints go there.

[MEASURED on the GTX 1080]

| Job | Rate | Source |
|---|---|---|
| ResNet-50 classifier training, 512², deterministic, microbatch 8 | 20.6 img/s | stress test X07; pilot fold runs 20.0–20.9 img/s |
| Matrix-A extraction, ResNet-50, batch 32 | 78.6 img/s GPU-only; 58.2 img/s when decoding on the fly | stress test E02 |
| Pilot 5-fold GPU chain (train, extract A, Grad-CAM) | ≈ 2 h 14 min | `pilot/RUNLOG.md` |
| 3,185 PadChest-GR canvases (512², float32, 3.3 GB) | ≈ 4.5 min with 8 processes | `pilot/RUNLOG.md` |

ConvNeXt-T and grid-head extraction rates are not measured yet; S04 measures them.

**Workstation GPU budget [ADR Consequences and decision 31; PROJECTED]:** about **15–25 GTX-1080 hours** for extraction, ETM perturbation passes, attribution, the cross-hardware check and MIMIC, plus **42.17 hours and loading, monitoring and checkpoint overhead** for S05 CheXpert pretraining (§5.5): about 57–67 GTX-1080 hours plus the S05 overhead in all, at any hour the PC has power (§5.3; decision 36), as interruptible jobs (§5.6).

### 5.2 Running the container

PowerShell (the PI):

```powershell
docker compose run --rm cxr python -m cxr_audit.cli stages
```

Git Bash (agents). `MSYS_NO_PATHCONV=1` stops Git Bash from rewriting container paths such as `/workspace/...`:

```bash
MSYS_NO_PATHCONV=1 docker compose run --rm cxr python -m cxr_audit.cli stages
```

- **GPU job, detached and named:** `MSYS_NO_PATHCONV=1 docker compose run -d --name cxr-<stage>-<cell> cxr python -m cxr_audit.cli <stage> ...`, then `docker logs -f cxr-<stage>-<cell>`.
- **CPU job beside a running GPU job:** hide the GPU with `-e CUDA_VISIBLE_DEVICES=`, and start it only after the GPU job has started.
- PowerShell 5.1 mangles nested double quotes in native arguments, so the PI is given script paths, never `bash -c "..."` one-liners.

### 5.3 GPU slots: MRI priority, any hour with power, and the isolation check

- **The MRI project has priority on the GTX 1080** [ADR decision 11].
- **Any hour with power [ADR decision 36].** Until the X-ray workstation GPU work is done, X-ray GPU jobs may use the GTX 1080 at any hour the PC has power, not only at night and at weekends, unless the PI says the MRI project needs it. HG-10 is a **standing grant** that the PI can withdraw: the agent does not ask before each job while it stands. When the PI says the MRI project needs the GPU, or withdraws the grant, the running X-ray job is stopped with a safe stop (§5.6) and no new one starts until the PI grants the GPU again. (Before decision 36, X-ray GPU jobs ran only in night or weekend slots that the PI granted, and the agent asked before every job.)
- **Before every GPU job,** run from PowerShell at the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\host\gpu_isolation_check.ps1
```

  ✅ exit code 0 and a last line starting with `ISOLATED:`. ⛔ `NOT ISOLATED:` (exit 1) or `UNVERIFIED:` (exit 2): do not start.

  The check is unchanged by decision 36: it still runs before every job, a resume after a power cut included (§5.6), and still refuses while any other container runs.

- **What the check measures:** it samples the Windows per-process GPU 3D-engine counters for 20 s (10 samples, 2 s apart). It fails if any process other than the WSL VM (`vmmem`, `vmmemWSL`, `vmwp`) peaks above 5 %, or if **any** Docker container is running, MRI containers included; so it also enforces the MRI project's priority. If the counters return no samples it reports `UNVERIFIED`, which never counts as isolated. It changes nothing. Its output goes into the stage record (SOP-05).

### 5.4 Workstation operating rules (carried over)

These rules come from the v3 execution plan, now `docs/history/EXPERIMENT_EXECUTION_PLAN_v3.md`, and `docs/EXECUTION_ENVIRONMENT_SPEC.md` §10. They bind every workstation job.

| Rule | Requirement |
|---|---|
| R1 GPU isolation | One GPU job at a time; the isolation check exits 0 first |
| R2 CPU beside GPU | Only with `-e CUDA_VISIBLE_DEVICES=`, started after the GPU job |
| R3 Execution forms | ResNet-50 cells use the subsampled 1×1 downsample (`scripts/stress/deterministic_ops.py --check` passes); the detector uses the sorted-accumulation RoIAlign backward; ConvNeXt-T forms are qualified at S04 |
| R4 Memory | `expandable_segments:True`; both out-of-memory error types count; microbatch from the probe |
| R5 Data path | Archives on `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`; extraction into `cxr_data` through staging; canvases in `/cache`; never process image trees on a bind mount |
| R6 Data loading | `num_workers=6`, `persistent_workers=True`, **`pin_memory=False`**, seeded workers and epoch order |
| R7 Linear algebra | Float64 on the CPU; one SVD per fold reused |
| R8 Resampling | `joblib`, 8 workers, one BLAS thread each, tasks of ≥ 50 replicates |
| R9 Long runs | Detached named containers; checkpoints with RNG state; Windows Update paused; sleep off. Since decision 36: S05 checkpoints every 15 minutes of training and at every epoch end, verified by SHA-256, on the host folder `/ckpt` (§5.5); S02, S11, S15 and S17 in resumable units; a safe stop before every scheduled power cut (§5.6) |
| R10 After updates | Re-run the environment checks and an isolated determinism pair before the next GPU job |

Not allowed on the workstation: `cudnn.benchmark=True` with determinism, `warn_only=True`, `torch.compile`, AMP or FP16 for speed, two GPU jobs at once, any single GPU kernel longer than about 1.5 s.

The Modal containers have their own GPU, so R1, the 1.5 s kernel limit and `pin_memory=False` do not bind them. Their data-loading settings are fixed in `configs/v4/cloud.yaml` and do not change the numerics.

### 5.5 CheXpert pretraining on the workstation (S05) [ADR decisions 5, 25, 31 and 36]

- **Runs:** ResNet-50 seed 17; ConvNeXt-T seeds 17, 23 and 42. Each uses a GAP + linear head on the 14 CheXpert observations, U-Ignore masking of uncertain labels with blank labels as negatives (ADR decision 34), and a 384² letterboxed canvas built on the workstation from the full-resolution CheXpert-v1.0 release (S02). The recipe (AdamW 1e-4, weight decay 1e-4, effective batch 64 through accumulation, 5 % warm-up then cosine decay, 3 epochs, the last checkpoint with a CheXpert-validation sanity floor of 0.80, intensity-only augmentation) is fixed in `configs/v4/pretraining.yaml`.
- **Two parts [ADR decision 36]:** **S05a** (ResNet-50 seed 17 and ConvNeXt-T seed 17) runs first, because S06 and every main fine-tune need only these two trunks. **S05b** (ConvNeXt-T seeds 23 and 42, the pretraining-variance sensitivity) follows and may run beside S06–S08; only wave W2b (the four sensitivity fine-tunes, §3.7) waits for it.
- **Recipe lock before the first optimizer step [ADR decision 36; SOP-04 §1.0]:** S05 reads only CheXpert and never a PadChest-GR, RSNA or MIMIC row, so it can unseal nothing and may start before Freeze 1, but only after:
  1. the S04 workstation probe has entered the microbatch and the accumulation steps in `configs/v4/pretraining.yaml`;
  2. the PI has approved the S05 recipe (HG-8a): decisions 5, 25, 31, 33, 34 and 36, SPEC §8.1.3 and `configs/v4/pretraining.yaml`;
  3. the agent has written the marker `protocol/S05_RECIPE_LOCK.json` and recorded it in a dated row of `protocol/amendments.md` (SOP-04 §1.0).

  S05 refuses to start without the marker, or when a hash in it no longer matches. Every other gate stands: `validation_select` and every fine-tune still wait for Freeze 1.
- **Numerics:** strict IEEE FP32 without autocast. The GTX 1080 (Pascal, compute capability 6.1) has no bf16 and no TF32, and no bf16 is used anywhere in the study. The rules of §5.4 apply.
- **Slots:** any hour the PC has power (§5.3; HG-10 is a standing grant), after the isolation check. The 17 October 2026 synthetic S04 measurements project 42.17 GTX-1080 hours for the four runs, plus loading, monitoring and checkpoint overhead: S05a 16.46 hours, S05b 25.71 hours. Both backbones passed at microbatch 16, accumulation 4; all shorter final microbatches passed. This replaces the earlier 20–25-hour projection and is not measured end-to-end fit time.
- **Checkpoints and resume [ADR decision 36]:** no numeric setting changes; only the checkpoint cadence and the resume mechanics do.
  - A checkpoint is written every 15 minutes of training, at an optimizer-step boundary, and at every epoch end: model, optimizer, scheduler, RNG state and the position within the epoch.
  - Each is written to a temporary file in `/ckpt` (§5.6), flushed, renamed, and then given a SHA-256 sidecar, so an interruption never leaves a half-written checkpoint that looks complete. The last two are kept.
  - A resume loads the newest checkpoint whose hash verifies, otherwise the one before.
  - The epoch's sample order is derived from (seed, epoch) and each image's intensity scale from (seed, epoch, image index), so a resumed run sees the same images in the same order with the same augmentation.
  - S05 stays seeded but not bitwise reproducible (the numerics of `configs/v4/pretraining.yaml`); the hashed trunk is the artifact of record.
  - A safe stop (`docker stop`, which sends SIGTERM) writes a checkpoint at the next step boundary (§5.6).
  - The fit record counts the resumes and the training time lost, and records for each resume whether the newest checkpoint verified or the one before was used (SOP-05 §3).
- **Output:** `record.json` (SOP-05 fit-record fields, `backend = local`, `precision = fp32`) and the SHA-256 of the trunk weights; the pretraining head is discarded. Completed trunk weights are copied to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` the same day (§5.6).
- **Weights to Modal only:** after each S05 part passes its completion checks, its two verified trunk files may enter a separately HG-9-approved upload manifest. S05a trunks are last in the initial package; W2b waits for both S05b hashes. Trunks and all descendants are never published. Verification and F: backup complete locally even while uploads are held.
- **Data:** CheXpert images and canvases never leave the workstation (SOP-02 §1).

### 5.6 Power cuts [ADR decision 36]

**Facts.**

- The PI works in Ukraine. The regional distribution company publishes hourly power-cut schedules per queue line (the PI's line, 5.1, was off for 3 hours on 17 October 2026), and attacks cause unannounced cuts. Up to about 8 hours a day without power is possible.
- **No backup power exists.** The workstation has no UPS, so every cut is a sudden power loss.
- The remaining workstation GPU work cannot move to a cloud: S05 is bound by the CheXpert agreement (decision 31), and S10, S11, S15, S17 and S18 by CPE-CXR-1 and the single extraction device (decision 12).

**Where checkpoints go.** S05 writes its checkpoints to the host NTFS folder `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-work\ckpt`, bind-mounted in the container at `/ckpt`, not into Docker Desktop's virtual disk on `F:`, which a sudden power loss is more likely to damage. The mount is added to `compose.yaml` with the code port. A checkpoint is a few large files, not an image tree, so rule R5 does not apply to it. Completed trunk weights are copied to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` the same day.

**Resumable units.** S02 (canvas shards), S11, S15 and S17 (one encoder and one partition at a time) write each unit atomically (temporary name, then rename) and skip a unit that is already complete.

**Safe stop before a scheduled cut (PI).** About 10 minutes before a scheduled cut, from PowerShell at the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\host\safe_stop.ps1
```

It stops the running X-ray job with `docker stop` (SIGTERM); S05 writes a checkpoint at the next optimizer-step boundary, and a unit-based stage leaves the unit in progress to be redone. The script is written with the code port; its expected output (✅ and ⛔ lines) is added here then [TO VERIFY].

**After power returns (PI).** One command, from PowerShell at the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\host\resume.ps1
```

It runs the GPU isolation check (§5.3) and, only if it exits 0, continues the next unfinished unit (for S05, from the newest verified checkpoint). Nothing restarts without this command. The script is written with the code port; its expected output is added here then [TO VERIFY].

**What a sudden cut costs.**

| Work | Loss |
|---|---|
| S05 | at most about 15 minutes of training; about 30 minutes if the newest checkpoint fails its hash and the one before is used |
| S02, S11, S15, S17 | the unit in progress (one canvas shard; one encoder × one partition) |
| Modal waves | none from the cut: they are launched detached (§3.7) |
| S08 Modal waves | detached and bounded like every other Modal wave; reconcile saved call IDs and fit records after local power returns; no Colab or bridge job |
| Docker Desktop's virtual disk on `F:` | a sudden power loss may damage it. The checkpoints are outside it; the canvases in `/cache` can be rebuilt from the release archives (S02), and the volumes restored from the backups on `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` (`docs/EXECUTION_ENVIRONMENT_SPEC.md` §9.3) |

**PC settings (PI, once).**

- Sleep off and Windows Update paused while jobs run (R9).
- Recommended, optional: the BIOS option "Restore on AC power loss" (its name varies by board) set to power on, so the PC starts by itself when power returns. The queue still continues only through `resume.ps1`.

The days that S05's early start gains are kept as outage buffers in the schedule (SOP-06 §2.1).

---

## 6. Cross-hardware check [ADR decision 12]

**Why.** Fine-tuning runs on the L40S (late-18-October PI decision), but every A, every evaluation and every reported number comes from the workstation GTX 1080. The check shows that a downloaded checkpoint behaves on the GTX 1080 as it did on the GPU that trained it.

**When.** Part of S10 `checkpoint-pull`, before Freeze 2, on the workstation GPU at any hour with power (§5.3). `validation_select` is cloud-permitted and already used for model selection, so this exposes nothing new.

**What.** For every checkpoint used downstream (the 20 full-train encoders, the 100 cross-fit encoders, the reference and sensitivity encoders and the detector; no bridge encoders):

1. The Modal fit record holds the `validation_select` core-head AP at the selected epoch and the per-row core-head logits (keyed by pseudonymous row key, on `cxr-runs` only).
2. The workstation reloads the checkpoint and recomputes both on `validation_select`.
3. Compared: the absolute AP difference, the maximum absolute logit difference, and rank agreement of the logits.

**Tolerance.** Frozen at Freeze 1 in `configs/v4/cloud.yaml`, informed by the synthetic cross-hardware comparison of S04 (the same synthetic checkpoint evaluated on the L40S and the GTX 1080). No value is set before that measurement.

**On failure.** Stop. No latent extraction starts. The failure is recorded in the S10 stage record and resolved by an amendment after diagnosis (for example a TF32 leak or an image mismatch), never by loosening the tolerance silently.

---

## 7. One-time setup by the PI

Do these steps in order. Steps 1–3 are PowerShell commands at `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray`; steps 4–6 are browser steps.

**Step 1. Check the Modal profile.**

```powershell
uvx --from modal==1.6.1 modal profile current
```

✅ It prints `radiukp`. ⛔ Anything else, or an error: stop and paste the output.

**Step 2. Check the environments.**

```powershell
uvx --from modal==1.6.1 modal environment list
```

✅ The list contains `main` and `cxr`. ⛔ `cxr` is missing: stop and paste the output.

**Step 3. Check that `cxr` holds no volumes yet.**

```powershell
uvx --from modal==1.6.1 modal volume list --env cxr
```

✅ An empty list before S03 (later: only `cxr-canvases` and `cxr-runs`). ⛔ Any other volume: stop and paste the output.

**Step 4. Modal credits, limits and members (browser).**

1. Open https://modal.com/settings/radiukp/usage while signed in as the owner.
2. Read the remaining credit balance, the usage limit and the spend limit.
3. ✅ Spend limit is $0; record the current usage ceiling and raise it to the maximum shown. ⛔ A nonzero spend limit without a named-wave PI decision blocks a wave. Storage can still bill after credits run out; apply §3.10.
4. Open the workspace members page under Settings. ✅ You are the only member. ⛔ Any other member: stop; CPE-CXR-1 assumes a single-member workspace.

**Steps 5–6. Lapsed.** No Colab setup, compute-unit purchase or Drive-folder creation. Record the confirmed-empty folder deletion separately, if applicable.

**Paste back the observed facts:** profile; environment names; volume names/counts; credits remaining and expiration; usage ceiling before/after; spend limit; member count. Do not paste tokens or credentials.

## 8. Open items

A7 final text and $200 confirmation; reviewed stream-3 hardware amendment; reviewed stream-2 storage/reconciliation implementation; real S01/S02 acceptance and HG-9 dry-run receipt; S04 training-step/cross-hardware qualification. No S05b recipe or image changes are authorized.
