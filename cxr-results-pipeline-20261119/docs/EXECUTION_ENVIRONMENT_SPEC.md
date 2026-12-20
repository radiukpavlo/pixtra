# CXR-TRANS-AUDIT: execution-environment specification, a Linux container on Docker Desktop (Windows 11)

## 0. Document control

**Version:** 3.0.0. **Date:** September 25, 2026; revisions 4 and 5 on September 26, 2026 (inventory and source checks: September 24–25, 2026; stress test and first data downloads: September 26, 2026). **Status:** adopted by the principal investigator's decision of September 25, 2026 ([ADR-0003](adr/0003-docker-desktop-linux-container-runtime.md)). Its settings are frozen with the `protocol-v3.0.0` tag at milestone M0.

**Revisions (September 25, 2026, before the freeze; approved by the principal investigator).** No frozen setting changed, so the version number stays 3.0.0.

1. The archive moved from `__PIXTRA_DRIVE_ROOT_4EAC808749FA__\cxr-archive` to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`, because BitLocker could not open `D:` during installation (§2.2, §14).
2. The GPU-kernel check (C10; §5.3, Appendix D) now accepts binary-compatible `sm_60` code, because the `cu126` wheels have no `sm_61` target.
3. Docker Desktop has no disk-usage limit with the WSL 2 back end (§6.4), so free space on `F:` is watched instead. Qualification also recorded a one-off determinism mismatch, with a stricter rule for closing C11 (§13).

**Revision 4 (September 26, 2026, before the freeze; the principal investigator's six decisions after the stress test).** This revision records the measured results of the stress test `stress-20260926-0851` and the isolated repeat `iso-20260926-1823`. The execution plan is [EXPERIMENT_EXECUTION_PLAN_v3.md](history/EXPERIMENT_EXECUTION_PLAN_v3.md).

- **Measured budget:** §4 now gives measured rates instead of projections.
- **GPU isolation:** GPU jobs run one at a time with no other GPU activity (§10.8).
- **Two deterministic execution forms:** the subsampled 1×1 downsample and the sorted-accumulation RoIAlign backward (§10.1).
- **Memory:** `configs/runtime.env` gains `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (Appendix C; §10.2).
- **Data loading:** `pin_memory=False` (§10.3).
- **Linear algebra:** FP64 decompositions on the CPU (§5.2).
- **Extraction:** archive extraction goes through staging and promotion (§9.2).
- **Docker Desktop:** a start-up recovery script (§6.4).

**Revision 5 (September 26, 2026, before the freeze; requested by the principal investigator).** This revision records the first real downloads, following `docs/DATA_ACQUISITION_AGENTS_PROMPT.md` 1.3.0. No frozen setting changed.

- §9.2 describes the scripted fetches that replace the browser steps.
- §4.5 gives measured archive sizes.
- `physionet.org` is slow from this host, about 65 KB/s per connection.
- `b2drop.bsc.es` limits each client to three simultaneous downloads.
- **Verification script:** `scripts/verify_environment.py` reads Git state without optional locks (Appendix D).

Only pre-freeze values changed, so the version number stays 3.0.0; `protocol/amendments.md` records the change.

**Supersedes:** version 2.0.0 (Windows native; [archived](history/EXECUTION_ENVIRONMENT_SPEC_v2.0.0.md)) and version 1.0.0 (WSL 2 with a user-managed Ubuntu distribution; [archived](history/EXECUTION_ENVIRONMENT_SPEC_v1.0.0.md)).

**Authority:** subordinate to [SPECIFICATION.md](../SPECIFICATION.md) 3.0.0. This version implements Decisions D3 and D18 **unchanged**: one 8–24 GB GPU, FP32 primary; Linux or WSL2, Python 3.12, a `uv` lockfile, a Docker image pinned by digest. It also implements §14.2 (provenance), §14.3 (replay boundary) and §15.3 (resource policy). The protocol text now records the execution host and this realization of D18 (SPECIFICATION.md §0, §0.2, §14.1, §14.2, §15, §15.3; `configs/study_v3.yaml` `runtime`; `protocol/amendments.md`).

**Labels.**

- **[MEASURED]** — read from this PC on 2026-09-24 or 2026-09-25 (Appendix I), or in the stress test and diagnostics of 2026-09-26 (test IDs such as G05 or X07 refer to `docs/STRESS_TEST_AGENTS_PROMPT.md` and the stress report).
- **[VERIFIED]** — checked against a primary or vendor source on those dates (Appendix J).
- **[PROJECTED]** — a planning estimate, not a result; the M5 probe (SPECIFICATION.md §15.3) supersedes it.
- **[PROPOSED]** — an engineering setting to be frozen explicitly at M0 if adopted.
- **[ACTION-USER]** — only the PC owner can perform it (administrator rights, hardware, credentials, licence acceptance, security settings, data-use agreements).
- **[DECISION]** — needs the principal investigator's sign-off.

---

## 1. Executive summary

### 1.1 Architecture

```text
Windows 11 Pro 25H2 (execution and authoring host)
├─ NVIDIA Windows driver, R580 branch (582.66+): the only GPU driver on the machine
├─ WSL 2 platform, installed without any Linux distribution
│  └─ Docker Desktop, WSL 2 back end: Docker creates and manages its own internal distribution
│     └─ Docker data disk on __PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\DockerDesktop (images, containers, named volumes; BitLocker)
│        └─ container "cxr" = image cxr-audit-env (Ubuntu 24.04 pinned by digest)
│             ├─ uv 0.12.18 → CPython 3.12 → /opt/venv from uv.lock
│             │    └─ torch 2.14.0+cu126, torchvision 0.29.0+cu126 (bring their CUDA 12.6 libraries)
│             ├─ GPU: GeForce GTX 1080 through Docker Desktop GPU paravirtualization (--gpus all)
│             ├─ /workspace            ← bind mount of __PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray (code, configs, registry; LF)
│             ├─ /workspace/data       ← named volume cxr_data (restricted cohort data, manifests, normalized ledgers)
│             ├─ /workspace/artifacts  ← named volume cxr_artifacts (run outputs, checkpoints, logs)
│             ├─ /cache                ← named volume cxr_cache (uv cache, ImageNet weights, preprocessing caches)
│             ├─ /archive              ← bind mount of __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive (release archives, backups, image tarballs; BitLocker)
│             ├─ /chexpert             ← read-only bind mount of __PIXTRA_DRIVE_ROOT_4EAC808749FA__\cxr-chexpert (CheXpert-v1.0 release zips; ADR-0004 decision 33)
│             └─ /ckpt                 ← bind mount of __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-work\ckpt (S05 checkpoints on host NTFS; planned, added to compose.yaml with the code port; ADR-0004 decision 36)
└─ Authoring: Git for Windows, Claude Code desktop and editors work on __PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray
```

### 1.2 Binding stack

| Layer | Exact choice | Why |
|---|---|---|
| Host | Windows 11 Pro 25H2, build 26200.9550 [MEASURED] | Meets Docker Desktop's requirement: Windows 11 Pro 23H2, build 22631, or later [VERIFIED] |
| GPU driver | NVIDIA R580 branch, ≥ 582.66 (installed) | Last branch supporting Pascal; provides GPU paravirtualization to WSL 2 |
| Linux runtime | WSL 2 platform ≥ 2.1.5 with **no user distribution**; Docker Desktop (4.91.0 at audit) with the WSL 2 back end | Realizes D18 without installing Ubuntu yourself (ADR-0003) |
| Container base | `ubuntu:24.04@sha256:008173c23f95b170204355c12626cb5a965d779a7e1283b09e9cffbb1bf33ca3` (pinned 2026-09-25; re-confirm at M0) | D18 "pinned by digest"; the PyTorch wheels bring CUDA, so no `nvidia/cuda` base is needed |
| Package manager | `uv` 0.12.18, copied from `ghcr.io/astral-sh/uv:0.12.18@sha256:3adc3706091ce7c2fe595e669628caedd6d951551b92b258b7e7dbe06d9440bc` (pinned 2026-09-25) | D18 lockfile |
| Interpreter | CPython 3.12.14, `uv`-managed; pinned in `.python-version` on 2026-09-25 (re-confirm at M0) | D18 |
| Virtual environment | `/opt/venv` inside the image, created by `uv sync --locked` from the committed `uv.lock`; never modified at run time | Locked versions and hashes |
| Deep-learning stack | `torch==2.14.0+cu126`, `torchvision==0.29.0+cu126` | PyTorch 2.14 is the last release with CUDA 12.x wheels, the only ones with Pascal (sm_61) support |
| Orchestration | Docker Compose (`compose.yaml`): services `lock` (resolves the lock) and `cxr` (runs everything) | One reproducible entry point |
| Storage | Docker named volumes (ext4 inside Docker's disk on `F:`) for data, caches and artifacts; code bind-mounted from `E:`; archives on `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` (BitLocker with TPM, on a different NVMe from `F:`) | Native Linux I/O; restricted data never on the Windows code checkout; backups survive a failure of Docker's disk |

### 1.3 What gets installed on Windows

Only three things are installed; everything else lives in the image:

1. the WSL 2 platform, with no distribution;
2. Docker Desktop;
3. optional tools (PowerShell 7, GitHub CLI, an editor).

The NVIDIA driver and Git are already present. Python, `uv`, CUDA, 7-Zip, `wget` and the checksum tools are all inside the image.

### 1.4 Compute and risks

**Compute (measured, 2026-09-26):** about 9 GPU-hours (6.7–11.8) for the mandatory scope and about 8 CPU-hours, with deterministic training at 20.6 img/s (classifier) and 10.2 img/s (detector) using the execution forms of §10.1. With the 3–5× planning allowance, that is 0.8 / 1.5 / 2.5 GPU-days (low / expected / high; Section 4). The GTX 1080 meets D3's lower bound.

**Main risks and their controls:**

| Risk | Control |
|---|---|
| Another GPU context (a second container or a GPU-busy desktop application) changes summation order, so training stops replaying bitwise | GPU isolation for every GPU job, with a pre-flight check (§10.8) |
| Silent spill of VRAM into system RAM (no out-of-memory error) | `expandable_segments` (§10.2) |
| WSL 2 limits inside the container (incomplete `nvidia-smi` queries) | Measured by the stress test; pinned memory works up to 8 GiB but is slower (§10.3) |
| Docker Desktop crashes at start on leftover socket files after a restart | `scripts/host/reset_docker_sockets.ps1` (§6.4) |
| Docker Desktop, WSL or driver updates changing the stack | Frozen during runs (§10.5) |
| Bind-mounted files with CRLF line endings | `.gitattributes` and a one-time re-checkout (§7.1) |
| Restricted data written outside the volumes | Mount checks (C13) |
| Container shared memory too small for data-loading workers | `shm_size: 8gb` |
| Power cuts of up to about 8 hours a day with no backup power, so every cut is a sudden power loss (ADR-0004 decision 36) | Interruptible jobs: S05 checkpoints every 15 minutes on the host folder `/ckpt`, verified on resume; resumable units for the other GPU stages; a safe stop before scheduled cuts (§10, item 6; SOP-01 §5.6) |

---

## 2. Current workstation audit

### 2.1 Hardware [MEASURED 2026-09-24]

| Component | Measured value | Verdict |
|---|---|---|
| Board | ASUS PRIME X470-PRO, BIOS 4207 (2018-12-07). Two PCIe 3.0 x16 slots from the CPU (x16, or x8/x8), one PCIe 2.0 slot from the chipset [VERIFIED]; no Thunderbolt/USB4 | Adequate; BIOS update optional (Ryzen 5000 CPUs need ≥ 5809) |
| CPU | AMD Ryzen 7 2700, 8 cores / 16 threads, AVX2, SVM (hardware virtualization with SLAT) enabled | Adequate; meets Docker Desktop's virtualization requirement |
| RAM | 32 GB (4 × 8 GB DDR4-2400); board maximum 64 GB [VERIFIED] | Adequate (Docker requires 8 GB); 64 GB optional |
| GPU | GeForce GTX 1080, 8 GB, compute capability 6.1; driver 582.66, WDDM; slot `PCIEX16_1`; drives the desktop (1,266 MiB in use at audit time) | Meets D3's lower bound |
| Disks | `C:` 585 GB (466 GB free) and `E:` 346 GB (132 GB free) on the 970 EVO Plus NVMe. `F:` on the 960 EVO NVMe. `D:` on the 1 TB HDD, 572 GB free | See §2.2 |

### 2.2 State relevant to this version [MEASURED 2026-09-25]

| Item | Measured | Consequence |
|---|---|---|
| `F:` | NTFS, 464.8 GB, **empty** (464.7 GB free; only `$RECYCLE.BIN` and `System Volume Information`) | Dedicated to Docker's data disk and the WSL swap file; stays NTFS; BitLocker before use |
| `C:` | Operating-system volume on the 970 EVO Plus NVMe; BitLocker on (TPM, XTS-AES 128); 460 GB free [MEASURED at installation, 2026-09-25] | Holds `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` (archives, backups, image tarballs). It is outside the user profile, so OneDrive does not sync it, and it is a different physical disk from `F:` |
| `D:` | User folders present (Music, Photos, Videos, Stored, …), 572 GB free. At installation (2026-09-25), `manage-bde` could not open the volume ("could not be opened by BitLocker"). Two fixes did not help: clearing the MBR active flag (it was already clear) and moving leftover 2022 boot files into `__PIXTRA_DRIVE_ROOT_4EAC808749FA__\_old_boot_2022` [MEASURED] | Not used by the project; the archive moved to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` |
| WSL | Not installed | Install the platform only, with `--no-distribution` (§6.2) |
| Docker | Not installed | Install Docker Desktop (§6.4) |
| Git line endings | `core.autocrlf=true` (Git for Windows system config) had left 40 text files checked out as CRLF | Fixed on 2026-09-25: `.gitattributes` now enforces LF, and this checkout's working tree was converted to LF (§7.1). Without it, the container's Git would report a dirty tree and frozen-file hashes would differ |
| Git file modes | `core.filemode=false` in the repository config | Git inside the container ignores the permission bits that Windows bind mounts expose, so file modes never make the tree look dirty |
| Page file | Fixed 5,120 MB | Adequate for this design (no Windows-side Python workers); "system managed" recommended |
| Microsoft Defender | Real-time protection on | Keep; container data lives inside Docker's virtual disk |

### 2.3 Windows packages [MEASURED 2026-09-25 with `winget show`]

| Tool | winget ID | Version listed | Role |
|---|---|---|---|
| Docker Desktop | `Docker.DockerDesktop` | 4.91.0 | **Required** |
| PowerShell 7 | `Microsoft.PowerShell` | 7.6.6.0 | Recommended shell |
| GitHub CLI | `GitHub.cli` | 2.101.0 | Optional |
| Visual Studio Code | `Microsoft.VisualStudioCode` | 1.139.0 | Optional; the Dev Containers extension can attach to the `cxr` container |
| RTK | `rtk-ai.rtk` | v0.48.0 | Optional agent token efficiency |
| MiKTeX | `MiKTeX.MiKTeX` | 25.12 | Optional, manuscript at M15 |
| uv, Python, 7-Zip, Wget, CUDA Toolkit | — | — | **Not installed on Windows**; the image provides them, or they are not needed |

---

## 3. Decision and alternatives

| Path | Linux distribution installed by you? | D18 as written? | Status |
|---|---|---|---|
| **A. Linux container on Docker Desktop (this document)** | No; Docker manages its own internal WSL distribution | Yes | **Adopted** (ADR-0003) |
| B. Windows native with `uv` (version 2.0.0) | No | No: would require changing D18 | Declined; archived |
| C. WSL 2 with an Ubuntu distribution (version 1.0.0) | Yes, as one virtual-disk file | Yes | Declined; archived |
| D. Hyper-V, VirtualBox or VMware virtual machine | Yes | — | Not viable: no CUDA access to the GTX 1080 on this host |
| E. Dual boot with native Linux | Yes | Yes | Excluded by the investigator |

Why A:

- It keeps D18 intact and avoids a user-managed distribution.
- GPU throughput equals the WSL 2 path, since both use the same paravirtualized driver.
- Data-loading workers use Linux `fork` semantics, so Windows `spawn` and page-file problems do not arise.
- Restricted data stays inside encrypted Docker volumes instead of on the code checkout.

---

## 4. Computational resource assessment

Rates are **[MEASURED]** in the stress test of 2026-09-26 on synthetic data (stress report; time model `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\environment\stress_stress-20260926-0851\results\timemodel_forms\time_model.md`). That time model's ingest row (1.6–2.0 h) is overstated: its decode rate mixes slow synthetic formats such as JPEG 2000, while PNG decoding alone gives the 15–20 min of §4.3. Wall times derived from them are **[PROJECTED]**: a budget, not findings. The M5 probe on real data supersedes them.

### 4.1 Workload inventory from the frozen configuration

| Stage (milestone) | Device | Size and multiplicity | SPECIFICATION.md |
|---|---|---|---|
| Ingest, QC, deduplication, CheXmask joins (M1–M3) | CPU, I/O | PadChest-GR 4,555 studies; RSNA ≤ 28,255 adult annotated images; MIMIC 2,000 patients × ≈ 3.5 studies ≈ 6,000–7,000 images plus MS-CXR extras; exact-file and decoded-pixel hashes; RLE decode of 3 masks per image | §4, §7, §12 |
| Semantic tables B (M4) | CPU | 75 features, 248 typed columns per cohort | §6, §7 |
| Classifier training (M5) | GPU | ResNet-50 `IMAGENET1K_V2`, 512 × 512 letterbox, FP32, AdamW, effective batch 32 from microbatches {4, 8, 16}, ≤ 40 epochs; ≈ 3,190 training studies; seeds 17, 23, 42 | §8.1 |
| Detector training (M5) | GPU | Faster R-CNN ResNet-50 FPN at 512 px, effective batch 8, 30 epochs, seed 17 | §8.4 |
| Matrix A extraction (M6) | GPU | 2,048-d float32 per image of all cohorts, per trained encoder | §8.3 |
| Transition and comparators (M7) | CPU (MLP optionally on GPU) | 5 outer × 4 inner patient-grouped folds; 7 λ values; ≤ 75 targets; PCA rank ≤ 128; MLP with 2 learning rates × 2 weight decays × 5 seeds per outer fold | §9 |
| WEDD and stability (M9) | CPU | Gaussian profile; 500 bootstrap refits; 3 comparators; one-factor grid | §11.3–11.4 |
| Rules, gate, routing (M10–M11) | CPU | Training anchors; ≤ 50 candidates | §11.5–11.7 |
| Evaluation and stability (M13–M14) | CPU | 2,000 patient-cluster bootstrap replicates (10,000 as a sensitivity); 200-replicate downstream refit bootstrap | §13 |
| Optional ETM, Grad-CAM, intensity robustness, DenseNet-121, AMP | GPU + CPU | §4.2 | §8.5, §10, §13.3 |

### 4.2 GPU time on the GTX 1080 (FP32, inside the container)

**Measured basis:**
- FP32 GEMM reaches 7.45 TFLOPS at n = 4096 and holds 7.40 TFLOPS over 20 minutes; the card is power-capped at 198 W and stays at ≤ 71 °C (G01, G04).
- Deterministic cuDNN (§10.1) costs 3.2× on ResNet-50 training at 512 px: 8.1 img/s, against 26.2 with `benchmark=True`. The cost sits in the dgrad of the three 1×1 stride-2 downsample convolutions (589 of 641 ms per step; G07). The subsampled execution form of §10.1 removes it: **20.6 img/s** at microbatch 8, forward bitwise identical, repeatable across containers (X07).
- The detector needs the sorted-accumulation RoIAlign backward to train deterministically at all (E04, X06). With both execution forms it trains at **10.2 img/s** at microbatch 8 (X08).
- Inference reaches 78.6 img/s GPU-only and 58.2 img/s when decoding on the fly (batch 32). The detector infers at 16.6 img/s.
- FP16 is no faster than FP32 (G01), so the AMP sensitivity is a correctness probe only.

| Job | Volume | Wall time [PROJECTED from MEASURED rates] |
|---|---|---|
| 100-image probes (classifier, detector) | 3 and 4 microbatch candidates | ≈ 15 min including start-up |
| Classifier, seeds 17, 23, 42 | ≈ 3,190 images × ≤ 40 epochs × 3, plus validation passes | 2.9 / 4.8 / 7.2 h (early stopping at 0.5 / 0.75 / 1.0 of the epochs) |
| Detector, seed 17 | ≈ 3,000 images × 30 epochs at 10.2 img/s | 2.6–3.2 h |
| Matrix A, all cohorts | ≈ 41,000 images × 3 encoders | 0.6–0.8 h (≈ 0.45 h from the canvas cache) |
| Detector inference | ≈ 30,000 images at 16.6 img/s | 0.5–0.7 h |
| **Mandatory total** | | **6.7 / 8.9 / 11.8 GPU-hours** |
| Optional ETM, Grad-CAM, intensity robustness, DenseNet-121 | | ≈ +3–5 h (DenseNet-121 has no strided 1×1 convolutions; probe its deterministic rate first) |

Planning allowance for debugging and reruns: 3–5×, that is **0.8 / 1.5 / 2.5 GPU-days** over the project. Without the execution forms of §10.1, the classifier alone would take 7.1–17.7 h, and the detector could not train deterministically. A 16 GB Blackwell card such as the RTX 5070 Ti would cut these times to roughly one quarter to one third.

### 4.3 CPU time on the Ryzen 7 2700 (16 virtual CPUs in the VM)

**Measured basis:**
- FP64 GEMM: 116 GFLOPS with 8 threads and 141 with 16 (P01).
- `scipy.linalg.svd` of 20,000 × 2048 takes 14.2 s (P02).
- A nested ridge fit takes 103 s with full-SVD PCA and 14 s randomized (P03).
- A bootstrap replicate takes 9 ms; with 8 workers the speed-up is only 3.2×, because the tasks are small (P05).
- A PadChest-like 16-bit PNG decodes in 0.15 s per process (D05); `sha256sum` runs at 1.1 GB/s (D03).

| Job | Wall time [PROJECTED from MEASURED rates] |
|---|---|
| Decode, QC, hashing, PadChest-GR canvas cache (0.15 s per PNG and process) | ≈ 15–20 min with 8 processes |
| CheXmask streaming join and RLE decode | 20–60 min (not yet measured) |
| Nested ridge, pseudoinverse, mean baseline (one SVD per fold, reused for all λ and targets) | < 10 min |
| Nonlinear comparator (≈ 400 small MLP fits, 4.1 s each on the CPU; the GPU is no faster, 3.7 s) | ≈ 0.5 h on the CPU |
| WEDD with the 500-replicate gate, comparators and grid | ≤ 1 h (proxy: WEDD is not implemented yet) |
| Fixed-model bootstrap (2,000 replicates) and downstream refit bootstrap (200 replicates, 8 workers, tasks of ≥ 50 replicates) | **≤ 6 h (dominant CPU job; conservative)** |
| **Total** | **≈ 8 CPU-hours** |

### 4.4 Memory

**VRAM [MEASURED, G05, X08].** The desktop holds about 1 GiB, which leaves about 7.0 GiB. Classifier (ResNet-50, 512 px, FP32, deterministic):

| Classifier microbatch | Peak allocated | Peak reserved | Rate (strided form) | Probe rule (§10.2) |
|---|---|---|---|---|
| 4 | 2.05 GiB | 2.29 GiB | 7.9 img/s | qualifies |
| 8 | 3.72 GiB | 4.38 GiB | 8.05 img/s (20.6 with the subsampled form) | **picked** |
| 12 | 6.41 GiB | 7.81 GiB | 6.8 img/s | not a candidate |
| 16 | 8.06 GiB | 10.25 GiB | 1.58 img/s: silently spilled into system RAM without an error | fails (memory and speed) |

The detector with both execution forms reserves 1.45, 2.02 and 3.36 GiB at microbatch 2, 4 and 8, so microbatch 8 (the whole effective batch) fits. The frozen microbatch must stay constant across seeds 17, 23 and 42.

With `expandable_segments:True` (Appendix C), allocation beyond about 7.25 GiB raises `RuntimeError: CUDA driver error: out of memory` instead of spilling. Without it, 9.75 GiB allocated on the 8 GiB card.

**VM RAM.** The WSL 2 VM that runs Docker is capped by `.wslconfig` (Appendix B): 20 GB of RAM plus 16 GB of swap on `F:`. Projected peaks are 10–14 GB during training with 6 fork workers, and 8–14 GB during parallel bootstraps. The stress test held 28 GiB in one container (RAM plus 13 GB of swap) without an out-of-memory kill (P06). The container's `/dev/shm` is set to 8 GB (filled to 7 GiB and released cleanly, P07), because PyTorch passes batches between data-loading workers through shared memory, and Docker's default shared-memory segment is too small [VERIFIED, PyTorch README]. CheXmask CSVs must be streamed, never loaded whole. With 64 GB installed, raise `memory` to 48 GB.

### 4.5 Storage

| Item | Size | Location |
|---|---|---|
| Execution image (Ubuntu, Python, torch `cu126` with CUDA libraries, dependencies) | ≈ 8–10 GB | Docker disk on `F:` |
| PadChest-GR archive `PadChest_GR.zip.001`–`.037` | 38,531,867,282 B [MEASURED 2026-09-26] | `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\padchest_gr` |
| PadChest-GR extracted PNGs | ≈ 38–40 GB | Volume `cxr_data` |
| PadChest-GR prior studies | 9.0 GB | **Do not download** ("never read") |
| RSNA archive (both image sets, annotations, mapping, NIH metadata) and extraction | 7.48 GB archive [MEASURED 2026-09-26]; ≈ 4 GB extracted | Archive on `C:`, extraction in `cxr_data` |
| MIMIC-CXR-JPG sample + MS-CXR extras + label/metadata CSVs + reports | ≈ 11–14 GB | `cxr_data` |
| Chest ImaGenome 1.0.0 (size not published on its landing page), MS-CXR 1.1.0 (small) | Record at download | `cxr_data` |
| CheXmask 1.0.0: 3 CSVs of a 37.3 GB release | 19,777,690,913 B [MEASURED 2026-09-26] | CSVs in `cxr_data` (no zip) |
| Canvas cache, `uv` cache, ImageNet weights | ≈ 6–10 GB | Volume `cxr_cache` |
| CheXpert-v1.0 release (four batch zips and three files; v4, ADR-0004 decision 33) | 471,189,687,015 B [MEASURED 2026-10-15] | `__PIXTRA_DRIVE_ROOT_4EAC808749FA__\cxr-chexpert` (HDD), read-only, mounted at `/chexpert` |
| CheXpert canvases for S05 (191,212 frontal images at 384², float32) | ≈ 113 GB [ESTIMATED 2026-10-15] | Volume `cxr_cache` |
| Artifacts (A, B, OOF, S, rules, bootstraps, QC panels, figures) | ≈ 6–12 GB | Volume `cxr_artifacts` |
| Checkpoints (keep-all ≈ 47 GB, or ≈ 2 GB for last and best) | 2–47 GB | `cxr_artifacts`, archived to `C:` |
| WSL swap | 16 GB | `__PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\WSL\swap.vhdx` |
| Image tarballs for replay (`docker save`) | ≈ 4 GB each (compressed layers; the image unpacks to 11.7 GB) [MEASURED] | `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\images` |
| **Total** | **Docker disk ≈ 120–185 GB of `F:`, plus ≈ 113 GB of CheXpert canvases in v4 (on 2026-10-15 the disk image held 171 GB and `F:` had 280 GB free); `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` ≈ 65–110 GB; the CheXpert release 471 GB on `D:`** | |

### 4.6 Evidence from the six source papers

| Source | Reported compute | Implication |
|---|---|---|
| P1, P2 | No hardware or runtime reported | — |
| P3 (Supplement S1–S4) | MNIST ETM on the CPU: 384,160 unknowns, 47,424,160 equations, 127 LSQR iterations, solve time 47.3 s | This project's ETM operator has ≤ 4 × 129 unknowns, so the solve is sub-second |
| P4 (Table 2; Supplement S2, S6, S8) | RTX 3090 + Core i9-10900K: ridge 0.045 s, RBF 2.86 s, MLP 0.69 s; WEDD protocol ≈ 7.2 s per seed | The symbolic layers take seconds; resampling multiplicity drives CPU time |
| P5 (§4.3; Table S4) | Single-processor, five folds: MLP 5,401 s, ridge 24.9 s, Huber 8.8 s; replay only from frozen latents in one pinned environment | Run the MLP comparator in parallel or on the GPU; pin the image and thread counts |
| P6 | Release manifest with environment metadata, package versions and SHA-256 | Manifest fields (§8.9) |

### 4.7 Verdict

The PC runs the whole protocol inside the container. This was qualified on 2026-09-25 (C1–C20) and stress-tested on 2026-09-26.

- **Machine time:** one full computational pass needs about 9 GPU-hours and 8 CPU-hours: two GPU nights in M5–M6 and one CPU night in M13–M14. This holds with deterministic training, provided the execution forms of §10.1 and GPU isolation (§10.8) are used.
- **Calendar:** the indicative engineering effort in SPECIFICATION.md §15 remains 15–20 weeks and sets the calendar.
- **Job order and operating rules:** [EXPERIMENT_EXECUTION_PLAN_v3.md](history/EXPERIMENT_EXECUTION_PLAN_v3.md).

---

## 5. GPU and CUDA inside the container

### 5.1 Compatibility chain for the GTX 1080 [VERIFIED]

| Layer | Status for compute capability 6.1 |
|---|---|
| Windows driver | R580 is the last branch for Maxwell, Pascal and Volta, with security updates through October 2028. The installed 582.66 is R580. |
| WSL 2 GPU | Supported on Pascal and later in WDDM mode. The Windows driver supplies the CUDA driver library to the Linux side. |
| Docker Desktop | NVIDIA GPU paravirtualization on the WSL 2 back end; containers request the GPU with `--gpus all` (Compose: a `deploy.resources.reservations.devices` entry with `capabilities: [gpu]`). |
| CUDA toolkit line | CUDA 13.x removed Pascal, so CUDA 12.x is the last line with sm_61. |
| PyTorch | `cu126` wheels cover sm_50–sm_90. **2.14.0 is the last release with any CUDA 12.x wheel**, and 2.15 drops `cu126`. The default PyPI wheel of 2.14 is a CUDA 13.0 build without Pascal kernels. |
| torchvision | `0.29.0+cu126` (cp312, `manylinux_2_28_x86_64`). |
| `uv` automatic backend | `--torch-backend=auto` ignored compute capability for a GTX 1080 Ti (astral-sh/uv issue #14742). |

### 5.2 Hard rules

1. Resolve `torch` and `torchvision` only from `https://download.pytorch.org/whl/cu126`, through the explicit index in Appendix A. Never use PyPI's default wheels or `--torch-backend=auto`.
2. Never install an NVIDIA driver, a CUDA toolkit, or `cuda`/`cuda-drivers` packages in the image. The driver comes from Windows through Docker Desktop, and the PyTorch wheels bring the CUDA runtime, cuBLAS and cuDNN.
3. Use the plain `ubuntu:24.04` base, pinned by digest. An `nvidia/cuda` base only adds a toolkit the project does not use.
4. Request the GPU only as "all GPUs" (`--gpus all`). WSL 2 cannot pass individual GPUs to containers.
5. Keep the Windows driver on the R580 branch.
6. Run in eager mode. `torch.compile`'s GPU backend (Triton) does not support compute capability 6.1; it raises `GPUTooOldForTriton` (G09). The same limitation disables torchvision's compiled RoIAlign fallback (§10.1).
7. FP32 means IEEE FP32. On Pascal this is automatic; on an Ampere-or-newer replacement, TF32 must be disabled (Appendix D records the policy).
8. `CUBLAS_WORKSPACE_CONFIG=:4096:8` must be set before CUDA initializes when deterministic algorithms are on (Appendix C).
9. Run one GPU job at a time under GPU isolation (§10.8).
10. Keep every single GPU kernel below about 1.5 s. The card drives the desktop, and Windows resets the driver after 2 s. Kernels of up to 1.52 s were measured as safe (G10).
11. Run decompositions (SVD, eigendecomposition, least squares) in Float64 on the CPU. The FP32 GPU SVD has relative residuals of 5 × 10⁻⁴ to 2 × 10⁻³, and FP64 on the GPU is slower than SciPy (G08).
12. Do not use FP16, BF16 or AMP for speed. FP16 runs at 1.0–1.1 × FP32 and BF16 at about 0.6 × on this GPU (G01).

### 5.3 Connecting the GPU

**A. The installed GTX 1080** is already connected: `PCIEX16_1`, status OK, driver 582.66.

1. [ACTION-USER] Optional: NVIDIA Control Panel → Manage 3D Settings → Global → CUDA – Sysmem Fallback Policy → **Prefer No Sysmem Fallback**. Without protection, the default allocator allocated 9.75 GiB on the 8 GiB card, silently spilling the excess into system RAM (G05). `expandable_segments` in `configs/runtime.env` prevents that inside the container (§10.2), whatever this Windows setting governs. The probe's throughput guard stays mandatory.
2. [ACTION-USER] Check that the power connectors are seated and clean the heatsink. Training runs at the card's 198 W power cap. The 20-minute soak reached 71 °C without thermal throttling (G04), and Pascal throttles at about 83 °C.
3. Close GPU-heavy desktop applications before probes and long runs, and check isolation with `scripts/host/gpu_isolation_check.ps1` (§10.8). The desktop shares the card's memory (about 1 GiB) and its time.
4. Verify each layer:

```powershell
nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,compute_cap --format=csv
```

```powershell
docker run --rm --gpus=all ubuntu:24.04 nvidia-smi
```

```powershell
docker compose run --rm cxr python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0), 'sm_60' in torch.cuda.get_arch_list())"
```

The second command is a quick check. If `nvidia-smi` is not found inside that plain container, the host's `nvidia-smi` and the third command remain decisive. The third command needs the image from §8; its expected output is `2.14.0+cu126 12.6 NVIDIA GeForce GTX 1080 (6, 1) True`.

The `cu126` wheels contain no `sm_61` target; their architecture list is `sm_50, sm_60, sm_70, sm_75, sm_80, sm_86, sm_90` [MEASURED 2026-09-25]. CUDA runs `sm_60` code on any compute-capability 6.x device, so `sm_60` is the right thing to check for on the GTX 1080. Appendix D applies the same rule.

Docker also documents an `nbody` sample test. That sample's CUDA build is not guaranteed to include Pascal kernels, so check C10 (Section 11) is the decisive GPU test here.

**B. Installing a replacement GPU**, only if DEC-2 chooses an upgrade. [ACTION-USER]

1. Check the PSU (wattage, connectors) and case clearance.
2. Power off, unplug, discharge static.
3. Replace the card in `PCIEX16_1` (PCIe 3.0 x16), with separate PSU cables per 8-pin input or a fully seated 12V-2x6 cable.
4. BIOS: Above 4G Decoding = Enabled, CSM = Disabled; keep SVM enabled, since Docker and WSL need it.
5. Driver: "Custom → Clean installation".
6. Rerun the three checks above.
7. For a Blackwell card (sm_120), switch the index to `cu130`, re-lock and rebuild before M0.

### 5.4 [DECISION] GPU upgrade options

| Option | Examples (vendor figures; verify at purchase) | Lock implication |
|---|---|---|
| **A. Keep the GTX 1080 (default)** | — | `cu126` |
| B. Ampere/Ada, 16–24 GB | RTX 3090 / 4090 (24 GB), RTX 4070 Ti SUPER / 4080 SUPER (16 GB), RTX 4060 Ti 16 GB (x8 interface), RTX 4000 Ada (20 GB, 130 W) | Same `cu126` lock |
| C. Blackwell, 16–24 GB | RTX 5060 Ti 16 GB (x8 interface), RTX 5070 Ti 16 GB (NVIDIA recommends a 750 W PSU), RTX PRO 4000 Blackwell (24 GB, 140 W) | `cu130`: change the index, re-lock, rebuild before M0 |

No purchase is needed. If one is made, make it before M0 (lock and image) and M5 (probe), and never between seeds.

---

## 6. Windows host preparation [ACTION-USER]

### 6.1 Windows settings

1. **Updates.** Install pending Windows updates. While jobs run, use **Pause updates** and set active hours.
2. **Sleep.** Settings → System → Power: Sleep = Never on mains power.
3. **Encryption.** Enable BitLocker on `F:` (Docker's disk, which will hold the restricted data) **before** any data arrives, store the recovery key offline, and turn on auto-unlock (`manage-bde -autounlock -enable F:`). Otherwise Docker Desktop cannot start after a reboot until `F:` is unlocked by hand. `C:` holds `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` and must also have BitLocker on; auto-unlock of data drives requires it.
4. **No cloud sync.** Keep `__PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\DockerDesktop` and `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` out of OneDrive and any other sync tool.
5. **Page file.** Optionally set it to "system managed" (System → About → Advanced system settings → Performance → Advanced → Virtual memory).
6. **Archive folders.** Create them once:

```powershell
New-Item -ItemType Directory -Force __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\padchest_gr, __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\rsna, __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\mimic, __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\chexmask, __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\licenses_and_access, __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\images, __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\backups, __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\environment
```

### 6.2 WSL 2 platform, without any Linux distribution

In an administrator PowerShell:

```powershell
wsl --install --no-distribution
```

Restart Windows, then run:

```powershell
wsl --update
```

```powershell
wsl --version
```

`wsl --version` must report WSL 2.1.5 or later, the minimum for Docker Desktop [VERIFIED]. This installs only the WSL platform. No Ubuntu or other distribution is added, and Docker Desktop later creates its own internal one.

### 6.3 WSL VM resources (`__PIXTRA_USER_PROFILE_VARIABLE_263451127E04__\.wslconfig`)

Create the file from Appendix B **before** starting Docker Desktop. In WSL 2 mode, Docker Desktop takes its CPU, memory and swap limits from this file, not from its own settings [VERIFIED]. The file sets 20 GB of RAM, 16 processors and 16 GB of swap on `__PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\WSL`.

```powershell
New-Item -ItemType Directory -Force __PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\WSL, __PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\DockerDesktop
```

To apply later changes, run `wsl --shutdown` and restart Docker Desktop.

### 6.4 Install and configure Docker Desktop

1. Install it; the installer shows Docker's terms, which you accept yourself:

```powershell
winget install --id Docker.DockerDesktop -e
```

   Alternative for a fresh install that places the data disk on `F:` immediately: download "Docker Desktop Installer.exe" and run it with `install --backend=wsl-2 --wsl-default-data-root=__PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\DockerDesktop` [VERIFIED flags].
2. Sign out and back in, or restart, then start Docker Desktop.
3. Licensing: Docker Desktop is free for small businesses (fewer than 250 employees and under $10 million annual revenue), personal use, education and non-commercial open-source projects; larger professional use needs a paid plan [VERIFIED]. [DECISION DEC-D1] Confirm your eligibility.
4. Settings:

| Setting | Value | Why |
|---|---|---|
| General → Use the WSL 2 based engine | On | WSL 2 back end (required for GPU support) |
| Resources → Advanced → **Disk image location** | `__PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\DockerDesktop` (set before pulling or building anything) | Images, containers and volumes on the empty NVMe |
| Resources → Advanced → Disk usage limit | **Not available with the WSL 2 back end.** Docker documents this setting for Mac, Linux and Hyper-V only, and Docker Desktop 4.91.0 shows no such control. The data disk grows on demand up to about 1 TB, which is more than `F:` holds [MEASURED 2026-09-25] | Watch `F:` with check C16 and `docker system df` instead (§10.6, §13) |
| Resources → Resource Saver | On (default) | The VM stops when idle and restarts in 3–10 s when a container starts [VERIFIED] |
| Resources → WSL integration | Leave all distributions off (there are none) | — |
| Software updates | Turn off automatic update checks and component updates during the study; update only between milestones (§10.5) | Environment stability |
| General → Start Docker Desktop when you sign in | **On** (recommended) | After a Windows restart, Docker Desktop does not start by itself otherwise, and the containers cannot run |

5. Check:

```powershell
docker version
```

```powershell
docker info --format "{{.OperatingSystem}} | {{.KernelVersion}} | {{.DockerRootDir}}"
```

```powershell
wsl --list --verbose
```

The last command should list only Docker's own distribution (`docker-desktop`), running on version 2. Confirm that `__PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\DockerDesktop` now contains Docker's virtual disk.

6. **Start-up crash after a restart [MEASURED 2026-09-26].**
   - **Symptom:** Docker Desktop 4.91.0 shows an error dialog. Its backend log (`%LOCALAPPDATA%\Docker\log\host\com.docker.backend.exe.log`) reads: `rename …\<name>.sock …\<name>.sock.stale: The file cannot be accessed by the system`.
   - **Cause:** Windows refuses to rename or delete the Unix-socket placeholders (AF_UNIX reparse points) that an earlier session left in `%LOCALAPPDATA%\Docker\run` or `%LOCALAPPDATA%\docker-secrets-engine`. Each failed start leaves new ones.
   - **Never choose "Reset to factory defaults":** it deletes the images and the data volumes.
   - **Fix:** from a normal PowerShell at the repository root, run
     ```powershell
     powershell -NoProfile -ExecutionPolicy Bypass -File scripts\host\reset_docker_sockets.ps1
     ```
     It stops Docker Desktop, renames only folders that hold nothing but such placeholders (nothing is deleted) and starts Docker again.
   - **Then:** check with `docker info` and re-run `docker compose run --rm cxr`.

### 6.5 Optional Windows tools

```powershell
winget install --id Microsoft.PowerShell -e
```

```powershell
winget install --id GitHub.cli -e
```

```powershell
winget install --id Microsoft.VisualStudioCode -e
```

```powershell
winget install --id rtk-ai.rtk -e
```

```powershell
winget install --id MiKTeX.MiKTeX -e
```

---

## 7. Repository preparation (Windows side)

### 7.1 LF line endings (one-time)

This revision adds `.gitattributes` rules (`* text=auto eol=lf` plus explicit binary patterns), so every checkout uses LF. **For this checkout (`__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray`) the conversion was done on 2026-09-25**: carriage returns were stripped from the working tree before the commit, and fresh clones get LF automatically. The following sequence is needed only for a clone made before this revision, whose files keep CRLF until they are checked out again. It discards uncommitted changes, so commit first and confirm that the status command prints nothing:

```powershell
git -C __PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray status --porcelain
```

```powershell
git -C __PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray config core.autocrlf false
```

```powershell
git -C __PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray rm -r --cached -q .
```

```powershell
git -C __PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray reset --hard HEAD
```

```powershell
git -C __PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray ls-files --eol
```

The last command must show no `w/crlf` entry (check C8).

### 7.2 Environment files at the repository root

These files were created from Appendices A and C–G on 2026-09-25 and committed. The appendices remain identical reference copies, so any change must be made in both places.

| File | Content | Purpose |
|---|---|---|
| `pyproject.toml` | Appendix A | Dependency constraints, the explicit `cu126` index, pytest configuration |
| `configs/runtime.env` | Appendix C | Determinism and thread variables, loaded by Compose |
| `scripts/verify_environment.py` | Appendix D | Environment qualification inside the container |
| `Dockerfile` | Appendix E | Stages `base` (Ubuntu, tools, `uv`, Python) and `env` (locked `/opt/venv`) |
| `compose.yaml` | Appendix F | Services `lock` and `cxr`, GPU reservation, volumes, shared memory |
| `.dockerignore` | Appendix G | Whitelist: only `pyproject.toml`, `uv.lock` and `.python-version` enter the build context, so no data can reach an image |
| `.python-version`, `uv.lock` | Generated in §8.1 | Interpreter pin and full lock |

### 7.3 Git identity and tag signing (D21)

Git for Windows ships `ssh-keygen`.

```powershell
git config --global user.name "<name>"
```

```powershell
git config --global user.email "<email>"
```

```powershell
ssh-keygen -t ed25519 -C "<email>"
```

```powershell
git config --global gpg.format ssh
```

```powershell
git config --global user.signingkey "$HOME\.ssh\id_ed25519.pub"
```

```powershell
git config --global tag.gpgSign true
```

For `git tag -v`, also create an allowed-signers file listing your email and public key, and set `gpg.ssh.allowedSignersFile` to it. The signed annotated tag `protocol-v3.0.0` is created at M0 on Windows.

---

## 8. Build, lock and run

All commands run in PowerShell from `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray`.

### 8.1 First lock (creates `.python-version` and `uv.lock`)

```powershell
docker compose build lock
```

```powershell
docker compose run --rm lock uv python pin 3.12
```

```powershell
docker compose run --rm lock
```

The last command runs `uv lock` against the explicit `cu126` index. Commit `.python-version` and `uv.lock`. Then replace `3.12` in `.python-version` with the exact patch the verification reports (`docker compose run --rm lock uv python pin 3.12.<patch>`), re-lock and rebuild. This was done on 2026-09-25: CPython 3.12.14, commit `0b2d903`. Re-confirm it at M0.

### 8.2 Build the execution image and record its identity

```powershell
docker compose build cxr
```

```powershell
docker image inspect cxr-audit-env:local --format "{{.Id}}"
```

The build fails if `uv.lock` does not match `pyproject.toml`, because the Dockerfile runs `uv sync --locked`. That failure is the lock check.

Pinning by digest (check C6) happens before M0:

1. `docker buildx imagetools inspect ubuntu:24.04` and `docker buildx imagetools inspect ghcr.io/astral-sh/uv:0.12.18` print the digests.
2. Write them into the two `ARG` defaults of the Dockerfile as `name:tag@sha256:<digest>`.
3. Rebuild.

### 8.3 Qualification, tests and ImageNet weights

The default command of `cxr` runs Appendix D and writes `artifacts/environment/verify.json` into the artifacts volume:

```powershell
docker compose run --rm cxr
```

Run the repository tests; registry tests pass, and implementation tests skip until `src/cxr_audit` exists:

```powershell
docker compose run --rm cxr python -m pytest -q
```

Download the two pinned ImageNet initializations once (`IMAGENET1K_V2` for the classifier, `IMAGENET1K_V1` for the detector backbone):

```powershell
docker compose run --rm cxr python -c "from torchvision.models import ResNet50_Weights as W; [w.get_state_dict(progress=True, check_hash=True) for w in (W.IMAGENET1K_V2, W.IMAGENET1K_V1)]"
```

```powershell
docker compose run --rm cxr sh -c "sha256sum /cache/torch/hub/checkpoints/resnet50-*.pth"
```

Record the SHA-256 of `resnet50-11ad3fa6.pth` (V2) in `configs/base_model/classifier.yaml` → `init_weights_sha256`, and that of `resnet50-0676ba61.pth` (V1) in `configs/detector.resolved.yaml` at M5. Also fill `configs/base_model/classifier.yaml` → `pin: {torch: "2.14.0+cu126", torchvision: "0.29.0+cu126"}` at M0.

### 8.4 Running the pipeline (SPECIFICATION.md §15.1 inside the container)

Define a helper in your PowerShell profile:

```powershell
function cxr { docker compose run --rm cxr @args }
```

Then, from the repository root:

```powershell
cxr python -m cxr_audit.cli ingest --config configs/study_v3.yaml
```

```powershell
cxr python -m cxr_audit.cli train-predictor --seed 17
```

```powershell
cxr python -m cxr_audit.cli evaluate --split test --no-fit
```

All other §15.1 commands follow the same pattern.

**GPU jobs and CPU jobs (§10.8).**
- **GPU jobs** are the probes, `train-predictor`, `train-localizer`, `extract-formal` and detector inference. They run one at a time, after `scripts/host/gpu_isolation_check.ps1` exits with code 0 (its last line starts with `ISOLATED:`).
- **CPU-only jobs** may run at the same time only with the GPU hidden:

```powershell
docker compose run --rm -e CUDA_VISIBLE_DEVICES= cxr python -m cxr_audit.cli check-semantic-eligibility
```

A CPU job that initialized CUDA would itself become a second GPU context. The job order is in [EXPERIMENT_EXECUTION_PLAN_v3.md](history/EXPERIMENT_EXECUTION_PLAN_v3.md) §3.

### 8.5 Long runs

Start named, detached containers so a closed terminal does not stop the job:

```powershell
docker compose run -d --name cxr-train-s17 cxr python -m cxr_audit.cli train-predictor --seed 17
```

```powershell
docker logs -f cxr-train-s17
```

Remove the container after the logs and artifacts are collected:

```powershell
docker rm cxr-train-s17
```

The pipeline's epoch checkpoints with RNG state make every run resumable. Since ADR-0004 decision 36, S05 also writes a checkpoint every 15 minutes of training to the host folder `/ckpt`, the other workstation GPU stages run as resumable units, and long runs are stopped with a safe stop (`docker stop`) before a scheduled power cut and continued with one command after power returns ([SOP-01](protocols/SOP-01_COMPUTE.md) §5.6).

### 8.6 Changing dependencies

- Before the freeze: edit `pyproject.toml`, run `docker compose run --rm lock`, rebuild, and rerun §8.3.
- After the freeze: any change is an amendment under `protocol/amendments.md` with a new tag.
- Never run `uv pip install` or `pip install` inside a running container; the environment is immutable by design.

### 8.7 Archiving the image for replay

The image contains no cohort data (see the `.dockerignore` whitelist), so it may be archived:

```powershell
docker save -o __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\images\cxr-audit-env_2026-09-25.tar cxr-audit-env:local
```

`docker load -i <file>` restores the identical environment later, even if the package indexes change.

### 8.8 Host facts for manifests

The container cannot see the Windows host's versions, so record them after installation, at M0, at M5 and after any update (Appendix H). Copy the file into the artifacts volume with:

```powershell
cxr cp /archive/environment/host_facts.json artifacts/environment/
```

### 8.9 Manifest fields contributed by this environment

- **Image and base:** image identifier; base-image and `uv`-image digests.
- **Environment contents:** `uv.lock` hash; exact Python patch; `torch`, `torchvision`, CUDA and cuDNN versions; BLAS backend and thread counts; environment variables.
- **Code:** git commit and dirty-tree state, read inside the container.
- **Host:** Docker Desktop version, WSL version, kernel release, Windows build and NVIDIA driver version (host facts).
- **GPU jobs:** the isolation pre-flight output (§10.8), the execution forms in use (§10.1), the microbatch and the peak reserved memory.

---

## 9. Data volumes, acquisition and security

### 9.1 Volume and mount map

| Container path | Source | Holds | Restricted? |
|---|---|---|---|
| `/workspace` | Bind mount of `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray` | Code, configs, registry, tests, specification | No |
| `/workspace/data` | Volume `cxr_data` | `restricted/`, `manifests/`, `normalized/` (SPECIFICATION.md §14.1) | **Yes** |
| `/workspace/artifacts` | Volume `cxr_artifacts` | Runs, checkpoints, logs, metrics | Partly (per-image tables) |
| `/cache` | Volume `cxr_cache` | `uv` cache, ImageNet weights, preprocessing caches (derived images) | **Yes** (derived pixels) |
| `/archive` | Bind mount of `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` | Release archives, backups, image tarballs, host facts | **Yes** |
| `/chexpert` | Read-only bind mount of `__PIXTRA_DRIVE_ROOT_4EAC808749FA__\cxr-chexpert` (HDD) | The CheXpert-v1.0 release: four batch zips and three files, read in place by S02, never unpacked (ADR-0004 decisions 31 and 33) | **Yes** |
| `/ckpt` | Bind mount of `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-work\ckpt` (host NTFS; planned, added to `compose.yaml` with the code port) | S05 checkpoints, kept outside Docker Desktop's virtual disk on `F:`, which a sudden power loss is more likely to damage; completed trunk weights are copied to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` the same day (ADR-0004 decision 36; SOP-01 §5.6) | No (model state only; never published, SOP-02 §8) |

Compose prefixes volume names with the project name, so `docker volume ls` shows them as `cxr-audit_cxr_data`, `cxr-audit_cxr_artifacts` and `cxr-audit_cxr_cache`. The volumes overlay the repository's git-ignored `data/` and `artifacts/` folders, so restricted content never lands on `E:`. [PROPOSED] The implementation must refuse to write cohort data unless `/workspace/data` and `/workspace/artifacts` are mount points; check C13 verifies this.

### 9.2 Acquisition

Each resource has its own access gate (SPECIFICATION.md §4.4, M1); a missing permission gives `BLOCKED_DATA_ACCESS` for that branch. The executable procedure is [DATA_ACQUISITION_AGENTS_PROMPT.md](DATA_ACQUISITION_AGENTS_PROMPT.md) with `scripts/data/acquire.sh`; the table below is the reference. Open a shell in the container with `cxr bash`. `wget --ask-password` prompts for credentials, which never go into a script.

**Extraction rule [MEASURED 2026-09-26].**
- A failed `7z x`, `unzip` or `tar` run exits non-zero, but it can leave full-size corrupted output files (L25).
- So archives are extracted into a staging folder in the `cxr_data` volume and promoted only after a clean exit, as `acquire.sh` does. A rerun starts the staging afresh. Hashes are checked afterwards.
- Never extract or process image trees on a bind mount: `/archive` manages 188 small files/s, against 5,385 on a volume (D02).
- The CheXpert release is read, never extracted: S02 streams each zip once, in member order, from the read-only `/chexpert` mount. Large sequential reads ran at 37.5 MB/s through that mount and about 154 MB/s on the host [MEASURED 2026-10-15], so one container pass over the 471 GB takes about 3.5 hours.

| Resource | Access [ACTION-USER] | Fetch | Verify |
|---|---|---|---|
| PadChest-GR | BIMCV form; PadChest Research Use Agreement | `acquire.sh padchest` lists the B2DROP share from the access e-mail over public WebDAV (no credential for an unprotected share) and fetches `grounded_reports_20240819.json`, `master_table.csv.zip` and `PadChest_GR.zip.001`–`.037` to `/archive/padchest_gr`, with at most three simultaneous downloads (the server answers HTTP 429 to a fourth [MEASURED 2026-09-26]). It skips the prior studies. Extract in the container through staging (`acquire.sh padchest`): `7z x -aoa /archive/padchest_gr/PadChest_GR.zip.001 -o/workspace/data/restricted/padchest_gr/images.partial`, then promote to `images/` | Part count and sizes; `sha256sum` every file into the manifest |
| RSNA 2018 | RSNA terms of use | `acquire.sh open` fetches the public S3 files of the RSNA challenge page (adjudicated image zip, annotations JSON, mapping JSON, original single-reader set, terms PDFs) and the NIH `Data_Entry_2017_v2020.csv` from its direct NIH Box link to `/archive/rsna`; `acquire.sh finalize` extracts into `/workspace/data/restricted/rsna` | SHA-256; decode two landmark DICOMs and record the transfer syntax (Pillow is expected to suffice; otherwise the `jpeg-extra` group) |
| MIMIC-CXR-JPG 2.1.0, MIMIC-CXR 2.1.0 (reports), Chest ImaGenome 1.0.0, MS-CXR 1.1.0; optional MIMIC-IV (age) | PhysioNet credentialing, CITI training, DUA 1.5.0 per project | In the container, metadata and labels first: `cd /workspace/data/restricted/mimic && wget -N -c --user <physionet-user> --ask-password https://physionet.org/files/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-metadata.csv.gz`. JPGs only after the label-blind 2,000-patient manifest is frozen (M3): `wget -N -c -x -nH --cut-dirs=1 --user <physionet-user> --ask-password -i mimic_sample_urls.txt` | `sha256sum -c --ignore-missing SHA256SUMS.txt` |
| CheXmask 1.0.0 (CC BY 4.0) | None | `acquire.sh open` fetches `OriginalResolution/Padchest.csv`, `ChestX-Ray8.csv` and `MIMIC-CXR-JPG.csv` from `physionet.org` in that priority order. There is no anonymous AWS copy (not in `physionet-open`), and `physionet.org` served about 65 KB/s per connection [MEASURED 2026-09-26], so the 19.8 GB can take more than a day; the transfer resumes after any interruption | Compare with the SHA-256 values in `configs/source_bindings/chexmask.json` |

Archive the agreements and approved access scope under `/workspace/data/restricted/licenses_and_access/` and `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\licenses_and_access\` first (SPECIFICATION.md §4.4).

### 9.3 Backups

After each milestone, back up artifacts:

```powershell
cxr rsync -a --checksum /workspace/artifacts/ /archive/backups/artifacts/
```

For a dated snapshot of the restricted data volume:

```powershell
cxr sh -c "tar -C /workspace/data -czf /archive/backups/cxr_data_$(date +%F).tgz ."
```

Both targets are on BitLocker-protected `C:`, a different physical disk from Docker's `F:`. Never copy restricted data to cloud storage, except under the cloud-processing exception CPE-CXR-1 ([ADR-0004](adr/0004-v4-semantic-ready-network-and-cloud-compute.md) decision 10; [SOP-02](protocols/SOP-02_DATA_GOVERNANCE.md)): only derived training canvases and labels of PadChest-GR `train` and `validation_select`, in the named Modal volumes and the private Drive folder `MyDrive/cxr-audit/` used by the Colab L4 runtimes (ADR-0004 decision 35), plus the CheXpert-pretrained trunk weights (ADR-0004 decision 31). Backups, archives, sealed partitions, RSNA, MIMIC and CheXpert images and canvases never go to any cloud.

### 9.4 Security rules

- BitLocker on `F:` and `C:`.
- The containers publish no network ports.
- The `.dockerignore` whitelist keeps data out of images, and restricted data never appears on `E:`.
- No example images or report text in public artifacts (SPECIFICATION.md §14.5).

---

## 10. Runtime policies (SPECIFICATION.md §15.3 in the container)

1. **Precision and determinism.**
   - FP32 primary, with AMP only as a measured sensitivity.
   - `torch.use_deterministic_algorithms(True)`, `cudnn.deterministic = True`, `cudnn.benchmark = False`.
   - `PYTHONHASHSEED`, `CUBLAS_WORKSPACE_CONFIG` and thread counts from `configs/runtime.env`.
   - Seeded DataLoader workers (`worker_init_fn` plus a seeded `generator`); the epoch order is re-seeded per epoch, so a resumed run replays exactly.
   - A determinism `RuntimeError` is recorded and resolved with an exactly equivalent deterministic operation, never with `warn_only=True`. `cudnn.benchmark=True` is not reproducible even with deterministic algorithms (G07D: 4 distinct digests in 5 containers).
   - **Execution forms (PI decisions of 2026-09-26; reference implementation and self-check: `scripts/stress/deterministic_ops.py`):**
     1. **Subsampled downsample.** In the classifier and the detector backbone, each 1×1 stride-2 downsample convolution (`layer2`–`layer4`, block 0) is computed as a stride-2 subsample followed by a 1×1 stride-1 convolution sharing the same weights. It is the same map: forward outputs were bitwise identical with the ImageNet weights. It avoids cuDNN's slow deterministic dgrad for strided 1×1 convolutions, which carried 589 of 641 ms per training step. Deterministic training runs at 20.6 img/s instead of 8.1 (G07, X07).
     2. **Sorted RoIAlign backward.** In the detector, RoIAlign keeps torchvision's native forward and uses a backward that accumulates with `index_put_(accumulate=True)`. PyTorch implements that deterministically, by sorting and then segment-summing. torchvision's own backward raises under deterministic mode. Its pure-PyTorch fallback requires `torch.compile`, which does not support sm_61, and its eager form disagreed with the native op (E04, X06). The replacement agrees with the native gradient to 2.3 × 10⁻⁶ relative and repeats across containers. With form 1, detector training runs at 10.2 img/s (X08).
2. **100-image probe (M5), [PROPOSED] selection rule.** Try classifier candidates {16, 8, 4}, largest first. A candidate qualifies if all three hold:
   1. no out-of-memory error, where both `torch.cuda.OutOfMemoryError` and `RuntimeError: CUDA driver error: out of memory` count (the latter is what `expandable_segments` raises);
   2. peak reserved memory ≤ 90 % of the VRAM free at start;
   3. images/s ≥ 70 % of the next-smaller candidate's rate, which guards against memory spill.

   Use detector candidates {8, 4, 2, 1}. Record peak memory, throughput, projected wall time, scratch demand and the checkpoint path, then freeze the values for all seeds. The measured expectation is microbatch 8 for both models (§4.4). `configs/runtime.env` sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: with it, over-allocation fails cleanly at about 7.25 GiB instead of spilling into system RAM, while the verification digest and training speed stay unchanged (G05; 2026-09-26).
3. **Data pipeline.**
   - Fork-based DataLoader workers (the Linux default), `num_workers=6`, `persistent_workers=True`, `prefetch_factor=2–4`, 8 GB `/dev/shm`.
   - **`pin_memory=False`.** Pinned host memory works under WSL 2 (up to 8 GiB was allocated, G06), but it halved DataLoader throughput: 56 against 110 batches/s (P07).
   - Cache PadChest-GR canvases as float32 memory-mapped arrays in `/cache`, keyed by the split-manifest, preprocessing and code hashes, and verify equality with on-the-fly preprocessing on 20 images. The cache saves 120 decodes per training image and lifts extraction from 58 to 79 img/s.
   - Stream RSNA and MIMIC images.
4. **CPU parallelism.**
   - `joblib` with `n_jobs=8` and one BLAS thread per worker (`threadpoolctl`); 8 BLAS threads in the main process; record `threadpool_info()`.
   - Resampling jobs submit tasks of at least 50 replicates. A 9 ms replicate otherwise caps the 8-worker speed-up at 3.2× (P05).
   - Decompositions run in Float64 on the CPU, with one SVD per training fold reused across all λ and targets (§5.2 rule 11).
5. **Stability of the stack.**
   - Apply Docker Desktop, WSL (`wsl --update`), NVIDIA driver and Windows updates only between milestones, never during runs.
   - After any update, rerun check C3 on the host, checks C10–C14 (`docker compose run --rm cxr`), Appendix H and one isolated E02 pair (`docs/history/EXPERIMENT_EXECUTION_PLAN_v3.md` R10), and record the new versions.
   - Seeds 17, 23 and 42 must run on the same image identifier.
6. **Long-run hygiene.** Detached named containers; sleep disabled; Windows Update paused; temperature watched with the host's `nvidia-smi`; `docker system df` to watch disk use on `F:`. No UPS or other backup power exists, so every power cut is a sudden power loss (ADR-0004 decision 36; rule R9 of SOP-01 §5.4): S05 checkpoints every 15 minutes of training, verified by SHA-256, on `/ckpt`; S02, S11, S15 and S17 run as resumable units; the PI runs a safe stop before a scheduled cut and one resume command after power returns ([SOP-01](protocols/SOP-01_COMPUTE.md) §5.6).
7. **Monitoring.**

```powershell
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 5
```

```powershell
docker stats
```

Inside the container, `nvidia-smi` answers only a subset of queries.

8. **GPU isolation [MEASURED; PI decision of 2026-09-26].**
   - **The rule:** training, probes, matrix-A extraction and detector inference run one GPU job at a time, with no other GPU activity:
     - never two GPU containers at once;
     - browsers, games, video and 3-D tools closed;
     - GPU-accelerated windows (the Claude app, Docker Desktop) minimized.
   - **Before each GPU job,** `scripts/host/gpu_isolation_check.ps1` must exit with code 0 (its last line starts with `ISOLATED:`), and its output goes into the run's logs (§8.9).
   - **CPU work beside a GPU job:** the check fails while any container runs. CPU-only containers therefore start after the GPU job has started, and always with `-e CUDA_VISIBLE_DEVICES=` (§8.4). That includes data-acquisition containers.
   - **Evidence:**
     - A second GPU context changes the summation order of whole output tiles. Identical FP32 GEMMs gave 0 mismatches in 109,503 alone, and 7 in 87,500 with a second container; each mismatch spanned about 125 contiguous elements at rounding level (X01).
     - Two 600-image training runs diverged at random optimizer steps (3 and 14) while the desktop was live (E02, E03, X05).
     - The same pair matched bit for bit under isolation: matrix A, ridge and bootstrap hashes equal (`iso-20260926-1823`). The compositor's background share of the GPU (≤ 1–3 %) did not break reproducibility.
   - **Scope:** SPECIFICATION.md §14.3 claims deterministic replay only from the frozen matrices A onward. Isolation makes retraining on this host reproducible too; it does not widen the claim.

---

## 11. Qualification checklist (all must pass before M1 compute work)

| ID | Check | Command | Pass criterion |
|---|---|---|---|
| C1 | Windows build | `Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' \| Select DisplayVersion, CurrentBuild` | Build ≥ 22631 (measured: 26200) |
| C2 | WSL platform, no user distribution | `wsl --version`; `wsl --list --verbose` | WSL ≥ 2.1.5; only `docker-desktop` listed |
| C3 | Docker Desktop and back end | `docker version`; `docker info --format "{{.OperatingSystem}} \| {{.KernelVersion}}"` | Docker Desktop server; WSL 2 kernel (`…microsoft-standard-WSL2`) |
| C4 | Data disk location | `Get-ChildItem __PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\DockerDesktop` | Docker's virtual disk present on `F:` |
| C5 | BitLocker | `manage-bde -status F:` and `manage-bde -status C:` (administrator) | Protection on for both; `F:` Automatic Unlock enabled |
| C6 | Digest pins | `Select-String -Path Dockerfile -Pattern '@sha256:'` | Both `ARG` defaults pinned by digest |
| C7 | Build-context whitelist | `Get-Content .dockerignore` | Matches Appendix G |
| C8 | Line endings | `git ls-files --eol` | No `w/crlf` |
| C9 | Locked build | `docker compose build cxr` | Succeeds (`uv sync --locked`) |
| C10 | GPU stack in the container | `docker compose run --rm cxr` (Appendix D) | torch 2.14.0+cu126, torchvision 0.29.0+cu126, CUDA 12.6, and kernels this GPU can run (`kernels_for_this_gpu`: the wheels' `sm_60` code serves compute capability 6.1) |
| C11 | Determinism | Appendix D | Identical digests; no determinism `RuntimeError` |
| C12 | Data-loading workers and shared memory | Appendix D | 6 workers `ok`; `/dev/shm` ≥ 4 GiB |
| C13 | Volumes mounted | Appendix D | `/workspace/data`, `/workspace/artifacts`, `/cache` are mount points |
| C14 | FP32 policy and BLAS | Appendix D | Recorded |
| C15 | Repository tests | `docker compose run --rm cxr python -m pytest -q` | Registry tests pass; implementation tests skip cleanly |
| C16 | Storage | `Get-Volume -DriveLetter F, C` | ≥ 300 GB free on `F:` before data; ≥ 150 GB free on `C:` |
| C17 | Clean tree inside the container | Appendix D `git` field after committing | `"dirty": false` |
| C18 | Tag signing (Windows) | `git tag -s sign-check -m check; git tag -v sign-check; git tag -d sign-check` | "Good" signature |
| C19 | Environment manifest | Appendix D output in `artifacts/environment/verify.json`; Appendix H `host_facts.json` | Both saved; `"passed": true` |
| C20 | Replay archive | `Get-ChildItem __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\images` | Tarball of the frozen image present |

---

## 12. Ordered execution plan

| Step | Duration | Performed by |
|---|---|---|
| 1. Windows settings; BitLocker on `F:` (with auto-unlock) and `C:`; archive folders | 30–60 min, plus background encryption | [ACTION-USER] |
| 2. WSL platform only (`--no-distribution`), restart, `wsl --update` | 15–20 min | [ACTION-USER] |
| 3. `.wslconfig`; Docker Desktop install; data disk to `__PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\DockerDesktop`; settings | 20–30 min | [ACTION-USER] |
| 4. Commit this revision, convert the checkout to LF (§7.1), add the environment files (§7.2): **done on 2026-09-25** | — | agent |
| 5. Lock (§8.1); pin digests; build the image (≈ 3–4 GB download): **done on 2026-09-25** | 20–40 min | agent |
| 6. Qualification C1–C19; ImageNet weights; host facts: **done on 2026-09-25** (installation report); stress test on 2026-09-26 | 20–30 min | agent and user |
| 7. Archive the image to `C:` (C20): **done on 2026-09-25** | 5–10 min | agent |
| 8. Data access approvals and downloads (≈ 75 GB of archives) | days to weeks for approvals; 2–12 h of transfer | [ACTION-USER] |

Hands-on setup takes about half a working day, with no Linux distribution to install or maintain.

---

## 13. Risks and mitigations

| Risk | Effect | Mitigation |
|---|---|---|
| Newer PyTorch or CUDA pulled into the image | No Pascal kernels | Explicit `cu126` index; lock; digest-pinned bases; check C10 |
| Docker Desktop, WSL or driver auto-update | Environment drift mid-study | Updates off during runs; update between milestones; rerun C3, C10–C14 and an isolated E02 pair; record versions |
| CRLF files in the bind mount | Dirty tree (runs ineligible) and hash mismatch | `.gitattributes` and §7.1 re-checkout; checks C8 and C17 |
| Restricted data written outside volumes | Data on the code checkout or in an image | Volume overlay; C13 guard; `.dockerignore` whitelist |
| Default container shared memory | Data-loading workers crash | `shm_size: 8gb`; check C12 |
| Pinned memory under WSL 2 | Slower data loading (56 against 110 batches/s, P07) | `pin_memory=False` (§10.3) |
| Silent VRAM spill into system RAM | Throughput collapses without an error (1.58 img/s at microbatch 16, G05) | `expandable_segments:True` gives a clean out-of-memory error; probe speed guard (§10.2) |
| Deterministic mode raising or running slowly | No deterministic detector training; classifier at 8.1 img/s | Execution forms of §10.1 (X06–X08) |
| Docker Desktop crashes at start on leftover socket placeholders after a restart | Containers cannot run | `scripts/host/reset_docker_sockets.ps1`; never "Reset to factory defaults" (§6.4) |
| A failed archive extraction leaves full-size corrupted files | Silent data corruption on rerun | Staging and promotion in `acquire.sh`; post-extraction hash checks (§9.2) |
| Desktop sharing the GPU | Smaller microbatch | Close GPU-heavy applications; probe guard |
| Slow bind-mount I/O | Slow imports or scans of the repository | Only code is bind-mounted; data, caches and artifacts are in volumes |
| Docker licence | Non-compliant use | DEC-D1 eligibility confirmation |
| Disk exhaustion on `F:` | Failed runs | No disk limit exists under WSL 2 (§6.4). Check free space on `F:` (C16) and `docker system df` before each download and milestone; checkpoint policy (DEC-6) |
| Non-determinism between identical seeded runs. At installation, two digests differed once without a determinism error; the stress test traced this to concurrent GPU contexts (X01, E02, X05) | Seeds might not replay bitwise | GPU isolation (§10.8), confirmed by the isolated E02 repeat (bitwise). C11 counts as passed only after 5 consecutive passing verification runs (PI decision of September 25, 2026). The M5 probe repeats the determinism check on the real training loop, and any mismatch is recorded |
| Archive on the operating-system volume `C:` | A full `C:` destabilizes Windows; a Windows reset or reinstall could remove `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` | Check C16 (≥ 150 GB free on `C:`) before each download and milestone; never reset or reinstall Windows without first copying `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` elsewhere |
| Image rebuilt later with different content | Replay failure | Archived tarball (C20); digests; lock |
| Forced restart or sleep | Lost run time | Paused updates; sleep off; checkpoints; detached containers |
| Power cuts of up to about 8 hours a day; no backup power (ADR-0004 decision 36) | Sudden power loss: lost training time; possible damage to Docker Desktop's virtual disk on `F:` | S05 checkpoints every 15 minutes on the host NTFS folder `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-work\ckpt` (`/ckpt`), the newest verified one loaded on resume; resumable units for S02, S11, S15 and S17; a safe stop before scheduled cuts; completed weights copied to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` the same day; canvases rebuildable from the release archives; buffer days in the schedule (SOP-01 §5.6) |
| Git and container writing the index at the same time | Index conflicts | Do not run Windows Git operations while a container job runs Git commands |

---

## 14. Decisions

**Resolved in this revision:**

- **D18 kept.** Realized as a Docker Desktop Linux container (ADR-0003); protocol text updated.
- **LF line endings enforced** with `.gitattributes`.
- **`F:` dedicated** to Docker's data disk and the WSL swap. No Dev Drive is needed, because heavy I/O happens inside Docker's ext4 volumes.
- **Docker is the execution vehicle**, which settles v2's DEC-7.
- **Environment files added and committed** (§7.2), including `configs/runtime.env` as a configuration file frozen with the tag. This resolves DEC-5.
- **Archive on `C:`** (principal investigator, September 25, 2026). BitLocker could not open `D:` (§2.2), so archives, backups, image tarballs and host facts go to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`. That volume is encrypted with the TPM and sits on a different physical disk from Docker's `F:`.
- **Stress-test decisions** (principal investigator, September 26, 2026; stress report and [EXPERIMENT_EXECUTION_PLAN_v3.md](history/EXPERIMENT_EXECUTION_PLAN_v3.md)):
  1. GPU isolation for every GPU job (§10.8), confirmed by the isolated E02 repeat.
  2. The sorted-accumulation RoIAlign backward for the detector (§10.1).
  3. The subsampled 1×1 downsample execution form (§10.1), adopted after testing (2.5× faster, forward bitwise identical).
  4. `expandable_segments:True` against silent VRAM spill (§10.2; Appendix C); "Prefer No Sysmem Fallback" stays optional.
  5. `pin_memory=False` (§10.3); Float64 decompositions on the CPU (§5.2); measured budget in §4.
  6. `scripts/verify_environment.py` reads Git state with `--no-optional-locks`, and the stress suite's time model no longer takes G07's `channels_last` rate as the protocol rate.

**Open [DECISION]:**

- **DEC-D1 Docker licence.** Confirm your Docker Desktop licence eligibility (§6.4).
- **DEC-2 GPU.** Keep the GTX 1080 (default) or upgrade before M0 (§5.4).
- **DEC-3 RAM.** Optionally upgrade to 64 GB and raise `.wslconfig` `memory` to 48 GB.
- **DEC-4 Probe rule.** Adopt the rule in Section 10, item 2, or replace it, before M0.
- **DEC-6 Checkpoints.** Keep all (≈ 47 GB, archived to `C:`) or last plus best.
- **DEC-8 Code licence.** Resolved on 2026-10-14: MIT (`LICENSE`; `pyproject.toml` `license = "MIT"`).
- **DEC-D2 Python patch.** Resolved on 2026-09-25: `.python-version` pins CPython 3.12.14 (commit `0b2d903`); re-confirm at M0 (§8.1).

---

## 15. Cloud tiers (v4)

[ADR-0004](adr/0004-v4-semantic-ready-network-and-cloud-compute.md) (decisions 10–12, 31, 32, 35 and 36) adds two cloud tiers beside this workstation. The operating procedure is [SOP-01](protocols/SOP-01_COMPUTE.md); the data rules are [SOP-02](protocols/SOP-02_DATA_GOVERNANCE.md).

- **Modal** (workspace `radiukp`, environment `cxr`): the full-train fine-tunes (S06, S07) and the detector on an L40S, pinned with no fallback, in strict IEEE FP32 with TF32 disabled, under a $100 cumulative cap and paid from credits only (spend limit $0; decision 35).
- **Colab** (Google AI Pro): the cross-fitted fine-tunes (S08) and the hardware-bridge fits on an L4, pinned with no fallback, in strict IEEE FP32 with TF32 disabled, under the compute-unit guard, with epoch checkpoints in the private Drive folder `MyDrive/cxr-audit/` (decision 35); plus synthetic sandbox tests. It never holds CheXpert images or canvases, `validation_gate`, `test`, RSNA or MIMIC.
- **This workstation** keeps every row the encoders never saw, all A extraction, every CPU stage, MIMIC and the CheXpert pretraining (S05, strict FP32; CheXpert images never leave it). Since decision 36, X-ray GPU jobs may run at any hour the PC has power (HG-10 is a standing grant), and every workstation job survives a power cut (§10, item 6; SOP-01 §5.6).
- **One environment.** The same `uv.lock` and digest-pinned base images build the Docker image here and the Modal image, and the Colab runtimes install from the same lock. The cu126 wheels have no Blackwell kernels, so Blackwell GPUs are not used.
- The rules of this specification (§5.2, §10) bind the workstation. SOP-01 §5.4 lists which of them do not apply inside Modal containers.

---

## Appendix A. `pyproject.toml`

```toml
# CXR-TRANS-AUDIT execution environment (docs/EXECUTION_ENVIRONMENT_SPEC.md 3.0.0, Appendix A).
# Resolved into uv.lock by `docker compose run --rm lock`; installed into /opt/venv by the Dockerfile.
[project]
name = "cxr-audit"
version = "0.1.0.dev0"
description = "Research-only transition-matrix audit of a frozen chest-radiograph classifier (SPECIFICATION.md 3.0.0)"
requires-python = "==3.12.*"   # no readme field: the image's build context contains only the lock inputs
dependencies = [
    # GPU stack: last Pascal-capable release; resolved from the explicit cu126 index below
    "torch==2.14.0",
    "torchvision==0.29.0",
    # numerics and tables (Float64 linear algebra; Parquet via PyArrow with Snappy, §14.2)
    "numpy>=2.1",
    "scipy>=1.14",            # SVD, LSQR and LinearOperator (ETM), statistics
    "pandas>=2.2",
    "pyarrow>=17",
    "scikit-learn>=1.5",      # shift-audit logistic regression, reference metrics
    "statsmodels>=0.14.2",    # Wilson intervals, exact McNemar
    # pinned image decoders (§8.2)
    "pydicom>=3.0",
    "pillow>=10.4",
    # registry, schemas, provenance
    "pyyaml>=6.0.1",
    "jsonschema>=4.23",
    "safetensors>=0.4.5",
    # execution control and telemetry recorded in manifests
    "joblib>=1.4",
    "threadpoolctl>=3.5",
    "psutil>=6.0",
    "nvidia-ml-py>=12.560",
    # figures and progress reporting
    "matplotlib>=3.9",
    "tqdm>=4.66",
]

[project.optional-dependencies]
# Only if a mounted DICOM uses a transfer syntax that Pillow cannot decode (pylibjpeg-libjpeg is GPL-3.0).
jpeg-extra = ["pylibjpeg>=2.0", "pylibjpeg-libjpeg>=2.1"]

[dependency-groups]
dev = ["pytest>=8.3", "pytest-xdist>=3.6", "pytest-cov>=5.0", "ruff>=0.6", "mypy>=1.11"]
notebook = ["jupyterlab>=4.2", "ipykernel>=6.29"]

[tool.uv]
required-version = ">=0.12.18,<0.13"
python-preference = "only-managed"
environments = ["sys_platform == 'linux' and platform_machine == 'x86_64'"]
# The package lives in src/cxr_audit (src layout; build backend below). `package` stays false on purpose:
# `package = true` turns the lock's project source from `virtual` into `editable`, so uv.lock would have to be
# regenerated and `uv sync --locked` (Dockerfile, Modal image) would refuse the current lock. The code is
# importable without installing it: the container sets PYTHONPATH=/workspace/src, pytest uses pythonpath=["src"],
# the Modal image adds it with add_local_python_source("cxr_audit") and Colab installs the wheel from `uv build`.
# Flip to true only together with an intentional `docker compose run --rm lock` and a protocol amendment.
package = false

[build-system]   # used by `uv build` (wheel for the Colab install); not used by `uv sync` while package = false
requires = ["uv_build>=0.12.18,<0.13"]
build-backend = "uv_build"

[tool.uv.build-backend]
module-name = "cxr_audit"
module-root = "src"

[[tool.uv.index]]
name = "pytorch-cu126"   # for a Blackwell GPU (DEC-2 option C): pytorch-cu130 and .../whl/cu130
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu126" }]
torchvision = [{ index = "pytorch-cu126" }]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]

[tool.ruff.lint]
# EXE002 (executable bit without a shebang) is an artefact of the Windows host: files on the Docker Desktop bind
# mount appear as mode 0777 inside the container, so every .py file would be reported.
extend-ignore = ["EXE002"]
```

## Appendix B. `__PIXTRA_USER_PROFILE_VARIABLE_263451127E04__\.wslconfig`

```ini
# WSL 2 VM that runs Docker Desktop: 32 GB RAM host, 8 cores / 16 threads (raise memory to 48GB with 64 GB RAM)
[wsl2]
memory=20GB
processors=16
swap=16GB
swapFile=__PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\\WSL\\swap.vhdx
guiApplications=false
```

## Appendix C. `configs/runtime.env` (loaded by Compose `env_file`)

```ini
# Determinism (configs/study_v3.yaml) and fixed thread counts (replay boundary, SPECIFICATION.md §14.3)
PYTHONHASHSEED=0
CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=0
OMP_NUM_THREADS=8
OPENBLAS_NUM_THREADS=8
MKL_NUM_THREADS=8
NUMEXPR_NUM_THREADS=8
PYTHONUTF8=1
# Out-of-memory raises at about 7.25 GiB instead of silently spilling into system RAM (stress test G05, 2026-09-26)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

## Appendix D. `scripts/verify_environment.py`

```python
#!/usr/bin/env python3
"""Qualify the CXR-TRANS-AUDIT execution container (docs/EXECUTION_ENVIRONMENT_SPEC.md 3.0.0, checks C10-C14, C17, C19).

Default command of the Compose service `cxr`:
    docker compose run --rm cxr
which runs:
    python scripts/verify_environment.py --out artifacts/environment/verify.json --workers 6

Writes only an environment report and never reads cohort data. Exits with status 1 if a required check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

# cuBLAS requires this before CUDA initialises whenever deterministic algorithms are enabled.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402
from threadpoolctl import threadpool_info  # noqa: E402

# Update these if DEC-2 selects a Blackwell GPU (cu130 lock).
EXPECTED = {"python": (3, 12), "torch": "2.14.0", "torchvision": "0.29.0", "cuda": "12.6"}
REQUIRED_MOUNTS = ("/workspace", "/workspace/data", "/workspace/artifacts", "/cache")


class TinyDataset(torch.utils.data.Dataset):
    """Top-level dataset whose items are large enough to pass through /dev/shm between workers."""

    def __len__(self) -> int:
        return 64

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.full((3, 256, 256), float(index))


def cpu_name() -> str | None:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            return next((ln.split(":", 1)[1].strip() for ln in fh if ln.startswith("model name")), None)
    except OSError:
        return None


def shm_gib() -> float | None:
    try:
        stat = os.statvfs("/dev/shm")
        return round(stat.f_frsize * stat.f_blocks / 2**30, 2)
    except OSError:
        return None


def git_state(repo: str = "/workspace") -> dict:
    if shutil.which("git") is None:
        return {"available": False}
    head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    # --no-optional-locks: never refresh .git/index from inside the container (env §13, concurrent Git writers).
    status = subprocess.run(["git", "--no-optional-locks", "-C", repo, "status", "--porcelain"],
                            capture_output=True, text=True, check=False)
    return {
        "commit": head.stdout.strip() or None,
        "dirty": bool(status.stdout.strip()),
        "error": (head.stderr or status.stderr).strip() or None,
    }


def nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    query = "--query-gpu=name,driver_version,memory.total,memory.used,compute_cap"
    out = subprocess.run([exe, query, "--format=csv,noheader"], capture_output=True, text=True, check=False)
    return (out.stdout or out.stderr).strip()


def force_ieee_fp32() -> str:
    """Make FP32 mean IEEE FP32 on Ampere and newer GPUs; a no-op on Pascal, which has no TF32.

    Uses either the fp32_precision API (PyTorch >= 2.9) or the legacy allow_tf32 flags, never both.
    """
    if hasattr(torch.backends.cudnn, "conv") and hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        return "fp32_precision=ieee"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return "allow_tf32=False"


def kernels_for(major: int, minor: int, arch_list: list[str]) -> bool:
    """True if the wheel ships GPU code this device can run.

    CUDA binaries for sm_XY run on devices of the same major version X with minor >= Y, so the cu126
    wheels' sm_60 code serves compute capability 6.1 (GTX 1080). Architecture-specific targets such as
    sm_90a run only on their exact capability.
    """
    for arch in arch_list:
        if not arch.startswith("sm_"):
            continue
        code = arch[3:]
        digits = code.rstrip("af")
        if len(digits) < 2 or not digits.isdigit():
            continue
        arch_major, arch_minor = int(digits[:-1]), int(digits[-1])
        if arch_major == major and (arch_minor == minor if digits != code else arch_minor <= minor):
            return True
    return False


def train_digest(seed: int, steps: int = 2) -> str:
    """SHA-256 of ResNet-50 parameters after seeded FP32 training steps at 512 px."""
    torch.manual_seed(seed)
    model = torchvision.models.resnet50(weights=None, num_classes=4).cuda().train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    x = torch.rand(2, 3, 512, 512, device="cuda")
    y = (torch.rand(2, 4, device="cuda") > 0.5).float()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        torch.nn.functional.binary_cross_entropy_with_logits(model(x), y).backward()
        opt.step()
    digest = hashlib.sha256()
    for p in model.parameters():
        digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def dataloader_workers(workers: int) -> str:
    """Start workers as the pipeline will; a failure here usually means /dev/shm is too small."""
    try:
        loader = torch.utils.data.DataLoader(TinyDataset(), batch_size=8, num_workers=workers)
        items = sum(int(batch.shape[0]) for batch in loader)
        return f"ok: {items} items through {workers} workers"
    except (OSError, RuntimeError) as exc:
        return f"failed: {exc}"


def synthetic_throughput(batch: int, iters: int = 10) -> float | str:
    """Synthetic training images/s at 512 px: a planning signal, not the M5 probe."""
    try:
        model = torchvision.models.resnet50(weights=None, num_classes=4).cuda().train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.rand(batch, 3, 512, 512, device="cuda")
        y = torch.zeros(batch, 4, device="cuda")
        for i in range(iters + 2):
            if i == 2:
                torch.cuda.synchronize()
                start = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.binary_cross_entropy_with_logits(model(x), y).backward()
            opt.step()
        torch.cuda.synchronize()
        return round(batch * iters / (time.perf_counter() - start), 1)
    except torch.cuda.OutOfMemoryError:
        return "out_of_memory"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", help="write the JSON report to this path")
    parser.add_argument("--workers", type=int, default=6, help="DataLoader workers to test (0 = skip)")
    parser.add_argument("--bench", type=int, default=0, metavar="BATCH", help="add a synthetic throughput figure")
    args = parser.parse_args()

    report: dict = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "kernel": platform.release(),
        "in_container": os.path.exists("/.dockerenv"),
        "host": {
            "cpu": cpu_name(),
            "logical_cpus": os.cpu_count(),
            "ram_gib": round(psutil.virtual_memory().total / 2**30, 1),
            "swap_gib": round(psutil.swap_memory().total / 2**30, 1),
            "shm_gib": shm_gib(),
        },
        "mounts": {path: os.path.ismount(path) for path in REQUIRED_MOUNTS},
        "git": git_state(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "nvidia_smi": nvidia_smi(),
        "blas": threadpool_info(),
        "env": {k: os.environ.get(k) for k in (
            "PYTHONHASHSEED", "PYTHONUTF8", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS",
            "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF")},
    }
    checks: dict[str, bool] = {
        "python_3_12": sys.version_info[:2] == EXPECTED["python"],
        "linux": platform.system() == "Linux",
        "in_container": report["in_container"],
        "volumes_mounted": all(report["mounts"].values()),
        "shm_at_least_4_gib": (report["host"]["shm_gib"] or 0) >= 4,
        "torch_version": torch.__version__.split("+")[0] == EXPECTED["torch"],
        "torchvision_version": torchvision.__version__.split("+")[0] == EXPECTED["torchvision"],
        "cuda_runtime": (torch.version.cuda or "").startswith(EXPECTED["cuda"]),
        "cuda_available": torch.cuda.is_available(),
    }
    if args.workers > 0:
        report["dataloader"] = dataloader_workers(args.workers)
        checks["dataloader_workers"] = report["dataloader"].startswith("ok")
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        report.update({
            "device": props.name,
            "capability": f"{major}.{minor}",
            "total_memory_gib": round(props.total_memory / 2**30, 2),
            "arch_list": torch.cuda.get_arch_list(),
            "fp32_policy": force_ieee_fp32(),
        })
        checks["kernels_for_this_gpu"] = kernels_for(major, minor, torch.cuda.get_arch_list())
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            first, second = train_digest(17), train_digest(17)
            checks["deterministic_training_step"] = first == second
            report["determinism_digest"] = first
        except RuntimeError as exc:  # an operation without a deterministic CUDA implementation
            checks["deterministic_training_step"] = False
            report["determinism_error"] = str(exc)
        report["peak_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        if args.bench:
            report["synthetic_images_per_s"] = synthetic_throughput(args.bench)
    report["checks"] = checks
    report["passed"] = all(checks.values())
    text = json.dumps(report, indent=2, default=str)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
```

## Appendix E. `Dockerfile`

```dockerfile
# syntax=docker/dockerfile:1
# CXR-TRANS-AUDIT execution image (docs/EXECUTION_ENVIRONMENT_SPEC.md 3.0.0; Decision D18; ADR-0003).
# Before M0, pin both defaults as name:tag@sha256:<digest> using:
#   docker buildx imagetools inspect ubuntu:24.04
#   docker buildx imagetools inspect ghcr.io/astral-sh/uv:0.12.18
ARG UBUNTU_IMAGE=ubuntu:24.04@sha256:008173c23f95b170204355c12626cb5a965d779a7e1283b09e9cffbb1bf33ca3
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.12.18@sha256:3adc3706091ce7c2fe595e669628caedd6d951551b92b258b7e7dbe06d9440bc

FROM ${UV_IMAGE} AS uv

FROM ${UBUNTU_IMAGE} AS base
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    TZ=Etc/UTC \
    UV_PYTHON_INSTALL_DIR=/opt/uv/python \
    UV_PYTHON_PREFERENCE=only-managed \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_LINK_MODE=copy \
    UV_CACHE_DIR=/cache/uv \
    TORCH_HOME=/cache/torch \
    PYTHONPATH=/workspace/src
ENV PATH=/opt/venv/bin:$PATH
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      ca-certificates curl wget aria2 git git-lfs p7zip-full unzip pigz pv jq rsync time poppler-utils \
 && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
RUN uv python install 3.12 \
 && git config --system --add safe.directory /workspace \
 && git config --system core.autocrlf false
WORKDIR /workspace

FROM base AS env
COPY pyproject.toml uv.lock .python-version /opt/project/
RUN --mount=type=cache,target=/cache/uv \
    cd /opt/project && uv sync --locked --no-install-project
```

## Appendix F. `compose.yaml`

```yaml
# CXR-TRANS-AUDIT execution project for Docker Desktop (docs/EXECUTION_ENVIRONMENT_SPEC.md 3.0.0; ADR-0003).
name: cxr-audit

x-workspace: &workspace
  env_file:
    - configs/runtime.env
  working_dir: /workspace
  init: true
  volumes:
    - type: bind
      source: .
      target: /workspace
    - type: volume
      source: cxr_data
      target: /workspace/data
    - type: volume
      source: cxr_artifacts
      target: /workspace/artifacts
    - type: volume
      source: cxr_cache
      target: /cache
    - type: bind
      source: __PIXTRA_DRIVE_ROOT_82179DA17054__/cxr-archive
      target: /archive
    # CheXpert-v1.0 release (ADR-0004 decisions 31 and 33): four batch zips plus label files, read in place by S02
    - type: bind
      source: __PIXTRA_DRIVE_ROOT_4EAC808749FA__/cxr-chexpert
      target: /chexpert
      read_only: true

services:
  lock:
    <<: *workspace
    build:
      context: .
      target: base
    image: cxr-audit-base:local
    command: ["uv", "lock"]

  cxr:
    <<: *workspace
    build:
      context: .
      target: env
    image: cxr-audit-env:local
    shm_size: "8gb"
    ulimits:
      memlock: -1
      stack: 67108864
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    command: ["python", "scripts/verify_environment.py", "--out", "artifacts/environment/verify.json", "--workers", "6"]

volumes:
  cxr_data:
  cxr_artifacts:
  cxr_cache:
```

## Appendix G. `.dockerignore`

```text
# Whitelist: the image needs only the dependency definition.
# Code is bind-mounted and data lives in volumes, so nothing else may enter the build context.
*
!pyproject.toml
!uv.lock
!.python-version
```

## Appendix H. Host facts recorder (PowerShell 7; run after installation, at M0, at M5 and after any update)

```powershell
$facts = [ordered]@{
    recorded_utc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    windows      = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion' | Select-Object DisplayVersion, CurrentBuild, UBR
    wsl          = ((wsl --version | Out-String) -replace "`0", '').Trim()
    docker       = docker version --format '{{json .}}' | ConvertFrom-Json
    nvidia       = nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv,noheader
    image_id     = docker image inspect cxr-audit-env:local --format '{{.Id}}'
}
$facts | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\environment\host_facts.json
```

## Appendix I. Commands used for the inventory (re-run to re-audit)

```powershell
Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors, VirtualizationFirmwareEnabled
Get-CimInstance Win32_PhysicalMemory | Select-Object Manufacturer, PartNumber, Capacity, ConfiguredClockSpeed
Get-PhysicalDisk | Select-Object DeviceId, FriendlyName, MediaType, BusType, Size; Get-Volume | Where-Object DriveLetter
Get-ChildItem -Force __PIXTRA_DRIVE_ROOT_D7FE3EFA590F__\; Get-ChildItem -Force __PIXTRA_DRIVE_ROOT_4EAC808749FA__\
(Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion') | Select-Object DisplayVersion, CurrentBuild, UBR
git config --show-origin --get-all core.autocrlf; git ls-files --eol
nvidia-smi; wsl --status; winget show --id Docker.DockerDesktop --exact --source winget
```

## Appendix J. Sources checked on 2026-09-24 and 2026-09-25

- Docker Desktop for Windows (system requirements, WSL ≥ 2.1.5, installer flags): https://docs.docker.com/desktop/setup/install/windows-install/
- Docker Desktop settings (disk image location, `.wslconfig` limits, Resource Saver, updates): https://docs.docker.com/desktop/settings-and-maintenance/settings/
- Docker Desktop GPU support: https://docs.docker.com/desktop/features/gpu/ ; Compose GPU reservations: https://docs.docker.com/compose/how-tos/gpu-support/
- Docker Desktop licence terms: https://docs.docker.com/subscription/desktop-license/
- `uv` in Docker: https://docs.astral.sh/uv/guides/integration/docker/ ; PyTorch integration: https://docs.astral.sh/uv/guides/integration/pytorch/ ; `--torch-backend=auto` issue: https://github.com/astral-sh/uv/issues/14742
- PyTorch shared memory in containers (README): https://github.com/pytorch/pytorch/blob/main/README.md
- PyTorch compatibility matrix: https://github.com/pytorch/pytorch/blob/main/RELEASE.md ; CUDA 12.6 end notice (2026-09-04): https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432 ; PyTorch 2.14 release blog: https://pytorch.org/blog/pytorch-2-14-release-blog/ ; wheel index: https://download.pytorch.org/whl/cu126/torch/
- PyTorch determinism: https://docs.pytorch.org/docs/2.14/generated/torch.use_deterministic_algorithms.html ; https://docs.pytorch.org/docs/stable/notes/randomness.html
- PyTorch CUDA memory management (`PYTORCH_CUDA_ALLOC_CONF`, `expandable_segments`): https://docs.pytorch.org/docs/stable/notes/cuda.html ; torchvision RoIAlign and its compiled fallback (`torchvision/ops/roi_align.py`, 0.29.0, read in the image on 2026-09-26): https://github.com/pytorch/vision/blob/main/torchvision/ops/roi_align.py
- CUDA on WSL (Pascal and later; limitations): https://docs.nvidia.com/cuda/wsl-user-guide/index.html ; WSL commands and configuration: https://learn.microsoft.com/en-us/windows/wsl/basic-commands ; https://learn.microsoft.com/en-us/windows/wsl/wsl-config
- NVIDIA R580 as the last Pascal branch: https://nvidia.custhelp.com/app/answers/detail/a_id/5706/ ; https://www.phoronix.com/news/NVIDIA-580-Linux-Driver-Last-HW
- Hyper-V GPU partitioning (Windows Server 2025): https://learn.microsoft.com/en-us/windows-server/virtualization/hyper-v/gpu-partitioning
- ASUS PRIME X470-PRO CPU support: https://www.asus.com/supportonly/prime%20x470-pro/helpdesk_cpu/
- Datasets: https://physionet.org/content/chexmask-cxr-segmentation-data/1.0.0/ ; https://physionet.org/content/mimic-cxr-jpg/2.1.0/ ; https://www.rsna.org/rsnai/ai-image-challenge/rsna-pneumonia-detection-challenge-2018
- RTK: https://github.com/rtk-ai/rtk/blob/develop/INSTALL.md ; Benjamin-Plus: https://github.com/JetBrains/benjamin-plus-skill
