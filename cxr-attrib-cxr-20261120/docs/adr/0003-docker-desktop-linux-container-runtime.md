# ADR-0003: Execution host and runtime realization: a Linux container on Docker Desktop

**Status:** accepted, September 25, 2026 (pre-freeze). **Relates to:** Decisions D3 and D18 of [SPECIFICATION.md](../../SPECIFICATION.md) 3.0.0, both unchanged. **Details:** [docs/EXECUTION_ENVIRONMENT_SPEC.md](../EXECUTION_ENVIRONMENT_SPEC.md) 3.0.0.

## Context

D18 binds Linux or WSL2, Python 3.12, a `uv` lockfile and an optional Docker image pinned by digest. The investigator's workstation runs Windows 11 Pro with one NVIDIA GeForce GTX 1080 (8 GB, compute capability 6.1). The investigator does not want to install or maintain a Linux distribution. Two alternatives were declined:

- WSL 2 with an Ubuntu distribution (environment specification 1.0.0).
- Windows-native execution (environment specification 2.0.0), which would have required changing D18.

## Decision

Keep D18.

- **Execution.** The pipeline runs inside a Linux container built from the committed `uv.lock`. Its base images (Ubuntu 24.04 and `uv` 0.12.18) are pinned by digest. It is run by Docker Desktop's WSL 2 back end, which Docker installs and manages.
- **GPU.** The container reaches the GPU through Docker Desktop's GPU paravirtualization (`--gpus all`).
- **Storage.** Code is bind-mounted from the Windows checkout. Cohort data, caches and artifacts live in Docker named volumes inside Docker's virtual disk on the dedicated NVMe drive `F:`. Release archives and backups go to a BitLocker-protected folder, `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`, on a different physical disk from `F:`. *Amended September 25, 2026 (before the freeze):* the plan named `D:`, but BitLocker could not open that volume during installation, so the principal investigator moved the archive to `C:` (environment specification §2.2, §14).
- **Hosts.** The Windows 11 workstation becomes the execution host, within D3, and remains the authoring host.

## Consequences

- The GTX 1080 fixes the deep-learning stack at `torch 2.14.0+cu126` and `torchvision 0.29.0+cu126`, the last releases with CUDA 12.x wheels. It also keeps the Windows driver on the R580 branch, the last one supporting Pascal.
- Every manifest records the image identifier, the base-image digests, the Docker Desktop, WSL and kernel versions and the Windows driver version (SPECIFICATION.md §14.2). Deterministic replay is claimed from the frozen matrices A onward (replay boundary, §14.3). *Amended September 26, 2026:* on this host, retraining reruns bitwise only under GPU isolation, with no concurrent GPU activity; the stress test showed that a second GPU context changes summation order. GPU jobs therefore run one at a time, and two exactly equivalent deterministic execution forms make deterministic training practical on the GTX 1080 (environment specification §10.1, §10.8; `docs/history/EXPERIMENT_EXECUTION_PLAN_v3.md`).
- The repository is checked out with LF line endings (`.gitattributes`), so frozen-file hashes and dirty-tree checks agree between Windows and the container.
- WSL 2 limits apply inside the container: restricted pinned memory and incomplete `nvidia-smi` queries. *Amended September 26, 2026:* the stress test measured pinned memory halving data-loader throughput (P07), so data loaders use `pin_memory=False` (environment specification §10.3).
- Docker Desktop's subscription terms apply. The investigator confirms eligibility; the free categories include personal, education and small-business use.
- Docker Desktop, WSL, NVIDIA driver and Windows updates are applied only between milestones, followed by the environment qualification.
- Environment specifications 1.0.0 (WSL 2 distribution) and 2.0.0 (Windows native) remain under `docs/history/` as documented alternatives.
