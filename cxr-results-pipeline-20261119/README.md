# transition-matrix-x-ray (CXR-TRANS-AUDIT)

A research-only, post-hoc audit of chest-radiograph classifiers. A purpose-built network's frozen latent representation is mapped by a leakage-controlled linear transition into a typed radiographic description (opacity phenotype, laterality, zones, box and mask geometry, associated findings). That description is discretized into named predicates, and the study's **headline deliverable** is a legible **production rulebook** for every audited head: an ordered list of at most 12 IF–THEN rules plus an explicit default rule, each rule labelled with a certification tier (CERTIFIED, PROVISIONAL or UNCERTIFIED) assigned on a held-out validation split.

- **Models (v4):** a 2×2 factorial of backbones {ConvNeXt-Tiny, ResNet-50} × bottlenecks {spatial grid, global average pooling}, each pretrained on CheXpert and fine-tuned on PadChest-GR. The primary model is `cnxt_grid`; `rn50_gap` is the version-3 comparator. `rn50_gap_v3ref`, the literal version-3 encoder (ImageNet-only), is a descriptive reference.
- **Cohorts:** PadChest-GR (development and internal test), RSNA (external test), and a 2,000-patient MIMIC-CXR sample (external test, deferred until PhysioNet access). CheXmask is an auxiliary mask tier; CheXpert is a pretraining-only source.
- **Not a diagnostic device.** Outputs are audit artifacts, never clinical decisions.

## Status

- The v4 design is settled ([ADR-0004](docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md)); `SPECIFICATION.md` 4.0.0 is drafted for the PI's review on branch `v4/restructure`.
- The package `src/cxr_audit/` and the configuration overlay `configs/v4/` are being built.
- Nothing has been executed beyond the pilot on the PadChest-GR train split. The validation and test partitions and RSNA have never been unblinded; MIMIC has never been accessed.
- The next step is in [`docs/knowledge_base/00_SESSION_START.md`](docs/knowledge_base/00_SESSION_START.md).

## Authoritative documents

| Document | Role |
|---|---|
| [`SPECIFICATION.md`](SPECIFICATION.md) 4.0.0 | The research design |
| [ADR-0004](docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md) | Binding v4 decisions and the implementation contract (stage, cell, seed, config, cloud and freeze names) |
| [`docs/protocols/`](docs/protocols/README.md) | Operating procedures SOP-01 to SOP-07: compute, data governance, MIMIC activation, freezes and preregistration, run provenance, execution sequence, manuscript bundle |
| [`docs/knowledge_base/00_SESSION_START.md`](docs/knowledge_base/00_SESSION_START.md) | Session start: state, reading order, non-negotiables, human gates, progress log |
| [`CONTEXT.md`](CONTEXT.md) | The fixed vocabulary |
| [`docs/EXECUTION_ENVIRONMENT_SPEC.md`](docs/EXECUTION_ENVIRONMENT_SPEC.md), [ADR-0003](docs/adr/0003-docker-desktop-linux-container-runtime.md) | The workstation's digest-pinned Docker Desktop container |
| [`protocol/amendments.md`](protocol/amendments.md) | The only place where a frozen value may change |
| [`CLAUDE.md`](CLAUDE.md) = [`AGENTS.md`](AGENTS.md) | Short guide for coding agents |

Earlier versions (SPECIFICATION 2.0.0 and 3.0.0, the two original strategy drafts, the v3 execution plan, environment specifications 1.0.0 and 2.0.0) are kept in `docs/history/` for provenance.

## Repository layout

| Path | Contents |
|---|---|
| `src/cxr_audit/` | The package and its single CLI, `python -m cxr_audit.cli <stage>` (being built) |
| `configs/` | Frozen protocol values: the v3 base files and the v4 overlay `configs/v4/`; `configs/source_bindings/` holds the dataset release bindings |
| `registry/` | Machine-readable semantic registry, reason codes, pattern templates, estimator-to-partition registry |
| `protocol/` | Amendments log and freeze records |
| `docs/protocols/` | Operating procedures |
| `docs/knowledge_base/` | Session-start page |
| `docs/adr/`, `docs/history/` | Decision records; archived versions |
| `cloud/` | Modal and Colab support and the two ledgers (`modal_ledger.csv` for Modal data and costs, `colab_ledger.csv` for Colab and Drive data events, waves, fits and sandbox sessions) |
| `notebooks/` | Colab notebooks for synthetic sandbox tests and, only if the S00 Colab CLI test fails, the code-only notebooks for the S08 cross-fitted fine-tunes on the L4, which the agent generates and the PI runs without editing (ADR-0004 decisions 35 and 36); CheXpert pretraining runs on the workstation (decision 31) |
| `scripts/` | Host checks (`scripts/host/`), data acquisition (`scripts/data/`), stress-test tooling (`scripts/stress/`) |
| `tests/` | Tests, rewritten against `cxr_audit` |
| `pilot/` | **Frozen** pilot batch: code, tests, run log and aggregate results behind the BAITmp-2026 conference paper; never edited |
| `manuscript/` | The conference paper (`manuscript/conference/`) and, later, the journal paper |
| `sources/` | The six methodological source papers |
| `pyproject.toml`, `uv.lock`, `Dockerfile`, `compose.yaml` | The single locked environment used on the workstation, Modal and Colab |

Restricted cohort data, canvases, checkpoints and per-image matrices are never in this repository; they live in Docker volumes on the workstation, in `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` and, for the S05 checkpoints, in `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-work\ckpt` (ADR-0004 decision 36).

## Where to start

Read [`docs/knowledge_base/00_SESSION_START.md`](docs/knowledge_base/00_SESSION_START.md), then [SOP-06](docs/protocols/SOP-06_EXECUTION_SEQUENCE.md) for the stage sequence S00–S20 and the human gates.

## Data governance

Only derived training canvases and labels of PadChest-GR `train` and `validation_select` may be processed in the cloud (exception CPE-CXR-1: Modal, Colab L4 runtimes and one private Drive folder; ADR-0004 decision 35). CheXpert images and canvases stay on the workstation; only the CheXpert-pretrained weights go to Modal and the Drive folder, and they and every model fine-tuned from them are never published (ADR-0004 decision 31). The sealed partitions, RSNA and MIMIC never leave the workstation, and no restricted data are ever sent to an LLM service ([SOP-02](docs/protocols/SOP-02_DATA_GOVERNANCE.md)). Access is governed by the PadChest Research Use Agreement, the RSNA terms of use, the PhysioNet credentialed data use agreements, the CheXpert research use agreement, and CC BY 4.0 for CheXmask.

## Licence

The code is released under the MIT licence (`LICENSE`; PI decision DEC-8 of 14 October 2026). The licence covers the code only: no data are distributed with this repository, the datasets stay under their own agreements, and no trained weights are released.

## Dates

Target: submission no later than **30 November 2026**; each stage starts when its predecessor's checks pass, and the full scope takes precedence over the date. MIMIC is optional for this paper (access cut-off **6 November 2026**, otherwise a follow-up paper). Outer bound: the *Journal of Imaging* Special Issue deadline, **29 June 2027**.
