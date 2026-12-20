# CXR-TRANS-AUDIT: unified implementation specification

## 0. Document control and non-negotiable execution rules

**Specification version:** 4.0.0. **Decision date:** October 14, 2026. **Status:** approved by the PI at HG-8 (28 October 2026); frozen by the signed tag `protocol-v4.0.0` plus an embargoed OSF registration (Freeze 1). No confirmatory experiment has been executed; the only executed chest X-ray experiments are the development-stage cross-fitted runs on the PadChest-GR train split recorded in `pilot/` (September 28–30, 2026). **Supersedes:** `SPECIFICATION.md` 3.0.0 (September 24, 2026; never tagged), archived verbatim as `docs/history/SPECIFICATION_v3.0.0.md`. Version 3.0.0 superseded 2.0.0 (`docs/history/SPECIFICATION_v2.0.0.md`), which superseded the two strategy drafts now archived as `docs/history/AGENTS_strategy_draft_PadChest-RSNA.md` (PadChest-GR/RSNA, 1.0.0) and `docs/history/CLAUDE_strategy_draft_VinDr-MIMIC.md` (VinDr-CXR/MIMIC-CXR). Where any passage in an archived document conflicts with this document, this document controls the research design; the root `AGENTS.md` and `CLAUDE.md` are short agent guides, not protocols. **Intended users:** the principal investigator and research-engineering agents implementing the study end to end. **Intended use:** retrospective, research-only auditing of frozen chest-radiograph classifiers' representations and of the production rules derived from them; not diagnosis, triage, treatment selection, or patient management.

**Provenance of this version.** Version 4.0.0 implements every decision of ADR-0004 (`docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md`): decisions 1–17 were settled in a structured design interview with the principal investigator on October 14, 2026, and decisions 18–21 (D36–D39, the production rulebook) by the PI's instruction of the same day that version 4.0.0 must produce a legible rulebook of production rules (Appendix B). They follow the September pilot on the PadChest-GR train split (`pilot/RESULTS.md`), which showed four things: the pooled 2048-d ResNet-50 vector did not encode position (primary geometry estimand ρ = −0.043, 95 % CI −0.074 to −0.015; under the amended gate the primary geometry rulebook was empty in every fold); fit-row diagnostics were grossly optimistic (core-head AUROC 0.997 on encoder-training rows versus 0.780 held out); with ImageNet initialization and 3,185 training studies the classifier was modest (held-out core-head AUROC 0.767); and the full mandatory 3.0.0 compute fits in about 7–12 GTX-1080 hours. Version 4.0.0 therefore makes a purpose-built, semantics-ready network the primary audited model, keeps the 3.0.0 encoder design as a mandatory comparator so that the pilot's negative finding is also tested on sealed data, and replaces the possibility of an empty rulebook by a guaranteed, tier-certified production rulebook. The changes were informed by train-split data only, with `validation_select`, `validation_gate`, test, RSNA and MIMIC sealed, so they are not post hoc. Everything that ADR-0004 does not change — cohorts, partitions, registry contents, the estimand definitions, the WEDD, rough-set and routing components of the rule policy, the statistics and sealing — carries over from 3.0.0 unchanged; the change summary below lists the changes and Section 2.5 the 3.0.0 errata fixed here. Version 3.0.0 was produced by (i) a complete re-reading of the six methodological source papers with page-referenced fact sheets, (ii) a primary-source fact check of every dataset, standard, journal and implementation claim inherited from version 2.0.0, and (iii) a structured design interview with the principal investigator in which twenty-one decisions were put as explicit options with a recommended default and settled one branch at a time (Appendix A). The decision ledger is Section 0.2. Every decision in the ledger is binding; every fact correction from (i) and (ii) is applied in place and listed in Section 2.3.

**Labels used throughout.** **[INHERITED]** marks a mechanism supported by the six supplied papers; **[VERIFIED]** marks a publicly documented fact confirmed against a primary source on September 24, 2026 or, for facts added in version 4.0.0, on October 14, 2026 (Section 19 states the verification status of each source); **[PROPOSED]** marks the chest X-ray adaptation specified here; **[BLOCKED]** marks an artifact that requires unavailable data, permissions or compute. **[PRESPEC]** marks a numerical setting that must be copied into `configs/` and frozen before any held-out evaluation; such values are engineering settings, not validated clinical cutoffs and not promised results. Unmarked engineering prescriptions are proposed decisions.

**Cohorts.** (Amended October 13, 2026: external test B is deferred and `BLOCKED_DATA_ACCESS`; see §4.6, which takes precedence over the text below. Amended October 14, 2026 by Decision D25: CheXpert-v1.0-small is admitted as a pretraining-only source; amended the same day by Decision D49: the source is the full-resolution CheXpert-v1.0 release, because CheXpert-v1.0-small is no longer distributed, and its images stay on the workstation. Status October 21, 2026: external test B was returned to this paper on October 20, 2026; see §4.6.) The three image cohorts are **PadChest-GR** (development and internal testing), the **RSNA Pneumonia Detection Challenge annotated release** (external test A) and **MIMIC-CXR** (external test B: a fixed 2,000-patient label-blind probability sample plus a separately reported MS-CXR selected-positive overlap stratum). MIMIC-CXR-JPG, the parent reports, Chest ImaGenome and MS-CXR annotate or re-encode MIMIC images; they are not additional image cohorts. **CheXmask** is admitted as an **auxiliary algorithmic layer** (lung and heart masks with a published quality index) for all three cohorts; it is not a study cohort, never enters the classifier input, and only feeds a clearly labelled secondary evidence tier. **CheXpert-v1.0** (Stanford AIMI; the full-resolution release, D49) is admitted only as a **pretraining source** for the backbones (§8.1.3): it is never evaluated, never enters A, B or T, is not a study cohort, and shares no patients with PadChest-GR, RSNA or MIMIC. This amends the 3.0.0 sentence that excluded "CheXpert as an image cohort"; CheXpert remains excluded as a study or evaluation cohort. No other parent-cohort images, VinDr-CXR, other mask datasets, or chest-X-ray-pretrained weights of undocumented provenance may be added. ImageNet initialization is general-purpose model initialization, not a chest X-ray cohort; the CheXpert-pretrained weights are produced by this project and enter the study as hashed input artifacts with documented provenance.

**Agents MUST** preserve source labels, uncertainty, annotation omissions, identifiers, partition boundaries and explicit failures. **Agents MUST NOT** manufacture patient data, semantic values, rules, clinical thresholds, external compatibility, access permissions or results; recruit clinicians; request new radiology annotations; or represent existing public annotations as a new clinical validation study. No generated report, synthetic image or model prediction may substitute for a missing reference annotation. For every in-scope audited head, the pipeline MUST produce a production rulebook — an ordered list of legible IF–THEN rules ending in an explicit default rule — whose every rule carries a prespecified certification tier earned on held-out validation patients (Decision D36, §11); an empty rulebook is not an acceptable final deliverable for an in-scope head, `BLOCKED_DATA_ACCESS` and `NE` still apply when its inputs do not exist, and no threshold, gate or tier criterion may be tuned on the data to make rules appear or to raise their tier. (This replaces the 3.0.0 sentence "A technically valid empty rulebook is an acceptable outcome.") An ineligible feature, class, rule or metric is reported as such with its failing criterion, never silently dropped or relaxed.

**Reading convention.** `[P1]`–`[P6]` identify the six supplied methodological papers (Section 19.3, with SHA-256 of the exact reviewed files). `[D…]`, `[S…]`, `[J…]`, `[M…]` and `[G…]` identify dataset, standards, journal, implementation and governance sources (Sections 19.4–19.8). `[MRI-P2]` identifies the sister project's neural-encoder protocol, an internal design precedent rather than one of P1–P6 (Section 2.5). Physical PDF page numbers include appended supplements even when printed numbering restarts. Citations to supplied author manuscripts (P3 as supplied, P5, P6) do not establish that the supplied text equals a published version; P3 and P4 have since appeared in *Machine Learning and Knowledge Extraction* (Section 19.3).

**Execution boundary.** PadChest-GR, the RSNA annotated release with the official RSNA-to-NIH mapping, and the CheXmask files have been mounted on the workstation and partially bound since September 26, 2026 (`configs/source_bindings/{padchest_gr,rsna,chexmask}.json`; Section 7.3 lists the remaining verify-on-mount items). The pilot built a train-split reference table for PadChest-GR (`pilot/`); the definitive version-4.0.0 reference tables **B**, matrices **A**, transitions, rulebooks and outcome tables do not exist yet and are `NOT_CREATED` until their stages run (Section 15). Every MIMIC-dependent artifact is `BLOCKED_DATA_ACCESS` (§4.6), and CheXpert-v1.0 was downloaded and fully verified on October 15, 2026 (agreement read October 14; release pins and counts in §8.1.3; A7-EC-20261018). Section 7 binds each release to its documented or mounted file schemas; Section 15 makes access, compute, budget and storage testable gates. Execution uses three environments built from one lockfile, under the cloud processing exception CPE-CXR-1 (§12.5; Decisions D30–D32):
- **Workstation** (execution and authoring host): the investigator's Windows 11 Pro workstation with one NVIDIA GeForce GTX 1080 (8 GB of video memory), running the pipeline inside a digest-pinned Linux container on Docker Desktop's WSL 2 back end, which realizes Decision D18 without a user-managed Linux distribution (ADR-0003; `docs/EXECUTION_ENVIRONMENT_SPEC.md`). It processes every row an encoder never saw, extracts every matrix A, and runs the CPU stages, rule discovery and certification, ETM, attribution, the controls, MIMIC and the four CheXpert pretraining runs (strict FP32; D49). The MRI sister project has priority on its GPU; X-ray GPU jobs run at any hour the workstation has power unless the PI says the MRI project needs it (D54; it was night or weekend slots), always after `scripts/host/gpu_isolation_check.ps1` exits 0, and every workstation job is interruptible because power cuts are frequent (D54).
- **Modal** (workspace `radiukp`, environment `cxr`): S06, S07, S08 and S09 on pinned L40S in strict FP32, under the wave guard. Cumulative cap $200 (PI decision recorded 2026-10-22, A7-BG-20261022-K21; HG-8 approved 2026-10-28), revisited by the PI after W1 (A7-BG-20261022-K21); default spend $0, no MRI credit reservation. No upload before HG-9.
- **Google Colab and Drive:** no study runs or study data, including synthetic study qualification; HG-11 lapses and no study folder is needed. Historical plans remain recorded but confer no current permission.

**Freeze policy (Decision D21 rev.; ADR-0004 annex).** Four markers under `artifacts/<run_id>/`, each hashed into every downstream manifest:
1. **Freeze 1, protocol.** This file, `registry/` (`semantic_registry.yaml`, `reason_codes.yaml`, `pattern_templates.yaml`, `estimator_partition_registry.csv`) and every file under `configs/` (the 3.0.0 base files and the `configs/v4/` overlay, including `configs/v4/rules.yaml`) are frozen by the signed, annotated git tag `protocol-v4.0.0`, and an embargoed OSF registration holds the PDF of this file and the tag's file hashes. Marker `PROTOCOL_TAG.json` (tag commit and OSF registration identifier). Both are completed after stages S00–S04 pass and before any use of `validation_select`.
2. **Freeze 2, encoders.** `FROZEN_ENCODERS.json`: the checkpoint hashes of every fine-tuned encoder and of the detector, written automatically after S10. It precedes any latent extraction for `validation_gate`, test, RSNA or MIMIC.
3. **Rule freeze.** `FROZEN_RULES.json`: encoders, transitions, decoders, snapped cut-points, the ordered production rulebooks of every in-scope head and the tier criteria, written automatically at the end of S14 (§11.7). It precedes any reading of `validation_gate` and any use of `validation_select` reference values or labels for rule certification.
4. **Freeze 3, audit bundle.** `FROZEN.json`: everything in `FROZEN_RULES.json` plus the certification tiers, calibrators, the ETM selection and every other frozen object of every cell, written automatically after S12–S16. It precedes any unblinding of test, RSNA or MIMIC.

`validation_gate` is opened only once, for rule certification as part of the pooled validation split, after `FROZEN_RULES.json` exists (§12.6). Any later change to a value frozen by Freeze 1 requires a dated entry in `protocol/amendments.md`, a new tag `protocol-v4.0.x` and, if any held-out or external partition has already been unblinded, an explicit statement that the change is post hoc. The 3.0.0 tag `protocol-v3.0.0` was never created; its amendment rows remain as pre-freeze history.

**Version 4.0.0 change summary.** Each decision of ADR-0004 and the sections it changed:

| ADR-0004 decision | Ledger (§0.2) | Sections changed |
|---|---|---|
| 1 Design basis: semantics-ready network primary, 3.0.0 encoder as comparator | D22 | §0, §1, §2.5, §3, §8.1, §19 |
| 2 Venue: *Journal of Imaging* Special Issue; IJIGSP dropped | D4 rev. | §18, §19.6 |
| 3 Model set: 2×2 factorial of backbones and bottlenecks | D23 (D5, D9 rev.) | §1, §3.2–3.4, §8.1, §8.3, §9, §10, §11.1, §13.3, §13.5, §16 |
| 4 Spatial-grid bottleneck | D24 | §8.1.2, §8.3, §8.5, §13.5.4 |
| 5 CheXpert pretraining | D25 | §0 (Cohorts), §4.2–4.4, §8.1.3, §8.2, §12.5, §17, §19.4 |
| 6 Fine-tuning recipe, learning-rate selection, seeds | D26 | §8.1.4, §8.1.6, §14.2 |
| 7 Fitting design: full-train encoders plus cross-fitted encoders | D27 | §8.1.5, §9.3, §13.5.2 |
| 8 Fixed-sequence co-primary H1 → H2 | D28 | §1.4, §3.3, §3.4, §13.3 |
| 9 Required audits: decision span, exact grid attribution, controls, ETM, detector | D29 (D17 rev.) | §1.4, §8.4, §8.5, §10, §13.2, §13.5 |
| 10 Cloud processing exception CPE-CXR-1 | D30 | §0, §12.5, §14.5, §15.2; `protocol/amendments.md` |
| 11 Compute: Modal, Colab, workstation; one lockfile | D3 rev., D18 rev., D31 | §0, §8.1.6, §14.2, §15.3 |
| 12 A extraction on a single device | D32 | §8.3, §14.3 |
| 13 MIMIC inclusion cut-off (amended by 28) | D1 rev. | §4.6, §12.5, §12.6 |
| 14 Freeze and preregistration | D21 rev. | §0, §12.6, §14.2, §15 |
| 15 Repository and documentation | D20 rev., D33 | §14.1 |
| 16 Scheduling: readiness-gated (amended by 27) | D34 | §15 |
| 17 Authors | D35 | §18 |
| 18 Production rulebook guarantee: ordered list with default rule, candidate ladder, list learner, certification tiers, routes, adequacy criteria | D36 (D11, D13 rev.) | §0 (non-negotiables), §1.4, §2.2, §3.1, §3.3, §3.4, §11, §13.2, §13.3, §15, §16, §17 |
| 19 Rule substrate: cross-fitted out-of-fold train rows; certification on the pooled validation split; amends revision R1 | D37 | §3.1, §8.1.5, §8.3, §9.3, §9.5, §11.2–11.8, §12.2, §12.6 |
| 20 Rule scope: core head in every cell, auxiliary heads in the primary cell, companions, antecedent exclusions | D38 | §8.1.7, §11.1, §11.2 |
| 21 Legibility: ≤ 12 rules plus default, ≤ 3 conditions, positive predicates, display fields, snapping, publication files | D39 | §6.1, §11.3.2, §11.10, §16; `registry/semantic_registry.yaml` (display fields) |
| 22 v3 reference cell `rn50_gap_v3ref` | D40 | §1, §3.3, §8.1, §11.1, §13.3, §15 |
| 23 Example traces only in the restricted rulebook file; at most six published | D41 | §11.10, §14.5 |
| 24 Mask tier out of the primary rules | D42 | §11.1 |
| 25 CheXpert pretraining recipe | D43 | §8.1.3 |
| 26 Confirmed defaults | D44 | §8.1, §15.3, §18 |
| 27 Submission target 30 November 2026; scope over date | D45 (D34 rev.) | §0.2, §15 |
| 28 MIMIC optional; access cut-off 6 November 2026 | D46 (D1 rev.) | §4.6, §13, §15 |
| 29 Pixel-free Figures 5 and 12 | D47 | §16 |
| 30 Extended version of the BAITmp-2026 workshop paper | D48 | §18 |
| 31 CheXpert stays on the workstation: full-resolution release, S05 on the GTX 1080 in strict FP32, no bf16, trunk weights to Modal but never published, Colab a synthetic sandbox only (until D53) | D49 (D3, D25, D30, D31, D43 rev.) | §0, §0.2, §4.3, §4.4, §8.1.3, §12.5, §14.1, §14.2, §14.5, §15, §15.3, §17, §18, §19.2, §19.4, §19.7, Appendix B |
| 32 Modal paid from credits only: each wave within the $250 cap ($100 since D53) [cap $200: PI decision recorded 2026-10-22 (A7-BG-20261022-K21); HG-8 approved 2026-10-28] and the credits remaining, spend limit $0, storage reserve $10 | D50 (D30, D31, D44 rev.) | §0, §0.2, §12.5, §15, §15.3, §19.2, Appendix B |
| 33 CheXbert labels for S05; the release as four batch zips plus label files, kept read-only on D: and read without unpacking | D51 (D25 rev.) | §0.2, §8.1.3, §19.4, Appendix B |
| 34 Blank CheXbert labels count as negatives in S05 (pretraining only; −1 stays masked) | D52 (D25, D51 rev.) | §0.2, §6.7, §8.1.3, Appendix B |
| 35 Historical compute split (superseded late 18 October: S08 on Modal; no bridge or Colab/Drive study use): Modal capped at $100 for S06, S07 and S09; S08 (the cross-fitted fine-tunes) on the Colab L4 under a compute-unit guard; CPE-CXR-1 extended to Colab and one private Drive folder; hardware bridge proposed | D53 (D3, D30, D31, D49, D50 rev.) | §0, §0.2, §8.1.4, §8.1.5, §8.3, §12.5, §14.2, §14.3, §15, §15.3, §17, §19, Appendix B |
| 36 Local compute under power cuts: S05 may start before Freeze 1 under a recipe lock; S05a (the seed-17 trunks) before S06, S05b beside S06–S08; 15-minute verified checkpoints and resumable workstation units; the GPU at any hour with power; a use rule replaces the Colab AI-hiding condition | D54 (D21, D31, D43, D49, D53 rev.) | §0, §0.2, §8.1.3, §12.5, §15, §15.3, §17, Appendix B |
| 37 Risk-mitigation decisions of 18 October 2026: H1 precision analysis as design justification; plain superiority of `cnxt_grid` as key secondary estimand 9 in BH family F6; CERTIFIED-minority label (positive class only) and the named sensitivity criterion 1-minority; S08 moved to the Modal L40S and the hardware bridge struck; MIMIC moved to the follow-up paper now; W2b the only deferrable analysis | D55 (D28, D36, D45, D46, D53 amended) | §0.2, §1.4, §3.3, §3.4, new §3.6, §4.6, §8.1.1, §8.1.3–§8.1.5, §8.3, §11.8 (E34), §13.3, §13.5.1, §14, §15, §15.3, §17, §19.2, Appendix B (item 29); `configs/v4/study_v4.yaml`, `rules.yaml`, `gates.yaml`; `scripts/analysis/h1_precision_sim.py`, `protocol/qualification/h1_precision_sim_20261018.json` |
| 3.0.0 errata | — | §2.5, §6.1, §6.4, §12.3, §13.3, §15.2, §19.2, Appendix A; `registry/estimator_partition_registry.csv` |

**Version 3.0.0 pre-freeze history (v3-era; retained for provenance).** The three dated paragraphs below record pre-freeze revisions of version 3.0.0 and stay as written. Where version 4.0.0 states otherwise, version 4.0.0 controls: revision R1 (reconstruction gate and feature ranking on `validation_select`) is amended by Decision D37 (both now use the cross-fitted out-of-fold train rows, §11.2); revision R3 (`A_spatial`) is withdrawn (§8.5); the anticipated one-class or empty rulebook of R4 is superseded by the production-rulebook guarantee (D36, §11.1); the seeds are those of §8.1.4; and the 3.0.0 milestones named below are replaced by the stage graph of Section 15.

**Pre-freeze revision (September 25, 2026).** At the investigator's request, the execution host and the realization of Decision D18 were recorded in ADR-0003. The edits touch §0 (execution boundary), §0.2 (D18), §14.1, §14.2, §15 (M0), §15.3 and the `runtime` block of `configs/study_v3.yaml`, and add `.gitattributes` rules enforcing LF line endings and the container environment files (`pyproject.toml`, `Dockerfile`, `compose.yaml`, `.dockerignore`, `configs/runtime.env`, `scripts/verify_environment.py`). No binding value changed, and no partition had been unblinded.

**Pre-freeze revision (September 26, 2026).** After the environment stress test (`docs/STRESS_TEST_AGENTS_PROMPT.md`, run `stress-20260926-0851`, and the isolated repeat `iso-20260926-1823`), the investigator adopted six execution decisions. The edits touch §0, §8.1, §8.3, §8.4, §14.1, §14.2, §14.3 and §15.3; `configs/base_model/classifier.yaml`, `configs/base_model/detector.yaml`, the `runtime` block of `configs/study_v3.yaml` and `configs/runtime.env`; and they add `docs/EXPERIMENT_EXECUTION_PLAN.md` (version 4.0.0 note: archived as `docs/history/EXPERIMENT_EXECUTION_PLAN_v3.md` and superseded by `docs/protocols/SOP-06_EXECUTION_SEQUENCE.md`, with the operating rules in `docs/protocols/SOP-01_COMPUTE.md`). The six decisions:
1. GPU isolation for GPU jobs.
2. A sorted-accumulation RoIAlign backward for the detector.
3. A subsampled execution form for the 1×1 stride-2 downsample convolutions.
4. Clean out-of-memory errors instead of silent VRAM spill into system memory.
5. `pin_memory=False`, CPU Float64 decompositions and a measured compute budget.
6. Two code fixes (the verification script and the stress-test time model).

Forms 2 and 3 are exactly equivalent deterministic execution forms. Model definitions, weights, seeds, estimands and every other protocol value are unchanged, and no partition had been unblinded.

**Pre-freeze revision (September 29, 2026).** Four revisions were informed by computational experiments on the official PadChest-GR training split only (5-fold patient-grouped cross-fitting; `pilot/RESULTS.md`, `pilot/results/pilot01/`). `validation_select`, `validation_gate`, test, RSNA and MIMIC stayed sealed, so no held-out or external partition had been unblinded and the revisions are not post hoc. The edits touch §0, §3.3, §6.3, §8.5, §9.3, §11.2, §13.3, §15 (M8) and §17; `registry/semantic_registry.yaml` (`core_left`, `core_right`), `registry/estimator_partition_registry.csv` (`semantic_eligibility_gates`, `feature_budget_ranking`, `A_spatial_variance_filter_scaler_pca_basis`, `transition_spatial_W_c_T_K`), `configs/rule_policy.yaml` (`eligibility_gates.reconstruction`, `feature_budget.ranking`) and `configs/bootstrap.yaml` (`secondary_test`). The four revisions:
1. **R1, reconstruction gate on encoder-held-out data.** The gate is evaluated on `validation_select` with the frozen transition: MAE improvement over the observed-training-mean baseline ≥ 5 % and paired patient-cluster bootstrap 95 % lower bound > 0; Booleans also improve Brier over prevalence there. The development feature ranking for the `q` sensitivities uses the same `validation_select` point estimates (PI decision, September 29, 2026). The OOF-ledger improvement becomes a reported diagnostic only. Reason: on encoder-training rows it was strongly optimistic (fold-median MAE improvement +0.13 to +0.24 for union area, middle band, span width and box count versus −0.05 to +0.01 on held-out patients; core-head AUROC 0.997 versus 0.780; `optimism.json`).
2. **R2, side from lobe and bilateral tokens.** `core_left` and `core_right` also read the side-bearing lobe tokens and the bilateral compounds; with the exact tokens {left, right, bilateral} alone, core laterality was observed for 120 of 224 core-positive training studies.
3. **R3, spatial-representation sensitivity `A_spatial`** (optional; §8.5, §13.3). Centroid, band and side semantics were not recoverable from the pooled 2048-d vector even on encoder-training images.
4. **R4, secondary RMSE estimand and an anticipated one-class rulebook** (§3.3, §17). 93 % of geometry rows were zero, and only negative-consequent rules arose.

WEDD cuts and rule discovery stay on training anchors from the OOF ledger, and the rule gate stays on `validation_gate`. No other value changed; feature and column counts are unchanged.

### 0.1 How to read this document

| If you are… | Start with… |
|---|---|
| deciding whether the design is sound | Sections 0.2, 1, 3, 17 |
| implementing data ingestion, adapters and the three reference tables **B** | Sections 4, 6, 7, 12 |
| implementing the four encoder cells, pretraining, fine-tuning, the detector and matrix **A** | Section 8 |
| implementing the transition **T** and the ETM branch | Sections 9, 10 |
| implementing the production rulebooks (substrate, WEDD, candidate ladder, list learner, certification, routes, publication) | Section 11 |
| implementing evaluation, statistics, ablations and the architecture audits | Section 13 |
| running the cloud and workstation stages | Sections 12.5, 12.6, 14, 15 |
| building the repository, tests and release | Sections 14, 15, 16 |
| writing the manuscript | Sections 16, 17, 18 |

Conventions: **A**, **B**, **T**, **S** denote matrices; `n` is the number of aligned analysis objects (rows); `k` the latent dimension of the encoder in question; `l` the number of numeric semantic targets. A **cell** is one of `cnxt_grid`, `cnxt_gap`, `rn50_grid`, `rn50_gap` (§8.1); every A, T, cut-point and rulebook belongs to one cell and one fine-tuning seed, written `A^{(c,s)}` where the distinction matters. A **production rulebook** is an ordered decision list of IF–THEN rules ending in a default rule (§11.6). All sample tables are row-oriented (Section 9.1). File and folder names are literal. Equations are numbered (E1), (E2), … within this document; equations added in version 4.0.0 continue from (E21) wherever they appear, so that the 3.0.0 numbers stay valid. Source-paper equation numbers are quoted as "P4 Eq. (6)".

### 0.2 Decision ledger (binding; settled in the design interviews of September 24, 2026 and October 14, 2026)

Rows D1–D21 come from the interview of September 24, 2026 (Appendix A). Rows marked "rev. v4", rows D22–D35 and the annotations marked *Rev. v4* come from the interview of October 14, 2026, and rows D36–D39 from the PI's production-rule instruction of the same day (Appendix B; ADR-0004). A revised row replaces its 3.0.0 binding value.

| ID | Decision | Binding value | Where implemented |
|---|---|---|---|
| D1 | Cohort scope | All three cohorts required: PadChest-GR development; RSNA external A; MIMIC 2,000-patient sample external B with MS-CXR selected stratum. *Amended 2026-10-13: external B deferred (`BLOCKED_DATA_ACCESS`), pre-registered for reactivation; §4.6.* *Returned to this paper 2026-10-20 (§4.6).* *Rev. v4 (ADR-0004 decision 13): inclusion cut-off for credentialing and the four agreements 6 November 2026 (D46; was 28 February 2027), with S18 finished before S19, otherwise `NE` in this paper and a follow-up paper; frozen bundles of all 20 full-train encoders; workstation only* | §4, §4.6, §12 |
| D2 | Data access | Unverified at authoring; real `BLOCKED_DATA_ACCESS` gates remain; public schemas bound as verify-on-mount. *Status October 14, 2026: PadChest-GR, RSNA and CheXmask mounted and partially bound since 2026-09-26 (`configs/source_bindings/`); MIMIC not accessed (§4.6); CheXpert agreement read on October 14, 2026 and the full-resolution release not yet downloaded (D25, D49)* [Status update, A7-EC-20261018: downloaded and verified October 15, 2026; the October 14 statement is historical.] | §4.3, §7, §15 |
| D3 (rev. v4) | Compute | Current study execution on workstation and Modal under one lockfile (D31; late-18-October PI): workstation single GPU (GTX 1080, 8 GB) for every encoder-unseen row, all A extraction, the CPU stages, ETM, attribution, controls and MIMIC; Modal L40S in strict FP32 for fine-tuning and detector training on CPE-CXR-1 data (late-18-Oct PI: every full-train and cross-fitted fine-tune and the detector on Modal L40S); CheXpert pretraining on the workstation GPU in strict FP32 (D49; was Colab A100 with bf16); 512 px fine-tuning inputs; microbatching by measured probe | §8.1.6, §12.5, §15.3 |
| D4 (rev. v4) | Venue | *Journal of Imaging* (MDPI), Special Issue "Artificial Intelligence in Medical Imaging: Innovations and Challenges" (deadline 29 June 2027 per the live page; target submission 30 November 2026, D45); fallback Special Issue "AI-Driven Medical Image Processing: Progress and Challenges" (30 November 2027; proposed, not a PI decision); IJIGSP dropped | §18 |
| D5 (rev. v4) | Predictor design | Multi-label predictor in each of the four cells of D23; audited head = core union {alveolar pattern, consolidation, infiltrates}; auxiliary heads (D14) shape the latent space, are reported, and receive descriptive production rulebooks in the primary cell (D38) | §3.1, §8.1 |
| D6 | Primary semantic family | Image-frame box geometry (three families) carries the primary hypothesis; core laterality is the key secondary endpoint | §3.3, §6 |
| D7 | Lung masks | CheXmask admitted as a quality-gated secondary algorithmic tier (`E3M`); primary targets remain mask-free | §6.4, §7.5 |
| D8 | Negative evidence | Released negative-sentence labels (tier `E2L`) plus normal-category studies (release `label_group` = `Normal`; tier `E2N`); whitelist-only negatives as a sensitivity | §6.1, §7.2 |
| D9 (rev. v4) | Encoder | Superseded by the 2×2 factorial of D23: ConvNeXt-Tiny (`ConvNeXt_Tiny_Weights.IMAGENET1K_V1`) and ResNet-50 (`ResNet50_Weights.IMAGENET1K_V2`), each CheXpert-pretrained (D25); `rn50_gap` (2048-d post-ReLU pooled vector) is the mandatory 3.0.0 comparator; the literal 3.0.0 encoder (ImageNet-only) is kept as the reference cell `rn50_gap_v3ref` (D40); the DenseNet-121 sensitivity is withdrawn | §8.1 |
| D10 | Detector | Faster R-CNN ResNet-50 FPN is a required secondary output | §8.4 |
| D11 | Rule tier | Variable-precision discovery (β = 0.10, confidence ≥ 0.90, ≥ 30 anchor patients) primary; confidence-1 rules flagged as the strict subset; validation gate Wilson lower bound ≥ 0.75 on ≥ 30 matched anchors. *Rev. v4 (D36): the discovery values become ladder level L1 and the gate values become the CERTIFIED tier on the pooled validation split; no rule is withheld for failing them* | §11.5, §11.8 |
| D12 | Primary test | Paired ridge-minus-mean training-SD-normalized MAE, family aggregate, with smallest effect of interest: 95 % CI lower bound of relative MAE reduction > 0.10 (in version 4.0.0 the H1 criterion for `cnxt_grid`, D28) | §3.3, §13.3 |
| D13 | Rule consequent | `d_model` (frozen predictor decision) primary; dataset-label rulebook as companion; measured-B oracle as third artifact. *Rev. v4 (D38): both companions take the ordered-list form for the core head of the primary cell* | §11.1 |
| D14 | Auxiliary heads | Every PadChest-GR stratification category (except the normal category, release `label_group` = `Normal`) with ≥ 100 positive training studies, frozen from actual counts at cohort build | §8.1 |
| D15 | WEDD profile | P4 Gaussian, candidate-wise min–max profile `wedd_gaussian_mm_v1` plus the P5 500-replicate stability gate; uniform kernel as sensitivity | §11.3, §11.4 |
| D16 | External laterality reference | Mask-assigned box side (tier `E3M`) is the RSNA laterality reference and the PadChest cross-check | §6.4, §13.2 |
| D17 (rev. v4) | ETM | Required (D29), with the minimal preregistered 3.0.0 scope: translation and small rotation, generator residuals, finite-action defect, laterality flip-consistency diagnostic; seed 17 of every cell, on the workstation | §10 |
| D18 (rev. v4) | Runtime | One `uv.lock` (CPython 3.12, torch 2.14.0+cu126) for the workstation's Docker image, the Modal image and the Colab installation; on the workstation a Linux container on Docker Desktop's WSL 2 back end (ADR-0003); the cu126 builds run on sm_61, sm_80 and sm_89 but not on Blackwell, so Colab G4 is not used | §14.2; ADR-0003; `docs/EXECUTION_ENVIRONMENT_SPEC.md` |
| D19 | Deliverables | This specification plus machine-readable registry, frozen configs, reason codes, estimator-to-partition template and pytest skeletons | §14, §15 |
| D20 (rev. v4) | File plan | `SPECIFICATION.md` replaced in place as 4.0.0 with 3.0.0 archived in `docs/history/`; `CLAUDE.md` and `AGENTS.md` become short, identical agent guides and the strategy drafts move to `docs/history/`; README, `CONTEXT.md` and ADRs refreshed (D33) | repository root; §14.1 |
| D21 (rev. v4) | Freeze record | Signed tag `protocol-v4.0.0` plus an embargoed OSF registration (PDF of this file and the tag's file hashes), both before any `validation_select` use; Freeze 2 `FROZEN_ENCODERS.json`; rule freeze `FROZEN_RULES.json` before `validation_gate` opens; Freeze 3 `FROZEN.json` | §0, §12.6, §14.2 |
| D22 | Design basis | `SPECIFICATION.md` 4.0.0 replaces 3.0.0 in place; a purpose-built, semantics-ready network is the primary audited model; the 3.0.0 encoder design (ResNet-50, global average pooling, linear head) is a mandatory comparator; cohorts, partitions, registry, the primary estimand ρ, the rule components, the statistics and sealing carry over; the changes are pilot-informed on train-split data only and therefore not post hoc | §0, §1, §8.1 |
| D23 | Model set | 2×2 factorial: backbones {ResNet-50, ConvNeXt-Tiny} × bottlenecks {global average pooling, spatial grid}: `cnxt_grid` (primary), `cnxt_gap`, `rn50_grid`, `rn50_gap` (3.0.0 comparator); each cell has its own A, T, cut-points and rulebook; latents never pooled across cells; audited head = core union; auxiliary heads as D14 | §8.1, §9, §11.1 |
| D24 | Grid bottleneck | Last-stage 16 × 16 map → `Conv2d(C, 32, 1, bias=False)` → `BatchNorm2d(32)` → ReLU → `avg_pool2d(kernel=4, stride=4)` → flatten (channel, row, column) = 512 values; head `Linear(512, H)` with bias, no bypass; masks never an input; grid cells are positions on the 512² letterboxed canvas | §8.1.2 |
| D25 | Pretraining | CheXpert as a pretraining-only source (the full-resolution CheXpert-v1.0 release since D49; was CheXpert-v1.0-small): frontal train images, 14 observations with the CheXbert labels (D51), U-Ignore, blank trained as negative (D52; was masked), 384² letterbox, GAP + linear head, seed 17 per backbone plus ConvNeXt-T seeds 23 and 42 (pretraining-variance sensitivity), strict FP32 on the workstation GTX 1080 (D49; was bf16 on Colab A100); weights hashed and never published (D49); no patient overlap with the study cohorts | §0, §8.1.3 |
| D26 | Fine-tuning | 3.0.0 recipe (§8.1.4) in strict FP32 with TF32 disabled and deterministic algorithms; learning rate per cell from {3e-5, 1e-4, 3e-4} by `validation_select` core-head AP with seed 17, then fixed; seeds {17, 23, 42, 101, 202}, seed 17 the frozen primary bundle | §8.1.4 |
| D27 | Fitting design | Primary: one full-train encoder per cell and seed, whose train-row latents fit T, and whose bundle is certified and evaluated on encoder-unseen rows; 5 cross-fitted encoders per cell and seed on the 3.0.0 outer folds, held-out reconstructions averaged in B-space only for the ensemble sensitivity; 128 fine-tunes. *The cross-fitted encoders also supply the rule substrate (D37)* | §8.1.5, §9.3 |
| D28 | Hypotheses | Fixed-sequence co-primary at α = 0.05: H1 ρ(`cnxt_grid`, seed 17) test-set lower bound > 0.10; H2, only if H1 holds, Δρ = ρ(`cnxt_grid`) − ρ(`cnxt_gap`) lower bound > 0; backbone contrasts, interaction, seed variance and cross-fit optimism as key secondary estimands under BH within prespecified families. *Amended 2026-10-18 (D55): plain superiority of `cnxt_grid` (95 % lower bound of ρ > 0) added as key secondary estimand 9, the fifth test of BH family F6; H1 and H2 unchanged* | §3.3, §3.4, §13.3 |
| D29 | Required audits | Decision-span audit (held-out R² of the head logit on reconstructed concepts against a random-subspace null, no fixed cut-off); exact grid attribution versus Grad-CAM for all four cells against the radiologist boxes with centre and uniform nulls; randomization and permutation controls; ETM required (D17 rev.); detector required (D10) | §8.4, §8.5, §10, §13.5 |
| D30 | Cloud processing exception CPE-CXR-1 | Only training-side derived canvases with pseudonymous keys and their labels (PadChest-GR `train` and `validation_select`; CheXpert data no longer since D49, which admits only the CheXpert-pretrained trunk weights to Modal) may be processed in the cloud; `validation_gate`, test, RSNA and MIMIC never leave the workstation; MIMIC never in any cloud; uploads and deletions ledgered; volumes deleted after publication or on PI request (D50: right after the verified checkpoint pull); since D53 the locations also include Colab L4 runtimes and the private Drive folder `MyDrive/cxr-audit/` [historical text above kept; late-18-October PI allocation (A7-BG-20261018): the D53 Colab L4/private Drive extension is withdrawn and Colab and Drive have no study use; current CPE-CXR-1 governance is Modal-only, and HG-9 approves only listed Modal uploads; retention and deletion follow the registered rule of §12.5 ("Ledgers and retention") and §15.3 ("Credits and storage"): per-wave SHA-256 verification and verified F: backup before deletion, and both project volumes deleted after Freeze 2; this annotation adds no deletion, recovery or other permission (A7-EC-20261025-FREEZE1)] | §12.5 |
| D31 | Compute | Modal environment `cxr`, L40S pinned without fallback, strict FP32, $250 cumulative hard cap ($100 since D53) [cap $200: PI decision recorded 2026-10-22 (A7-BG-20261022-K21); HG-8 approved 2026-10-28] with a projected-cost guard (and the credits remaining, D50) and `cloud/modal_ledger.csv`; Colab AI Pro as a synthetic sandbox only (D49; was also the four pretraining runs on A100 in bf16; D53 also assigned S08 to the L4, withdrawn late 18 October); workstation for every encoder-unseen row, A extraction, CPU stages, MIMIC and CheXpert pretraining (D49), with MRI priority and night or weekend GPU slots | §15.3 |
| D32 | A extraction | Every A (train rows included) extracted on the workstation GPU from downloaded, hashed checkpoints; replay boundary unchanged; cross-hardware check of `validation_select` metrics with a tolerance frozen at the tag | §8.3, §14.3 |
| D33 | Repository | Package `src/cxr_audit/` with one CLI and a stage pipeline; `configs/v4/` overlay; `pilot/` frozen in place as the record behind the BAITmp-2026 paper; operating procedures in `docs/protocols/`; session-start knowledge base `docs/knowledge_base/00_SESSION_START.md`; work on branch `v4/restructure`, local commits, no push without PI instruction | §14.1 |
| D34 | Scheduling | Readiness-gated: each stage starts when its predecessors' acceptance checks pass, through the experiments and the manuscript bundle. *Amended by D45 and D46 (October 14, 2026):* stored dates are the submission target (30 November 2026), the MIMIC access cut-off (6 November 2026) and the Special Issue deadline (29 June 2027, outer bound) | §15 |
| D35 | Authors | Pavlo Radiuk, Oleksander Barmak, Iurii Krak | §18 |
| D36 | Production rulebook guarantee | For every in-scope consequent (D38) the pipeline emits a production rulebook — an ordered decision list of IF–THEN rules over named predicates of B̂ ending with an explicit default rule — so every case is covered; an empty rulebook is no longer an acceptable final deliverable for an in-scope head (`BLOCKED_DATA_ACCESS` and `NE` still apply when inputs do not exist); honesty through prespecified certification tiers (CERTIFIED ≥ 30 matched and Wilson 95 % lower bound of precision ≥ 0.75; PROVISIONAL ≥ 10 matched and point precision ≥ 0.75; UNCERTIFIED otherwise) on the pooled validation split; routes = tier of the first fired rule; candidate ladder L1–L3 searched per consequent class; deterministic sequential-covering list learner (a candidate is still supported while its matches among still-uncovered discovery rows meet its ladder level's minimum support) with a class-coverage guarantee (if the list would otherwise contain no positive rule, the best positive candidate is appended when the list is below the cap, or replaces the last rule added when the list is at the cap); certification counts each case only under the first rule that fires; cross-validated certification; rulebook adequacy criteria reported as met or not met, with CART, 1R and majority-class baselines; data-dependent tuning of any rule threshold or tier criterion is forbidden. Supersedes the 3.0.0 statement "a technically valid empty rulebook is an acceptable outcome" for in-scope heads. *Amended 2026-10-18 (D55): a CERTIFIED-minority label for positive-consequent rules (E34: `m_i` ≥ 15 and Wilson lower bound ≥ 0.60) counts only toward the named sensitivity criterion 1-minority; E29, the tiers, the routes and the primary criteria unchanged* | §0, §1.4, §3.3, §11, §13.2 |
| D37 | Rule substrate | Reconstruction gate, Boolean calibrators and state thresholds, WEDD cut-points, candidate ladder and list learner use the train split's cross-fitted out-of-fold rows (fold k: encoder E_k trained without fold k, T_k fitted on E_k's latents of its own training rows and applied to fold k; out-of-fold consequent = E_k's head decision at E_k's own max-F1 threshold on `validation_select`); certification on the pooled validation split (`validation_select` ∪ `validation_gate`, 455 studies) with the full-train seed-17 bundle; test = final evaluation of the frozen tier-labeled rulebooks; B-space average of the five fold encoders as a sensitivity; seeds 23–202 rebuild rulebooks for stability only. Amends revision R1 of September 29, 2026 | §9.3, §11.2–11.8, §12.2, §12.6 |
| D38 | Rule scope | Production rulebooks for the core head in all four cells (seed 17) and for each auxiliary head (D14) in `cnxt_grid` (seed 17, secondary and descriptive); the label rulebook and the measured-B oracle (D13) in the same ordered-list form for the core head of the primary cell; antecedents never include a feature that defines or restates the consequent | §11.1, §11.2 |
| D39 | Legibility | ≤ 12 rules plus the default, ≤ 3 conditions per rule; positive-form predicates only; names and units from the registry fields `display_name`, `display_unit`, `display_levels`; cut-points snapped before the list learner and certification to 2 significant figures in display units or to a named level; every rule published with an English sentence, its formal Boolean form, tier, ladder level, statistics on discovery, cross-validated and validation rows, coverage and fidelity; one ID-free example trace per rule kept in the restricted canonical `rulebook.json`, while published cards and tables show aggregate per-rule statistics and at most six ID-free traces in total (§11.10, §14.5; PI-confirmed October 14, 2026, D41); `rulebook.json` (canonical), `rulebook.md`, a LaTeX table and a one-page rulebook card per head; byte-identical outputs from identical inputs | §6.1, §11.3.2, §11.10, §14.5, §16 |
| D40 | v3 reference cell | The literal 3.0.0 encoder `rn50_gap_v3ref` (ResNet-50, ImageNet-only `ResNet50_Weights.IMAGENET1K_V2`, global average pooling, A = 2048; the 3.0.0 recipe at the fixed learning rate 1e-4) with seed 17: one full-train and five cross-fitted fits (6 fine-tunes, about $4); outside the factorial, H1/H2 and the required audits; its own A, T, gates and a descriptive core-head rulebook, internal partitions only; descriptive pretraining contrast `ρ(rn50_gap) − ρ(rn50_gap_v3ref)` | §3.3, §8.1, §11.1 |
| D41 | Example traces | One ID-free example trace per rule, only in the restricted canonical `rulebook.json`; published cards, tables and figures show aggregate statistics and at most six ID-free traces in total (PI decision of September 30, 2026, confirmed for version 4.0.0) | §11.10, §14.5 |
| D42 | Mask tier in rules | CheXmask-derived block-D (`E3M`) features stay out of every primary predicate set and enter only the named sensitivity "with `E3M` features" | §11.1, §13.3 |
| D43 | Pretraining recipe | One recipe for both backbones: AdamW, peak learning rate 1e-4, weight decay 1e-4, effective batch 64, 5 % linear warm-up then cosine decay to zero, 3 epochs; the last checkpoint, no early stopping; the CheXpert validation split (frontal) scored per epoch for reporting and a sanity floor (final mean AUROC ≥ 0.80 over the five competition observations, else debugged, never re-tuned); intensity-only augmentation, no flips; ConvNeXt stochastic depth 0.1; at most 100 Colab compute units for S05 (lapsed with D49: initially about 20–25 GTX-1080 hours; S04 now projects 42.17 plus overhead, §8.1.3) | §8.1.3 |
| D44 | Confirmed defaults | Modal containers 4 CPU / 16 GiB with timeout 6 h, 3 retries, at most 10 containers, preemptible with resume and Volumes v2; budget-guard safety factor 1.5 and $40 storage reserve ($10 since D50); ConvNeXt stochastic depth 0.1; CART baseline minimum leaf 20; the working title of §18 | §8.1, §11.11, §15.3, §18 |
| D45 | Submission target | Submission no later than 30 November 2026; stages stay readiness-gated; the full scope takes precedence (no required analysis is dropped or shortened to meet the date, which slips instead), with the Special Issue deadline 29 June 2027 as the outer bound; amends D34. *Amended 2026-10-18 (D55): the W2b deferral rule (§15) is the only exception* | §15 |
| D46 | MIMIC optional | External cohort B enters this paper only if PhysioNet credentialing and the four agreements are archived by 6 November 2026 and S18 finishes before the results freeze (S19); otherwise `BLOCKED_DATA_ACCESS`/`NE` here and a follow-up paper; decided by dates only, never by results; amends D1 rev. v4. *Amended 2026-10-18 (D55): MIMIC moved to the follow-up paper now (`BLOCKED_DATA_ACCESS`; the PI's PhysioNet application under review); returned to this paper only by a dated amendment if access is archived by 6 November 2026 and S18 can finish before S19* *Returned to this paper 2026-10-20 under this decision (§4.6).* | §4.6, §15 |
| D47 | Pixel-free figures | Figures 5 and 12 of §16 are pixel-free (geometry schematics on an empty canvas frame; aggregate failure tables); no radiograph pixel appears in the paper or the supplement | §16 |
| D48 | Extended conference paper | The paper extends the BAITmp-2026 workshop paper "Auditing chest X-ray explanations through evidence-typed transition matrices" (CEUR-WS) under MDPI's rule: cited, noted on the first page, copyright status recorded, disclosed in the cover letter with a statement of what changed, new title and abstract, no verbatim text reuse | §18 |
| D49 | CheXpert local only | CheXpert images and every image derived from them (the 384² canvases) stay on the workstation and never go to Modal, Colab or Google Drive; CPE-CXR-1 no longer admits CheXpert data and the Drive folder `MyDrive/cxr-audit/` is not used (human gate HG-4 lapses); the source is the full-resolution CheXpert-v1.0 release, because CheXpert-v1.0-small is no longer distributed, with the same canvas pipeline (long side 384); S05 runs on the workstation GTX 1080 in strict FP32 (Pascal, compute capability 6.1, has no bf16) in night or weekend slots (at any hour with power since D54) after the GPU isolation check, with the D43 recipe otherwise unchanged, initially about 20–25 GTX-1080 hours for the four runs [PROJECTED; superseded by the 17 October S04 projection of 42.17 hours plus overhead, §8.1.3]; no bf16 anywhere in the study; the 100-compute-unit Colab cap and human gate HG-11 lapse; the trunk weights are uploaded to the private, single-member Modal workspace for fine-tuning without waiting for Stanford (PI reading: the weights are not the Dataset, and this is personal research use), and Stanford AIMI is asked for written confirmation for the record; CheXpert-pretrained weights and every model fine-tuned from them are never published or shared, and the paper reports only their SHA-256 hashes; Colab is only a sandbox for code tests on synthetic data and never holds study data; amends D3, D25, D30, D31 and D43 | §0, §4.4, §8.1.3, §12.5, §14.5, §15 |
| D50 | Modal credits only | Credits on 14 October 2026: $120.00 ($98.52 K-Dense grant valid to 30 April 2027; $21.48 goodwill credit expiring 31 October 2026); dashboard usage limit $120 and spend limit $0, which stays $0 (compute stops when credits are exhausted; storage still accrues, A7-BG-20261018); the $250 cap ($100 since D53) stays the upper bound, and the guard refuses a wave unless committed spend + storage reserve + projection × 1.5 ≤ $100 (D53; A7-EC-20261018) and storage reserve + projection × 1.5 ≤ credits remaining (the dashboard figure already nets out past spend), with the credits remaining read from the dashboard before each wave and entered in the ledger; storage reserve $10 (was $40), because the volumes are deleted right after the checkpoint pull; if the projection measured at S04 shows that the 138 fine-tunes do not fit the credits, the PI decides before the wave whether to add credits, and scope is never cut silently; amends D31 and D44 | §15.3 [A7-BG-20261018; PI decision recorded 2026-10-22 (A7-BG-20261022-K21); HG-8 approved 2026-10-28: current scope is all Modal waves W1/W2/W2b/W3/W4, including all 138 fine-tunes; cap $200, credits guard unchanged.] |
| D51 | CheXpert labels and release layout | S05 trains on the CheXbert labels (`train_cheXbert.csv`; Smit et al. 2020 [D17]), the provider's recommendation; they code 1/0/−1/blank like the CheXpert-labeler `train.csv`, so the 14 observations and U-Ignore are unchanged (blank coding: D52), and the radiologist-labelled `valid.csv` stays the monitoring set. The release arrives from the portal as four batch zips (batch 1: validation images, `valid.csv`, `train.csv`; batches 2–4: train images) plus `train_cheXbert.csv`, `train_visualCheXbert.csv` and a README; it is kept read-only in `__PIXTRA_DRIVE_ROOT_4EAC808749FA__\cxr-chexpert`, and S02 reads the zips without unpacking and records the SHA-256 of each file | §8.1.3 |
| D52 | Blank CheXpert labels in pretraining | S05 trains blank (not mentioned) CheXbert labels as negatives (0) and masks uncertain labels (−1), as Irvin et al. 2019 do [D16]; on the downloaded release, masking blanks would leave `No Finding` with no negatives and Atelectasis with 730 (measured October 15, 2026). Pretraining only: CheXpert is never evaluated, and every study endpoint keeps the rule that blank never maps to negative (§6.7) | §6.7, §8.1.3 |
| D53 | Compute split (historical decision amended late 18 October) | Decision 35 originally assigned S08 to Colab L4 under a $100 Modal cap and proposed a four-fit bridge; D54 later substituted a use rule for hidden AI features. Current PI allocation: all 138 fine-tunes, including 105 S08 fits, and S09 run on Modal L40S; S07 and S08 may run concurrently. The bridge and hardware-split limitation are removed. No Colab/Drive study use, HG-11 lapsed, HG-9 Modal only. No MRI reservation. A7-BG-20261018 with A7-BG-20261022-K21: cap $200 (PI decision recorded 2026-10-22; HG-8 approved 2026-10-28), retains the 1.5 factor, $10 reserve and current-credit guard; spend limit remains $0 with the storage-accrual caveat. HG-7 (A7-REC-20261028-HG7-CPE-CXR-1) and HG-8 (A7-REC-20261028-HG8-EXACT-TEXT) were approved on 2026-10-28. | §8, §12.5, §15.3 |
| D54 | Local compute under power cuts | The PI works in Ukraine under scheduled hourly power cuts and unannounced cuts after attacks (up to about 8 hours a day possible; the workstation has no backup power), and Colab on the PI's account offers no control that hides its generative AI features (October 16–17, 2026). (i) S05 may start before Freeze 1 after a recipe lock: the S04 probe values are entered, the PI approves the S05 recipe (decisions 5, 25, 31, 33, 34 and 36 of ADR-0004, §8.1.3 and `configs/v4/pretraining.yaml`; HG-8a), and the marker `protocol/S05_RECIPE_LOCK.json` records the commit and the hashes of the recipe, the S05 code and the release pins, with a dated amendment row; S05 refuses without it; the OSF registration discloses that S05 began before it; `validation_select` and every fine-tune still wait for Freeze 1. (ii) S05a (the two seed-17 trunks) precedes S06; S05b (ConvNeXt-Tiny seeds 23 and 42) may run beside S06–S08, and only the four sensitivity fine-tunes wait for it. (iii) Workstation jobs are interruptible: S05 checkpoints every 15 minutes of training and at every epoch end (atomic write, SHA-256 sidecar, last two kept, resume from the newest verified one, sample order and augmentation derived from seed, epoch and image index) on a host NTFS folder; S02, S11, S15 and S17 run as resumable units; no numeric setting changes. (iv) X-ray GPU jobs may run at any hour the workstation has power unless the PI says the MRI project needs the GPU (was night or weekend slots), always after the isolation check. (v) A use rule replaces "Colab's generative AI features hidden": study work on Colab runs only through the Colab CLI from the workstation container (else an agent-generated code-only notebook run without editing), no Gemini or other generative AI feature of Colab or Drive is invoked on the study folder, files or notebooks, and the route is ledgered | §0, §8.1.3, §12.5, §15, §15.3, §17, Appendix B |
| D55 | Risk-mitigation decisions (October 18, 2026) | After S05a completed, the PI chose in a structured interview on October 18, 2026 (`docs/knowledge_base/MITIGATION_PLAN_2026-10-18.md` §3.4; ADR-0004 decision 37; Appendix B, item 29): (i) a simulation of H1's precision from the pilot's saved aggregates at the v4 test size is the design justification of §3.6; H1 stays at lower bound > 0.10; (ii) key secondary estimand 9: the 95 % lower bound of ρ(`cnxt_grid`, seed 17) on internal test > 0, the fifth test of BH family F6 at q = 0.05, outside the fixed sequence; (iii) CERTIFIED-minority: a label, not a tier, for positive-consequent rules not CERTIFIED under E29 with `m_i` ≥ 15 and Wilson 95 % lower bound ≥ 0.60 under the same first-match counting (E34), reported as weaker evidence and counted only toward the named sensitivity criterion 1-minority; E29, the tiers, the routes, H5 and the primary adequacy criteria unchanged; (iv) S08 (the 100 cross-fitted fine-tunes and the 5 v3-reference folds) runs on the Modal L40S with the same image, recipe and strict FP32 as S06 and S07, instead of the Colab L4 (amends D53; PI decision later the same day, item 29g); every fine-tune then runs on one GPU type, so the four-fit hardware bridge, kept in the interview (item 29d), is struck and the hardware-split limitation is withdrawn; (v) MIMIC moves to the follow-up paper now (`BLOCKED_DATA_ACCESS`; the PI's PhysioNet application is under review); returned to this paper only by a dated amendment if access is archived by 6 November 2026 and S18 can finish before S19 (D46); no S18 code meanwhile; RSNA remains the external cohort and R-D4 a declared deviation; (vi) only W2b (the four pretraining-sensitivity fine-tunes, with key secondary estimand 7) is deferrable: if S19 for H1, H2 and the other key secondary estimands is not complete by 20 November 2026, W2b moves to the first revision of this paper; the decision-9 audits stay required; otherwise scope wins and the date moves (D45). *Cross-reference added 2026-10-25: one exception to "otherwise scope wins" now applies: if on 20 November 2026 S19 is complete for H1, H2 and the key secondary estimands other than estimand 7 and only W2b is not, W2b moves to the first revision automatically, on the date alone, with no PI discretion to wait (§15 deferral rule; PI DECISION 2026-10-23, `requests/20261023-1243_PI_decisions_interview_nonlinear_K46_K49_R04_W2b_FINAL.md`, item 1.2; A7-SCI-20261023-R04W2B; HG-8 approved 2026-10-28).* *Status 2026-10-21: the MIMIC move of (v) was reversed under D46 on 2026-10-20 (§4.6).* | §1.4, §3.3, §3.4, §3.6, §4.6, §8.1.1, §8.1.3–§8.1.5, §8.3, §11.8, §13.3, §14, §15, §15.3, §17, §19.2 |

---

## 1. Executive research concept and novelty claim

### 1.1 Research concept

Develop a post-hoc audit for adult frontal chest X-ray opacity classifiers trained on PadChest-GR that ends in **legible production rules**, and test whether a classifier's architecture can be designed to make that audit work. Version 4.0.0 builds a **semantics-ready network**: its last representation before an exact linear head is a 4 × 4 spatial grid on the input canvas (Decision D24), compared in a 2×2 factorial with the global-average-pooled representation of version 3.0.0 over two backbones, ConvNeXt-Tiny and ResNet-50 (Decision D23). After freezing each image predictor, reconstruct a structured radiographic representation from its bottleneck activations by an inspectable affine transition, discretize the reconstruction into named symbolic states, learn an **ordered production rulebook** (IF–THEN rules over those states, ending in a default rule) that reproduces the predictor's decision, certify every rule on held-out validation patients, and test the unchanged, tier-labelled bundles on the internal test set, RSNA and a fixed MIMIC-CXR sample (the MIMIC branch is deferred; §4.6):

`opacity phenotype -> annotation-supported anatomy (laterality, zones, lobes) -> image-frame and mask-normalized geometry -> distribution -> associated findings -> evidence quality -> ordered production rules with certification tiers`.

The question is **which parts of the model's behavior can be reconstructed and stated as production rules in observable, reference-supported terms, how strongly each rule is certified, which parts cease to be verifiable under annotation uncertainty, incomplete localization, or institutional shift, and how much the network's bottleneck design changes the answer.** The pilot on the training split motivated the redesign: the pooled 2048-d ResNet-50 vector did not encode position (geometry-family ρ = −0.043; centroid, band and side semantics at chance even on encoder-training images), and under the amended 3.0.0 gate the primary geometry rulebook was empty in every fold (`pilot/RESULTS.md`). Version 4.0.0 asks on sealed data whether a spatial bottleneck changes the reconstruction, keeps the pooled ResNet-50 as a comparator so that the pilot's negative finding is itself tested, and always delivers a rulebook whose rules are labelled by how well held-out evidence supports them. The study is not a system for confirming infectious pneumonia. A radiographic opacity, a report's differential diagnosis, a dataset's pneumonia-related label and a clinically established pneumonia diagnosis are different endpoints. PadChest-GR deliberately omits `pneumonia` from its finding vocabulary because it requires clinical context; RSNA's annotations concern opacities compatible with possible pneumonia; MIMIC's CheXpert `Lung Opacity` is a report-derived label. These restrictions determine the study's claims. [D1–D5, D8–D9; **VERIFIED**]

The image-only predictor and its explanations are separate outputs. A predicted opacity score is always available, and the production rulebook always returns a rule-based decision with the tier of the rule that produced it; a case decided by an UNCERTIFIED rule or by the default rule is reported as such, never as certified evidence. Conversely, a reconstructed semantic feature can be evaluated whatever the rulebook contains. Never suppress a failed stage by substituting measured reference features for reconstructed features at inference.

### 1.2 Central research question

> Can a chest-radiograph classifier be designed so that its decisions can be stated as legible, certified production rules over its own representation? Specifically: can the bottleneck activations of frozen, multi-label chest-radiograph classifiers be transitioned, by a leakage-controlled affine operator, into a typed radiographic description (phenotype, laterality, zones, geometric extent, distribution, associated findings) with quantified per-feature fidelity in interpretable units; does a spatial-grid bottleneck improve that reconstruction over global average pooling with the backbone held fixed; does the audited head's decision direction lie in the span of the recovered concepts; and what ordered production rulebook over the reconstructed description reproduces the predictor's decision — with which rules certified, provisional or uncertified on held-out patients, and with what coverage, fidelity and balanced fidelity per certification tier on the internal test set and under independent external shift?

### 1.3 Contribution to claim, conditional on the results

The intended contribution is an **evidence-typed, factorial image-processing audit that ends in certified production rules**. It (i) designs a classifier's bottleneck for semantic auditability and measures, in a controlled 2×2 factorial with five training seeds per cell, what the spatial bottleneck and the backbone each contribute; (ii) connects frozen neural features to reference-supported radiographic descriptors and quantifies reconstruction, decision alignment and localization separately; (iii) delivers, for every in-scope head, a legible ordered production rulebook whose every rule carries a prespecified certification tier earned on held-out validation patients; and (iv) reports where the evidence does not support a feature, rule or route. The methodological emphasis is the handling of annotation omission, incompatible label meanings, uncertain semantics, algorithmic auxiliary evidence and geometry-derived explanations across three different reference systems, and the separation of rule production (always) from rule certification (only where the evidence supports it).

Do not claim invention of the transition matrix, ridge regression, Lie-algebra regularization, entropy-density discretization, rough sets, decision lists or sequential covering. Those mechanisms are inherited [P1–P6] or standard. Nor claim invention of spatial pooling, ConvNeXt, class-activation mapping, Grad-CAM or concept bottlenecks. A publishable advance must be demonstrated through the implemented semantic contract, the controlled architectural comparison, the certified rulebooks, the external failure analysis and the reproducible evidence chain, not through a renamed combination of established components.

### 1.4 Primary and secondary outputs

The paper has two primary outputs: a confirmatory reconstruction result (tested) and the production rulebook (produced and certified, not a hypothesis).

**Primary output 1: reconstruction (co-primary hypotheses).** Patient-weighted, feature-wise semantic reconstruction on PadChest-GR's internal test set for the primary cell `cnxt_grid` (fine-tuning seed 17), summarized by the prespecified geometry-family aggregate ρ of Section 3.3 and judged against the smallest effect of interest of Decision D12 (H1); if H1 holds, the bottleneck contrast Δρ between `cnxt_grid` and `cnxt_gap` (H2). H1 and H2 form a fixed-sequence co-primary (Decision D28).

**Primary output 2: the production rulebook of the primary core head (Decision D36).** The ordered production rulebook explaining `d_model` of `cnxt_grid` (seed 17): at most 12 legible IF–THEN rules of at most 3 conditions plus a default rule, each with its certification tier from the pooled validation split, published as `rulebook.json`, `rulebook.md`, a LaTeX table and a one-page rulebook card (§11.10). Its frozen test-set evaluation reports coverage, fidelity and balanced fidelity per route tier, and the prespecified **rulebook adequacy criteria** of Section 3.3 are reported as met or not met, next to the CART, 1R and majority-class baselines.

**Key secondary output.** Reconstruction of core-finding laterality (left, right, bilateral) against radiologist-reviewed location labels (internal) and against mask-assigned box side (internal cross-check and RSNA external), with binary metrics, for every cell.

**Key secondary estimands.** The backbone contrasts and the backbone × bottleneck interaction; seed variance over five fine-tuning seeds per cell; cross-fit optimism (full-train versus cross-fitted reconstruction); the decision-span audit; pretraining-seed variance (deferrable under the rule of Section 15); the superiority of `cnxt_grid` over the mean baseline (95 % lower bound of ρ > 0; Section 3.3).

**Required secondary outputs.** The core-head production rulebooks of the three other cells (seed 17), with tiers, adequacy criteria and baselines; the descriptive core-head rulebook and ρ of the v3 reference cell `rn50_gap_v3ref` (Decision D40); one descriptive production rulebook per auxiliary head of `cnxt_grid` (Decision D38); the label-companion and measured-B oracle rulebooks of the primary cell in the same ordered-list form; cross-validated certification and rule-set stability across folds and the five seeds; two separately reported external transport analyses with annotation-compatibility qualifications (the MIMIC analysis `NE` while deferred), including the frozen rulebooks' routes and fidelity on RSNA; simpler-discretizer comparisons; the affine-versus-nonlinear comparison under a frozen criterion; the separately trained box detector and its comparison with transition-based semantic localization; exact grid attribution of the grid cells and Grad-CAM of all four cells against the radiologist boxes; the randomization and permutation controls; the ETM branch (Decision D17 rev.).

**Optional branches.** None. ETM, Grad-CAM, the five-seed training replication and the comparator cells are required in version 4.0.0. The DenseNet-121 encoder sensitivity and the `A_spatial` sensitivity of version 3.0.0 are withdrawn, superseded by the factorial (§8.5).

**Outside scope.** Clinical utility, physician preference, diagnostic safety, patient outcomes, workflow benefit, causal explanation, and any statement about infectious etiology.

### 1.5 Intended use and non-claims

- Outputs are audit artifacts: matrices, transition weights, per-feature fidelity tables, rulebooks, route statistics. They are not diagnostic outputs.
- Pneumonia is not established by a chest radiograph alone; the ATS/IDSA framing distinguishes radiographic infiltrate from clinical diagnosis [S4 context; §5]. This project keeps three vocabularies apart and never conflates them: **dataset label** (PadChest-GR finding inventory, RSNA `Target`, MIMIC CheXpert state), **radiographic finding** (opacity, consolidation, effusion and their geometry), **clinical diagnosis** (never claimed).
- No clinicians are recruited. Reader variability is quantified only from the multi-reader structure already released with the data (PadChest-GR two-reader box sets; RSNA multi-reader test annotations if released with the mapping).
- Transition weights are fitted associations under the training distribution, not causal or physiological statements [P6, Appendix C].
- A case decided by the default rule or by an UNCERTIFIED rule has no certified rule evidence; a certification tier states fidelity to the model's decision on held-out patients, not clinical correctness, and no route is evidence of clinically safe deferral [P5 §3.5].

---

## 2. Methodological lineage from all six papers

### 2.1 Source-by-source reconstruction (corrected against the page-referenced fact sheets)

| Source and reviewed artifact | Scientific objective, inputs, A and B | Estimation and downstream mechanisms | Evidence boundary and what this study inherits |
|---|---|---|---|
| **P1**, *Mathematics* 2024;12:1024, 32 pp. | Relate formal deep-model features to an understandable representation on the same objects. MNIST: penultimate CNN activations (k = 490) to raw pixels (l = 784); FNC-1: RoBERTa penultimate features (768) to TF-IDF (1024); Iris: a 2-D MDS plane to the four raw features in a human-in-the-loop hyperplane procedure. | Operationally `AT ≈ B` with `T ≈ A⁺B`, `A⁺ = VΣ⁺Uᵀ` (Eqs. 5–9); Eqs. (3) and (10) are printed in column style (`B = TA`, `b* = Ta*`) although every computation uses the row form. MDS is the only visual-analytics reducer used; t-SNE appears only as a reference title. No centering, regularization, intercept, PCA or singular-value threshold. Evaluation by SSIM/PSNR (MNIST) and class-wise F1 (FNC-1). | Inherit aligned object rows and feature-to-feature reconstruction; use the raw pseudoinverse only as the historical baseline (it interpolates fitted rows exactly when under-determined). Do not inherit subjective trust as validation, manual boundary editing, "change of basis" wording, or "penultimate weights" wording for per-sample activations. |
| **P2**, *Front. Artif. Intell.* 2024;7:1482141, 13 pp. | Remove the need for a paired interpretable model: build B from expert-defined, measurable features. ECG (m = 52,180, k = 8,192, l = 3) and cardiac MRI (m = 100, k = 1,024, l = 20). | Same pseudoinverse estimator as P1, no centering or regularization; six admissible sources of feature values; four selection criteria and five construction steps; class-level Cohen's κ between predictor labels and labels implied by reconstructed features. PCA is used as a visual check; t-SNE is named, not illustrated; MDS does not appear. The MRI fit is under-determined (m < k). | Inherit the registry-as-design-object idea, measurable definitions with units, and the four criteria with "expert consensus" replaced by standards-based grounding. Do not inherit a new expert panel, class-level κ as the only fidelity measure, or the unregularized estimator. |
| **P3**, ETM, supplied February 16, 2026 main text plus April 4, 2026 supplement (37 pp.); published as *Mach. Learn. Knowl. Extr.* 2026;8(4):92 | Map formal to mental features while approximately intertwining a Lie-group action: `B ≈ A Tᵀ` with `T ∈ ℝ^{l×k}` (Eq. 1; Appendix A prints the transposed shape). Executed only for SO(2) rotation on MNIST; SE(2) only in a linear toy. | Generators by finite differences (Eq. 8 forward; main text uses central differences with ε = 0.1 rad and Tikhonov α_J = 10⁻³; the supplement's released code uses ε = 10⁻⁴ with SVD-truncated pseudoinverses at τ = 10⁻⁸, unreconciled). Objective Eq. (17) `‖Bᵀ − TAᵀ‖²_F + λ Σ‖TJ^A_i − J^B_i T‖²_F`; the stacked system Eq. (20) and Algorithm 1 use `λ·K_i`, so the effective squared penalty is λ². SVD or LSQR without materializing Kronecker products. Metrics MSE/SSIM/PSNR, SymDef, NSD, drop. λ grid {0, 10⁻³, 10⁻², 10⁻¹, 0.5, 1, 5, 10}, operating point 0.5. Over-regularization warning; residual diagnostics η_A, η_B and an L-curve heuristic are named in the supplement without a knee formula. | Inherit an optional symmetry experiment only with actual image actions and analytic semantic actions. Treat penalty bookkeeping, step size and residual diagnostics as project-defined. Discrete groups (flips) are not treated in P3; their exclusion here is a project decision. The controlled S6 benchmark reduces SymDef by a factor of about 4 (0.77 → 0.19), not by three orders of magnitude; acceptance tests must not borrow that ratio. |
| **P4**, SEMTRA, *Mach. Learn. Knowl. Extr.* 2026;8(7):181, 43 pp. incl. supplement | Frozen representation to continuous semantics to symbolic audit on AwA2 (class-level attribute prototypes), SUN and Derm7pt. The fidelity target is a ridge classifier on compressed features, not the CNN head. | Center A, rank-64 SVD retaining 95 % variance, ridge with one global α from {0.01, 0.1, 1, 10, 100}, min–max targets, analytic intercept `b₀ = b̄ − āT` (printed inconsistently with the centered design). Attribute score Eq. (8) with q = 18. WEDD: Gaussian KDE with Silverman bandwidth, entropy base N_c, candidate-wise min–max normalization, λ_H = 0.65, max depth 2, min bin 30, min gain 0.002; no bootstrap stability gate. Rough sets: indiscernibility, lower approximation, greedy constrained reducts with τ = 0.84 and s_min = 18, no maximum length; rules are not pure. Conflicts are formally resolved by an integral support score with a class-prior tie-break (Eq. 17), and soft matches emit labels, although the metric accounting treats conflicts as non-covered. Metrics Eqs. (19)–(24). 60/20/20 splits, seeds 42–46. Synthetic control reaches macro-F1 0.879 at zero noise. | Inherit the staged pipeline, target-explicit metrics (reconstruction → B, fidelity → predictor, accuracy → labels), the WEDD profile and the audit-tax framing. Depart explicitly: no label on conflict, no label from soft matching, explicit partition of routes, per-target λ, an intercept consistent with the centered design, a stability gate, a maximum rule length, and synthetic acceptance thresholds defined on this project's own generator. |
| **P5**, CARDIA-X, supplied September 6, 2026 manuscript plus supplement (60 pp.) | ECG audit: 52-target typed contract, 512-channel pre-activation representation, masked targets, PTB-XL development and LUDB external branch. | Zero-variance removal, standardization, PCA at 0.99 variance (rank 13), masked per-target ridge solved by SVD with cutoff `max(\|O_j\|, r)·ε·s₁`; one global λ = 100 locked; intercept fixed at zero in standardized space although targets are centered per target on observed rows while Z is centered globally. Typed transforms in prose (winsorize 0.5/99.5 + standardize; log(1+x) for counts and the unbounded ratio; clipped logit for bounded). Nonlinear criterion met (+8.74 %) yet the executed pipeline stayed affine. WEDD with uniform counting kernel, robust bandwidth, base-2 entropy, α = 0.65, depth 3, min leaf 10, gain 10⁻⁶, 500 patient-cluster replicates, selection frequency ≥ 0.60 within 0.10 IQR, flip rate ≤ 0.10; depth-2 leaves were the unstable structure. Variable-precision tier β = 0.10. Soft-match fraction 0.60, penalty c_γ = 0.25, hard-veto criticality 1.50. No numeric support or confidence gate, no enumerated reason codes, ECE with equal-width bins. Estimator-to-partition registry (38 objects), notation registry (121 symbols), replay boundary, explicit empty result, and a diagnosed label-export failure reported instead of a rulebook. | Inherit typed units, masks, branch boundaries, the stability gate, the variable-precision tier, the empty-result discipline (for in-scope rulebook heads replaced in version 4.0.0 by the production-rulebook guarantee with certification tiers, D36; it still governs non-estimable metrics), the registries and the replay boundary. Numeric class gates, reason codes, per-target λ and the unpenalized intercept are project definitions, not P5 inheritances. |
| **P6**, XAI-CRI, supplied September 2, 2026 manuscript (28 pp.) | Cardiac MRI (ACDC development, 100-case M&Ms external): deterministic image/mask descriptors as A, measured CMR quantities as B; the evaluated A is not a trained neural latent. | `B̂ = AT`, ridge with λ by internal CV; training-only median imputers, 1st/99th percentile clipping, Z-scaling for A; NRMSE normalized by the evaluation-split SD; four QC severities with feature-level exclusion; WEDD displayed as raw entropy plus Gaussian density without normalization or parameters; a 200-rule book induced on measured B; masked Hamming similarity as evidence only; margin-based conflict resolution not fully excluded; unsupported predicates left unmatched; perturbation diagnostics per family; synthetic 10-d → 6-d → 3-rule control with seed 20260613; assets generated from frozen reports; SHA-256 release manifest. | Inherit row alignment by `sample_id`, feature-level QC exclusion, external freezing, unsupported-predicate handling, per-family perturbation diagnostics and the manuscript-asset discipline. Do not present P6's measured-B rulebook figures as precedent for rules over reconstructed semantics; do not inherit evaluation-split normalization for the primary metric. |

### 2.2 Reconciliation table: never silently combine these definitions

| Issue | Source definitions or discrepancy | Binding decision for this project | Status |
|---|---|---|---|
| Matrix orientation | P1/P2 print `B = TA` yet compute `AT ≈ B`; P3 uses `T ∈ ℝ^{l×k}` with `B ≈ ATᵀ` (and prints the transposed shape in its appendix); P4–P6 use `T ∈ ℝ^{k×l}`. | Row convention everywhere: `A ∈ ℝ^{n×k}`, `B ∈ ℝ^{n×l}`, `T ∈ ℝ^{k×l}`, predictions `AT + intercept`. The ETM operator is `U = Tᵀ` where expressly declared (Section 10). | Inherited objective; explicit dimensional repair |
| Meaning of transition | P1/P2 liken the operation to a change of basis. | A rectangular approximate regression is not generally invertible, a basis change or a causal relation. | Restriction |
| "Weights" wording | P1 calls per-sample activations "weight coefficients". | Extract per-image activations; the network parameters are the same for every image. | Clarification |
| Visual analytics | P1 uses MDS; P2 names PCA and t-SNE and illustrates PCA only. | Visualization is descriptive; no embedding determines row alignment or eligibility. | Optional diagnostic |
| Intercept | P4 centers A then prints the uncentered-design intercept `b₀ = b̄ − āT`, which double-centers if applied literally. P5 fixes `c = 0` although observed-row masks differ per target. | Fit an unpenalized intercept per target on that target's observed training rows (Section 9.2); use one of the two exactly equivalent formulations, never both corrections. | Explicit correction |
| Regularization notation | Ridge λ (P4/P5/P6) and ETM λ (P3) are different objects; P3 stacks `λK` while its objective has `λ‖·‖²`. | `lambda_ridge` and `gamma_etm` are distinct; stack `sqrt(gamma_etm)·K` for a `gamma_etm‖Ku‖²` penalty. | Explicit correction |
| Regularization selection | P4: one global α; P5: one global λ = 100; P6: internal CV. | Per-target λ on the inner folds of a nested, patient-grouped design (Section 9.3); a single global λ is a sensitivity. | Project extension |
| Latent rank | P4: 64 components at 95 %; P5: 0.99 variance (rank 13). | Smallest rank retaining 99 % training variance, capped at 128 and at `n_train − 1`; caps 32/64 as sensitivities; the achieved variance is reported. | Project choice |
| Target transforms | P4: min–max to [0,1]; P5: typed transforms (winsorize/standardize, log1p, clipped logit). | Identity for binary targets and for genuinely bounded geometry fractions; standardization on observed training rows; `log1p` for counts as a named sensitivity; no clipped logit in the primary fit (Section 9.1). | Project choice; do not mix within one run |
| Finite differences (ETM) | P3 Eq. (8) forward; main text central ε = 0.1 rad; released code ε = 10⁻⁴. | Central differences with physically declared steps and a half/default/double step study (Section 10.2). | New configuration |
| Linear interpretability | P3's "cognitive linearity" hypothesis; P5's nonlinear criterion was met but not adopted. | Linearity is an inspectable restriction tested against matched mean and nonlinear baselines; the executed audit remains affine regardless of the outcome, which is reported. | Restricted inheritance |
| WEDD kernel/objective | P4: Gaussian KDE, base-N_c entropy, candidate-wise min–max; P5: uniform counting kernel, base 2, min–max; P6: raw entropy plus Gaussian density, unnormalized. | Primary `wedd_gaussian_mm_v1` (P4 profile, base 2, which equals base N_c for a binary decision) with the P5 stability gate; `wedd_uniform_mm_v1` as a named sensitivity; P6's unnormalized form is not used. | Selected implementation (D15) |
| WEDD stability | Absent in P4; P5 uses 500 patient-cluster replicates, ≥ 0.60 selection frequency within 0.10 IQR, flip rate ≤ 0.10. | Adopt the P5 gate on training anchors (Section 11.4). | Inherited from P5 |
| Rule purity | P4 lower approximations are pure but its rules satisfy only τ = 0.84 and traces show far lower confidence; P5 defines a variable-precision tier β = 0.10. | Candidate ladder: L1 = variable precision β = 0.10 (confidence ≥ 0.90, support ≥ 30), L2 (≥ 0.80, ≥ 30), L3 (≥ 0.70, ≥ 20); confidence-1 rules flagged `strict_on_discovery`; held-out certification tiers are separate from discovery levels; no wording of logical certainty for non-strict rules (Section 11.5). | Separated definitions (D11 rev., D36) |
| Support | P4 §3.4 defines joint support, its Table 8 footnote antecedent coverage; P5 Eq. (14) uses antecedent support. | Store `antecedent_n`, `joint_n`, `confidence = joint_n/antecedent_n`; no unlabeled "support" field. | Reconciliation |
| Maximum rule length | Not defined in P4 or P5 (observed mean ≈ 4 in P4). | At most 3 conditions per rule and 12 rules plus a default rule (D39) [PRESPEC; 3.0.0 used `L_max = 4`]. | Project constant |
| Conflict and soft inference | P4 resolves conflicts by score with a class-prior tie-break and emits labels on soft matches; P5 routes conflicts without score-based resolution; P6 abstains or routes to review "without sufficient confidence margin". | Ordered decision list with first-match semantics and an explicit default rule (D36): no score-based resolution and no route-level conflict; the conflict-encounter rate is reported as a diagnostic; near-miss (soft) matches are listed for default-route cases and never change a decision; routes by certification tier partition every case with a valid A (Section 11.9). | Conservative adaptation (rev. v4) |
| Coverage | Sources variously count a fired rule or an accepted deterministic output. | Every case is decided by exactly one rule; coverage, fidelity and balanced fidelity are reported per route tier (certified, provisional, uncertified, default) and overall (Section 13.2). | Reconciliation (rev. v4) |
| Normalized error | P6 Eq. (13) uses evaluation-split SD; other text uses training SD. | Training SD of the target for all splits; evaluation-SD normalization is a separately named sensitivity. | Explicit choice |
| Calibration bins | P5: 10 equal-width bins; P6: 10 equal-mass bins. | 10 equal-mass bins with realized-bin reporting (Section 13.2); equal-width as a display sensitivity. | Explicit choice |
| Numeric class gates | Not in P5 (qualitative only). | Project values in Section 11.2 [PRESPEC]. | Project constants |
| Reason codes | "Reason-coded abstention" in P5 without an enumerated list; four outputs in P6. | Enumerated codes in `registry/reason_codes.yaml`, kept for accounting of why no earlier rule fired (Section 11.9). | Project definition |
| Predicate alignment score | P5 Eq. (15): six weighted components summing to 0.94, normalized; P6 Eq. (9): weighted mean minus penalties plus abstention credit. | Not used. Radiographic pattern templates are descriptive research templates without a numeric alignment score in the first study (Section 11.13). | Not adopted |
| Synthetic acceptance thresholds | P4's own generator reaches macro-F1 0.879 at zero noise; P3's S6 SymDef ratio ≈ 0.24. | Acceptance thresholds are defined on this project's own exactly recoverable generators (Section 15.2), never borrowed from source results. | Project definition |
| External evidence | P5 fits a separate external-branch transition and forbids rules from it; P6 applies only the transition externally. | Neither RSNA nor MIMIC receives any fitting, calibration, tuning, feature selection or rule induction; a separately fitted `T_mimic` is not part of this study (Section 12.3). | P6-style boundary |
| Measured vs reconstructed B | P6's rulebook is induced on measured B; P4 on reconstructed B̂. | Production rules use reconstructed B̂: discovered on the cross-fitted out-of-fold reconstruction and certified with the frozen full-train bundle (D37); measured-B rules are an oracle ablation with separate paths and names. | No mixing |
| QC and safety | P6 initializes human adjudication as `pending_review`; P5 separates structural from clinically appropriate deferral. | Automated QC is not radiologist adjudication; neither the default route nor a QC exclusion is proven safe deferral; no clinician task is created. | Reporting restriction |
| Clinical thresholds | ECG timing and CMR volume thresholds are domain-specific. | None transfers to CXR. Image-box ratios receive research discretization; no severity cutoffs are invented. | Domain-specific |

### 2.3 Fact corrections applied relative to version 2.0.0 and the historical drafts

| Item | Earlier statement | Corrected statement (source) |
|---|---|---|
| P1 visual analytics | "MDS/t-SNE" | MDS only; t-SNE is a cited title (P1 fact sheet §3.5). |
| P2 visual analytics | "MDS/PCA/t-SNE illustrations" | PCA illustrated, t-SNE named, MDS absent (P2 fact sheet §6f). |
| P2 value sources | "four ways" | Six enumerated ways (P2 §3.2, p. 5). |
| P3 status and identifiers | "MAKE 2026;8:92" from the PDF | The supplied PDF carries placeholders; the published record is MAKE 2026, 8(4), 92, DOI 10.3390/make8040092 (Crossref, issued 2026-04-06). |
| P3 operator symbol | "column operator U" | P3 calls the operator T; U is its SVD factor (P3 fact sheet §2). |
| P3 synthetic ratio | "SymDef ≤ 10⁻³ × baseline (S6)" | Table S6 ratio ≈ 0.24; the 10⁻³ pattern belongs to the MDS-proxy synthetic (P3 fact sheet §8). |
| P4 conflict handling | "P4 abstains on conflict" | P4 formally resolves conflicts (Eq. 17) and emits labels on soft matches; its accounting treats conflicts as non-covered (P4 fact sheet §5). |
| P4 fidelity target | "the CNN" | A ridge classifier on compressed ResNet-101 features (P4 p. 12, p. 30). |
| P4 rank | "randomized SVD at 0.99 variance" | 64 components retaining 95 % variance (P4 p. 30). |
| P4 synthetic layer | "10-d → 6-d → 3 rules" | 10-d formal space and three rules; no 6-d semantic layer is described (P4 pp. 13, 23). The 6-d layer belongs to P6's control. |
| P5 λ selection | "per target" | One global λ = 100 locked (P5 p. 45). |
| P5 nonlinear criterion | "not met" implied | Met (+8.74 %), yet the affine pipeline was retained (P5 §4.3, S3.4). |
| P5 class gates | "≥ 100/≥ 30/≥ 30 positives, AUROC CI > 0.60" | Not in P5; project constants (P5 fact sheet items 49–50). |
| P5 ECE | "10 equal-mass bins" | 10 equal-width bins (P5 p. 11). |
| P5 DECIDE-AI | "not applicable" | "Applied selectively; no live clinical evaluation" (P5 p. 4). |
| P6 rule metadata | "π_r, eligibility, VPRS flag from P6 §3.7" | Not in P6; project additions (P6 fact sheet §7). |
| P6 clipping | 0.5/99.5 percentiles attributed to P6 | P6 clips at 1st/99th percentiles (P6 p. 5). |
| RSNA counts | "recount after acquisition" | 29,894 examinations from 12,274 unique patients after 106 exclusions; 1,639 examinations from minors; patients recur up to 75 times [D5, **VERIFIED**]. |
| RSNA identifiers | "patientId is an image UUID" | Confirmed; the official RSNA-to-NIH mapping file is published on the RSNA page [D4]. |
| PadChest-GR licence | "research-use agreement" | The paper is CC BY 4.0; the dataset is request-based under the PadChest Research Use Agreement [D1–D3]. |
| PadChest-GR priors | "some readers had access to prior examinations" | The prior image was always displayed when available (31.7 % of studies) [D2]. |
| PadChest-GR vocabulary | "edema unsupported until proven" | `pneumonia` and `edema` are absent from the vocabulary; `infiltrates` appears in the non-stratified list (154 images); the alveolar-pattern group contains consolidation, cavitation, air bronchogram and abscess [D2]. |
| CheXpert Plus | "223,462 images" | 223,462 image–report pairs; 223,228 unique images [D7]. |
| MIMIC accounting | "227,835 studies" | 227,835 studies (DICOM release) versus 227,827 reports (JPG page); 65,379 patients appears in the data paper only [D8–D9]. |
| STARD-AI correction | "July 2026" | Nature Medicine 2026;32(9):3493, issued 2026-07-13; concerns the steering-committee author list [S6]. |

### 2.4 Feature-construction lessons carried forward

P1 shows that the mental representation can be pixels, term features or physical measurements rather than another neural embedding. P2 makes the feature registry the central design object: define the concept, obtain reproducible measurements, align them to the same objects as A; its under-determined MRI fit is the concrete motivation for a regularized, rank-reduced estimator. P3 requires the extraction function to be rerun on transformed inputs; an arbitrary linear action on a visualization is not an image transformation. P4 adds eligibility and symbolic compression and shows through its own results that compact rules can have far lower fidelity than the predictor (covered fidelity 0.40 against 0.71 predictor accuracy). P5 adds type-dependent transforms, observation masks, class-support gating, threshold stability and the distinction between replayable downstream analysis and undocumented neural training. P6 adds native-image provenance, per-feature QC and explicit unsupported imaging predicates.

For chest radiographs these become: image-only activations in A; existing annotation, report, scene-graph and image-geometry evidence in B with explicit tiers; source-specific evidence states; quality-gated algorithmic masks only in a labelled secondary tier; no pseudo-labels presented as radiologist references; and no rule promoted because a visually plausible explanation exists.

### 2.5 Version 4.0.0 additions: the MRI Paper 2 design precedent and errata of version 3.0.0

**Internal design precedent `[MRI-P2]`.** The sister project's neural-encoder protocol (`__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-mri\docs\NEURAL_ENCODER_EXPERIMENT_PROTOCOL.md`; specified, not executed when this version was written) designs the neural network for the audit instead of auditing whatever network exists: a semantics-ready last representation feeding an exact linear head, every needed feature extracted from the model itself, a decision-span check of the head against the recovered concepts, attribution against the reference, and randomization controls. Version 4.0.0 adopts that design logic for chest radiographs (Decisions D22–D24, D29) with three differences: the bottleneck is a spatial 4 × 4 grid on the input canvas, because the primary semantics are image-frame geometry (§8.1.2); the design is tested in a 2×2 factorial with the 3.0.0 encoder as comparator rather than assumed (D23); and the decision-span audit is a held-out R² against a random-subspace null with no fixed cut-off, so the precedent's fixed η ≤ 0.10 rule is reported only descriptively (§13.5.3). `[MRI-P2]` is an internal precedent, not one of the six source papers and not evidence; nothing in this protocol depends on its results.

**Errata of version 3.0.0 corrected in place.**

| # | 3.0.0 statement | Correction in version 4.0.0 | Where |
|---|---|---|---|
| 1 | "Block C count: 10; block D count: 15." | Block D has **14** features in the registry (75 = 31 + 18 + 10 + 14 + 2) | §6.4 |
| 2 | Registry field `mental_model_tier` | The registry field is `mental_model_tier` | §6.1 |
| 3 | Rule-policy ablation `q` {4, 8} | `q` {4, 8, 12}, matching the feature-budget sensitivities of §11.2 | §13.3 |
| 4 | `tests/test_no_reference_at_inference.py` named as delivered | It was not in the checkout; it is a version 4.0.0 deliverable (§15.2 test 10) | §12.3, §15.2 |
| 5 | Source material "held on other storage", Q2 "to be inventoried later", and `BLOCKED_DATA_ACCESS_NOT_CREATED` for PadChest-GR and RSNA | PadChest-GR, RSNA with the NIH mapping and CheXmask have been mounted since September 26, 2026; their definitive B tables are `NOT_CREATED`, not blocked; only the MIMIC family is `BLOCKED_DATA_ACCESS` | §0, §19.2, Appendix A |
| 6 | Seeds 17 (primary) with 23 and 42 as sensitivities | Resolved by Decision D26: fine-tuning seeds 17, 23, 42, 101, 202 for every cell, seed 17 the frozen primary bundle | §8.1.4, §14.2 |
| 7 | Forbidden-partition lists naming `external_mimic` without `mimic_mscxr_selected_positive` | `mimic_mscxr_selected_positive` added wherever `external_mimic` is forbidden | `registry/estimator_partition_registry.csv` |
| 8 | Pilot primary estimand (not a 3.0.0 text error; recorded here because `pilot/` is frozen) | The pilot computed `ρ_j` from raw patient-weighted MAE (`pilot/steps/s05_transition.py`, lines 197–198) under fold-specific training SDs and averaged all six primary targets. Decision D12 normalizes each MAE by one training SD per target, which cancels within `ρ_j` when a single SD applies (§3.3), and aggregates only eligible targets. The pilot's headline ρ = −0.043 (−0.074 to −0.015) therefore uses all six targets; the eligible-only value under the protocol's definition was −0.021 (−0.055 to 0.013) (`pilot/RESULTS.md`). Neither value is a version 4.0.0 result | §0, §3.3 |

---

## 3. Research questions, hypotheses, and estimands

### 3.1 Endpoints and target separation

**Development endpoint (audited head).** `Y_pcgr_core` is the **complete positive-annotation inventory endpoint**: 1 when at least one positive finding of the study has an exact released label in `{alveolar pattern, consolidation, infiltrates}`; 0 when the inventory is complete and no core finding is positive, uncertain or conflicting; missing (masked) when the only qualifying evidence is uncertain or when core assertions conflict. Preserve the three components separately. `infiltrates` is a legacy dataset token, not a newly endorsed category. `cavitation`, `abscess` and `air bronchogram` are excluded from the union even though PadChest-GR groups them under an alveolar-pattern heading in its stratification table [D2]. The narrower union `{alveolar pattern, consolidation}` is a prespecified endpoint sensitivity, not a post-test replacement.

**Auxiliary heads (Decision D14).** For every PadChest-GR stratification category except the normal category (`Normal` in the release's `label_group`; `Negative` in the paper's Table A.1), define `Y_aux_<slug>` = 1 if any positive finding of the study carries that category's exact label, 0 if the inventory is complete and none does, missing under uncertainty or conflict. At cohort build, freeze the list of categories with ≥ 100 positive **training** studies into `configs/base_model/heads.frozen.yaml`; only those become heads. Auxiliary heads shape the latent space and are evaluated descriptively; their labels never enter B as explanatory features. In version 4.0.0 the decision `d_h` of each auxiliary head of `cnxt_grid` (seed 17) is the consequent of a secondary, descriptive production rulebook (Decision D38; 3.0.0 excluded auxiliary heads as consequents).

**Exact source-category mapping (PI decision, 20 October 2026; A7-SCI-20261020-1521).** The source category-to-exact-finding-label relationship must be explicitly published and hash-bound through the reviewed source/acceptance contracts; category names or study-level co-occurrence do not supply that relationship. If any exact source finding label in a selected category is uncovered by the frozen registry's block-A tokens, that category mapping remains unresolved and is refused. Never silently drop the finding label or category, infer a negative, or invent a crosswalk. Preserve the complete selected candidate-head inventory with separate typed unresolved diagnostics; do not add undeclared schema fields or silently change selected membership. **Whole-file withholding subsequently confirmed by the PI (20 October 2026; A7-SCI-20261020-1450):** withhold the final strict `heads_frozen/1` file until every selected category mapping resolves. All S06–S09 training, including the core head, waits because the complete head set defines each trained model. If a selected category truly cannot be resolved, the PI decides then whether to remove it through a separate dated amendment; no category removal is pre-approved. Unrelated code and inspection work that does not require frozen heads continues. This rule supplies no original-source authenticity, accepted input or real-stage admission.

**External endpoints.** `Y_rsna_possible_opacity` is RSNA's `Target` (opacity that may represent pneumonia in the appropriate clinical setting); `Target = 0` is not necessarily a normal image and includes the source class "No Lung Opacity / Not Normal". `Y_mimic_report_opacity` is the MIMIC-CXR-JPG 2.1.0 CheXpert `Lung Opacity` state: 1 positive, 0 explicit negative, −1 uncertain, blank unmentioned; the latter two are masked for binary accuracy, never recoded. A separately named MIMIC `Consolidation` state is a semantic comparator, not a substitute for the PadChest union. The three endpoints are related but nonidentical; no pooled accuracy is reported.

**Rule decision.** The primary production rulebook explains `d_model(x) = 1[p_core,calibrated(x) ≥ t_model]`, the frozen core-head decision of `cnxt_grid` (seed 17; Decision D13), and each comparator cell's core rulebook explains that cell's `d_model`. On the train split the consequent is the cross-fitted out-of-fold decision of §8.1.6 (Decision D37). The production rulebook is a primary **output** whose existence is guaranteed and whose quality is reported through certification tiers and the adequacy criteria of Section 3.3; it is not a hypothesis (Decision D36). The label-companion rulebook uses `d_reference = Y_pcgr_core` with its own configuration, directory and estimand. No consequent label may be inserted into A or copied into B. A clinically worded absence in B requires explicit negative evidence (Section 6.1); an inventory absence in Y only denotes no qualifying positive annotation.

### 3.2 Prespecified questions

| Question | Hypothesis to test, not assume | Estimand and population |
|---|---|---|
| RQ1: semantic recoverability | Ridge reconstructs annotation-supported box geometry from the primary cell's bottleneck more accurately than the training-mean baseline by at least the smallest effect of interest (H1). | Patient-weighted relative MAE reduction per geometry family on internal test rows with valid references, aggregated by the frozen family rule (Section 3.3), for `cnxt_grid` seed 17; every other cell and seed reported. |
| RQ1b: laterality (key secondary) | Reconstructed core laterality agrees with radiologist-reviewed location labels better than prevalence. | AUROC and Brier for `core_left`, `core_right`, `core_bilateral` on internal test rows with observed location labels; agreement with mask-assigned side as cross-check; every cell. |
| RQ2: adequacy of linearity | The affine bridge may be competitive with a small nonlinear mapper, but need not be. | Paired held-out masked error difference on identical targets, rows, frozen A and masks; runtime and parameter count as co-outcomes; frozen decision criterion (Section 9.4). |
| RQ3: production rules | The predictor's decision can be stated as a legible ordered production rulebook over reconstructed semantics; the question is how much of it is certified on held-out patients. This is a produced output with prespecified adequacy criteria, not a hypothesis test. | Per route tier (certified, provisional, uncertified, default) and overall: coverage, fidelity and balanced fidelity to `d_model`, accuracy against `Y_pcgr_core`, on internal test; the adequacy criteria of Section 3.3; CART, 1R and majority baselines; per cell, plus the auxiliary heads of `cnxt_grid` (Section 11). |
| RQ4: transport | Geometric reconstruction transfers to RSNA; report-derived and scene-graph semantics transfer to MIMIC with shifted calibration; laterality transfers to RSNA via the mask tier. The MIMIC arm is `NE` while external B is deferred (§4.6). | Separately for RSNA and MIMIC: frozen external errors where a compatible observed reference exists, rule fidelity to the same predictor per route tier, endpoint compatibility, coverage and missingness shift. MS-CXR supplies selected positive phrase-box localization only. |
| RQ5: discretization | WEDD may improve threshold stability or the coverage–fidelity trade-off relative to entropy-only and quantile discretizers. | Paired differences under identical rule budgets, learners and certification. |
| RQ6: localization | Transition-based semantic localization (bands, mask zones, side) and the exact grid attribution of the grid cells are compared with a dedicated detector and with Grad-CAM in all four cells. | Per-image agreement with reference boxes; detector AP and FROC; pointing on the 4 × 4 grid and energy inside the box against centre and uniform nulls (Section 13.5.4). |
| RQ7: ETM | Generator regularization reduces finite-action inconsistency without collapsing geometric reconstruction. | Held-out finite-action defect and reconstruction jointly; generator residuals; flip-consistency defect; seed 17 of every cell. |
| RQ8: architecture | A spatial bottleneck makes A semantically auditable: with the ConvNeXt-Tiny backbone fixed, the spatial grid improves geometric reconstruction over global average pooling (H2); backbone and interaction effects are estimated. | Δρ = ρ(`cnxt_grid`) − ρ(`cnxt_gap`) on internal test, paired by patient (seed 17); backbone contrasts and the interaction; seed and pretraining variance (Sections 3.3, 13.5.1). |
| RQ9: decision alignment | The audited head's decision direction is better expressed through the reconstructed concepts than through random subspaces of the same dimension. | Held-out R² of the core logit on the reconstructed concept scores and its percentile in a null of ≥ 1,000 random equal-dimension subspaces of A, per cell (Section 13.5.3). |

### 3.3 Primary estimand, co-primary hypotheses, rulebook adequacy criteria and tests [PRESPEC; Decisions D12, D28, D36]

**Primary continuous target set:** `box_union_fraction`, `box_centroid_x`, `box_centroid_y`, `box_band_top_fraction`, `box_band_middle_fraction`, `box_band_bottom_fraction`. They describe annotation rectangles in the image frame, not diseased tissue. The estimand is computed for every cell and fine-tuning seed; the confirmatory tests use seed 17.

**Target eligibility for the estimand [PI DECISION 2026-10-22; clarification, version 4.0.0; A7-SCI-20261022-K25; HG-8 approved 2026-10-28].** Eligibility is frozen from development data only (Section 11.2). A primary target enters ρ when it passes the data-support gates of Section 11.2 — definition and provenance, reference availability and variability. These gates read no reconstruction, so they are identical in every cell, and H1 and H2 compare the same targets. The reconstruction gate of Section 11.2, which depends on each cell's out-of-fold reconstruction, decides only which reconstructed targets may become rule antecedents; ρ restricted to the targets that pass it in a cell is reported as a sensitivity.

**Family aggregation.** Three families: union area {`box_union_fraction`}; centroid {`box_centroid_x`, `box_centroid_y`}; band distribution {three band fractions}. For each eligible target `j` compute, on the internal test rows with an observed reference, the patient-weighted MAE of ridge (`MAE_ridge,j`) and of the observed-training-mean baseline (`MAE_mean,j`), each divided by the training SD `s_j,train`. The relative reduction is

\[
\rho_j = 1 - \frac{MAE_{ridge,j}}{MAE_{mean,j}}, \qquad
\rho_{fam} = \operatorname{mean}_{j \in fam}\rho_j, \qquad
\rho = \operatorname{mean}_{fam\ estimable}\rho_{fam}.
\]

Averaging within families first prevents the three additive bands from carrying three times the weight of total area. At least two families and at least two individual targets must be estimable; otherwise report feature-level results and withdraw the aggregate without redefining it. In every cell and seed a single full-train transition supplies one training SD per target, so the normalization cancels within each `ρ_j`; it stays in the definition (Decision D12) because the normalized MAEs are reported (Section 9.6). The pilot computed `ρ_j` from raw MAE under fold-specific SDs; Section 2.5 reconciles the two.

**Co-primary hypotheses in fixed sequence (Decision D28).** Both are judged on the internal test set with fine-tuning seed 17, by the paired patient-cluster bootstrap of Section 13.1 (2,000 replicates, seed 20260906, percentile intervals) with the same patient draw for ridge and mean and, for H2, for both cells. A family enters H2 only if it is estimable in both cells, so the two aggregates are paired on identical targets and patients.

- **H1.** The 95 % lower bound of `ρ(cnxt_grid)` exceeds **0.10** (Decision D12): the primary cell's transition reduces normalized geometric error by more than ten percent with confidence.
- **H2,** tested only if H1 is accepted. With

\[
\Delta\rho = \rho(\texttt{cnxt\_grid}) - \rho(\texttt{cnxt\_gap}), \tag{E21}
\]

  the 95 % lower bound of `Δρ` exceeds **0**: with the ConvNeXt-Tiny backbone fixed, the spatial-grid bottleneck reconstructs geometry better than global average pooling.

Each hypothesis is judged by its two-sided 95 % percentile interval (α = 0.05). Testing H2 only after H1 is accepted controls the familywise error rate of the pair at α without further correction, so H1 and H2 belong to no Benjamini–Hochberg family (Section 13.3). If H1 is not accepted, H2 is not tested and `Δρ` is reported as an estimate with its interval only. Plain superiority of `cnxt_grid` (lower bound > 0) is key secondary estimand 9 below (amendment of October 18, 2026); the point estimates, and plain superiority in the other cells and seeds, are reported alongside. Neither outcome establishes clinical relevance, and no minimum accuracy or coverage is a condition for truthful reporting.

**Rulebook adequacy criteria (Decision D36) [PRESPEC; `configs/v4/rules.yaml`].** For each in-scope production rulebook, and headlined for the core head of `cnxt_grid` (seed 17), three criteria are reported as **met** or **not met** on the frozen, tier-labelled rulebook. They are not hypothesis tests, they never change the rulebook, and a criterion that is not met is reported, never repaired:
1. **Certified rules for both classes:** at least one CERTIFIED rule for each consequent class (positive and negative), the default rule counting for its class only if it earns CERTIFIED itself (§11.8).
2. **Balanced fidelity:** on internal test, the balanced fidelity of the rulebook's decision to `d_model` (E30, §13.2) has a patient-cluster bootstrap 95 % lower bound ≥ **0.70**.
3. **Certified coverage:** the share of internal-test cases routed to CERTIFIED rules is reported with its 95 % interval (reported, no threshold).
The same quantities are computed on identical predicates and rows for three baselines (§11.11): a CART tree of equal size (≤ 12 leaves), 1R, and the majority class.

**Named sensitivity of criterion 1: criterion 1-minority [PRESPEC; amendment of October 18, 2026; D55].** Criterion 1 is also reported in a sensitivity version in which a positive-consequent rule labelled CERTIFIED-minority (E34, §11.8) counts as certified evidence for the positive class, while the negative class still needs a CERTIFIED rule. Criterion 1-minority is reported beside the primary criterion 1, never replaces it and is described as weaker evidence; criteria 1–3 above, E29 and H5 are unchanged.

**Secondary geometric estimand [PRESPEC; pre-freeze revision of September 29, 2026].** The same aggregate with RMSE in place of MAE, `ρ_j^RMSE = 1 − RMSE_ridge,j / RMSE_mean,j` (patient-weighted, Section 13.2), averaged over the same targets and families under the same estimability rule and bootstrapped with the same paired patient draw, is reported next to `ρ` with its point estimate and 95 % interval, for every cell. It has no success criterion and never replaces the MAE-based primary. Reason: the geometry targets are zero-inflated (93 % zero rows in the training-split experiments), so a squared-loss reconstruction can lower RMSE while the mean baseline keeps the lower MAE.

**Key secondary endpoint.** `core_left`, `core_right`, `core_bilateral` reconstructed from A and evaluated against radiologist-reviewed PadChest location labels on internal test rows with observed labels: AUROC with patient-cluster CI, Brier score against prevalence, and confusion matrix at the development-calibrated threshold. Cross-check: agreement between label-derived and mask-assigned side on rows where both exist. External: the same features against mask-assigned side on RSNA (Decision D16), reported as an algorithmic-tier comparison. Reported for every cell; `cnxt_grid` seed 17 is the headline.

**Key secondary estimands [PRESPEC; Decision D28].** Each is estimated on internal test with the paired patient-cluster bootstrap of Section 13.1 and the same patient draws for every cell; tests are controlled by Benjamini–Hochberg within the families of Section 13.3.
1. **Backbone contrasts:** `ρ(cnxt_grid) − ρ(rn50_grid)` and `ρ(cnxt_gap) − ρ(rn50_gap)`.
2. **Bottleneck contrast within ResNet-50:** `ρ(rn50_grid) − ρ(rn50_gap)`.
3. **Interaction:** `[ρ(cnxt_grid) − ρ(cnxt_gap)] − [ρ(rn50_grid) − ρ(rn50_gap)]`.
4. **Seed variance:** ρ of every cell for each of the five fine-tuning seeds, with the per-cell mean, between-seed SD and range, and the contrasts as seed-paired means (Section 13.5.1).
5. **Cross-fit optimism:** per cell, `Δ_opt = ρ(full-train) − ρ(cross-fitted ensemble)` on internal test, and the encoder-training optimism on training rows (Section 13.5.2).
6. **Decision span:** the held-out R² of each cell's core logit on its reconstructed concepts and its percentile in the random-subspace null (Section 13.5.3).
7. **Pretraining-seed variance:** ρ and Δρ of the ConvNeXt cells fine-tuned (seed 17) from each of the three ConvNeXt-Tiny pretraining seeds (Section 8.1.3). Its four fine-tunes (wave W2b) are the only analysis that may be deferred, to the first revision of this paper, under the deferral rule of Section 15 (D55).
8. **Pretraining contrast (descriptive; Decision D40):** `ρ(rn50_gap) − ρ(rn50_gap_v3ref)` at seed 17, with its paired patient-cluster bootstrap 95 % interval on internal test; no test and no multiplicity family. The reference cell's ρ is shown beside the pilot's published value for context only, without a formal comparison, because the pilot used other rows and another fitting design.
9. **Superiority of `cnxt_grid` over the mean baseline [PRESPEC; amendment of October 18, 2026; D55]:** the 95 % lower bound of `ρ(cnxt_grid)` at fine-tuning seed 17 on internal test exceeds **0**. It reuses H1's estimand, targets, families, estimability rule, bootstrap replicates and patient draws, judged against 0 instead of 0.10. It is not a hypothesis of the fixed sequence: it does not gate H2, does not replace or relax H1, and is evaluated and reported whether or not H1 is accepted. Multiplicity: it is the fifth test of family F6 (Section 13.3), with the bootstrap p-value defined there, under Benjamini–Hochberg at q = 0.05. "`cnxt_grid` beats the mean baseline" is stated only when this test is rejected in F6; a 95 % interval that excludes 0 without that rejection is reported as such. Its expected precision is given in Section 3.6.

**Secondary endpoints.** Per-feature reconstruction metrics for every eligible target (Section 13.2); the affine-versus-nonlinear criterion (Section 9.4); production-rulebook metrics per tier, cross-validated certification and stability for every in-scope head (Sections 11.7, 13.2); external transport reports (Section 12.3); localization comparisons, exact grid attribution and Grad-CAM (Sections 13.2, 13.5.4); discretizer comparison; ETM (Section 10); randomization and permutation controls (Section 13.5.5).

### 3.4 Falsifiable predictions

Version 4.0.0 numbers the co-primary hypotheses H1 and H2; the predictions H2–H6 of version 3.0.0 become H3–H7. H5 is restated for the production rulebook: it is a descriptive prediction about the certified route, not an existence condition, because a rulebook is always produced (D36). Key secondary estimand 9 of Section 3.3 (lower bound of `ρ(cnxt_grid)` > 0) is not a numbered hypothesis and does not enter the fixed sequence.

| ID | Hypothesis | Prediction that would refute it |
|---|---|---|
| H1 | Geometric reconstruction from `cnxt_grid` beats the mean baseline by more than 10 % (RQ1; co-primary). | Bootstrap lower bound of `ρ(cnxt_grid)` ≤ 0.10. |
| H2 | With the ConvNeXt-Tiny backbone fixed, the grid bottleneck reconstructs geometry better than global average pooling (RQ8; co-primary, tested only if H1 is accepted). | Lower bound of `Δρ` ≤ 0; untested if H1 is not accepted. |
| H3 | Laterality is recoverable in `cnxt_grid`: AUROC ≥ 0.75 for `core_left` and `core_right` on internal test. | Either CI upper bound below 0.75. |
| H4 | The affine transition is adequate: the nonlinear mapper does not meet the frozen criterion of Section 9.4. | Criterion met → reported as such; the executed pipeline stays affine and a follow-up frozen study is proposed. |
| H5 | The primary production rulebook (`cnxt_grid`, seed 17) routes ≥ 0.30 of internal-test cases to CERTIFIED rules, with fidelity ≥ 0.80 on that certified route. | Either point estimate below its bound → reported as audit tax; the rulebook, its tiers and its adequacy criteria are reported unchanged. |
| H6 | Geometric reconstruction from `cnxt_grid` transfers to RSNA: `ρ` on RSNA rows with complete boxes has lower bound > 0. | Lower bound ≤ 0 → transport failure recorded per family. |
| H7 | ETM reduces the finite-action defect by ≥ 30 % at ≤ 5 % relative increase in geometric RMSE (required branch; each cell reported). | Otherwise ETM is reported as not beneficial for this registry. |

### 3.5 Non-estimable results

Every estimand is reported with its denominator and eligibility status. A quantity whose denominator is empty, whose reference is unsupported for a cohort, or whose bootstrap yields fewer than 95 % valid replicates is written as `NE` with a reason code, never as zero and never omitted [P5 convention].

### 3.6 Design justification: expected precision of H1 [PRESPEC; amendment of October 18, 2026; D55]

This section justifies H1's criterion against the test size; it changes no criterion, estimand or analysis. The numbers come from `scripts/analysis/h1_precision_sim.py` (seed 20261018; 2,000 simulated test splits, each analysed with the 2,000-replicate patient-cluster percentile bootstrap of §13.1; CPU only). Its output, `protocol/qualification/h1_precision_sim_20261018.json`, holds aggregates only and records every assumption, the input hashes and the calibration fit.

**Inputs.** Only aggregates that the September pilot saved (`pilot/results/pilot01/`, read as JSON; `pilot/` is never imported). For each of the six primary targets: the cross-fitted held-out MAE, RMSE, bias and Pearson correlation of ridge and of the mean baseline, the Spearman correlation on positive rows, and the bootstrap intervals of ρ_j, of the three families and of the aggregate. The pilot's aggregate was ρ = −0.043 (95 % interval −0.074 to −0.015) on 3,177 train-split rows, of which 216 (6.8 %) were localized core-positive studies and the rest zero for the area targets. The v4 internal test split has 915 studies (`configs/source_bindings/padchest_gr.json`); 897 patients are assumed from the train ratio (18 with two studies), and about 62 localized positives are expected among them.

**Model and assumptions.**
1. **Zero-inflation** is modelled explicitly: a test study is a localized positive with probability π = 0.068, the four area targets are 0 elsewhere, and the centroids are observed only on positives.
2. **Marginal errors.** Per target, a two-part error model is fitted by least squares to the pilot's aggregates, including each target's bootstrap standard error. On zero rows the mean baseline errs by its constant training mean and the ridge prediction is normal. On positive rows the truth follows a gamma law (areas) or a normal or two-normal law (centroids), and the ridge prediction is linear in the truth with heteroscedastic noise.
3. **Correlation between the ridge and mean-baseline errors.** On zero rows the baseline's error is a constant, so it does not co-vary with the ridge error. On positive rows the calibrated model implies a correlation of the absolute errors of 0.93–0.99 for the area targets and 0.64–0.71 for the centroids; the pilot's per-target standard errors pin these values down.
4. **Dependence across the six targets** is a Gaussian copula with two loadings (ω_area = 0.85, ω_cent = 0.95), set by matching the pilot's family and aggregate standard errors. At the pilot size the model reproduces the pilot's aggregate standard error (0.0151 against 0.0151).
5. **Design effect.** ρ is patient-weighted. A patient's second study is independent of the first in the base case and a copy of it in a sensitivity; with 18 of 897 patients holding two studies, the design effect is negligible.
6. **Transfer from the pilot to v4.** Version 4.0.0 changes the encoder, the pretraining and the bottleneck, so the pilot fixes the error scale and dependence, not the effect. The ridge absolute errors are scaled by one factor so that the population ρ equals an assumed true ρ, under three models: A, on every row; B, on positive rows and centroids only; C, on zero rows only, with the centroids unchanged. The mean baseline does not change. Design values take the least favourable of the three.
7. **Eligibility.** All three families are estimable (§3.3); losing the centroid family is a sensitivity.

**Results (base case, three families).**

| Transfer model | Half-width of the 95 % interval at true ρ = 0 / 0.10 / 0.20 | Smallest true ρ with power 0.80: lower bound > 0.10 (H1) | lower bound > 0 (estimand 9, unadjusted) | 99 % lower bound > 0 (estimand 9, BH worst case) |
|---|---|---|---|---|
| A | 0.050 / 0.045 / 0.040 | 0.166 | 0.073 | 0.088 |
| B | 0.052 / 0.054 / 0.058 | 0.195 | 0.087 | 0.108 |
| C | 0.047 / 0.042 / 0.048 | 0.165 | 0.065 | 0.078 |
| Analytic comparator: pilot SE × √(3,177/915), constant in ρ | 0.055 | 0.179 | 0.079 | 0.096 |

With 915 test studies, the expected half-width of the 95 % interval of ρ(`cnxt_grid`) is 0.042–0.054 at a true ρ of 0.10. H1 reaches power 0.80 only if the true ρ is at least **0.195** (least favourable transfer model; 0.165–0.195 across the three). Key secondary estimand 9 reaches power 0.80 at a true ρ of **0.087** when judged by its unadjusted 95 % lower bound. Because it is tested by Benjamini–Hochberg with four other tests in F6 (§13.3), its power lies between that of the 99 % lower bound (all four other tests null; design value **0.108**) and that of the 95 % lower bound (all four rejected).

**Sensitivities** (least favourable transfer model; H1 threshold, then the unadjusted estimand-9 threshold):
- prevalence 0.05: 0.211, 0.100; prevalence 0.09: 0.181, 0.076;
- each two-study patient's studies identical: 0.196, 0.087;
- cross-target loadings ω = 0: 0.177, 0.073; ω = 0.9: 0.197, 0.088;
- centroid family not estimable (ρ over the union and band families): 0.283, 0.144 (model A 0.175, C 0.159);
- independent ridge and baseline errors on positive rows: half-width 0.152 at ρ = 0.10 and an H1 threshold of > 0.40 (beyond the grid). This bound is inconsistent with the pilot: at the pilot size it gives an aggregate standard error of 0.0555, against the observed 0.0151.

Each power estimate has a Monte Carlo 95 % interval of about ±0.02 at power 0.80 (2,000 replicates); thresholds are interpolated on a 0.01 grid of true ρ.

**Consequence for the design.** H1's criterion is the smallest effect of interest of D12 and stays at lower bound > 0.10; it is not tuned to the expected effect. Relative to the pilot's ρ = −0.043, which was measured with the 3.0.0 encoder (ImageNet-only ResNet-50 with global average pooling), H1 needs the v4 changes to raise the true ρ by about 0.24. A non-accepted H1 is therefore a plausible, prespecified outcome and is reported as such, while key secondary estimand 9 records the weaker claim that `cnxt_grid` beats the mean baseline. No number in this section is evidence about the performance of version 4.0.0.

---
## 4. Dataset comparison and final three-cohort decision

### 4.1 Requirements the cohorts must satisfy

R-D1 public, versioned, citable, with documented access terms. R-D2 adult frontal chest radiographs with pneumonia- or opacity-related reference evidence. R-D3 at least one cohort with radiologist-drawn localization of opacity findings linked to finding sentences (development). R-D4 at least two independent external institutions with different reference systems (one box-based, one report-based); not met while external cohort B is deferred, a declared pre-freeze deviation (§4.6). R-D5 identifiers sufficient to prevent leakage (patient identifiers, or an official crosswalk to them). R-D6 no new clinician involvement. R-D7 every auxiliary algorithmic layer must ship a per-object quality index and cover every study cohort or be excluded.

### 4.2 Comparison of current resources (facts verified against primary sources on September 24, 2026)

Counts describe published resources, not this project's eligible sample. Release years and acquisition years differ. Access and licence snapshots must be retained at acquisition.

| Resource and version | Cohort and projections | Reference evidence and uncertainty | Identifiers, reports, access; implication for this study |
|---|---|---|---|
| **PadChest-GR** (BIMCV; NEJM AI 2025;2(7); arXiv 2411.05085v2) | 4,555 frontal current studies (3,099 abnormal, 1,456 normal) from adults older than 18, Spanish single institution, acquired 2014–2017; projections PA, AP and AP-horizontal; studies with more than one frontal image excluded by the authors. | Bilingual positive finding sentences reviewed by fourteen radiologists (nine senior, five junior), two readers per study or finding, an arbitrated official box set (436 cases, 7.0 %, decided at random) plus released alternative box sets (median IoU 0.530 on 5,242 findings); 11.7 % of 7,037 positive findings unboxed, by instruction for diffuse findings covering more than half of the image; structured location labels (laterality, lung-field zones, lobes, other anatomy) for 64.3 % of finding sentences; negative sentences extracted by GPT-4 without radiologist review; the linked prior image was displayed to annotators whenever available (31.7 % of studies); vocabulary has no `pneumonia` and no `edema` token. | Patient-grouped official 70/10/20 split. Request-based access under the PadChest Research Use Agreement (no sharing, no re-identification); the paper's CC BY 4.0 licence is not the data licence. Direct sentence-to-box linkage makes it the development cohort. [D1–D3] |
| **RSNA Pneumonia Detection Challenge 2018** (Shih et al., Radiol AI 2019;1(1):e180041) | 30,000 frontal NIH ChestX-ray14 radiographs (16,248 PA, 13,752 AP) from 12,274 unique patients; 106 excluded, leaving 29,894 annotated examinations, of which 1,639 are minors; patients recur up to 75 times. | Boxes for opacity that "may represent pneumonia in the appropriate clinical setting"; readers excluded obvious masses, nodules, lobar collapse and linear atelectasis. Training images read by one of six RSNA radiologists; the 4,527-image test pool read by two STR and one RSNA reader, 3,000 kept as challenge test. Binary `Target` plus three source classes (Lung Opacity; No Lung Opacity / Not Normal; Normal). No reports, no negative labels for other findings. | Challenge `patientId` is a per-image UUID; the official RSNA-to-NIH mapping file is published, enabling patient grouping and NIH age, sex and view metadata. Terms of use permit research and commercial use with attribution and a no-re-identification clause. External test A. [D4–D5] |
| **MIMIC-CXR 2.1.0 and MIMIC-CXR-JPG 2.1.0** (PhysioNet) | 377,110 images, 227,835 studies (DICOM page; the JPG page counts 227,827 reports), 65,379 patients (data paper), Beth Israel Deaconess emergency department 2011–2016; frontal AP and PA plus laterals; official patient-level split 64,586/500/293 patients. | Free-text reports; CheXpert and NegBio labels with 1/0/−1/blank encoding; single-radiologist mention-based labels for the official test split. View and orientation metadata in the JPG metadata file; age and sex only through the MIMIC-IV `hosp.patients` linkage. | Stable `subject_id`, `study_id`, `dicom_id`. Credentialed access (CITI training, Data Use Agreement 1.5.0). JPGs are a rendering of the same images and never an independent sample. External test B. [D8–D9] |
| **Chest ImaGenome 1.0.0** (MIMIC derivative) | 242,072 automatically generated frontal scene graphs; gold subset of 500 patients (1,000 images). | 29 anatomical objects with boxes in both a 224×224 padded frame and original coordinates; attribute categories anatomicalfinding, disease, nlp, technicalassessment, tubesandlines, devices, texture; silver (automatic) and gold (manually corrected) tiers. | Joins by MIMIC image identifier; credentialed. Supplies zone-level report-derived anatomy; not a box reference for opacity extent. [D12] |
| **MS-CXR 1.1.0** (MIMIC derivative) | 1,162 phrase–box pairs from 851 subjects (Pneumonia 182, Consolidation 117, Lung opacity 82, Pleural effusion 96, Atelectasis 61, Edema 46, Cardiomegaly 333, Pneumothorax 245). | Radiologist-reviewed or newly drawn positive boxes; no negative inventory; coordinate frame not stated on the landing page and must be verified from per-image width and height after download. | Joins by MIMIC identifiers; credentialed. A selected positive localization stratum only. [D13] |
| **CheXpert** (Stanford, 2019) | 224,316 radiographs, 65,240 patients, 2002–2017, frontal and lateral. | Fourteen labeler observations with 1/0/−1/blank; no native boxes. | Patient hierarchy; research-use agreement. Not selected as a study cohort (no finding-to-box linkage); CheXpert-v1.0 (frontal train images of the full-resolution release, D49; CheXpert-v1.0-small is no longer distributed) is admitted in version 4.0.0 as a **pretraining-only** source (D25; §8.1.3). [D6, D16] |
| **CheXpert Plus** (2024) | 223,462 image–report pairs (223,228 unique images), 187,711 studies, 64,725 patients. | Adds reports, demographics, RadGraph; still no native box reference. | Non-commercial research-use agreement on Redivis. Not selected. [D7] |
| **VinDr-CXR 1.0.0** (PhysioNet) | 18,000 adult PA images, two Vietnamese hospitals, 15,000/3,000 split. | 22 local findings with boxes (three readers per training image; five-reader consensus test) and six global labels including Pneumonia; no reports; no patient identifiers. | Credentialed. Not selected: image-level identifiers only, no report linkage, and the interview bound the PadChest-GR development choice. [D10–D11] |
| **CheXmask 1.0.0** (PhysioNet, CC BY 4.0; auxiliary, not a cohort) | Lung and heart masks for ChestX-ray8, CheXpert, MIMIC-CXR-JPG, PadChest and VinDr-CXR, produced by HybridGNet, with a per-mask reverse-classification-accuracy quality index and landmarks. | Algorithm output, not radiologist segmentation; authors recommend Dice RCA ≥ 0.7 for high-quality masks. | Open licence. Joins to PadChest image identifiers, to NIH image indices (hence to RSNA through the official mapping) and to MIMIC `dicom_id`; exact join keys and mask resolution are verify-on-mount items (Section 7.5). [D14] |

### 4.3 Binding selection

**Development cohort: PadChest-GR.** Use only the released current frontal image per study, the official split, the released positive finding sentences and labels, the official arbitrated box set and the released location labels. Alternative box sets are an uncertainty sensitivity. Prior images are never model inputs; the fact that annotators saw the linked prior when available is a stated limitation of single-image reconstruction. [D1–D3]

**External cohort A: RSNA.** Treat every eligible annotated image as an untouched external cohort regardless of its challenge directory name. Eligibility: patient-linked through the official mapping, adult (age > 18 from NIH metadata), frontal. Preserve the three-class source label for stratification. Use the adjudicated challenge annotations as the reference box set; the original single-reader annotations, if mounted, are a reader-variability sensitivity. [D4–D5]

**External cohort B: MIMIC-CXR family (deferred; §4.6).** Universe: all MIMIC-CXR patients with at least one JPG image whose verified `ViewPosition` is PA or AP and whose parent study has a report, across all official splits (MIMIC is never used for fitting, so the official split has no role except that single-radiologist labels exist only for the official test split and are reported as a second label source where they intersect the sample). Sample: the first **2,000** distinct patients after sorting namespaced patient identifiers by `SHA256("cxr-trans-audit-mimic-v1|" + namespaced_patient_id)` ascending, ties broken by the identifier; selection reads no label. Retain all eligible frontal studies of a selected patient and one image per study (ascending verified image identifier). If MIMIC-IV `anchor_age` is authorized and joinable before hashing, restrict the universe to adults (> 18) first; otherwise record age `UNKNOWN` and make no adult-matched claim. Freeze and hash the manifest before any prediction or reference inspection. MS-CXR pairs inside or outside the sample form a separate **selected positive annotation stratum of the same cohort** used only for phrase-box localization diagnostics; it holds every planned MS-CXR image, following §12.2, and the number actually available and the reason for any missing image or group are reported [PI DECISION 2026-10-22; A7-SCI-20261022-K50; HG-8 approved 2026-10-28]. [D8–D9, D12–D13]

**Auxiliary layer: CheXmask.** For every image of the three cohorts, look up the CheXmask record by the verify-on-mount join key, resample masks to the native image grid, compute the quality index and set `mask_qc_pass = (dice_rca_mean ≥ 0.70)` [PRESPEC]. Mask-derived features form tier `E3M` and are secondary targets; they never enter the classifier input, the primary geometry family or the primary rulebook. Images without a CheXmask record or failing the gate have all `E3M` cells `QC_BLOCKED` with the reason recorded. [D14]

**Rejected alternatives.** VinDr-CXR (no report linkage, no patient identifiers); CheXpert and CheXpert Plus as study cohorts (no finding-to-box linkage; CheXpert-v1.0 serves only for pretraining, §8.1.3); a separately fitted MIMIC transition (would turn external test B into a development branch; deferred to a future protocol).

### 4.4 Access and compatibility gates

Before image processing, archive the exact agreements, approved access scope, release checksums, official split files, mapping files and derivative links for all three cohorts, the MIMIC derivatives, CheXmask and the CheXpert pretraining source. Confirm whether derived per-image tables, row identifiers, example images and report excerpts may be redistributed under each agreement; do not infer permission from public discoverability. Failure to mount a resource blocks its corresponding **B** and analyses, not schema generation, synthetic tests or mathematical verification.

| Gate | Condition | Blocked consequence |
|---|---|---|
| PadChest-GR raw schema | Release files inspected; finding, location, box and split fields bound in `configs/source_bindings/padchest_gr.json` | `B_padchest_gr`, predictor, everything downstream |
| RSNA patient crosswalk | Official mapping resolves every used UUID to an NIH image index and patient identifier; adult filter applied | Patient-level RSNA analysis; an image-level exploratory analysis needs a new protocol version |
| MIMIC joins | Exact `dicom_id` → `study_id` → `subject_id`; CheXpert, NegBio, metadata, ImaGenome and MS-CXR versions compatible | Corresponding reference features only; the frozen image-only route is unaffected |
| MIMIC age | MIMIC-IV `hosp.patients` join authorized before hashing | Adult-matched MIMIC claim |
| MS-CXR frame | Box frame verified against image width and height and two landmark cases; reversible transform recorded | MS-CXR localization stratum |
| CheXmask joins | Join key verified per cohort; mask resolution and orientation verified on two landmark cases per cohort | Tier `E3M` for that cohort |
| CheXpert agreement (version 4.0.0) | Registration accepted and the agreement archived; read on October 14, 2026 (D49): images and canvases stay on the workstation, and only the trunk weights go to the private Modal workspace only (late-18-October PI; supersedes the Drive allowance in D53), never published | CheXpert pretraining (S05) and the upload of the trunk weights |

### 4.5 Known cohort characteristics that shape the design

- PadChest-GR: unboxed diffuse positives (11.7 % of positive findings) make box geometry a **selected-population** target; the state `NOT_LOCALIZABLE` is mandatory and the missing-localization fraction is reported by finding and split. Negative sentences are LLM-extracted and unreviewed; hence tier `E2L` is separate from reviewed positives `E2`. Location labels exist for about two thirds of finding sentences; laterality and zone features are therefore conditional targets with explicit availability.
- RSNA: training-image labels come from a single reader; patients recur; 1,639 examinations are from minors and are excluded; the reference box merges medium- and high-likelihood opacities and drops low-likelihood boxes. All geometry on RSNA is source-specific annotation geometry, not disease extent.
- MIMIC: AP-heavy emergency practice, JPEG-rendered pixels, report-derived labels with known extraction error; ImaGenome zones are atlas-derived anatomy; MS-CXR is a selected positive set. External results are stratified by `ViewPosition` and by evidence tier and are never pooled with PadChest or RSNA.
- CheXmask: an algorithmic layer with a published quality index; masks may under-segment densely opacified lungs, inflating lung-normalized extent exactly in severe disease. This is why mask-normalized extent is a secondary target and the image-frame family stays primary (Decision D7), and why the correlation between mask quality and opacity presence is a required diagnostic.

### 4.6 Deferred external cohort B (MIMIC family) [PRESPEC; amended 2026-10-13]

**20 October reactivation (supersedes the deferred-access status below).** The PI returned MIMIC to this paper with adult eligibility `MIMIC-IV 3.1 anchor_age > 18` before hashing. Credentialing approval (19 October), CITI approval (20 October) and all five signed DUAs are PI-attested; five local PDF files were inventoried and hashed. The saved access matrix verifies HTTP 206 / OK for all five PhysioNet resources. First all-OK probe: 20 October 20:35:33 Kyiv (+03), using file write time and the PI's report that the probe ran immediately before saving. This meets the 6 November access cut-off. Receipt: `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/evidence/20261020_mimic_access_reactivation.json`. Cohort configuration records `mimic:{subject_id}` and adult linkage; `/archive/acquisition/decisions.env` sets `MIMIC_AGE=yes` and `MIMICIV_VERSION=3.1`. The earlier index started without that file and exited 1 with HTTP 403/429; its evidence is preserved and it is not completed acquisition. The PI will rerun index. Sampling has not been run or frozen by this work. **Status 21 October 2026:** the 2,000-patient sample (6,973 frontal studies; AP 4,213, PA 2,760) was drawn label-blind and committed as `protocol/mimic_sample_freeze.json` (commit `e6ddb55702e8444f76bf1f39e78157c4735ee571`, SHA-256 `852014a3dfd718caa88b84dfcc80c52548f1dfc6847c335a36254b37ab2e47bc`) before the first label payload was downloaded. Acquisition of the prescribed label and derivative releases and of 7,993 JPGs then completed on the workstation (`docs/protocols/S18_ACQUISITION_2026-10-21.md`, commit `ca4628b`). No MIMIC label, report text, image or outcome has been read, and S18 has not started. All workstation-only, label-blind sample-before-labels, complete frozen encoders/crosswalk/Freeze 3 and S18-before-S19 requirements remain. No analysis result, overall protocol approval or upload permission is granted.


**Status update, October 18, 2026 [amendment of October 18, 2026; D55].** By the PI's decision of October 18, 2026, MIMIC moves to the follow-up paper now. The branch stays `BLOCKED_DATA_ACCESS` in this paper because the PI's PhysioNet credentialing application is under review; every MIMIC-dependent output of this paper is `NE` with that reason; no S18 code is written meanwhile, and `data/mimic.py` stays a stub. The decision is reversible on dates only, never on results: if credentialing and the four agreements are archived by 6 November 2026 (D46), the PI may return MIMIC to this paper by a dated amendment, provided S18 can still finish before the results freeze (S19); otherwise it stays in the follow-up paper under the reactivation rules below. RSNA remains the only external cohort with radiologist boxes, and R-D4 (two external institutions) remains a declared deviation (§4.1). Where the text below treats MIMIC as optional for this paper (D46), this status controls.

**Status.** By the principal investigator's decision of October 13, 2026, external cohort B is deferred, because PhysioNet credentialed access has not been obtained. The branch covers:

- MIMIC-CXR-JPG 2.1.0;
- the MIMIC-CXR 2.1.0 reports;
- Chest ImaGenome 1.0.0;
- MS-CXR 1.1.0;
- MIMIC-IV age, if used.

The branch is `BLOCKED_DATA_ACCESS` (§4.4, §14.4). The study proceeds with:

- PadChest-GR, for development and internal testing;
- RSNA, as external cohort A;
- the CheXmask mask tier.

**Precedence.** This section overrides every statement that requires MIMIC. Every provision that names MIMIC-CXR, Chest ImaGenome, MS-CXR, `external_mimic` or `mimic_mscxr_selected_positive` stays unchanged as the pre-registered specification of the deferred branch. Those provisions bind only if the branch is reactivated under the conditions below.

**Declared deviation from R-D4.** The study has one external institution, with a box-based reference (RSNA), instead of two with different reference systems. This is a pre-freeze deviation. It is declared before any internal-test, validation or external partition is unblinded.

**Pre-specified consequences:**

1. **Non-estimable results.** Every estimand and output that needs MIMIC is reported as `NE` with reason `BLOCKED_DATA_ACCESS`. None is estimated from a substitute. This covers:
   - the MIMIC arm of RQ4: transport of report-derived and scene-graph semantics, and compatibility with the CheXpert `Lung Opacity` endpoint and the single-radiologist label source;
   - the `mimic_mscxr_selected_positive` phrase-box localization stratum;
   - MIMIC mask-tier diagnostics;
   - the MIMIC shift audit and `ViewPosition` strata;
   - the MIMIC external report (§12.3).
2. **Unaffected.** The primary estimand (§3.3, internal test), H6 (RSNA; H5 in version 3.0.0) and every other RSNA estimand are unaffected.
3. **No substitute cohort.** No other cohort (for example CheXpert, VinDr-CXR or NIH ChestX-ray14) replaces MIMIC without a new protocol version.
4. **Claim boundary.** Results are described as validated on "one independent external cohort with radiologist boxes (RSNA)". No claim is made about:
   - transport to report-derived or scene-graph references;
   - phrase grounding;
   - emergency-department, AP-heavy or JPEG-rendered data.
5. **Crosswalk.** The MIMIC semantic crosswalk is completed from the public documentation (`configs/source_bindings/mimic.json`) and frozen together with the RSNA crosswalk, before RSNA is unblinded (§12.3). A verify-on-mount item may later only block a feature, never add or remap one. Stream 3 drafts the MIMIC/RSNA → registry crosswalk from public label documentation only; no MIMIC file is read. Every mapping is cited to its source, and an unmappable label means "not a member". The PI approves the crosswalk by a dated A7 amendment, and it is frozen in `FROZEN.json` before any MIMIC label is opened; until then the real path holds as `PENDING_MIMIC_CROSSWALK` [PI DECISION 2026-10-22; A7-SCI-20261022-K46; HG-8 approved 2026-10-28].

**Reactivation.** All of the following are required; otherwise the study is complete without the branch.

1. PhysioNet credentialing and the data use agreements for each project are archived under `licenses_and_access`. MIMIC-IV is needed only if MIMIC-IV age is linked.
2. The namespaced patient-identifier format and the MIMIC-IV age decision are recorded in `configs/` and `protocol/amendments.md` before the sample is drawn.
3. The 2,000-patient manifest is drawn by the rule of §4.3, then hashed and committed before any label, report text or derivative is downloaded. `scripts/data/acquire.sh` enforces this order (`docs/DATA_ACQUISITION_AGENTS_PROMPT.md`, D3–D4).
4. Evaluation uses only the frozen analysis bundle and the crosswalk frozen under item 5 of the consequences. There is no refitting, recalibration, threshold change, feature change or rule change.
5. **Reporting.** The branch is reported as a separately dated extension, never pooled. The report states which partitions had already been unblinded at reactivation. Its results do not revise conclusions already drawn from the internal test or RSNA. S18 prepares in parallel, but reads MIMIC outcomes only after the S17 (RSNA) conclusions are recorded [PI DECISION 2026-10-22; A7-SCI-20261022-K48; HG-8 approved 2026-10-28].
6. **Recording.** Reactivation is recorded by an amendment row and a new tag `protocol-v4.0.x`.

**Inclusion cut-off [PRESPEC; version 4.0.0, ADR-0004 decision 13].** If PhysioNet credentialing and the signed agreements for MIMIC-CXR-JPG 2.1.0, MIMIC-CXR 2.1.0 (reports), Chest ImaGenome 1.0.0 and MS-CXR 1.1.0 are archived by **6 November 2026** (Decision D46; the earlier cut-off of 28 February 2027 is withdrawn) and S18 can finish before the results freeze (S19) of the submission, the branch is evaluated within the study as stage S18 with the frozen bundles of all 20 full-train encoders, on the workstation only and never in any cloud (§12.5), and is reported separately as required above. If they arrive later or not at all, or S18 cannot finish before S19, every MIMIC output in the paper is `BLOCKED_DATA_ACCESS`/`NE`, and MIMIC moves to a follow-up paper as a dated, unpooled extension. The choice depends on dates only, never on results. The MIMIC pipeline and crosswalk are built and tested on synthetic fixtures before access (`docs/protocols/SOP-03_MIMIC_ACTIVATION.md`) and frozen before RSNA is unblinded.

**Kept ready:**

- the acquisition tooling and runbook;
- the CheXmask file `OriginalResolution/MIMIC-CXR-JPG.csv`, already acquired and checksum-verified;
- the investigator's AWS identity linked to PhysioNet.

---

## 5. Standards and protocols evidence table

Three categories are kept separate: terminology, imaging-use or interpretation guidance, and AI reporting guidance. A reporting checklist is not a clinical diagnostic standard, and a paediatric epidemiological reading scheme is not an adult diagnostic criterion. All bibliographic identities were verified on September 24, 2026 (Section 19.5).

| Category | Source, version and scope | Applicability | Exact constrained decision |
|---|---|---|---|
| Radiographic terminology | **Fleischner Society Glossary of Terms for Thoracic Imaging, 2024**; Bankier AA et al., *Radiology* 2024;310(2):e232558. | Primary terminology reference; definitions do not create missing annotations. | Registry meanings use *opacity*, *consolidation*, *atelectasis*, *pleural effusion*, *cavity*, *nodule*; dataset legacy tokens (`infiltrates`) are retained as dataset-term columns and flagged; no CT attenuation criteria; image thirds are never called lobes or zones. Full-text page references are recorded in the registry before Freeze 1 (the 2024 text was paywalled at authoring; the 2008 glossary wording is the fallback). [S1] |
| Radiographic interpretation background | **WHO Manual of Diagnostic Imaging: Radiographic Anatomy and Interpretation of the Chest and the Pulmonary System**, Ellis and Flower, 2006, ISBN 9241546778 (WHO landing page dated 2012). | General anatomy and interpretation background, not a labelling protocol. | Keep anatomy, projection and pathology distinct; retain uncertainty when a single frontal image or a source annotation does not specify location. [S2] |
| Restricted historical scheme | **WHO/V&B/01.35 (2001)**, standardization of chest-radiograph interpretation for pneumonia in children. | Paediatric epidemiological reading scheme; not an adult diagnostic rule. | Used only as a descriptor-taxonomy scaffold (consolidation versus other opacity; uninterpretable state) and as context on reader variability; no WHO-compliant severity scoring is claimed. [S3] |
| Imaging-use guidance | **ACR Appropriateness Criteria: Acute Respiratory Illness in Immunocompetent Patients: 2024 Update**; Batra K et al., *J Am Coll Radiol* 2025;22(5):S14–S35; narrative "Revised 2024". | Guidance on when imaging is appropriate; this project lacks the clinical inputs to apply it. | Framing restricted to retrospective image analysis; no appropriateness rating becomes a B label; a negative radiograph or `opacity_core = 0` is never evidence of absent pneumonia. [S4] |
| AI imaging reporting | **CLAIM 2024 Update**; Tejani AS et al., *Radiol Artif Intell* 2024;6(4):e240300. | Primary reporting checklist. | Report data sources, partitions, reference standards, preprocessing, model selection, error analysis and reproducibility item by item; use "reference standard", never "ground truth". Checklist filed as `manuscript/CLAIM2024_checklist.md`. [S5] |
| Diagnostic-accuracy reporting | **STARD-AI 2025**; Sounderajah V et al., *Nat Med* 2025;31(10):3283–3289; author correction *Nat Med* 2026;32(9):3493 (consortium author list). | Applies to the predictive-compatibility estimand only; not every item applies to a technical audit. | Flow diagram of images through eligibility and QC; explicit handling of indeterminate (abstained) outputs and missing references; completed applicability crosswalk with reasons for non-applicable items. [S6] |
| Prediction-model reporting | **TRIPOD+AI**; Collins GS et al., *BMJ* 2024;385:e078378. | The frozen predictor's development and evaluation. | Model specification, partitions, calibration, uncertainty reported in the predictor table. [S7] |
| Early live clinical evaluation | **DECIDE-AI**; Vasey B et al., *Nat Med* 2022;28:924–933. | Not applied: no live clinical evaluation occurs. | Recorded as not applicable in the crosswalk with reason. [S8] |

CLAIM, STARD-AI and TRIPOD+AI are reporting guidance, not diagnostic standards, clinical certification or evidence of utility. Administrative ethics and privacy review and compliance with each data agreement remain necessary; no exemption or approval is invented.

---

## 6. Chest X-ray mental-model feature registry

### 6.1 Evidence tiers, states and typing conventions

The registry is a versioned contract (`registry/semantic_registry.yaml`, version 3.0.0). A feature cell is a nullable typed value plus an evidence tier and a state. Registry fields per feature: `name`, `family`, `mental_model_tier`, `meaning`, `dtype`, `unit`, `domain`, `evidence_sources` (per cohort), `algorithm_id`, `source_requirement`, `target_transform`, `discretization`, `transition_role`, `rule_role`, `primary_family` (null or one of `union_area`, `centroid`, `bands`), `key_secondary` (bool), `harmonization` (per external cohort), `dependencies`, `standard_ref`, `notes`; and, for every antecedent-eligible feature (66 of 75: all except the four `device_*` features, `box_centroid_x`, `box_centroid_y`, `mask_lung_area_fraction` and the two reserved features), the version 4.0.0 legibility fields `display_name` (the name printed in rules), `display_unit` (the unit in which thresholds are snapped and printed) and `display_levels` (the printed names of the symbolic states or count levels) (Decision D39; §11.3.2). The display fields change no value, state or role.

**Evidence tiers [PROPOSED].**

| Tier | Meaning | Cohorts |
|---|---|---|
| `E1_EXISTING_READER` | Radiologist-drawn or radiologist-reviewed box, or radiologist-adjudicated image-level target | PadChest-GR official boxes; RSNA boxes and `Target`; MS-CXR boxes |
| `E2_REPORT_REVIEWED` | Positive finding sentence label, location label or descriptor that passed PadChest-GR radiologist review | PadChest-GR |
| `E2L_REPORT_LLM` | Negative sentence label extracted by GPT-4 without radiologist review | PadChest-GR (Decision D8) |
| `E2N_NORMAL_STUDY` | Negative inferred for a registered finding from the study's normal category (release `label_group` = `Normal`) | PadChest-GR (Decision D8) |
| `E2C_REPORT_NLP` | CheXpert or NegBio report-labeler state | MIMIC |
| `E2A_SCENEGRAPH_GOLD`, `E2B_SCENEGRAPH_SILVER` | Manually corrected or automatically generated Chest ImaGenome attribute | MIMIC |
| `E3_BOX_GEOMETRY` | Deterministic computation from complete reference rectangles in the native image frame | PadChest-GR, RSNA (never MIMIC whole-image) |
| `E3M_MASK_GEOMETRY` | Deterministic computation from reference rectangles and quality-gated CheXmask masks | PadChest-GR, RSNA; MIMIC only for mask-only quantities |
| `E4_METADATA` | Verified image or acquisition metadata | all |
| `E5_UNSUPPORTED` | Prerequisites absent | all |

Every geometry cell additionally records its upstream reader tier. A gold scene graph is not a radiologist box reference; a silver scene graph is not a gold reference; a mask is not a radiologist segmentation; derived geometry never becomes segmentation truth.

**States [PROPOSED].** `OBSERVED`, `UNCERTAIN`, `NOT_MENTIONED`, `UNSUPPORTED`, `NOT_LOCALIZABLE`, `NOT_APPLICABLE`, `QC_BLOCKED`, `CONFLICT`. Values are null except when `OBSERVED`. A Boolean 0 means the feature-specific documented negative or complete-inventory membership, never "missing". No numeric sentinel is permitted. States are not probabilities and are not usable as rule antecedents. The negative-evidence policy of Decision D8 assigns a Boolean 0 with tier `E2L` or `E2N`; the registry's `negative_policy` field lists which tiers count as negatives in the primary contract (`E2_REPORT_REVIEWED`, `E2L_REPORT_LLM`, `E2N_NORMAL_STUDY`) and the sensitivity `whitelist_only` (only a versioned whitelist of exact negative sentences, tier `E2L` restricted).

**Rule eligibility is candidate-only** until the gates of Section 11.2 pass. Provenance and state take precedence over numerical confidence. No annotator category is turned into an invented probability.

### 6.2 Registry block A: finding assertions (Boolean, unitless, domain {0,1})

All columns in this block have `dtype = bool`, `target_transform = identity`, `discretization = development_calibrated_binary`, `transition_role = candidate`. Rule roles: `candidate_internal` unless stated. Cohort columns state the evidence source or `UNSUPPORTED`.

| Name | Meaning (Fleischner-conformant wording) | PadChest-GR | RSNA | MIMIC | Notes |
|---|---|---|---|---|---|
| `opacity_core` | Presence of the registered union {alveolar pattern, consolidation, infiltrates}; 1 if any component is positive and none conflicts; 0 only if every component is explicitly negative (`E2`, `E2L` or `E2N`); `CONFLICT` if any component conflicts; otherwise `UNCERTAIN` or `NOT_MENTIONED` | `E2`/`E2L`/`E2N` | `E1` via `Target` (different contract) | `E2C` via `Lung Opacity` (different contract) | Crosswalk slot; excluded from label-rule antecedents (tautology) |
| `alveolar_pattern` | Alveolar (air-space) pattern asserted; excludes the grouped tokens cavitation, abscess, air bronchogram | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `UNSUPPORTED` | Core component |
| `consolidation` | Homogeneous opacity obscuring vessels and airway walls | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `E2C` `Consolidation` (comparator) | Core component |
| `infiltrates` | Legacy dataset token mapped to non-consolidative opacity; not a Fleischner-recommended term | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `UNSUPPORTED` | Core component; flagged legacy |
| `interstitial_pattern` | Interstitial pattern asserted; subtypes retained in provenance | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `UNSUPPORTED` | Not a CT ground-glass measurement |
| `pleural_effusion` | Pleural effusion asserted | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `E2C` `Pleural Effusion`; `E2A/E2B` costophrenic-angle attribute | Blunted angle alone is not effusion |
| `atelectasis` | Atelectasis asserted (laminar, lobar, basal, segmental, total subtypes) | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `E2C` `Atelectasis` | — |
| `cardiomegaly` | Source-reported cardiac enlargement; not a measured ratio | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `E2C` `Cardiomegaly` | View-stratified |
| `pneumothorax` | Pneumothorax asserted | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `E2C` `Pneumothorax` | Rare in PadChest-GR (10 images) |
| `cavitation` | Cavitation asserted | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `UNSUPPORTED` | Rare |
| `edema` | Pulmonary edema asserted | `UNSUPPORTED` (no token) | `UNSUPPORTED` | `E2C` `Edema` | Crosswalk slot only |
| `nodule` | Nodule asserted (PadChest `Nodule` category) | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `E2C` `Lung Lesion` (weak) | RSNA readers excluded nodules from opacity boxes |
| `pleural_thickening` | Pleural thickening asserted | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `E2C` `Pleural Other` (weak) | — |
| `fracture` | Fracture asserted (any bone) | `E2`/`E2L`/`E2N` | `UNSUPPORTED` | `E2C` `Fracture` | — |
| `support_devices_any` | Any device or tube category asserted (union of the four device columns) | `E2` derived | `UNSUPPORTED` | `E2C` `Support Devices` | Confounder audit; `rule_role = never_antecedent_for_opacity` |
| `device_electrical`, `device_central_venous_catheter`, `device_endotracheal_tube`, `device_nsg_tube` | Individual PadChest device categories | `E2`/`E2N` | `UNSUPPORTED` | `UNSUPPORTED` | Components of the union; descriptive |
| `aux_aortic_elongation`, `aux_scoliosis`, `aux_vertebral_degenerative_changes`, `aux_hyperinflated_lung`, `aux_vascular_hilar_enlargement`, `aux_aortic_atheromatosis`, `aux_hemidiaphragm_elevation`, `aux_hypoexpansion`, `aux_hiatal_hernia`, `aux_bronchiectasis`, `aux_goiter`, `aux_osteopenia` | Remaining PadChest-GR stratification categories | `E2`/`E2N` | `UNSUPPORTED` | `UNSUPPORTED` (ImaGenome attributes may be crosswalked in a sidecar) | Auxiliary-head labels also live in `Y_padchest_gr`; as B features they are descriptive candidates, `rule_role = candidate_internal` |

Block A count: 31 columns. Exact PadChest-GR tokens for every category, and the whitelist of explicit negative sentences, are bound at S01 (`cohort-build`) after inspecting the release (`configs/source_bindings/padchest_gr.json`); the registry stores the canonical slug and the expected token as `verify_on_mount`.

### 6.3 Registry block B: anatomy from reviewed location labels (tier `E2_REPORT_REVIEWED`)

All Boolean unless stated; all `transition_role = candidate`, `rule_role = candidate_internal`; PadChest-GR only as reference (RSNA laterality reference comes from block D; MIMIC via ImaGenome crosswalk where exact).

| Name | Meaning | Extraction | Notes |
|---|---|---|---|
| `core_left`, `core_right` | Patient-side involvement of positive core findings | Union of the side-bearing location labels of positive core findings: `left` or `right`; the lobe tokens `left upper lobe`, `left lower lobe`, `lingula` (left) and `right upper lobe`, `right lower lobe`, `middle lobe` (right); and `bilateral`, `basal bilateral`, `diffuse bilateral`, `hilar bilateral`, which imply both sides. Observed only when every positive core finding has side information; `NOT_APPLICABLE` when no core finding; `NOT_MENTIONED` when some core finding lacks side. Side is derived: lobe tokens never populate the zone columns, and cell provenance keeps the source token | **Key secondary endpoint** (`key_secondary = true`); harmonizable with `mask_box_side_*` and with ImaGenome left/right objects; lobe and compound tokens admitted by the pre-freeze revision of September 29, 2026 |
| `core_bilateral` | Both sides involved | Derived from the two side columns when both observed | Key secondary |
| `core_zone_upper`, `core_zone_middle`, `core_zone_lower` | Lung-field zone membership as reported (upper/middle/lower lung field; `apical` maps to upper) | Location labels; observed only when every positive core finding has zone or lobe information | Frequently unavailable |
| `core_zone_hilar` | Hilar, perihilar, suprahilar or infrahilar membership | Location labels | Not a zone third; kept separate |
| `core_zone_count` | Number of reported zones among upper, middle, lower | Derived count {0,1,2,3} | `discretization = native`; `NOT_APPLICABLE` if incomplete |
| `core_lobe_rul`, `core_lobe_rml`, `core_lobe_rll`, `core_lobe_lul`, `core_lobe_lll` | Reported lobe membership | Exact lobe labels (`lingula` recorded as LUL with provenance) | Report-derived; not image-verified |
| `core_focal`, `core_multifocal`, `core_diffuse`, `core_central`, `core_peripheral` | Explicit distribution descriptors of core findings | Released structured descriptors or a frozen exact phrase mapping scoped to the same finding sentence | Never inferred from box counts or missing boxes |

Block B count: 18 columns.

### 6.4 Registry block C and D: geometry

Let the native image domain be `[0, W] × [0, H]` in pixel-edge coordinates, `U_box` the union of all complete official qualifying core-finding rectangles (overlaps counted once), `L_left`, `L_right` the patient-left and patient-right CheXmask lung masks and `L = L_left ∪ L_right`. "Right" and "left" are patient sides; image-left is patient-right in standard frontal presentation and is verified per image against DICOM orientation metadata and the mask side labels (Section 7.5).

**Block C, image-frame box geometry (tier `E3_BOX_GEOMETRY`) [INHERITED from v2, corrected].**

| Name | Meaning | dtype, unit, domain | Transform / discretization | Roles |
|---|---|---|---|---|
| `box_n` | Number of unique reference rectangles; not lesion count | int, count, ≥ 0 | identity (log1p sensitivity); WEDD | candidate; primary rulebook antecedent |
| `box_union_fraction` | `area(U_box)/(W·H)`; not fraction of diseased lung | float, fraction, [0,1] | identity; WEDD | **primary target, family `union_area`**; primary rulebook antecedent |
| `box_centroid_x`, `box_centroid_y` | Area-weighted union centroid, normalized; undefined for empty union | float, fraction, [0,1] | identity; WEDD | **primary targets, family `centroid`**; reconstruction and ETM only, never rule antecedents |
| `box_span_width`, `box_span_height` | Enclosing rectangle of the union divided by W, H; 0 for a complete empty inventory | float, fraction, [0,1] | identity; WEDD | candidate; primary rulebook antecedent |
| `box_band_top_fraction`, `box_band_middle_fraction`, `box_band_bottom_fraction` | Union area within each equal image-frame horizontal third, divided by `W·H`; sum equals `box_union_fraction` | float, fraction, [0,1] | identity; WEDD | **primary targets, family `bands`**; primary rulebook antecedents (never together with the total) |
| `box_band_count` | Number of thirds with positive union area (tolerance 1e-10) | int, {0,1,2,3} | native ordinal | candidate; primary rulebook antecedent |

States: `OBSERVED` when the study's core inventory is complete and every positive core finding is boxed (or the inventory is a complete negative, giving zeros and undefined centroids `NOT_APPLICABLE`); `NOT_LOCALIZABLE` when any positive core finding lacks a box; `UNCERTAIN` when the core endpoint is masked; `UNSUPPORTED` on MIMIC for every whole-image cell.

**Block D, mask-normalized geometry (tier `E3M_MASK_GEOMETRY`; Decision D7) [PROPOSED].** Observed only when `mask_qc_pass` and the block-C prerequisites hold; otherwise `QC_BLOCKED` or the block-C state.

| Name | Meaning | dtype, unit, domain | Transform / discretization | Roles |
|---|---|---|---|---|
| `mask_lung_area_fraction` | `area(L)/(W·H)` | float, fraction, [0,1] | identity; not discretized | context and secondary target; `rule_role = never` |
| `mask_opacity_lung_fraction` | `area(U_box ∩ L)/area(L)`; box-based upper-bound proxy of lung involvement | float, fraction, [0,1] | identity; WEDD | secondary target; internal-rich rulebook candidate |
| `mask_opacity_lung_fraction_left`, `mask_opacity_lung_fraction_right` | Per-lung analogues | float, fraction, [0,1] | identity; WEDD | secondary targets |
| `mask_zone_frac_ru`, `mask_zone_frac_rm`, `mask_zone_frac_rl`, `mask_zone_frac_lu`, `mask_zone_frac_lm`, `mask_zone_frac_ll` | `area(U_box ∩ Z)/area(Z)` for the six zones Z defined as thirds of each lung mask's vertical extent intersected with the mask | float, fraction, [0,1] | identity; WEDD (registry cuts {0, (0,0.10), ≥0.10} fallback) | secondary targets; geometric, never called anatomical lobes |
| `mask_zone_count` | Number of zones with fraction ≥ 0.10 [PRESPEC; sensitivity 0.05, 0.20] | int, {0..6} | registry cuts {0, 1, 2–3, ≥4} | secondary target |
| `mask_box_side_left`, `mask_box_side_right` | `U_box` covers ≥ 1 % [PRESPEC] of the patient-left or patient-right lung mask | bool | identity; native | **RSNA laterality reference** and PadChest cross-check (Decision D16) |
| `mask_box_bilateral` | Both side flags true | bool | native | derived |

Block C count: 10; block D count: 14 (corrected in version 4.0.0; §2.5).

### 6.5 Metadata and context columns (not features; never targets)

`sample_id`, `dataset`, `dataset_version`, `patient_id`, `study_id`, `image_id`, `split`, `projection` (`PA`, `AP`, `AP_HORIZONTAL`, `UNKNOWN`), `image_width`, `image_height`, `stored_bit_depth`, `qc_decode_ok`, `qc_finite`, `qc_nonconstant`, `qc_orientation_verified`, `mask_available`, `mask_dice_rca_mean`, `mask_qc_pass`, `mask_ctr_proxy` (maximum heart-mask width divided by maximum lung-union width; the explicit per-row maximum-width definition of §7.5, item 7, controls [A7-REC-20261023-RECON]; an algorithmic proxy, not a cardiothoracic-ratio measurement), `age_years` (nullable), `sex` (nullable), `acquisition_year` (nullable), `source_class` (nullable; RSNA three-class string or PadChest `Negative` flag). Count: 23 metadata and context columns.

**Label tables.** `Y_<cohort>.parquet` carries `sample_id`, `endpoint` (`Y_pcgr_core`, `Y_rsna_possible_opacity`, `Y_mimic_report_opacity`, `Y_mimic_radiologist_opacity` where available), `value`, `state`, and, for PadChest-GR, one `Y_aux_<slug>` column per stratification category with its state. Labels are decision attributes and stratifiers; they never enter **B** as explanatory features.

### 6.6 Reserved unsupported targets

`clinical_severity` and `etiology_pneumonia` are registered with `domain = null_only`, `transition_role = excluded`, `rule_role = excluded`, so that no adapter can populate them. Count: 2.

**Registry totals:** 31 + 18 + 10 + 14 + 2 = **75 semantic features**, each as `name__value`, `name__state`, `name__evidence`, plus 23 metadata columns: **248 typed B-table columns**. The machine-readable registry emits these counts; `tests/test_registry_check.py` asserts them.

### 6.7 Cross-dataset feature mapping (harmonization contract; pooling is forbidden)

| Feature family | RSNA compatibility | MIMIC-family compatibility | Permitted external claim |
|---|---|---|---|
| Core finding presence | Harmonizable, not exact: three PadChest tokens versus possible-pneumonia opacity `Target` | Harmonizable, not exact: CheXpert `Lung Opacity`, a report state | Label-compatibility transport with all three definitions displayed; no pooled accuracy |
| Consolidation and associated findings | Unsupported | `E2C` comparators for consolidation, effusion, atelectasis, cardiomegaly, pneumothorax, edema, nodule (`Lung Lesion`), pleural thickening (`Pleural Other`), fracture, support devices | Per-feature qualified report-label agreement with source-specific denominators |
| Image-frame box geometry | Same arithmetic, different annotation protocol; observed on complete boxes and complete negatives | Unsupported as whole-image references; MS-CXR phrase boxes are a selected positive localization diagnostic | RSNA source-specific geometry reconstruction; no disease-burden claim |
| Mask-normalized geometry | Same algorithm on the same mask source; observed where boxes complete and mask gate passes | Mask-only feature `mask_lung_area_fraction` may be observed; box-dependent quantities unsupported. `mask_ctr_proxy` is metadata only, never a B feature, reconstruction target or F3 member [integrator decision 2026-10-23, Q-XW-13; A7-SCI-20261023-K46; HG-8 approved 2026-10-28] | Algorithmic-tier comparison; masks are not radiologist segmentation |
| Laterality | Reference = `mask_box_side_*` (tier `E3M`), Decision D16 | ImaGenome left/right lung and zone objects under an exact ontology crosswalk (gold and silver reported separately) | Descriptive external validity with tier stated |
| Zones and lobes | Unsupported as anatomical references; mask zone thirds stay geometric | ImaGenome zone objects (upper/mid/lower, apical → upper) where crosswalked | Never infer anatomy from image thirds |
| Distribution descriptors | Unsupported | Unsupported unless an exact ImaGenome attribute exists | Internal only |
| Projection and age | PA/AP from NIH metadata; age from NIH metadata via mapping | PA/AP from JPG metadata; age only via MIMIC-IV join | View-stratified reports; adult-matched claims only where age verified |
| Uncertainty and missingness | Different annotation protocol | NLP, gold, silver and selected boxes have distinct mechanisms | Report each state and tier separately; blank never maps to negative (study endpoints; the pretraining-only CheXpert labels of §8.1.3 follow D52) |

The primary rulebook uses only block-C features that pass the development gates; it may be routed on every technically eligible external image using reconstructed B̂ without reference annotations, but reference-based evaluation is confined to each source's supported subset. The three **B** tables are never pooled.

---
## 7. Exact schemas, adapters and construction contract for the three reference tables B

### 7.1 Canonical artifacts and the numeric projection

Under `artifacts/<run_id>/semantics/<cohort>/` with `cohort ∈ {padchest_gr, rsna, mimic}`:

```text
B_<cohort>.parquet                 # 23 metadata columns + 75 x (name__value, name__state, name__evidence) = 248 columns
B_<cohort>.schema.json             # generated from registry/semantic_registry.yaml; never hand-edited
B_<cohort>.provenance.parquet      # one row per (sample_id, feature): state, evidence tier, upstream tier, algorithm id, source locators, hashes
B_<cohort>.preview.csv             # header-only until an authorized build; then 12 rows, no pixels
B_<cohort>.config.json             # cohort version, supported features, bindings hash, registry version
B_<cohort>.manifest.json           # status, counts, ordered-row hash, parent hashes, environment, code commit
Y_<cohort>.parquet                 # endpoints and auxiliary head labels with states
cohort_exclusions.parquet          # every excluded source object with its reason
mimic/B_mimic.evidence.parquet     # MIMIC sidecar: source_system, source_label, raw_label_state, gold_or_silver, object, phrase_id, box_id, frame, selection_stratum
mimic/MS_CXR_phrase_boxes.parquet  # selected positive phrase-box pairs, selection_stratum = MS_CXR_SELECTED_POSITIVE
chexmask/mask_records_<cohort>.parquet  # join key, quality index, mask dimensions, orientation check result, decode hash
```

The typed table is not an all-real matrix. Its explicit numeric projection `B_numeric` with the same-shaped mask `M` (Section 9.1) selects columns **by registry identity** (`transition_role ∈ {candidate, candidate_secondary}`), never by dtype; Booleans become 0/1 only in that projection; strings and states never become numbers. Rows are sorted by `sample_id` and the ordered identifier list is hashed; `A`, `B` and `Y` must join one-to-one. An image with an unrecoverable decode error lives in `cohort_exclusions.parquet`, not in an analysis table with invented values. PadChest-GR rows carry the official `train`, `validation`, `test` membership with validation sub-roles in a separate manifest; RSNA and MIMIC rows carry `external_rsna` and `external_mimic` regardless of source split names; MS-CXR pairs carry `mimic_mscxr_selected_positive`.

### 7.2 Normalized ledger interface (a new project interface, not a claim about any release's keys)

Each adapter emits `data/normalized/normalized_<cohort>.jsonl`, one object per included image:

```text
meta: sample_id, dataset, dataset_version, patient_id, study_id, image_id, split, projection,
      image_width, image_height, stored_bit_depth, qc_decode_ok, qc_finite, qc_nonconstant,
      qc_orientation_verified, age_years, sex, acquisition_year, source_class
inventory_complete: bool            # the source's positive inventory for this image is fully loaded
negative_inventory_tier: one of E2N_NORMAL_STUDY | null      # PadChest-GR normal-category study (label_group Normal)
supported_features: frozen cohort-level list of registry names
source_refs: [{role: image | annotations | patient_mapping | mask | report_labels | scene_graph | phrase_boxes,
               path: relative path under data/restricted, sha256: actual digest}]
annotation_locator: exact JSON pointer, CSV row selector or file offset
findings: [{finding_id, assertion: present | absent | uncertain, labels: [exact source tokens],
            location_tokens: [exact source tokens], descriptor_tokens: [exact source tokens],
            evidence_tier: E2_REPORT_REVIEWED | E2L_REPORT_LLM | E1_EXISTING_READER | E2C_REPORT_NLP | E2A_SCENEGRAPH_GOLD | E2B_SCENEGRAPH_SILVER,
            localization_status: complete | unlocalized | not_applicable,
            boxes: [[x0, y0, x1, y1], ...] in native pixel-edge coordinates, box_set: official | extra,
            source_locator}]
rsna_target: 0 | 1 (RSNA only);  rsna_boxes: [[x0, y0, x1, y1], ...]
mask_record: {join_key, dice_rca_mean, height, width, decode_sha256, side_check: passed | failed | not_run} | null
```

A missing key, unrecognized coordinate frame, ambiguous report-to-image link, unavailable patient identifier or unverifiable orientation raises an error; no heuristic fallback exists. Every raw-key binding lives in `configs/source_bindings/<cohort>.json`, whose templates in this checkout list the publicly documented expectations with `status: verify_on_mount`.

### 7.3 Source adapters and verify-on-mount bindings

Public documentation was collected on September 24, 2026 (Section 19.4). Items marked **verify on mount** are not documented anywhere fetched and must be confirmed against the mounted files before the binding is frozen at S01.

**PadChest-GR adapter (`src/cxr_audit/ingest/padchest_gr.py`).**

| Item | Publicly documented expectation | Binding status |
|---|---|---|
| Release files | `grounded_reports_20240819.json` (6.3 MB), `master_table.csv.zip` (0.6 MB), `Padchest_GR_files/PadChest_GR.zip.001–.037` (38.5 GB), `PadChest_GR_progression_prior_studies/*.zip.001–.009` (9.0 GB; never read) | file names verified; JSON keys and CSV columns **verify on mount** |
| Per-finding content | Positive sentences (English and Spanish) with finding labels, location labels, progression labels; up to two independent box sets with an official arbitration; negative sentences (GPT-4 extracted): the paper reports 3,422, and the released `grounded_reports_20240819.json` holds 3,442 (`abnormal = false`; 3,441 distinct per study, none empty; counted 2026-09-26). Construction uses the release | keying of official versus extra box sets: bound on mount (`boxes` official, `extra_boxes` alternative; `configs/source_bindings/padchest_gr.json`) |
| Images | PNG at original DICOM resolution (bit depth unstated); one frontal image per study | PNG header versus `Rows`/`Columns` **verify on mount** |
| Image identifier | Whether PadChest-GR image keys equal PadChest `ImageID` (needed for the CheXmask join) | **verify on mount** |
| Box convention | Frame, `xyxy` versus `xywh`, pixel-edge versus center | **verify on mount**; two landmark cases required |
| Labels | Finding tokens of Tables A.1 and B.1; location tokens of Table E.1 (114 entries, hierarchy not recoverable from HTML) | tokens listed in the registry as `pcgr_tokens`; confirm spelling and casing |
| Rules | Positive labels → tier `E2_REPORT_REVIEWED`; a negative sentence → Boolean 0 with tier `E2L_REPORT_LLM` **only for the finding it names**; a normal-category study (`master_table.label_group` = `Normal` in the release; the paper's Table A.1 calls the category `Negative`) → Boolean 0 for every registered PadChest finding with tier `E2N_NORMAL_STUDY`; uncertain phrases and assertion conflicts stay `UNCERTAIN` or `CONFLICT`; generic statements ("no significant findings"), multiclause statements and double negatives never produce individual negatives; unmatched text goes to `unmapped_reference_phrases.parquet`. Location tokens map through the registry's `pcgr_location_tokens`; lobes never become zones; `right`/`left`/`bilateral` are location labels, not separate fields. Localization is `complete` iff every positive core finding has at least one official box; the authors' 0.1 % area filter is already applied. Priors are never inputs. | — |

**RSNA adapter (`src/cxr_audit/ingest/rsna.py`).**

| Item | Publicly documented expectation | Binding status |
|---|---|---|
| Preferred sources | RSNA-hosted adjudicated annotations JSON (MD.ai export: label groups, `Calculated` group with exactly `Normal`, `No Lung Opacity / Not Normal`, `Lung Opacity` bbox; float `{x, y, width, height}` on 1024 × 1024 images), the adjudicated image zip with `<StudyInstanceUID>/<SeriesInstanceUID>/<SOPInstanceUID>.dcm` paths, and the mapping JSON with keys `img_id` (NIH `Image Index`), `subset_img_id` (UUID), `subset_group`, `subset_init_label`, `orig_labels`, the three DICOM UIDs and MD.ai identifiers | schemas verified from the public files; `subset_img_id == Kaggle patientId` **verify on mount** |
| Kaggle cross-check | `stage_2_train_labels.csv` with `patientId, x, y, width, height, Target` (upper-left `xywh`); `stage_2_detailed_class_info.csv` with `patientId, class` | column order, blank encoding for `Target = 0` **verify on mount** |
| Patient link and demographics | `img_id` → NIH `Data_Entry_2017_v2020.csv` (`Image Index, Finding Labels, Follow-up #, Patient ID, Patient Age, Patient Gender, View Position, OriginalImage[Width,Height], OriginalImagePixelSpacing[x,y]`; 2017 age encoding like `058Y`) | v2020 header and age encoding **verify on mount** |
| Rules | `Target = 1` iff at least one `Lung Opacity` box in the `Calculated` group; `Target = 0` requires no box; source class from the global label; every used UUID must resolve through the mapping to an NIH `Image Index` and `Patient ID`, else exclusion with a count; adults only (age > 18); the 106 unannotated examinations and any non-frontal image are excluded; recurring patients are grouped; DICOM `Rows`/`Columns` must equal 1024 and `BitsStored` is recorded; boxes convert to native `xyxy` pixel-edge coordinates with the rounding policy recorded; the original single-reader annotations are a sensitivity source only | — |

**MIMIC adapter (`src/cxr_audit/data/mimic.py` owns pure parsing, joins, typed states and selected-positive stratum construction; `src/cxr_audit/stageio/mimic.py` owns preconditions, authenticated input closure, orchestration and receipts; no new ingest namespace).** [integrator decision 2026-10-23, Q6; A7-CFG-20261023-K49; HG-8 approved 2026-10-28]

| Item | Publicly documented expectation | Binding status |
|---|---|---|
| Images and metadata | MIMIC-CXR-JPG 2.1.0 `files/p1X/p<subject>/s<study>/<dicom_id>.jpg` (8-bit, histogram-equalized, original DICOM resolution); `mimic-cxr-2.0.0-metadata.csv.gz` (`dicom_id, PerformedProcedureStepDescription, ViewPosition, Rows, Columns, StudyDate, StudyTime, ProcedureCodeSequence_CodeMeaning, ViewCodeSequence_CodeMeaning, PatientOrientationCodeSequence_CodeMeaning`); `mimic-cxr-2.0.0-split.csv.gz` (`dicom_id, study_id, subject_id, split`) | presence of `subject_id`/`study_id` in the metadata file and the image-list file name (`IMAGE_FILENAMES` versus `RECORDS`) **verify on mount** |
| Reports and labels | `mimic-cxr-2.0.0-chexpert.csv.gz` and `-negbio.csv.gz` (`subject_id, study_id` plus the 14 label columns with 1.0/0.0/−1.0/blank); `mimic-cxr-2.1.0-test-set-labeled.csv` (`study_id` plus 14 columns, blank/1.0/0.0); report text files `files/p1X/p<subject>/s<study>.txt` from the DICOM release | row count of the test-set file and reports archive name **verify on mount** |
| Chest ImaGenome 1.0.0 | `silver_dataset/scene_graph.zip` (one JSON per image: `image_id`, `patient_id`, `study_id`, `viewpoint`, `objects` with `bbox_name` and both `x1..height` (224 × 224 padded frame) and `original_*` (original grid) coordinates, `attributes` as `category\|relation\|label` strings); `gold_dataset/*` with 500 patients, 1,000 images, `gold_bbox_scaling_factors_original_to_224x224.csv`; `splits/images_to_avoid.csv` | splits and gold CSV columns **verify on mount**; use `original_*` coordinates only after checking two landmark cases against `Rows`/`Columns` |
| MS-CXR 1.1.0 | `MS_CXR_Local_Alignment_v1.1.0.json` (COCO: `categories{id, name, supercategory}`, `images{id, file_name = <dicom_id>.jpg, width, height, num_annotations, path}`, `annotations{id, image_id, …, split}`) and the CSV twin | elided annotation keys and CSV columns **verify on mount**; box frame presumed original JPG pixels, **verify on mount** with two landmark cases; never rely on `path` |
| Age | Not in any MIMIC-CXR file; only through MIMIC-IV `hosp.patients` (`anchor_age`, ages over 89 set to 91) by `subject_id` | requires separate authorization; otherwise `age_years` null and `UNKNOWN` |
| Rules | Join `dicom_id → study_id → subject_id` exactly; frontal iff `ViewPosition ∈ {PA, AP}`; preserve each CheXpert and NegBio state independently as tier `E2C_REPORT_NLP`; `Lung Opacity` 1/0 defines `Y_mimic_report_opacity`, −1 and blank are masked; `No Finding` never backfills negatives in the primary contract; ImaGenome gold and silver stay separate tiers and are never coalesced; opacity or consolidation attributes with relation `yes` on `left lung` or any left zone object → `core_left` evidence (analogously right); zone objects map upper/mid/lower with apical → upper; MS-CXR pairs whose category is in the frozen whitelist `{Pneumonia, Consolidation, Lung opacity}` enter the selected-positive localization stratum after frame verification, deduplicated by box identity with all phrase identifiers retained; MS-CXR never yields `box_n = 0`, negative boxes or a whole-image extent; **all MIMIC whole-image box-geometry cells remain `UNSUPPORTED`** | — |

**CheXmask tier (`src/cxr_audit/ingest/chexmask.py`; Section 7.5).**

| Item | Publicly documented expectation | Binding status |
|---|---|---|
| Files | `OriginalResolution/{Padchest, ChestX-Ray8, MIMIC-CXR-JPG}.csv` with header `<id>, Dice RCA (Mean), Dice RCA (Max), Landmarks, Left Lung, Right Lung, Heart, Height, Width`; identifier columns `ImageID` (PadChest), `Image Index` (ChestX-ray8), `dicom_id` (MIMIC-CXR-JPG); masks as run-length encodings at the source image resolution; `Preprocessed/` masks at 1024 × 1024 (no ChestX-Ray8 file there); SHA-256 in `SHA256SUMS.txt`; CC BY 4.0 | verified from the open files |
| Joins | PadChest-GR image key ↔ `ImageID` (requires the PadChest-GR identifier check above); RSNA `img_id` ↔ `Image Index`; MIMIC `dicom_id` ↔ `dicom_id` | PadChest-GR link **verify on mount**; RSNA PNG-to-DICOM geometry preservation **verify on mount** |
| Decoding | RLE start index and ordering, landmark serialization (two formats observed) | decode with the CheXmask repository script; never assume |
| Quality | `Dice RCA (Mean) ≥ 0.70` recommended by the authors; adopted as `mask_qc_pass` | frozen |

### 7.4 Construction kernel contract

The reference construction kernel of version 2.0.0 (archived as `docs/history/SPECIFICATION_v2.0.0.md`, Section 7.3, with a passing synthetic self-test) is the implementation to port to `src/cxr_audit/contract.py` under the 3.0.0 registry. Required behavior:

- `resolve_assertion(items) → (value, state, tier, ids)`: `CONFLICT` if both present and absent assertions exist; `OBSERVED` true if any present; `UNCERTAIN` if only uncertain; `OBSERVED` false only from an explicit negative assertion or the `E2N` inventory tier; `NOT_MENTIONED` otherwise; the tier of a Boolean 0 records which negative tier produced it.
- `union_moments(rectangles) → (area, m_x, m_y)`: exact area and first moments of axis-aligned rectangle unions (sweep over distinct x-edges, merged y-intervals); overlaps count once.
- `geometry(rectangles, W, H)`: block-C features with the band identity `Σ bands = union` asserted to 1e-10; out-of-image or degenerate rectangles raise errors instead of being clipped.
- `mask_geometry(rectangles, masks, orientation)`: block-D features (Section 7.5).
- `extract(record) → (row, provenance, labels)`: applies Section 6 state logic; every feature cell has provenance; a `CONFLICT` in any core component gives `opacity_core = CONFLICT` and `Y_pcgr_core` missing; `QC_BLOCKED` propagates from the technical checks to all non-`UNSUPPORTED` cells; states and values obey the contract (value null unless `OBSERVED`).
- `verify_sources(record, root)`: every source hash matches; the image decodes; dimensions equal the bound annotation frame; native single-channel images only.
- `build(cohort, ledger, root, out)`: fails on mixed versions, duplicate identifiers, unfrozen feature bindings, patient leakage across partitions or a missing normalized ledger; writes Parquet with the registry schema; emits config and manifest with `status = BUILT_NOT_YET_ANALYSIS_ELIGIBLE` until Section 7.6 passes.
- `self_test()`: synthetic fixtures exercising rectangle arithmetic, band identity, empty-inventory zeros with `NOT_APPLICABLE` centroids, `NOT_LOCALIZABLE` for an unboxed positive, `UNCERTAIN` masking, `CONFLICT` propagation, `E2N` negatives, mask side assignment, and the registry count (75 features). Synthetic objects never enter cohort tables.

### 7.5 Mask tier procedure (tier `E3M_MASK_GEOMETRY`) [PRESPEC]

1. Look up the CheXmask record by the cohort's join key; absent record → `mask_available = false`, all block-D cells `QC_BLOCKED` (reason `MASK_MISSING`).
2. Decode the left-lung, right-lung and heart RLE masks with the repository decoder; require `Height`/`Width` to equal the native image dimensions (else `QC_BLOCKED`, reason `MASK_DIMENSION_MISMATCH`); resample only if a documented reversible preprocessing transform exists.
3. Quality gate: `mask_qc_pass = (dice_rca_mean ≥ 0.70)`; failure → block-D cells `QC_BLOCKED` (reason `MASK_QC_FAIL`); record the index in metadata.
4. Orientation contract: the mask named "Left Lung" is the **patient-left** lung under the project's orientation contract, verified by its per-image checks and the archived S01 landmark cases; verify per image that the heart-mask centroid lies on the same side as the mask labelled left and that any DICOM `PatientOrientation` or `PhotometricInterpretation` handling did not mirror the image; a failed check sets `qc_orientation_verified = false` and blocks the side flags (reason `ORIENTATION_UNVERIFIED`); two landmark cases per cohort are inspected and archived at S01; missing or contradictory orientation evidence keeps the side flags blocked; this alignment of wording neither authenticates the mask release nor makes the heart-centroid check sufficient evidence for every image [integrator decision 2026-10-23, Q-XW-13; A7-SCI-20261023-K46; HG-8 approved 2026-10-28].
5. Zones: for each lung mask compute the vertical extent `[y_top, y_bottom]`; three equal-height bands intersected with the mask give RU, RM, RL (patient right) and LU, LM, LL (patient left); `mask_zone_frac_z = area(U_box ∩ Z)/area(Z)`; `mask_zone_count = Σ 1[frac ≥ 0.10]`.
6. Side flags: `mask_box_side_left = area(U_box ∩ L_left)/area(L_left) ≥ 0.01`, analogously right; `mask_box_bilateral` is their conjunction; on RSNA these flags are the laterality reference (Decision D16); on PadChest-GR their agreement with label-derived `core_left`/`core_right` is reported.
7. Lung-normalized extent: `mask_opacity_lung_fraction = area(U_box ∩ L)/area(L)` and per-lung analogues; `mask_lung_area_fraction = area(L)/(W·H)`; `mask_ctr_proxy` = maximum heart-mask width divided by maximum lung-union width, each the maximum per-row horizontal extent of the mask (metadata, never a target; an algorithmic proxy, not a cardiothoracic-ratio measurement) [PI DECISION 2026-10-22; A7-CFG-20261022-K07; HG-8 approved 2026-10-28].
8. Block-D states follow block-C prerequisites: `NOT_LOCALIZABLE` or `UNCERTAIN` when the box inventory is incomplete or masked, regardless of mask quality; MIMIC box-dependent cells stay `UNSUPPORTED` while mask-only cells may be `OBSERVED`.
9. Diagnostic: report the distribution of `dice_rca_mean` by `opacity_core` state and by cohort (masks may under-segment opacified lungs).

### 7.6 Mandatory validation before promotion

| Test | Acceptance condition |
|---|---|
| Native-image binding | Every annotation frame equals the decoded image dimensions; any original-to-native transform is recorded and reversible; no unlogged clipping or rescaling of boxes |
| Source completeness | Every selected study appears exactly once in the cohort ledger or the exclusion ledger; every finding identifier maps to its source location; official-versus-extra arbitration preserved |
| Patient grouping | Zero patients span partitions; RSNA UUIDs resolve through the official mapping; MIMIC derivatives resolve through `subject_id`; absent links produce exclusions and counts |
| Semantic nulls | No unsupported, unmentioned or uncertain cell holds a value; unboxed positives never receive zero extent; `E2L` negatives apply only to the named finding; `E2N` negatives apply only to normal-category (`label_group` = `Normal`) studies |
| Label integrity | `Y_pcgr_core` and every `Y_aux_<slug>` recomputed independently from source annotations equal the exported labels; class-by-split counts published before training |
| Geometry | Overlaps count once; fractions in [0, 1]; band sum equals union; centroids in the unit square; pixel-edge convention identical across cohorts; mask zone fractions in [0, 1]; side flags consistent with the orientation check |
| Mask tier | Every `E3M` cell has `mask_qc_pass = true` and `qc_orientation_verified = true` when `OBSERVED`; quality distribution reported |
| QC | Decoder exceptions captured in the exclusion ledger; technical flags never recoded as expert quality scores |
| Schema and provenance | All 75 features present; every cell, including nulls, has provenance and state; metadata columns have lineage; counts equal the registry |
| Round trip | Parquet write and read preserve identifiers, nulls, states, types and the row-order hash; a shuffled A table is rejected |
| Leakage | The matrix builder has no access to predictions or test metrics; no annotation, target, report, box or file-name string enters A |

### 7.7 No-access behavior

In schema-only mode the kernel writes `B_<cohort>.schema.json`, header-only previews, `semantic_registry.json` (rendered from the YAML) and `artifact_status.json` with `BLOCKED_DATA_ACCESS`; it never writes a file named `B_<cohort>.parquet`, and synthetic self-test objects never appear in any cohort artifact.

---
## 8. Formal matrix A and base-model design

### 8.1 Image-only multi-label predictors: the 2×2 factorial (Decisions D5, D9 rev., D14, D22–D27)

#### 8.1.1 Cells

Version 4.0.0 audits four predictors, one per cell of a 2×2 factorial over two backbones and two bottlenecks (Decision D23). Every cell shares the cohort, the partitions, the heads, the input pipeline (§8.2), the fine-tuning recipe (§8.1.4) and the downstream audit; only the backbone and the layer that produces **A** differ.

| Cell | Backbone (torchvision weights, then CheXpert pretraining) | Bottleneck producing A | dim A | Role |
|---|---|---|---:|---|
| `cnxt_grid` | ConvNeXt-Tiny, `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` | spatial grid (E23) | 512 | **primary** audited model |
| `cnxt_gap` | ConvNeXt-Tiny, as above | global average pooling followed by the pretrained `LayerNorm2d` of the ConvNeXt classifier (E22) | 768 | isolates the bottleneck effect (H2) |
| `rn50_grid` | ResNet-50, `ResNet50_Weights.IMAGENET1K_V2` | spatial grid (E23) | 512 | isolates the backbone effect |
| `rn50_gap` | ResNet-50, as above | global average pooling, post-ReLU (E22) | 2048 | **3.0.0 comparator** |
| `rn50_gap_v3ref` | ResNet-50, `ResNet50_Weights.IMAGENET1K_V2` only (no CheXpert pretraining) | global average pooling, post-ReLU (E22) | 2048 | **v3 reference**, outside the factorial (D40) |

Each cell has its own A, transitions, decoders, cut-points and rulebooks; latents, transitions and rules are never pooled or transferred across cells. The weight-file SHA-256 of each torchvision initialization, the torch and torchvision versions and every derived checkpoint hash are pinned in `configs/v4/models.yaml`. `rn50_gap` reproduces the 3.0.0 **design** (ResNet-50, global average pooling, linear head) under the version 4.0.0 recipe — CheXpert pretraining, learning-rate selection, strict FP32 on the L40S (D53, D55 (iv); PI decision recorded 2026-10-22, A7-SCI-20261022-K02; HG-8 approved 2026-10-28) — so it is not the pilot's checkpoint; it tests whether the pilot's negative geometry finding holds on sealed data for that design. The **v3 reference cell** `rn50_gap_v3ref` (Decision D40) is the literal 3.0.0 encoder: ImageNet-only initialization, no CheXpert pretraining, and the 3.0.0 recipe of §8.1.4 at the fixed 3.0.0 learning rate 1e-4 (no learning-rate selection), seed 17 only, with one full-train and five cross-fitted fits. It lies outside the factorial, the hypotheses and the required audits (D29). It receives its own A, T, gates and a descriptive core-head production rulebook (§11.1), is certified and evaluated on internal partitions only (pooled validation and test, never RSNA or MIMIC), and bridges to the pilot through the pretraining contrast (§3.3, key secondary estimand 8). The architectures are reproducible research baselines, not claims about the best current chest radiograph model.

#### 8.1.2 Bottlenecks and heads (Decision D24)

Let `F(x) ∈ ℝ^{C×16×16}` be the last-stage feature map of the backbone on the 512 × 512 canvas: ResNet-50 `layer4` (`C = 2048`) or ConvNeXt-Tiny `features` (`C = 768`); both have stride 32. With `H` heads (core plus the frozen auxiliary heads), the **global-average-pooling cells** use

\[
a(x) = \operatorname{LN}\!\Big(\tfrac{1}{256}\textstyle\sum_{u,v} F(x)_{:,u,v}\Big) \in \mathbb{R}^{768}\ (\texttt{cnxt\_gap}),\qquad
a(x) = \tfrac{1}{256}\textstyle\sum_{u,v} F(x)_{:,u,v} \in \mathbb{R}^{2048}\ (\texttt{rn50\_gap}),\qquad
\ell_h(x) = w_h^\top a(x) + b_h, \tag{E22}
\]

where `LN` is the pretrained `LayerNorm2d` that opens torchvision's ConvNeXt classifier, kept so that the ConvNeXt GAP cell uses the backbone exactly as pretrained; ResNet-50's pooled vector is post-ReLU by construction. The **grid cells** insert a semantics-ready bottleneck:

\[
G(x) = \operatorname{ReLU}\big(\operatorname{BN}_{32}(W_1 \ast F(x))\big) \in \mathbb{R}^{32\times16\times16},\qquad
A_{c,r,q}(x) = \frac{1}{16}\sum_{u=0}^{3}\sum_{v=0}^{3} G(x)_{c,\,4r+u,\,4q+v}, \tag{E23}
\]

with `W_1` the weights of `Conv2d(C, 32, kernel_size=1, bias=False)`, `BN_32` a `BatchNorm2d(32)`, `c ∈ {0,…,31}` the channel, `r ∈ {0,…,3}` the grid row (top to bottom) and `q ∈ {0,…,3}` the grid column (image left to image right). The pooling is `avg_pool2d(kernel_size=4, stride=4)`, an exact, deterministic partition of the 16 × 16 map; `adaptive_avg_pool2d` is not used. The vector `a(x) = vec(A(x)) ∈ ℝ^{512}` is ordered (channel, row, column), index `16c + 4r + q`, and feeds the only path to the logits:

\[
\ell_h(x) = \sum_{c,r,q} W_{h,c,r,q}\,A_{c,r,q}(x) + b_h,\qquad h = 1,\dots,H, \tag{E24}
\]

a `Linear(512, H)` with bias and **no bypass, skip connection or second path** to the logits. Grid cell `(r, q)` pools the feature map over the 128 × 128-pixel block `[128q, 128q + 128) × [128r, 128r + 128)` of the letterboxed canvas, which is the image frame of the box-geometry targets (§6.4); the receptive field of each pooled feature is larger than its block, so a cell is a pooling position on the canvas, not an isolated view of that block. Masks, boxes and reference values never enter the network. The bottleneck, `BN_32` and the head are newly initialized at fine-tuning with the fine-tuning seed; `BN_32` uses its running statistics in evaluation mode.

#### 8.1.3 CheXpert pretraining (Decisions D25, D43, D49, D51, D52)

Each backbone is first trained on **CheXpert-v1.0** (Stanford AIMI; the full-resolution release, because CheXpert-v1.0-small is no longer distributed; D49) [D6, D16], a pretraining-only source (§0, Cohorts):
- **Data:** frontal (AP and PA) images of the CheXpert train split only; the 14 observations with the CheXbert labels (`train_cheXbert.csv`, the provider's recommendation; D51) [D17]; uncertain labels (−1) masked out of the loss (U-Ignore); blank (not mentioned) labels trained as negatives (0), as in Irvin et al. [D16] (D52; pretraining only, §6.7). CheXpert shares no patients with PadChest-GR, RSNA or MIMIC and is never evaluated as a study cohort. The raw release holds 191,010 frontal AP/PA train images (64,534 patients) and 202 frontal validation images [MEASURED October 15, 2026]; the SHA-256 of each release file is pinned in `configs/v4/pretraining.yaml`, and S02 refuses any other bytes.
- **Input-QC eligibility [PI clarification, October 17, 2026].** Use all frontal images passing the existing input-QC rules of §8.2. S02 re-reads each failed input to confirm its reason, preserves the raw release counts, and records excluded and eligible counts separately by split and reason in a workstation-only, hashed exclusion ledger. Archive-integrity errors, unexplained exceptions and inconsistent cache results stop the pipeline. The S05 recipe lock includes the final cache-manifest and exclusion-ledger hashes; all four fits and every resume use that same eligibility set, never failed-row placeholder canvases. Each epoch visits every eligible training image once. Monitoring uses every eligible official frontal validation image; exclusions are disclosed and an undefined required AUROC stops the run. No preprocessing threshold, model, optimization, augmentation, epoch count or checkpoint-selection rule changes.
- **Input:** a 384 × 384 letterboxed canvas built on the workstation from the full-resolution images by the steps of §8.2 at a long side of 384 pixels. CheXpert images and canvases never leave the workstation (D49).
- **Model:** the ImageNet-initialized backbone with a global-average-pooling + linear head on the 14 labels (for ConvNeXt-Tiny, torchvision's own `LayerNorm2d → Flatten → Linear` classifier with 14 outputs); masked binary cross-entropy.
- **Runs:** four in total: ResNet-50 seed 17; ConvNeXt-Tiny seeds 17, 23 and 42. Seed 17 of each backbone initializes every fine-tune of its two cells. ConvNeXt-Tiny seeds 23 and 42 form the **pretraining-variance sensitivity**: `cnxt_grid` and `cnxt_gap` are additionally fine-tuned with fine-tuning seed 17 from each of them (four fine-tunes beyond the 128 of §8.1.5), and their ρ and Δρ are compared with the seed-17 initialization (key secondary estimand 7, §3.3) [PROPOSED reading of D25]. These four fine-tunes (wave W2b) are the only analysis that may be deferred, under the deferral rule of §15 (D55).
- **Numerics and place:** the workstation GTX 1080 in strict IEEE FP32 (Pascal, compute capability 6.1, has no bf16 and no TF32), at any hour the workstation has power (D54; it was night or weekend slots) after the GPU isolation check, under the workstation operating rules (§15.3; D49; was Colab A100 with bf16). No bf16 is used anywhere in the study.
- **Settings [PRESPEC; Decision D43, PI decisions of October 14, 2026].** One recipe for both backbones: AdamW (β = (0.9, 0.999); weight decay 1e-4 on every parameter, as in fine-tuning), peak learning rate 1e-4 with linear warm-up over the first 5 % of optimizer steps and cosine decay to zero, effective batch 64 (microbatch and accumulation from the measured memory probe at S04), and **3 epochs** over all QC-eligible frontal train images. Augmentation is identical to fine-tuning (intensity scale drawn from [0.95, 1.05], no geometric transform, no flips); ConvNeXt-Tiny stochastic depth 0.1; unweighted masked loss; no gradient clipping and no EMA.
- **Checkpoint and monitoring [PRESPEC; D43].** The artifact is the end-of-epoch-3 trunk: no early stopping and no selection of any epoch, run or setting. After each epoch, the mean AUROC over the five CheXpert competition observations (atelectasis, cardiomegaly, consolidation, edema, pleural effusion) on the frontal images of the official CheXpert validation split is recorded for reporting and checked against a **sanity floor**: a final value below 0.80 stops the stage as a defect to be debugged, never as a reason to re-tune. CheXpert's validation split never selects anything, here or downstream, and no pretraining choice is selected on any PadChest-GR, RSNA or MIMIC partition.
- **Numerics and budget [PRESPEC; D43, D49].** Strict FP32 without autocast; the hashed trunk weights are the artifact of record; seeds fix Python, NumPy, torch and the data order. The S04 synthetic throughput measured on October 17, 2026 projects **42.17 GTX-1080 hours** for the four runs (S05a 16.46, S05b 25.71), plus data-loading, monitoring and checkpoint overhead; this replaces the earlier 20–25-hour projection. Both backbones use microbatch 16 and accumulation 4, effective batch 64; the 32 and 64 candidates exceeded memory, and all smaller partial batches passed (`cloud/qualification/s04_pretraining_gtx1080_20261017_scheduler_fix.json`). These are compute projections, not measured end-to-end fit durations; a run interrupted by a power cut or a safe stop resumes from its newest verified checkpoint (written every 15 minutes of training and at every epoch end, atomically, with a SHA-256 sidecar; the last two kept) with its RNG state and its position within the epoch; the sample order is derived from (seed, epoch) and each image's intensity scale from (seed, epoch, image index), so a resumed run sees the same images in the same order with the same augmentation (D54).
- **Timing and lock [PRESPEC; D54].** S05 may start before Freeze 1, because it reads only CheXpert: after the S04 probe values are entered in `configs/v4/pretraining.yaml`, the PI approves this recipe (HG-8a) and the marker `protocol/S05_RECIPE_LOCK.json` records the commit and the SHA-256 of the recipe file, the S05 code and the pinned release list, with a dated amendment row. S05 refuses to start without the marker or when a hash in it no longer matches; a recipe change after an S05 step restarts the affected runs. The OSF registration states that S05 began before it, under the locked hashes. S05a (ResNet-50 seed 17 and ConvNeXt-Tiny seed 17) runs first and is all that S06 needs; S05b (ConvNeXt-Tiny seeds 23 and 42) may run beside S06–S08, and only the four sensitivity fine-tunes wait for it. The 100-compute-unit Colab cap of D43 lapsed with D49.
- **Output:** the backbone weights (the pretraining head is discarded) become hashed input artifacts with fit records; ImageNet-only initialization remains only in the v3 reference cell (D40). The trunk weights are uploaded to the private Modal volume `cxr-canvases` and the private Drive folder `MyDrive/cxr-audit/` (D53) for fine-tuning (the PI's reading that they are not the Dataset; Stanford AIMI is asked for written confirmation for the record). They, and every model fine-tuned from them, are never published or shared; the paper reports only their SHA-256 hashes (D49).

#### 8.1.4 Fine-tuning (Decision D26)

Carried over from 3.0.0 unless stated:
- **Inputs and augmentation:** the 512 × 512 canvas of §8.2; intensity-only augmentation by a factor drawn uniformly from [0.95, 1.05]; no flips or geometric augmentation.
- **Loss and masking:** binary cross-entropy with logits, summed over heads and averaged over labelled entries; every head has a per-study mask so that missing or indeterminate labels (uncertain-only or conflicting inventories) contribute no gradient. Unweighted loss is primary; prevalence-weighted loss is a named sensitivity. No semantic labels, reports, masks, boxes, patient identifiers or file names enter the classifier tensor.
- **Optimization [PRESPEC]:** AdamW, weight decay 1e-4, constant learning rate, effective batch 32 via microbatches chosen by a measured memory probe on the target GPU (gradient accumulation divides the loss by the actual accumulation count and handles the final partial group), at most 40 epochs, early stopping on `validation_select` core-head average precision with patience 8 and minimum improvement 1e-4. Resumable optimizer and RNG state are checkpointed every epoch; minibatch order, precision mode and wall time are logged.
- **Learning rate [PRESPEC]:** chosen **per cell** from {3e-5, 1e-4, 3e-4} by the early-stopped `validation_select` core-head average precision of seed 17 trained on the full train split (ties toward the smaller learning rate), then fixed for every other seed and fold of that cell. The four selected seed-17 runs are the seed-17 full-train encoders. The v3 reference cell keeps the fixed 3.0.0 learning rate 1e-4 (D40).
- **Seeds [PRESPEC]:** fine-tuning seeds {17, 23, 42, 101, 202}; seed 17 is the frozen primary bundle and the others are replications that never replace it (D26 resolves the seed question of 3.0.0).
- **Numerics:** strict IEEE FP32 with TF32 disabled (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`), `torch.use_deterministic_algorithms(True)`, cuDNN benchmark off; automatic mixed precision is not used in fine-tuning. Learning-rate selection and every full-train/cross-fitted fine-tune run on the Modal L40S, pinned without fallback (D53, D55 (iv); §15.3; PI decision recorded 2026-10-22, A7-SCI-20261022-K02; HG-8 approved 2026-10-28). One microbatch per backbone is used for every fine-tune because ResNet-50 BatchNorm statistics depend on it; the S04 L40S training qualification set it at 16 for ConvNeXt-Tiny and 16 for ResNet-50, and at 8 for the detector (PI decision recorded 2026-10-22, A7-CFG-20261022-K19; HG-8 approved 2026-10-28).
- **Deterministic execution forms [PROPOSED, adopted September 26, 2026].** In both ResNet-50 cells, each of the three 1×1 stride-2 downsample convolutions (`layer2`–`layer4`, block 0) is computed as a stride-2 spatial subsample followed by a 1×1 stride-1 convolution that shares the same weights. This is the same function with the same parameters, so the initialization loads unchanged; forward outputs were bitwise identical in the stress test; only the backward kernels change (deterministic training rose from 8.1 to 20.6 images/s at 512 px on the GTX 1080; `docs/EXECUTION_ENVIRONMENT_SPEC.md` §10.1). Checkpoints store the form they were trained with; the reference implementation is `scripts/stress/deterministic_ops.py`.
- **ConvNeXt determinism qualification [PRESPEC].** Before Freeze 1, stage S04 `qualify` must show on the L40S that the ConvNeXt-Tiny forward and backward passes — depthwise 7 × 7 convolutions and LayerNorm included — run under `torch.use_deterministic_algorithms(True)` without error and reproduce bitwise across two synthetic runs. A failure is resolved by a dated amendment before Freeze 1 (for example an exactly equivalent execution form with a self-check, as for ResNet-50), never by a silent switch of backbone, precision or determinism setting; `warn_only=True` is never used.
- **No reselection after outcomes:** the cohort, the 512-pixel input and every value above are never changed after test outcomes are seen.

#### 8.1.5 Full-train and cross-fitted encoders (Decisions D27, D37)

- **Full-train encoders (primary).** One encoder per cell and seed, trained on the full PadChest-GR train split: 4 × 5 = 20. Its train-row latents fit the full-train transition T (§9.3); its bundle is certified on the pooled validation split and evaluated on test, RSNA and MIMIC, rows it never saw.
- **Cross-fitted encoders.** For each cell, seed and outer fold `k ∈ {1,…,5}` (indexed 0–4 in run identifiers and registry rows) of the 3.0.0 patient-grouped outer folds of the train split (anchor-stratified by `Y_pcgr_core`; the fold manifest is frozen at S01 and hashed), an encoder `E_k` is trained on the train split **without fold k**, with the cell's selected learning rate and the same recipe and early stopping: 4 × 5 × 5 = 100 encoders, all trained on the Modal L40S (D55 (iv), superseding D53; PI decision recorded 2026-10-22, A7-SCI-20261022-K02; HG-8 approved 2026-10-28). They serve two purposes: (i) the **rule substrate** — every train study receives exactly one out-of-fold reconstruction from an encoder that never saw it (D37; §9.3, E26); (ii) the **cross-fit sensitivity** — the B-space average of the five fold encoders' reconstructions on validation and test rows is compared with the full-train reconstruction (D27; §13.5.2). Held-out reconstructions are averaged in B-space only, never in latent space.
- **Count.** 12 learning-rate selection runs (4 cells × 3 rates, seed 17; the 4 selected runs are reused) + 16 further full-train runs + 100 cross-fitted runs = **128 fine-tunes**, plus the four pretraining-sensitivity fine-tunes of §8.1.3 and the six fits of the v3 reference cell (seed 17: one full-train, five cross-fitted; D40), **138 in total**, and the detector (§8.4).
- **Hardware [D55 (iv); PI DECISION 2026-10-22; A7-SCI-20261022-K02; HG-8 approved 2026-10-28].** Every fine-tune runs on Modal L40S. The four-fit bridge is removed; no bridge-only encoder exists. The L40S-to-GTX-1080 check remains required.

#### 8.1.6 Calibration and operating points

For every full-train and cross-fitted encoder, separately: per-head temperature scaling minimizing log loss on `validation_select`; the core-head decision threshold `t_model` maximizes F1 on `validation_select`, ties broken toward the larger threshold; `d_model(x) = 1[p_core,calibrated(x) ≥ t_model]`. For each auxiliary head `h` in scope for a rulebook (D38), `t_h` is chosen by the same rule and `d_h(x) = 1[p_h,calibrated(x) ≥ t_h]`. The out-of-fold decision of a train study in fold `k` is `E_k`'s decision at `E_k`'s own threshold (D37). All temperatures and thresholds are frozen before any rule decision label is generated and are applied unchanged internally and externally; external calibration is evaluated, never refitted.

#### 8.1.7 Audited and auxiliary heads (Decisions D14, D38)

The **audited head** of every cell is the core union `Y_pcgr_core`. **Auxiliary-head policy [PRESPEC].** A PadChest-GR stratification category (other than the normal category, `Normal` in the release's `label_group`) becomes a head iff it has ≥ 100 positive **training** studies at cohort build (Decision D14); the frozen list is written to `configs/base_model/heads.frozen.yaml` with the observed counts before any training, and every cell uses the same list. Device and tube categories are retained because they are visible image findings and serve the confounder audit of Section 13.4. Auxiliary heads are trained jointly, evaluated descriptively and, in `cnxt_grid` seed 17 only, each receives a secondary, descriptive production rulebook (Decision D38; §11.1).

### 8.2 Preprocessing and projection policy

1. Decode the native grayscale image with a pinned decoder. For DICOM (RSNA), apply modality and VOI LUTs where present, honor `PhotometricInterpretation` (invert `MONOCHROME1`) and valid pixel-padding metadata, and record the decision path; reject multiframe or color representations rather than inventing a conversion. For PNG (PadChest-GR) and JPEG (MIMIC-CXR-JPG, CheXpert-v1.0) read the stored intensities; do not assume uniform physical units across formats.
2. Apply a deterministic **per-image** robust intensity transform: subtract the 0.5th percentile, divide by the 99.5th minus 0.5th percentile of valid unpadded pixels, clip to [0, 1]. A zero percentile span is a QC failure. Per-image percentiles are an inference operation, not population fitting.
3. Resize preserving aspect ratio so that the long side is 512 pixels (384 for CheXpert pretraining), letterbox with zero padding to a square canvas, record scale and padding offsets (needed to map boxes into and out of the canvas). Never center-crop. Stage S02 `canvas-cache` stores the canvases of steps 1–3 with their transforms and hashes; the canvases of `train` and `validation_select` are the only PadChest-GR data that may be uploaded under CPE-CXR-1 (§12.5).
4. Replicate the grayscale channel to three channels and apply the fixed ImageNet channel normalization required by the initialization (the same constants for both backbones).
5. Keep `PA`, `AP` and `AP_HORIZONTAL` as explicit strata; an unknown view stays `UNKNOWN` and is never defaulted to PA. No horizontal flips or mirror augmentation anywhere in the primary pipeline.
   - The PadChest-GR release carries no projection. It is taken from the original PadChest table (`Projection`, joined by `ImageID`), where it is observed only if `MethodProjection` is "Manual review of DICOM fields" (4,539 of 4,555 images).
   - Values assigned by a classifier (`MethodProjection` = `resnet-50.t7`, 16 images) are `UNKNOWN` in every primary analysis and are used only in the named sensitivity `padchest_projection_classifier`.
   - Eligibility is unchanged, because the release contains frontal studies only.
6. Training augmentation is intensity-only: multiply the normalized image by a factor drawn uniformly from [0.95, 1.05], clip to [0, 1], then apply channel normalization. Geometric augmentation is excluded so that the ETM transformation study remains a controlled separate question.

### 8.3 Definition and extraction of matrix A (Decisions D23, D24, D32)

- **Row:** one frontal image (Section 12.1). **Columns:** per cell, the bottleneck vector immediately before the head: the 512 grid activations of E23 in (channel, row, column) order for `cnxt_grid` and `rn50_grid` (post-ReLU, pooled); the 768 values after global average pooling and the pretrained `LayerNorm2d` for `cnxt_gap`; the 2048 post-ReLU global-average-pooled values for `rn50_gap` (the 3.0.0 definition). Because the head is the only path to the logits (E22, E24), A is the complete input of every head.
- **Single device (D32):** every A — train rows included — is extracted on the workstation GTX 1080 from the downloaded checkpoints whose hashes are recorded in `FROZEN_ENCODERS.json`, so fit rows and evaluation rows share one device and one software stack. Full-train encoders extract every partition (train, `validation_select`, `validation_gate`, test, RSNA and, when activated, MIMIC); cross-fitted encoders extract every PadChest-GR row (their training rows for `T_k`, their held-out fold for the rule substrate, and the validation and test rows for the ensemble sensitivity); the four pretraining-sensitivity encoders and the randomly initialized control encoders (§13.5.5) extract `train` and `test`.
- **Extraction controls:** `model.eval()`, no dropout, no augmentation, no test-time augmentation, no gradient, deterministic algorithms enabled, batch order = sorted `sample_id`, GPU isolation on the workstation (§15.3). Stored as Float32 Parquet with `sample_id` first under `formal/<cell>/seed<s>/{full,fold<k>}/A_<cohort>.parquet` plus an ordered-identifier hash. The MS-CXR selected-positive stratum references existing `A_mimic` rows when the image is in the probability sample and has a separately labelled extra-extraction ledger otherwise.
- **Also stored, never as part of A:** per-head logits and calibrated probabilities, `d_model` and the auxiliary decisions `d_h`, the exact grid attribution maps of the grid cells (E25) and Grad-CAM maps of the core head for all four cells (§8.5).
- **Verification:** toggling any downstream explanation setting leaves predictor outputs and checkpoint hashes unchanged; exactly `dim A` finite activations per included object; for the grid cells, `Σ_{r,q} C_h[r,q] = ℓ_h − b_h` (E25) holds to a relative tolerance of 1e-5 in a Float64 recomputation, checked per object and head relative to `max(Σ_{r,q} |C_h[r,q]|, |ℓ_h − b_h|)`, with 0/0 counted as exact [PI DECISION 2026-10-22; A7-SCI-20261022-K06; HG-8 approved 2026-10-28]; `A`, `B` and `Y` identifier vectors agree element-wise (Section 14).
- **Cross-hardware check (D32) [PRESPEC].** For every checkpoint used downstream, the `validation_select` core-head average precision and per-row core-head logits recorded on Modal at the selected epoch are recomputed on the workstation; the absolute AP difference, the maximum absolute logit difference and the rank agreement must lie within the tolerances frozen at Freeze 1 in `configs/v4/cloud.yaml` (set from the synthetic L40S-versus-GTX-1080 comparison of S04; D53). A failure stops extraction and is resolved by an amendment after diagnosis, never by loosening a tolerance.
- **Extraction locks:** scripts that extract A for `validation_gate`, test, RSNA or MIMIC refuse to run unless `FROZEN_ENCODERS.json` exists and every checkpoint hash matches it; scripts that read outcomes of test, RSNA or MIMIC refuse to run unless `FROZEN.json` exists (§12.6). These markers replace the `FROZEN.flag` of version 3.0.0.

### 8.4 Localization baseline: required separate detector (Decision D10)

Train a Faster R-CNN with a ResNet-50 FPN backbone and one foreground class (`num_classes = 2`) on the same PadChest-GR training patients with the official core-finding boxes mapped into the letterboxed 512-pixel frame. Construct with `weights=None`, `weights_backbone=ResNet50_Weights.IMAGENET1K_V1` (the documented default backbone enum; record it), `trainable_backbone_layers=3`, and pass `min_size=512`, `max_size=512`, `box_score_thresh=0.05`, `box_nms_thresh=0.5`, `box_detections_per_img=100` as keyword arguments to the base class (these are not named builder parameters). Feed letterboxed RGB tensors in [0, 1] and let the detector transform normalize exactly once. Training [PRESPEC]: SGD, learning rate 0.005, momentum 0.9, weight decay 0.0005, effective batch 8 by accumulation, 30 epochs, constant learning rate, primary seed 17, resumable checkpoints, the same memory probe as the classifier. The detector keeps its ImageNet backbone initialization (no CheXpert pretraining) and is trained on Modal L40S in strict FP32 (stage S09) on CPE-CXR-1 data only; its detection score threshold is tuned only on `validation_select` and frozen; all inference on `validation_gate`, test and RSNA runs on the workstation. Positive studies with any unlocalized core finding are excluded from detector training and evaluation and counted; complete negative inventories contribute empty targets. All constructor defaults resolved at runtime are saved to `configs/detector.resolved.yaml`.

**Deterministic execution forms [PROPOSED, adopted September 26, 2026].** torchvision's RoIAlign CUDA backward has no deterministic implementation. It raises under `torch.use_deterministic_algorithms(True)`, and torchvision's pure-PyTorch fallback requires `torch.compile`, which the workstation GPU (compute capability 6.1) does not support.
- **RoIAlign:** the box pooler therefore uses torchvision's native RoIAlign forward with an exactly equivalent backward. It computes the same bilinear-interpolation gradient and accumulates it with a sorted, deterministic scatter. In the stress test it agreed with the native gradient to 2.3 × 10⁻⁶ relative and was bitwise repeatable across containers. The same form is used on the L40S.
- **Backbone:** the backbone's strided downsample convolutions use the execution form of §8.1.4.
- **Throughput:** together, the two forms trained the detector deterministically at 10.2 images/s at 512 px, microbatch 8, on the GTX 1080.
- **Reference implementation:** `scripts/stress/deterministic_ops.py`. `warn_only=True` is never used.

**Policy.** Classification and localization never share trained weights. The detector is a comparative localization system, not a source of reference **B** and not the feature extractor for **A**. Evaluate on PadChest-GR test and RSNA with each source's own reference definition, and on MIMIC only within the MS-CXR selected-positive stratum. Detecting a rectangle does not establish segmentation or etiology.

### 8.5 Exact grid attribution and Grad-CAM (Decision D29)

**Exact grid attribution (grid cells).** Because the head is linear in the pooled grid (E24), the core logit decomposes exactly over the 4 × 4 grid:

\[
C_h[r, q](x) = \sum_{c=0}^{31} W_{h,c,r,q}\,A_{c,r,q}(x),\qquad \sum_{r,q} C_h[r, q](x) = \ell_h(x) - b_h. \tag{E25}
\]

`C_core` is a signed 4 × 4 map of logit contributions on the canvas, computed in Float64 from the stored A and head weights; it is exact for the logit (no gradient, no baseline image, no smoothing), but it attributes the logit to pooling positions whose features have receptive fields wider than their block (§8.1.2). It is reported for `cnxt_grid` and `rn50_grid`.

**Grad-CAM (all four cells).** Grad-CAM of the core logit at the last backbone stage (ResNet-50 `layer4`; ConvNeXt-Tiny `features`), upsampled bilinearly to the canvas and normalized to its maximum, is computed for every cell on the workstation. For the GAP cells with a linear head it equals the class-activation map of the core logit up to the pretrained LayerNorm in `cnxt_gap`; for the grid cells it is computed through the bottleneck. A heatmap is not a reference mask.

**Comparison.** Both maps are compared with the radiologist boxes on internal test and RSNA (pointing, energy inside the box, centre and uniform nulls; §13.5.4); every threshold is fixed on development data before test unblinding. The DenseNet-121 encoder sensitivity and the `A_spatial` sensitivity of version 3.0.0 (pre-freeze revision R3) are **withdrawn**: the factorial's grid cells test the spatial question directly with an exact, prespecified bottleneck, and the four-cell design replaces the encoder sensitivity.

---

## 9. Transition-matrix mathematics and algorithms

### 9.1 Dimensions, fitted coordinates and typed transforms

Let `n` be the number of aligned analysis objects, `k` the raw formal dimension of the cell (512 for the grid cells, 768 for `cnxt_gap`, 2048 for `rn50_gap`; §8.3), `l` the number of registered numeric semantic targets (block A Booleans, block B Booleans and counts, blocks C and D geometry) and `M ∈ {0,1}^{n×l}` the reference-observation indicator (`M_ij = 1` iff the state is `OBSERVED`). Metadata, states, evidence tiers and reserved columns never enter the numeric projection; columns are selected by registry identity, never by dtype.

\[
A \in \mathbb{R}^{n\times k},\quad B \in \mathbb{R}^{n\times l},\quad M \in \{0,1\}^{n\times l},\quad T \in \mathbb{R}^{k\times l}. \tag{E1}
\]

**Latent preprocessing (fitted on the fitting rows only; frozen).** Remove zero-variance columns (`K` = retained indices, `k_K = |K|`); standardize with training means `μ_A` and positive training standard deviations `D_A = diag(s_A)`; compute a PCA basis `V_r ∈ ℝ^{k_K×r}` with `r` the smallest rank retaining 99 % of training variance subject to `r ≤ 128` and `r ≤ n_fit − 1` [PRESPEC; caps 32 and 64 as sensitivities]; if the cap binds, report the achieved variance.

\[
Z = (A_K - \mathbf{1}\mu_A^\top) D_A^{-1} V_r \in \mathbb{R}^{n\times r}. \tag{E2}
\]

**Typed target transforms (fitted on observed training rows; frozen) [PRESPEC].**

| Transform | Registry dtypes | `g_j(x)` | Inverse | Standardize |
|---|---|---|---|---|
| `identity` (primary for Booleans and bounded fractions) | bool, fraction in [0,1] | `x` | `x` (then clip to the declared domain only in the symbolic decoder) | Booleans: `μ = 0`, `s = 1`; fractions: observed-training mean and SD |
| `identity_count` (primary for counts) | count | `x` | `x`, zero floor in the decoder | observed-training mean and SD |
| `log1p` (count sensitivity) | count | `log(1+x)` | `exp(z) − 1`, floor 0 | yes |
| `logit_clipped` (fraction sensitivity) | fraction in (0,1) | `logit(clip(x, 0.001, 0.999))` | `sigmoid(z)` | yes |

\[
y_{ij} = \frac{g_j(B_{ij}) - \mu_{B,j}}{s_{B,j}},\qquad i \in O_j = \{i : M_{ij} = 1\}. \tag{E3}
\]

A target with fewer than 10 observed fitting rows is excluded from fitting with a reason [INHERITED, P5]; a constant target is retained as descriptive and never standardized by an artificial denominator. No missing B value is imputed. A non-finite A value indicates an extraction failure and excludes the row; no median imputation of A.

### 9.2 Historical pseudoinverse and the preferred mask-aware ridge

**Historical baseline [INHERITED, P1–P2].** `T_hist = A_c^+ B_c` on complete aligned rows with the same retained columns, centering and intercept convention as ridge, using the SVD pseudoinverse with cutoff `max(n, p)·ε_machine·σ_max`; never invert normal equations or use a determinant rank test.

**Masked ridge with an unpenalized intercept [PROPOSED correction of P4/P5].** For each target `j`, with observed rows `O_j`, `z̄_j = mean(Z[O_j])`, `ȳ_j = mean(y[O_j, j])`, `Z_{c,j} = Z[O_j] − 1 z̄_jᵀ`, `y_{c,j} = y[O_j, j] − ȳ_j`:

\[
(w_j, c_j) = \arg\min_{w, c}\ \frac{1}{|O_j|}\sum_{i\in O_j}(z_i w + c - y_{ij})^2 + \lambda_j\|w\|_2^2. \tag{E4}
\]

With the thin SVD `Z_{c,j} = U_j Σ_j V_jᵀ`,

\[
w_j = V_j\,\operatorname{diag}\!\left(\frac{\sigma_a}{\sigma_a^2 + |O_j|\lambda_j}\right) U_j^\top y_{c,j},\qquad c_j = \bar y_j - \bar z_j w_j. \tag{E5}
\]

The factor `|O_j|` follows from the mean-loss objective; omitting it changes the meaning of λ. Singular values below `max(|O_j|, r)·ε_machine·σ_1` are treated as zero; for `λ_j = 0` this is the pseudoinverse. Stack `W = [w_1 … w_l]`, `c = [c_1 … c_l]`:

\[
\widehat Y = Z W + \mathbf{1}c^\top,\qquad T_K = D_A^{-1} V_r W \in \mathbb{R}^{k_K\times l},\qquad \widehat B_{ij} = g_j^{-1}\big(s_{B,j}\widehat Y_{ij} + \mu_{B,j}\big). \tag{E6}
\]

The raw-coordinate operator has zeros in dropped columns and composed intercept `c − μ_Aᵀ T_K`. Use either the centered form with `c` or the uncentered form with the composed intercept, **never both corrections** (the P4 double-centering trap). With a nonlinear `g_j⁻¹` the map is affine in transformed coordinates, not linear in physical units. Persist `W`, `c`, the preprocessing objects, the transform parameters, the retained indices, `T_K` and the composed intercept as artifacts (`T_padchest_gr_ridge.parquet`, `.preproc.npz`, human-readable JSON).

**Salience diagnostic [INHERITED, P4, descriptive only].** `η_j = ‖T_{K,:j}‖₂` of the standardized-coefficient column is reported; it never decides eligibility.

### 9.3 Leakage-controlled fitting per cell and seed: full-train and cross-fitted transitions [PRESPEC; Decisions D27, D37]

Every cell (§8.1.1) and fine-tuning seed gets its own transitions; nothing below is pooled across cells. Two transitions are fitted, each with the nested procedure of 3.0.0:

- **Full-train transition `T`** on the full-train encoder's latents of all train rows. It is the transition of the frozen bundle: it reconstructs validation, test, RSNA and MIMIC rows, which that encoder never saw, and it defines the primary estimand ρ and every held-out reconstruction result.
- **Cross-fitted transitions `T_k`**, `k = 1,…,5`, one per outer fold of the train split. `T_k` is fitted on the latents of the cross-fitted encoder `E_k` (trained without fold k; §8.1.5) on **`E_k`'s own training rows** — the train split minus fold k — exactly as `T` is fitted on the full-train encoder's training rows, which mirrors deployment. `T_k` is then applied to `E_k`'s latents of fold k. With `k(i)` the fold of train study `i` and `a^{(k)}` the latents of `E_k`,

\[
\widehat B^{\,cf}_{i} = \operatorname{dec}\big(T_{k(i)};\, a^{(k(i))}(x_i)\big),\qquad
\widehat B^{\,ens}(x) = \frac{1}{5}\sum_{k=1}^{5}\operatorname{dec}\big(T_k;\, a^{(k)}(x)\big)\quad (x \notin \texttt{train}), \tag{E26}
\]

where `dec(T; a)` applies the frozen preprocessing, (E6) and the inverse target transform to raw continuous scores. `B̂^cf` gives **every train study exactly one out-of-fold reconstruction from an encoder that never saw it**; it is the **rule substrate** of Section 11 (D37). The B-space ensemble `B̂^ens` on validation and test rows is the **cross-fit sensitivity** (D27; §13.5.2); averages are taken over continuous scores before any symbolic decoding and never over latents. The fold-`k` core decision `d^{cf}_i` is `E_k`'s decision at `E_k`'s own threshold (§8.1.6).

```text
fit_transitions(cell, seed, folds, A_full, {A_k}, B, M, registry):
    verify identical A/B/Y identifier vectors, patient grouping, fold manifest, source hashes, masks
    # full-train transition (3.0.0 nested procedure, conditional on the frozen full-train encoder)
    for each outer fold f of train:                                    # encoder-conditional diagnostic ledger
        inner 4-fold patient-grouped selection of lambda_j on outer-train(f)  # grid below
        refit preprocessing and W on outer-train(f); predict outer-held-out(f) -> encoder-conditional OOF ledger
    repeat the inner selection on all train rows; fit the single frozen T on all train rows (A_full)
    # cross-fitted transitions (D37)
    for k in 1..5:
        rows_k = train minus fold k                                   # E_k's own training rows
        inner 4-fold patient-grouped selection of lambda_j on rows_k using A_k
        fit preprocessing, transforms and W_k on rows_k using A_k -> T_k
        predict fold k from A_k -> Bhat_cf[fold k]; record d_cf = E_k decision at E_k's threshold
    assert every train study has exactly one Bhat_cf row and no T_k saw its own fold
    predict validation_select, validation_gate, test, external_rsna, external_mimic with T on A_full; no fitting
    predict validation and test rows with every (T_k, A_k); average in B-space -> Bhat_ens (sensitivity)
    save raw scores; apply only frozen, declared decoders and calibrators (Section 9.5)

lambda grid: {0, 1e-6, 1e-4, 1e-2, 1e-1, 1, 10}                         # [PRESPEC]
inner score: MAE in original units (continuous), Brier of raw scores (Boolean); ties -> larger lambda
```

Fold-local discipline is unchanged from 3.0.0: the variance filter, scaler, PCA and every target transform are fitted on inner-train rows only during selection and on the fitting rows only for the final operator. A single global λ chosen by pooled masked MAE is a named sensitivity. The 3.0.0 out-of-fold ledger of the full-train transition is out of fold **conditional on the already frozen encoder**, which saw every training image; in the training-split experiments its improvement was strongly optimistic (Section 0, revision of September 29, 2026). It is retained as the **encoder-conditional diagnostic ledger** and never decides eligibility, cut-points or rules. Those use `B̂^cf`, whose encoders never saw the reconstructed rows (D37, amending revision R1). The pooled validation split, internal test and the external cohorts provide the full-pipeline held-out evidence for the frozen full-train bundle.

### 9.4 Required comparators and the frozen linearity criterion

Fit on identical inputs, rows and masks: (a) the observed-training-mean baseline (`Ŷ = ȳ_j`); (b) the historical pseudoinverse; (c) ridge (primary); (d) a nonlinear mapper `r → 128 → 64 → l` with GELU activations, dropout 0.1, masked mean-squared loss on standardized continuous targets and Brier loss on Boolean targets, each target's contribution normalized by its observed count; learning rate in {1e-4, 1e-3}, weight decay in {1e-5, 1e-3}, early stopping on the inner folds, five seeds per outer fold. The nonlinear branch never reads test or external losses during selection.

**Frozen decision criterion [INHERITED from P5, with the core subset defined here].** The nonlinear mapper is declared *better* only if it achieves ≥ 2 % relative reduction in pooled masked MAE in ≥ 4 of 5 outer folds **and** no target of the core subset `{box_union_fraction, box_centroid_x, box_centroid_y, the three band fractions, core_left, core_right, opacity_core}` degrades with a paired CI excluding zero. The outcome is reported either way; **the executed audit pipeline remains affine** (P5 retained its affine pipeline although its criterion was met), and adopting a nonlinear transition requires a new frozen protocol version.

**Scope and frozen full-train mapper [PI DECISION 2026-10-23, Q17 and Q18; A7-SCI-20261023-F2SEEDS; HG-8 approved 2026-10-28].** The nonlinear comparator, its criterion and F2 run only for `cnxt_grid`, `cnxt_gap`, `rn50_grid` and `rn50_gap` at encoder fine-tuning seed 17; seeds 23, 42, 101 and 202 and the v3 reference cell have none. Per mapper initialization seed (0–4, distinct from the encoder seeds), one network is refitted on all train rows of the S12 full-train transition `T` under the same settings, with refit epochs taken from that seed's inner best epochs at the selected grid point and no new inner cross-validation (five extra fits per unit); the frozen mapper and its settings are bound by `FROZEN.json` before test opens. The train outer-fold per-feature comparisons are descriptive only, never F2 members; H4 is unchanged. [Implementation reading, Stream 3, to confirm in review: the selected grid point minimizes the mean over the five outer folds of each fold's inner selection score, is selectable only when that score is finite in every inner fold of every outer fold, and ties go to the earlier point; each seed's refit epochs are the configured statistic of its best inner epochs at that point over all outer-by-inner fits; no selectable point, or a seed without a best inner epoch there, makes the mapper and every F2 comparison of the unit `NE`.]

### 9.5 Decoders and calibration of reconstructed targets

- **Boolean targets:** raw ridge scores are the reconstruction; a scalar logistic calibrator `sigmoid(a_j·score + b_j)` with `a_j ≥ 0`, fitted per cell and seed on the cross-fitted out-of-fold scores of the train anchors with an observed reference (Decision D37; 3.0.0 used `validation_select`), is stored separately from `T` and used for probabilities and for the symbolic states of Section 11.3. It is applied unchanged to the full-train bundle's scores on validation, test and external rows; the resulting transfer is a named risk (§17) and is checked at certification. Out-of-range score frequency is reported. If the fitted slope `a_j` is 0, the feature yields no reconstructed-Boolean states and carries a named, typed reason; it enters families as NE (p = 1 in m) [PI DECISION 2026-10-22; A7-SCI-20261022-K38; HG-8 approved 2026-10-28].
- **Bounded geometry:** raw error is primary; the symbolic decoder projects onto the declared interval but first blocks values more than 5 % of the interval width outside the domain (state `NUMERIC_DOMAIN_BLOCKED`). Every projection is logged; an unprojected symbolic sensitivity is reported: decision frames and route accounting are recomputed from the unprojected values and reported as a named descriptive sensitivity, outside BH [PI DECISION 2026-10-22; A7-SCI-20261022-K40; HG-8 approved 2026-10-28].
- **Counts:** zero floor; scores below −0.1 are blocked. Reconstructed expected counts are not rounded before WEDD.
- Clipping never conceals transition failure; ETM action metrics always use unprojected continuous coordinates.

### 9.6 Per-feature evaluation

For every target `j` and evaluation split `Q` on observed rows: MAE, RMSE, median absolute error, signed bias, training-SD-normalized MAE and RMSE, Pearson and Spearman correlation, Lin's concordance where defined, Bland–Altman bias and limits for the primary geometry targets (descriptive method-comparison plots); Booleans: AUROC, average precision, Brier, calibration intercept and slope (evaluation-only statistics), 10-equal-mass-bin ECE with realized bin counts; ordinal counts: level MAE and Spearman. Mixed-unit means across targets are descriptive only [INHERITED, P6]. Every metric carries a patient-cluster bootstrap CI (Section 13.1) and a failed-feature manifest lists every `NE`.

---

## 10. ETM branch and transformation policy (required; Decisions D17 rev., D29)

### 10.1 Scope and admissible actions [PRESPEC]

ETM is required in version 4.0.0 (Decision D17 rev.) with the minimal preregistered 3.0.0 scope, and must be a real generator-regularized experiment with actual image actions and analytic semantic actions, not a perturbation plot. It is run as stage S15 for the full-train seed-17 bundle of **each cell**: perturbation passes on the workstation GPU, the solver on the CPU. It uses a continuous geometric subspace; it never imposes a Lie action on Boolean assertions, WEDD bins or missingness. SEMTRA remains independent [INHERITED, P3; P4 Table A1]; ETM outputs never alter any rulebook (no ETM-substrate rulebook in this study). The grid cells are not translation-equivariant below the 128-pixel block size (§8.1.2); a residual translation defect there is an expected finding, not a defect of the method.

| Transformation | Policy | Semantic action and limitation |
|---|---|---|
| Translation | Primary: ±1 and ±2 pixels on the 512-pixel ETM canvas; reject trials where content or reference polygons would be clipped | Centroid moves by the known normalized translation; area invariant |
| In-plane rotation | Secondary: ±0.5° and ±1° about the canvas center with padding and no clipping | Transform reference polygons analytically (not re-boxed rectangles); centroids rotate; area invariant |
| Isotropic scale, intensity | Excluded from ETM in this study; intensity ±2 %/±5 % remains a robustness sensitivity of Section 13.3 | — |
| Horizontal flip | **Prohibited** as augmentation or invariant nuisance | Laterality is meaningful; a reflection is not connected to the identity of the rigid-motion group; used only in the flip-consistency diagnostic of Section 10.5 |
| Cropping, elastic deformation, synthesis | Excluded | No semantics-preserving action |

**Renderer.** Apply the per-image intensity transform, resize the native image so its long side is exactly 480 pixels, center it on a zero-padded 512 × 512 canvas (≥ 16 pixels margin), record the native-to-canvas affine map, transform about (256, 256) with inverse-grid bilinear sampling (`align_corners=False`, zero padding), then apply channel normalization without refitting percentiles. Identity ETM features and reference geometry are defined on this canvas and never substituted for the primary unpadded artifacts. Both γ = 0 and regularized ETM use the identical renderer. The reference is a box-derived polygon support, not a lesion mask; interpolation and boundary effects are measured, not assumed absent.

### 10.2 Homogeneous representation and generators

For rows with complete nonempty localization define the geometric vector on the canvas

\[
b_h(x) = (c_x, c_y, a, 1)^\top \in \mathbb{R}^4, \tag{E7}
\]

with normalized centroid, area fraction and a constant coordinate that makes translation linear. Analytic semantic generators: translations `J^B_x = E_{1,4}`, `J^B_y = E_{2,4}`; rotation about `(c_{0x}, c_{0y})`

\[
J^B_\theta = \begin{pmatrix} 0 & -1 & 0 & c_{0y}\\ 1 & 0 & 0 & -c_{0x}\\ 0 & 0 & 0 & 0\\ 0 & 0 & 0 & 0\end{pmatrix}. \tag{E8}
\]

Centering or scaling B or A changes generators by homogeneous conjugation `J_new = H J_old H⁻¹`; dimensionality reduction of A is not invertible, so the induced formal generator is estimated directly in the frozen reduced coordinates. With `a_h(x) = [z(x), 1]ᵀ ∈ ℝ^{r+1}`, obtain actual transformed images `g_i(±ε)x`, run the frozen preprocessing and encoder, and estimate by central differences

\[
\dot a_{h,i}(x) \approx \frac{a_h(g_i(+\varepsilon)x) - a_h(g_i(-\varepsilon)x)}{2\varepsilon} \approx J^A_i\, a_h(x). \tag{E9}
\]

Fit `J^A_i` on training rows by ridge with the homogeneous last row fixed to zero; select its penalty inside development folds; report the residual `η_i = ‖ΔA_i − A_h (J^A_i)ᵀ‖_F / ‖ΔA_i‖_F` [INHERITED, P3 Supplement Eq. 4]. Steps are declared in physical units (`1/512` canvas units per pixel for translation; radians for rotation), repeated at half and double step, with residual stability reported; a family with `η_i > 0.5` [PRESPEC] is dropped. P3's own step sizes (0.1 rad in the main text, 1e-4 in the released code) are not inherited.

### 10.3 Objective, vectorization and solver

With `U ∈ ℝ^{4×(r+1)}`, the exact constant row imposed and `q_G` admitted generators,

\[
\mathcal L(U) = \frac{1}{n}\|B_h^\top - U A_h^\top\|_F^2 + \lambda_{ridge}\|U_{nonbias}\|_F^2 + \frac{\gamma_{etm}}{q_G}\sum_{i=1}^{q_G}\|U J^A_i - J^B_i U\|_F^2. \tag{E10}
\]

Column-major vectorization gives `vec(U A_hᵀ) = (A_h ⊗ I_4) vec(U)` and `K_i = (J^A_i)ᵀ ⊗ I_4 − I_{r+1} ⊗ J^B_i` [INHERITED, P3 Eqs. 18–20]. The stacked least-squares system uses the fidelity block `(A_h ⊗ I_4)/√n`, symmetry blocks `√(γ_etm/q_G)·K_i` and the correctly weighted ridge block, so that the squared penalty equals (E10); P3's `λ·K_i` stacking, which squares the weight, is not reproduced. Free coefficients are solved after eliminating the fixed row, by a SciPy `LinearOperator` with tested forward and adjoint products and LSQR, never by a materialized Kronecker matrix; vectorization order is checked by an exact small numerical test. Iterative stopping tolerance is reported separately from any singular-value truncation.

### 10.4 Selection, metrics and stop conditions [PRESPEC]

`γ_etm ∈ {0, 0.001, 0.01, 0.1, 1, 10}` with a small independently selected ridge penalty. Freeze a validation Pareto choice on `validation_select` reference geometry, read only after `FROZEN_RULES.json` exists (§12.6), per cell: among settings whose development geometric reconstruction RMSE degrades by at most 5 % relative to γ = 0, minimize the finite-action defect. Report generator residuals, unnormalized commutator norms `‖U J^A_i − J^B_i U‖_F`, scale-normalized norms `‖·‖_F / (‖U‖_F‖J^A_i‖_F + ‖J^B_i‖_F‖U‖_F)` [INHERITED, P3 Eq. 28], and the held-out finite-action defect on actually transformed images

\[
D_g = \frac{\sum_x \|\widehat b_h(gx) - \rho_B(g)\widehat b_h(x)\|_2^2}{\sum_x \|\rho_B(g) b_h(x)\|_2^2 + \varepsilon_0}. \tag{E11}
\]

Also report ordinary reconstruction and the mean baseline; a collapsed operator can reduce a commutator without semantics, so ETM must beat the mean baseline before a trade-off is called useful. Verify the analytic action on reference polygons first; if a family's reference test fails, block it. With two or more generators, report Lie-bracket compatibility of the estimated `J^A` as a diagnostic. If no setting meets the Pareto rule, report that ETM did not meet its criterion for that cell (H7 refuted).

### 10.5 Laterality flip-consistency diagnostic (discrete; not part of the ETM objective)

For the frozen ridge transition and the ETM operator of each cell (seed 17), horizontally flip test images, reconstruct `b̂(flip x)` and compare with `P_LR b̂(x)`, where `P_LR` swaps `core_left/right`, `mask_box_side_left/right`, `mask_opacity_lung_fraction_left/right`, the six mask zone fractions across sides, and maps `box_centroid_x ↦ 1 − box_centroid_x`. Report the **flip defect** `‖b̂(flip x) − P_LR b̂(x)‖ / ‖b̂(x)‖` per image and the laterality-category agreement after flipping. A faithful transition must have a small flip defect **and must not be flip-invariant**; both statistics are reported.

---
## 11. WEDD, rough sets and the production rulebook: discovery, ordering, certification and routes

Version 4.0.0 guarantees a **production rulebook** for every in-scope audited consequent (Decision D36): an ordered list of legible IF–THEN rules over named semantic predicates of the reconstruction B̂, ending in an explicit default rule, so that every case receives a rule-based decision. Honesty is carried by **certification tiers** earned on held-out validation patients, never by withholding rules. The 3.0.0 machinery — typed eligibility gates, WEDD, the bootstrap stability gate, variable-precision rough sets, constrained reducts, reason codes and near-miss (soft) matching — is kept as components of this pipeline (Sections 11.2–11.5, 11.9). What changes is the rule substrate (cross-fitted out-of-fold rows; D37), the output form (an ordered decision list with a default rule; D36), the certification (tiers on the pooled validation split instead of a one-time admission gate; D36), the scope (D38) and the legibility contract (D39). A technically valid empty rulebook is no longer an acceptable final deliverable for an in-scope head; `BLOCKED_DATA_ACCESS` and `NE` still apply when the inputs do not exist (§14.4).

### 11.1 Production rulebooks in scope, consequents and anchors (Decisions D13 rev., D36, D38)

**Definition.** A production rulebook for head `h` of a cell is an ordered list

\[
\mathcal R_h = (r_1, \dots, r_m, r_0),\qquad r___PIXTRA_DRIVE_ROOT_70B011EEFBEA__\ \text{IF}\ \textstyle\bigwedge_{j \in R_i}\pi_{ij}(x)\ \text{THEN}\ d_h = y_i,\qquad r_0:\ \text{IF no earlier rule fires THEN}\ d_h = y_0,
\]

with `0 ≤ m ≤ 12`, `1 ≤ |R_i| ≤ 3`, each `π_ij` a positive-form predicate on one reconstructed symbol (§11.3.2) and `y_i ∈ {0, 1}`. A case is decided by the **first** rule whose antecedents all hold (first-match semantics); `r_0` is the default rule. Every case with a valid A therefore receives exactly one rule-based decision, and its route is the certification tier of that rule (§11.9).

| Rulebook | Cell, seed | Consequent | Antecedent substrate | Role |
|---|---|---|---|---|
| **Primary core** | `cnxt_grid`, 17 | `d_model` (core head) | Reconstructed B̂: discovery on the cross-fitted out-of-fold rows `B̂^cf`; certification, test and external inference with the full-train bundle (§9.3) | **Primary output 2** (§1.4) |
| Comparator core | `cnxt_gap`, `rn50_grid`, `rn50_gap`; 17 | that cell's `d_model` | as above, per cell | Required secondary output |
| v3 reference core | `rn50_gap_v3ref`, 17 | that cell's `d_model` | as above; certified on the pooled validation split, evaluated on internal test only | Secondary, descriptive (D40) |
| Auxiliary | `cnxt_grid`, 17; one per frozen auxiliary head `h` (D14) | `d_h` (§8.1.6) | as above | Secondary, descriptive |
| Label companion | `cnxt_grid`, 17 | `Y_pcgr_core` | as above; rows with masked `Y` excluded | Label-semantics audit; separate configuration, tiers and estimand |
| Measured-B oracle | `cnxt_grid`, 17 | `d_model` and `Y_pcgr_core` (two lists) | Measured **B** of the same anchors with its own cut-points fitted on measured values | Upper-context ablation isolating the transition-induced loss (P6 analogue); reads reference values by design and is never an inference product |
| Stability rebuilds | every factorial cell; seeds 23, 42, 101, 202 | core `d_model` | as the core rulebook of that cell | Stability only (§11.7): never certified, never evaluated on test outcomes, never substituted |

**Predicate set [PROPOSED; version 4.0.0; the mask-tier exclusion PI-confirmed October 14, 2026, Decision D42].** Every production rulebook draws its predicates from the reconstructed registry features whose `rule_role` admits them as antecedents in blocks A and B and in block C except the centroids (the 3.0.0 "internal-rich" candidate set without the mask tier) that pass the gates of Section 11.2, subject to the feature budget and the exclusions below. Block D (`E3M` mask tier) stays outside every primary predicate set, as Decision D7 and §4.3 require; its inclusion is the named sensitivity "with `E3M` features" (§13.3). The 3.0.0 primary set — the eight block-C "shared geometry" candidates, whose references also exist in RSNA — is retained as a **named sensitivity** of the primary core rulebook (same learner, ladder and tiers), reported with the RSNA transport analysis because its antecedents can be semantically verified there.

**Antecedent exclusions (Decision D38) [PRESPEC].** An antecedent never includes a feature that defines or restates its consequent:
- core-head rulebooks (every cell, the label companion and the oracle): `opacity_core`, `alveolar_pattern`, `consolidation` and `infiltrates`; `support_devices_any` is never an antecedent for an opacity consequent (registry `rule_role`);
- each auxiliary-head rulebook: the registry assertion or assertions bound to that head's stratification category, any location token of that finding, and, for a device or tube category, `support_devices_any`;
- in addition, the 3.0.0 no-tautology audit (§11.2) excludes any feature copied from, logically identical to, or deterministically encoding the consequent, and the dependency audit is stored per rulebook.

No threshold, rule or result migrates between rulebooks or cells. No rulebook is selected after inspecting test performance. For WEDD, discovery, the list learner and certification, select one **anchor study per patient** deterministically by the smallest `SHA256("anchor-v3|" + patient_id + "|" + sample_id)`, on the train split and on the pooled validation split by the same label-independent rule; store `rule_anchor_manifest.parquet` before any label or prediction is read. Counts of "matched cases" in this section are anchor patients. The predictors and the transitions may still use all studies.

### 11.2 Eligibility before and after discretization [PRESPEC; Decision D37]

Pre-discretization gates decide which reconstructed targets may become predicates; the post-discretization stability gate decides whether the resulting symbols may enter discovery. All gates use the train split only. The **data-support gates** (definition and provenance, reference availability, binary support, variability) read no reconstruction and are identical in every cell. The **reconstruction gate** uses the cross-fitted out-of-fold reconstruction `B̂^cf` (§9.3), whose encoders never saw the reconstructed rows; this amends revision R1 of September 29, 2026, which used `validation_select` (Decision D37). It is evaluated per cell and seed.

| Gate | Prespecified engineering condition |
|---|---|
| Definition and provenance | Valid registry definition, source binding, domain and units; no unsupported prerequisite or unresolved coordinate transform |
| Reference availability | ≥ 50 observed training patients; for block-C geometry, observed reference on ≥ 80 % of the training anchor rows on which the feature is applicable (`NOT_APPLICABLE` rows excluded from the denominator; non-random missingness reported separately) [PI DECISION 2026-10-22; A7-SCI-20261022-K17; HG-8 approved 2026-10-28] |
| Binary support | ≥ 20 explicit positives and ≥ 20 explicit negatives among training patients (negatives per the tiered policy of Decision D8; inventory absence alone does not supply negatives) |
| Variability | ≥ 3 distinct observed values for data-driven discretization; training SD > 0 |
| Reconstruction | On observed-target train anchor patients, comparing `B̂^cf` with the out-of-fold mean baseline (for fold k, the observed mean of `E_k`'s training rows): point estimate of the patient-weighted relative MAE improvement ≥ 5 % **and** 95 % lower bound > 0 by the paired patient-cluster bootstrap of `configs/bootstrap.yaml` (2,000 replicates, seed 20260906, percentile interval, same patient draw for both; an `NE` interval fails the gate); Booleans additionally improve raw-score Brier over the out-of-fold training prevalence. The encoder-conditional diagnostic ledger of the full-train transition (§9.3) is reported beside it and never decides eligibility or ranking |
| Discovery support | ≥ 20 observed target anchor patients in the out-of-fold rows (the minimum denominator of the reconstruction gate); any reference outside its domain or opposite states attached to one source assertion is an adapter failure to be corrected and rerun, with no subjective escape clause |
| Post-discretization stability | ≥ 60 % bootstrap recurrence of each retained cut (Section 11.4); symbolic state disagreement under the per-object test of Section 11.4 on train rows ≤ 10 % |
| Consequent support | A consequent class with < 20 discovery anchor patients receives no candidate search (reason `CLASS_INELIGIBLE`); the rulebook is still produced and that class can appear only as the default consequent |
| No tautology | Decision D38 exclusions (§11.1) plus any feature copied from, logically identical to, or deterministically encoding the consequent; the dependency audit is stored |

**Feature budget.** All eligible candidates up to `q = 8` per rulebook, chosen by a fixed ranking: the out-of-fold point estimate of the relative MAE improvement from the reconstruction gate (ties by registry order), computed once per cell and seed before discovery; never `box_union_fraction` together with all three band fractions (the lower-ranked of the conflicting features is skipped). `q ∈ {4, 12}` are sensitivities; an unavailable `q` is `NOT_APPLICABLE`.

**Two state systems.** Reference **B** carries the states of Section 6.1. Reconstructed **B̂** carries `ESTIMATED`, `INPUT_QC_BLOCKED`, `TARGET_INELIGIBLE`, `NUMERIC_DOMAIN_BLOCKED`, `UNSTABLE_ESTIMATE`. A reconstructed value is never relabelled with a reader tier. At inference, guards inspect only the image, permitted metadata, the frozen models and their outputs; they never read a reference B value, annotation availability, report, `Y` or detector reference box. Reference-verifiable coverage is an evaluation-only diagnostic added after inference. `UNSTABLE_ESTIMATE` is recorded per object (§11.4) and reported by route; it does not change a predicate's availability, so that discovery rows and inference rows follow identical matching semantics [PROPOSED, version 4.0.0].

### 11.3 Discretization into symbolic states

**Order of precedence [INHERITED, P6].** (1) native symbolic states; (2) registry-defined cuts; (3) semantic-supervised thresholds for reconstructed Booleans; (4) WEDD, with comparators run in parallel. Every cut-point of (3) and (4) is fitted on the out-of-fold discovery anchors of the rulebook and then snapped (§11.3.2) before any rule is discovered.

1. **Native states:** measured Booleans → {absent, present}; MIMIC report states → {absent, uncertain, present}; `unmentioned` blocks matching on that attribute (state `?`).
2. **Registry cuts:** `box_band_count` and `core_zone_count` native levels; `mask_zone_count` → {0, 1, 2–3, ≥ 4}; `mask_zone_frac_*` fallback {0, (0, 0.10), ≥ 0.10}.
3. **Reconstructed Booleans:** state `present` if the calibrated probability ≥ `θ_j + δ_j`, `absent` if ≤ `θ_j − δ_j`, `uncertain` otherwise, where `θ_j` maximizes Youden's J on the out-of-fold train anchors against the reference presence and `δ_j` is chosen so that the band contains the central 20 % of their calibrated scores [PRESPEC]; the calibrator is that of Section 9.5. Supervision is by the reference semantic, never by the decision attribute. (Version 3.0.0 used `validation_select`; Decision D37 moves this fit to the out-of-fold rows, so that no `validation_select` reference value is read before the rule freeze.)
4. **WEDD** for reconstructed continuous targets and, in the oracle rulebook, for measured continuous targets (Section 11.3.1), supervised by the rulebook's own consequent, so cut-points are fitted per rulebook.

Symbolic state matrix `S ∈ 𝒱^{n×q}` with `S_ij = q_j(B̂_ij)` (or of `B_ij` for the oracle) and the extra state `?` for masked or blocked cells.

#### 11.3.1 Exact WEDD profile `wedd_gaussian_mm_v1` [INHERITED from P4, with the P5 stability gate; Decision D15]

Work on the cross-fitted out-of-fold reconstructions `B̂^cf` of the train anchors after the fixed decoder (§9.3); never discretize measured B and deploy those bins on differently distributed B̂ (the oracle learns its own thresholds). For one attribute and a current node containing `n` eligible anchor objects, candidates `Θ_j` are the midpoints between adjacent unique values; a cut `t` induces `L_t = {x : z_j(x) ≤ t}`, `R_t = {x : z_j(x) > t}`; require `max(10, ceil(0.02·N_anchor_train))` patients in both children; constant or missing-only attributes produce no cut.

\[
H(G) = -\sum_{y\in\{0,1\}} p_G(y)\log_2 p_G(y),\qquad H_j(t) = \frac{|L_t|}{n}H(L_t) + \frac{|R_t|}{n}H(R_t),\qquad 0\log 0 = 0. \tag{E12}
\]

Base 2 equals P4's base `N_c` for a binary decision. Reject candidates with information gain `H(node) − H_j(t) < 10⁻³` bits [PRESPEC]. With the Gaussian kernel `K(u) = exp(−u²/2)/√(2π)` and the robust bandwidth

\[
\widehat p_j(t) = \frac{1}{n h_j}\sum_{i=1}^{n} K\!\left(\frac{t - z_{ij}}{h_j}\right),\qquad h_j = 0.9\,\min\!\left(s_j, \frac{IQR_j}{1.349}\right) n^{-1/5}, \tag{E13}
\]

falling back to `0.9·s_j·n^{−1/5}` when the IQR is zero (logged) and refusing to split when the SD is zero. Compute `H_j` and `p̂_j` on the same valid candidate set, min–max normalize each over that set (a zero range maps to zero), and minimize

\[
J_j(t) = 0.65\,\widetilde H_j(t) + 0.35\,\widetilde p_j(t). \tag{E14}
\]

Ties are broken by the larger child minimum support, then the smaller `t`. Grow best-first with at most three bins and depth two per feature [PRESPEC; depth three in sensitivity]; equal node priorities are broken lexicographically by node path. Evaluate Gaussian sums in chunks; a histogram approximation is allowed only as a separately named implementation with an equivalence test. Store each node's candidates, `H`, density, normalization extrema, bandwidth, supports, gain, selected cut, node path and fit hash in `wedd_candidates.parquet` and `thresholds.json`. Bins are `(−∞, t₁], (t₁, t₂], …, (t_last, +∞)` with exact right-closed boundaries; unit tests check equality at every cut and at adjacent floating-point values.

**Comparators** under identical support and bin limits: entropy-only recursive splitting (called "entropy-only", not MDLP, unless an actual MDL stopping rule is implemented and tested); a three-quantile discretizer fitted on the same anchors with duplicate cuts removed; `wedd_uniform_mm_v1` (P5's uniform counting kernel, otherwise identical). WEDD is not assumed superior [P4 p. 17]. Each comparator feeds the same snapping, ladder, list learner and certification.

#### 11.3.2 Snapping and display: the printed rule is the tested rule (Decision D39) [PRESPEC]

After the stability gate (§11.4) and **before** discovery, the list learner and certification, every retained cut-point is snapped:
- **Continuous quantities:** convert the cut to the feature's registered `display_unit` (for example a fraction of the image to percent), round to **2 significant figures** (round half to even on the decimal representation), and convert back exactly; the stored threshold is the decimal string, so the printed and the applied value are identical.
- **Counts and ordinals:** snap to the nearest registered level boundary, so that a midpoint cut of 1.5 becomes the predicate "≥ 2" and native ordinal levels keep their `display_levels` names.
- **Reconstructed Booleans:** the probability thresholds `θ_j ± δ_j` are snapped to 2 significant figures; the predicate prints the named level (`present`, `uncertain`, `absent`) and the level definition is printed in the rulebook's predicate glossary.
- **Collisions:** if two snapped cuts of one feature coincide, the duplicate is dropped; if a snapped bin falls below the minimum child support of §11.3.1 on the discovery anchors, it is merged with its neighbour by dropping the cut nearer the bin's median; every snap, drop and merge is logged in `thresholds.json` with the raw and snapped values.

**Positive-form predicates.** A predicate states that a symbol equals a named level (`pleural effusion = present`; "absent" is a state, not a negation) or that a quantity lies in a bin: `≤ t` for the lowest bin, `> t` for the highest, and `in (t₁, t₂]` for a middle bin, with integer counts printed as `≥` or `≤` an integer. The closed side follows the right-closed bin convention and is always printed. Negations, `≠` and negated compounds are not formed. Predicate names, units and level names come from the registry fields `display_name`, `display_unit` and `display_levels` of every antecedent-eligible feature; a feature without them cannot become an antecedent.

### 11.4 Bootstrap and per-object state stability [INHERITED, P5]

Refit thresholds on 500 patient-anchor bootstrap resamples of the out-of-fold discovery anchors with the identical configuration; a cut recurs if a cut within the same feature and node path lies within `0.1 × training IQR` (fallback `0.1 × training SD`) of the original; absence of the node or cut counts as non-recurrence; retain a cut only if its recurrence is ≥ 0.60 [PRESPEC]. Recurrence is judged on raw cuts, before snapping. Report recurrence and numerical spread; recurrence is not clinical reliability.

Per-object stability: for an object of the full-train bundle, apply the five encoder-conditional outer-fold mappers of the full-train transition (§9.3) to its A vector, decode with the final quantizer, and require at least four of five valid predictions to agree with the final mapper's symbol; otherwise the feature is flagged `UNSTABLE_ESTIMATE` for that object. The flag rate on train rows enters the stability gate of §11.2; at inference the flag is reported per route (§11.2, Two state systems). These are model-variation diagnostics, not confidence intervals. Intensity perturbations (±2 %, ±5 %) form a separate stability analysis; geometric transformations are not expected to leave spatial symbols invariant.

### 11.5 Rough-set decision table, variable-precision discovery and the candidate ladder (Decisions D11 rev., D36)

The decision system of a rulebook is `𝒟 = (U, C, d, V, f)` with `U` the out-of-fold train anchor universe, `C` the `q` eligible symbol columns, `d` the rulebook's consequent on those anchors (for model rulebooks the out-of-fold decision `d^cf` of §9.3; for the label companion `Y_pcgr_core`), and

\[
\operatorname{IND}(P) = \{(x, x') : s_j(x) = s_j(x')\ \forall j \in P\},\qquad
\underline{P}(Y_y) = \bigcup_{[x]_P \subseteq Y_y}[x]_P,\qquad
\overline{P}(Y_y) = \bigcup_{[x]_P \cap Y_y \neq \varnothing}[x]_P,\qquad
BN_P(Y_y) = \overline{P}(Y_y)\setminus\underline{P}(Y_y). \tag{E15}
\]

Equivalence classes are formed by hashing a fixed ordered signature; missing or unavailable states cannot act as literals; for a fixed attribute subset the indiscernibility is computed on its complete-symbol sub-universe and the excluded anchors are counted separately (pair-dependent "available features" would destroy transitivity).

**Candidate generation.** For every attribute subset `P ⊆ C` with `|P| ≤ 3` (Decision D39; 3.0.0 allowed 4) and every granule `[x]_P` on its complete-symbol sub-universe, form the candidate rule whose antecedent is the granule's signature and whose consequent is the granule's majority class (ties → negative). Then reduce each candidate by deterministic backward deletion of antecedents, rechecking support, confidence, evidence availability and the ladder level after each deletion and keeping a deletion only if the level is not worsened; break ties by larger resulting support, then registry order; deduplicate identical rules and remove strictly redundant supersets with the same consequent; a candidate is removed as strictly redundant when a subset with the same consequent reaches an equal or better ladder level [PI DECISION 2026-10-22; A7-SCI-20261022-K04; HG-8 approved 2026-10-28]. This is a greedy constrained reduct, not a claim to the globally minimal reduct [INHERITED, P4].

**Candidate ladder [PRESPEC; `configs/v4/rules.yaml`].** With `k` successes in `n` matched cases, the Wilson 95 % lower bound used throughout Sections 11.5–11.11 is

\[
\mathrm{LB}(k, n) = \frac{\hat p + \frac{z^2}{2n} - z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}},\qquad \hat p = \frac{k}{n},\quad z = 1.959964. \tag{E27}
\]

For a rule `r` with antecedent `ante(r)`, consequent `y_r` and a row set `U'`,

\[
s(r, U') = |\{x \in U' : x \models \mathrm{ante}(r)\}|,\quad
k(r, U') = |\{x \in U' : x \models \mathrm{ante}(r),\ d(x) = y_r\}|,\quad
\mathrm{level}(r, U') = \min\{\ell : k/s \ge c_\ell,\ s \ge s_\ell\}, \tag{E28}
\]

with `(c_1, s_1) = (0.90, 30)` (L1, the 3.0.0 discovery gate of D11), `(c_2, s_2) = (0.80, 30)` (L2) and `(c_3, s_3) = (0.70, 20)` (L3); `level = ∅` if no level holds. Level L1 is variable-precision admission at `β = 0.10` [INHERITED, P5]; L2 and L3 extend the same admission to `β = 0.20` and `β = 0.30`. The ladder is searched **separately for each consequent class** (positive and negative); a candidate enters the pool only if `level(r, U) ≠ ∅` on all discovery anchors `U`, and that level is the rule's fixed, recorded **ladder level**. Every rule records its level and a `strict_on_discovery` flag (`k = s`, pure lower approximation); only strict rules may be described as certain on discovery granules. The pool is limited to 50 candidates per class by level, then Wilson lower bound (E27), support, fewer conditions and the lexical order of the canonical rule key. Report the positive-region preservation diagnostic separately from support and confidence. Discovery reads no validation, test or external observation.

### 11.6 The ordered list learner, the default rule and the class-coverage guarantee (Decision D36) [PRESPEC]

The rulebook is built by **deterministic sequential covering** on the discovery anchors `U`. A candidate's ladder level is fixed on all discovery anchors (§11.5); the candidate stays **still supported** while it matches at least its level's minimum support `s_ℓ` among the rows still uncovered, and its Wilson lower bound (E27) and support are recomputed on those rows at each step.

```text
learn_rulebook(pool, U, d, cap = 12):                       # pool from Section 11.5, both classes
    rules = []; uncovered = U
    while len(rules) < cap:
        ok = [r for r in pool if r not in rules and s(r, uncovered) >= s_min(level(r, U))]   # still supported
        if not ok: break
        best = min(ok, key = (level(r, U),                     # fixed ladder level: L1 before L2 before L3
                              -LB(k(r, uncovered), s(r, uncovered)),   # (E27) on uncovered rows
                              -s(r, uncovered),                  # support
                              len(ante(r)),                      # fewer conditions
                              canonical_key(r)))                 # lexical order of predicate names
        rules.append(best); uncovered = uncovered minus {x : x |= ante(best)}
    if no r in rules has y_r = 1 and pool has a positive candidate:              # class-coverage guarantee
        if len(rules) < cap: prefix = rules            # below the cap: append
        else:                prefix = rules[:-1]       # at the cap: replace the last rule added
        rest = U minus rows matched by prefix
        pos = [r for r in pool if y_r = 1 and s(r, rest) >= s_min(level(r, U))] or [r for r in pool if y_r = 1 and s(r, rest) > 0]
        if pos: rules = prefix + [min(pos, key = same order evaluated on rest)]; mark class_coverage_insertion
        else:   record class_coverage_unattainable
        uncovered = U minus rows matched by rules
    y0 = majority of d over uncovered; ties -> 0             # default rule
    return rules + [default(y0)]
```

**Implemented readings [PRESPEC; `configs/v4/rules.yaml`, `src/cxr_audit/semtra/production_rules.py`].** (i) *Still supported*: a candidate qualifies at a step only if its matches among the still-uncovered discovery rows meet the minimum support of its ladder level (`s_ℓ` of E28); its level itself is not recomputed. (ii) *Class-coverage guarantee*: if any positive-consequent candidate exists and the list would otherwise contain no positive rule, the best positive candidate (same order, evaluated on the rows not matched by the rules it follows) is **appended when the list is below the cap, or replaces the last rule added when the list is at the cap**; a positive candidate that matches none of those rows cannot be placed, and `class_coverage_unattainable` is recorded. (iii) *Decision-list counting*: discovery, cross-validated and certification statistics count each case only under the first rule that fires (§11.8).

`canonical_key(r)` joins the rule's conditions, each written `feature|operator|snapped value`, sorted lexically, with ` AND `, followed by `=> y_r`. The cap (12 rules plus the default) and the length limit (3 conditions) are hard limits (D39). If the pool is empty, the rulebook is the **default rule alone**; it is still a production rulebook, and the adequacy criteria report the outcome (§3.3). The learner never reads a validation, test or external row. The same learner, with the same inputs and configuration, produces byte-identical rulebook files (§11.10).

### 11.7 Cross-validated certification, stability and the rule freeze (Decisions D36, D37)

**Cross-validated certification.** For each outer fold `j` of the discovery anchors, refit the whole symbolic chain — state thresholds, WEDD and its stability gate, snapping, discovery and the list learner — on the other four folds and apply the resulting rulebook to fold `j`. Report, pooled over the five held-out folds: fidelity and balanced fidelity to `d^cf` (E30), coverage by ladder level and default, and, for every rule of the final rulebook, its recurrence (number of fold rulebooks containing an identical rule: same snapped antecedent set and consequent) and its pooled held-out matched count, precision and Wilson interval over the folds where it recurs (`NE` if it recurs in none). Rule-set stability is the mean pairwise Jaccard similarity of the five fold rulebooks and of each fold rulebook with the final one, with exact identity and with the relaxed match of 3.0.0 (same consequent and overlapping antecedent intervals).

**Seed stability.** For every cell, the core rulebook is rebuilt from the full substrate of seeds 23, 42, 101 and 202 (their cross-fitted encoders, transitions, cut-points and learner) and compared with the seed-17 rulebook by exact and relaxed Jaccard, rule count and ladder composition. **Refit bootstrap:** for the primary core rulebook, a 200-replicate downstream refit bootstrap on the discovery anchors (transforms, cross-fitted transitions, thresholds, snapping and the learner refitted with the encoders frozen); a prespecified reduction to 100 replicates is allowed only before test unblinding and is recorded.

**Rule freeze.** At the end of stage S14, `FROZEN_RULES.json` is written atomically to `artifacts/<run_id>/`. It records, for every in-scope rulebook: the encoder checkpoint hashes; the full-train and cross-fitted transitions, decoders and calibrators; the state thresholds and snapped cut-points; the candidate pool; the ordered rulebook without tiers; the cross-validated certification and stability results; the tier criteria copied from `configs/v4/rules.yaml` with that file's hash; and the code commit. `validation_gate` is not opened, and no `validation_select` reference value or label is used for rule certification, before this file exists (§12.6).

### 11.8 Certification tiers on the pooled validation split (Decisions D11 rev., D36, D37) [PRESPEC]

Certification uses the **pooled validation split** (`validation_select` ∪ `validation_gate`, 455 studies; anchors per §11.1) with the frozen full-train **seed-17** bundle of the rulebook's cell: its reconstruction B̂, the frozen decoders, state thresholds and snapped cut-points, and its decisions `d_model` (or `d_h`; `Y_pcgr_core` for the label companion; measured B for the oracle). Each rule `r_i`, including the default `r_0`, is evaluated on the anchors it **decides** under first-match semantics: `m_i` anchors for which `r_i` is the first rule whose antecedents all hold, `k_i` of them with consequent equal to `y_i`. Then

\[
\mathrm{tier}(r_i) =
\begin{cases}
\text{CERTIFIED} & m_i \ge 30\ \text{and}\ \mathrm{LB}(k_i, m_i) \ge 0.75,\\
\text{PROVISIONAL} & \text{not CERTIFIED},\ m_i \ge 10\ \text{and}\ k_i/m_i \ge 0.75,\\
\text{UNCERTIFIED} & \text{otherwise}.
\end{cases} \tag{E29}
\]

The CERTIFIED values are those of the 3.0.0 gate (D11; 28 of 30 gives a lower bound of 0.79, 26 of 30 gives 0.70). Certification **never** changes, reorders, re-snaps or drops a rule and never tunes a tier criterion; a rule that earns no tier stays in the rulebook as UNCERTIFIED. The default rule is UNCERTIFIED unless it meets a criterion above, and it counts toward the adequacy criterion "a CERTIFIED rule for each consequent class" only if it earns CERTIFIED itself. Tiers are reported with `m_i`, `k_i`, the point precision and the Wilson interval; as sensitivities they are recomputed with the cross-fitted ensemble `B̂^ens` (§9.3) and with `validation_gate` alone, never replacing the primary tiers.

**CERTIFIED-minority label for positive-consequent rules [PRESPEC; amendment of October 18, 2026; D55].** About 32 core-positive studies are expected among the 455 pooled-validation studies at the 7 % training core prevalence (§17), so a positive-consequent rule can seldom decide the 30 anchors that CERTIFIED requires. A rule `r_i` whose consequent `y_i` is the positive class (`list_learner.positive_class` in `configs/v4/rules.yaml`) and which is not CERTIFIED under E29 is additionally labelled **CERTIFIED-minority** when

\[
m_i \ge 15 \quad\text{and}\quad \mathrm{LB}(k_i, m_i) \ge 0.60, \tag{E34}
\]

with `m_i`, `k_i` and the Wilson 95 % lower bound counted exactly as for E29: first-match semantics on the pooled validation split with the frozen seed-17 bundle (13 of 15 gives a lower bound of 0.62 and qualifies; 12 of 15 gives 0.55 and does not; 17 of 20 gives 0.64). The label is not a fourth tier: the rule keeps its E29 tier (PROVISIONAL or UNCERTIFIED) for routes, per-tier coverage and fidelity, H5 and every primary adequacy criterion. Negative-consequent rules never carry it, and the default rule carries it only if its own consequent is positive and it meets E34 itself. It is reported with `m_i`, `k_i`, the point precision and the Wilson interval, always as weaker evidence than CERTIFIED, and it counts only toward the named sensitivity criterion 1-minority (§3.3). Like E29, the label never changes, reorders, re-snaps or drops a rule, and neither E34 value is tuned. Positive rules may still fail E34: a positive rule must decide at least 15 pooled-validation anchors, and how many anchors the model decides positive is known only at certification. The `B̂^ens` and `validation_gate`-only sensitivities recompute the label beside the tiers.

**Semantic support (diagnostic).** For each antecedent of each rule, the pooled-validation anchors it decides are checked against the reference: the number with an observed reference, reference availability, and reconstructed-versus-reference symbol agreement with its Wilson interval (the 3.0.0 independent semantic gate). These are reported beside the tier, flagged when agreement is below 0.70 or its lower bound below 0.50, and never change the tier or the rule.

**Rule record.** Every rule record MUST contain: `rule_id` (content-derived from cell, head, canonical key and consequent), `position`, `ladder_level`, `tier`, `certified_minority` (E34; false for negative-consequent rules), `strict_on_discovery`, `class_coverage_insertion`, `consequent_endpoint`, `antecedents` (registry feature, `display_name`, operator, snapped threshold or level, `display_unit`, raw cut, numeric bounds, threshold digest), `consequent`, `sentence`, `boolean_form`, discovery statistics (`s`, `k`, confidence, Wilson interval), cross-validated statistics (recurrence, matched, precision, Wilson interval), validation statistics (`m_i`, `k_i`, precision, Wilson interval, share of anchors decided), `semantic_support_by_feature`, `caveat` ("model decision, not diagnosis" or "dataset label, not diagnosis"), `provenance` (digests of A, B, T, T_k, `B̂^cf`, thresholds, the anchor manifest, the decision vectors, `FROZEN_RULES.json`, the configuration and the code commit) and, in the restricted canonical file only, `example_trace` (§11.10). The final per-head files are written at S16; `FROZEN.json` (Freeze 3) follows once S12–S16 have passed.

### 11.9 Inference routes, near-miss matching and reason codes

```text
infer(image, permitted_metadata, frozen_bundle):
    if the image or its QC prevents a valid A:            return QC_ABSTAIN(reason)       # outside the rulebook denominators
    compute the base probability and d_model independently; neither gates or overrides a rule
    reconstruct semantics; apply the frozen decoder, domain guards and calibrators
    discretize with the frozen snapped cut-points; never read reference B or Y
    for rule in rulebook (ordered, default last):
        if rule is the default or every antecedent is available and holds:
            route = "default" if rule is the default else tier(rule)   # certified | provisional | uncertified
            return DECISION(y_rule, rule_id, route, reason codes, near-miss list if route == "default")
```

Over the `N` inputs with a valid A, the routes partition the cases: `certified + provisional + uncertified + default = 1`; `QC_ABSTAIN` cases (no valid A, hence no model decision) are counted in the flow and denominator reconciliation tables. A base-model disagreement with the fired rule is reported as unfaithfulness and never changes the rule's decision; neither the base decision nor any reference may act as a tie-breaker. First-match semantics leave no route-level conflict; the **conflict-encounter rate** `CE` counts cases for which any later non-default rule with a different consequent would also fire [INHERITED, P6, operational definition] and is reported as a diagnostic. A default-route case counts as "no certified rule evidence" (D36), whatever the default rule's own tier, which is reported separately.

**Near-miss matching** [adapted from P5/P6; 3.0.0 soft matching]: for default-route cases, with the full antecedent count `L_r`,

\[
\operatorname{sim}(x, r) = \frac{1}{L_r}\sum_{j\in R_r}\mathbf 1\{s_j(x)\ \text{available and}\ s_j(x) = v_{rj}\}. \tag{E16}
\]

Unavailable antecedents stay in the denominator. Require `L_r ≥ 2` with exactly one unsatisfied or unavailable condition, similarity `(L_r − 1)/L_r` [PI DECISION 2026-10-22; A7-CFG-20261018; A7-CFG-20261022-K08; HG-8 approved 2026-10-28]; rank by similarity, then discovery support, then rule identifier; list up to five near-miss rules with their mismatches. A near miss **never changes the decision or the route**; no clinical criticality weights are invented.

**Reason codes** (`registry/reason_codes.yaml`, unchanged), each tagged by scope, are kept for accounting. In version 4.0.0 every case carries the codes that explain why no earlier rule fired: a default-route case carries `MATCH_SOFT_ONLY` when near misses exist and `MATCH_NONE` otherwise, plus any `MATCH_MISSING_REQUIRED_SYMBOL`, `FEATURE_DOMAIN_BLOCKED` or `FEATURE_TARGET_INELIGIBLE` that blocked an earlier rule; `MATCH_CONFLICTING_CONSEQUENTS` marks a conflict encounter (CE) without changing the route; `FEATURE_UNSTABLE` records the per-object flag of §11.4; `CLASS_INELIGIBLE` records a consequent class without candidate search (§11.2). `RULEBOOK_EMPTY` cannot arise for an in-scope head, because the default rule always exists; it remains for blocked or out-of-scope contexts.

| Code | Scope | Meaning |
|---|---|---|
| `INPUT_DECODE_FAILURE` | input | Pixel data unreadable or non-finite |
| `INPUT_INVALID_VIEW` | input | View contract not met (lateral, unknown when required) |
| `INPUT_QC_BLOCKED` | input | Critical QC severity |
| `RULEBOOK_EMPTY` | rulebook | No rulebook (blocked or out-of-scope contexts only in version 4.0.0) |
| `CLASS_INELIGIBLE` | rulebook | Consequent class failed the support gate; no candidate search |
| `FEATURE_TARGET_INELIGIBLE` | feature | Required antecedent failed the eligibility gates |
| `FEATURE_DOMAIN_BLOCKED` | feature | Reconstructed value outside the numeric guard |
| `FEATURE_UNSTABLE` | feature | Per-object stability flag (reported; does not change the route) |
| `MATCH_MISSING_REQUIRED_SYMBOL` | match | A rule needed an unavailable symbol |
| `MATCH_CONFLICTING_CONSEQUENTS` | match | A later rule with a different consequent also fired (CE diagnostic) |
| `MATCH_SOFT_ONLY` | match | Default route with near-miss rules |
| `MATCH_NONE` | match | Default route without near-miss rules |
| `EXCLUDED_UPSTREAM` | flow | Removed by split or QC manifest before inference |

A boundary-region interpretation is reported only when the corresponding reference granule is known, never as a generic label for default-route cases.

### 11.10 Legibility and publication files (Decision D39) [PRESPEC]

**Limits.** At most 12 rules plus the default rule and at most 3 conditions per rule; positive-form predicates with registry display names (§11.3.2); snapped thresholds.

**Published per rule.** (i) An English sentence generated from the display fields by one fixed template, for example "IF the reconstructed box-union extent is above 3.5 % of the image AND bilateral core opacity is present, THEN the model's opacity decision is positive"; (ii) the formal Boolean form, for example `box_union_fraction > 0.035 ∧ core_bilateral = present ⇒ d_model = 1`; (iii) the tier and the ladder level; (iv) support, confidence and Wilson interval on the discovery, cross-validated and validation rows; (v) coverage (share of cases decided by the rule) and fidelity, on validation at S16 and on test after S17; (vi) its example trace, held only in the restricted canonical file (below).

**Example traces (PI decision of September 30, 2026, confirmed for version 4.0.0 on October 14, 2026; Decision D41).** One ID-free example trace per rule — the predicate values of one pooled-validation anchor the rule decides, the fired rule, the route and the model decision, as text, never pixels or row keys — is stored in the **restricted** canonical `rulebook.json`; the anchor is the one with the smallest `SHA256("trace-v4|" + rule_id + "|" + pseudonymous_key)`, chosen independently of whether the decision is faithful or correct. Published rulebook cards, tables and figures show aggregate per-rule statistics only, plus **at most six ID-free traces in total** across the manuscript and supplement, one per prespecified case role, each chosen within its role by the existing salted-hash, outcome-independent selection.

**Files per rulebook** under `rules/<cell>/seed<s>/<head>/`:
- `rulebook.json` — canonical and restricted (it holds the per-rule example traces);
- `rulebook.public.json` — the canonical file with the `example_trace` fields removed, generated deterministically;
- `rulebook.md` — the ordered rules as sentences and Boolean forms with tiers, statistics and the predicate glossary;
- `rulebook_table.tex` — the LaTeX table;
- `rulebook_card.pdf` and `rulebook_card.svg` — a one-page rulebook card for the paper: header (cell, head, seed, consequent definition and caveat), the ordered rule table (position, IF, THEN, tier, level, validation matched/precision/Wilson interval and, after S17, test coverage and fidelity), the default rule, the adequacy-criteria box, the baseline line (§11.11) and the predicate glossary (display names, registry names, units, level definitions with snapped thresholds).

The rule files are frozen at S16 without test numbers; the published card and table are regenerated at S20 from the frozen rulebook and the frozen S17 metrics.

**Determinism.** The same inputs produce byte-identical rulebook files: UTF-8, LF line endings, sorted JSON keys, two-space indentation, thresholds as their snapped decimal strings, statistics with fixed formatting (four decimals), no timestamps, host names or absolute paths inside rulebook files (they live in the manifest); figures are rendered with pinned fonts and fixed metadata.

### 11.11 Baselines on the same predicates (Decision D36) [PRESPEC]

On the same snapped symbolic predicates, discovery anchors and consequent, fit three baselines: (a) a CART classification tree (Gini impurity, at most 12 leaves, minimum leaf size 20, deterministic tie-breaking by feature order, no pruning on validation data), each leaf read as a rule over its path; (b) 1R, the single attribute whose one-rule-per-state classifier has the highest discovery accuracy (ties by registry order); (c) the majority class. Their leaves or rules receive tiers by E29 on the pooled validation split, so that certified coverage, fidelity and balanced fidelity on test are reported for the production rulebook and the baselines on identical rows. Baselines never replace a rulebook.

### 11.12 Worked example (synthetic numbers for exposition; no study data)

A toy primary rulebook has 1,000 discovery anchors, 120 with an out-of-fold positive decision, and three candidates over one continuous feature (`box_union_fraction`, displayed in percent of the image) and two reconstructed Booleans (`core_bilateral`, `pleural_effusion`):

| Candidate | Antecedent ⇒ consequent | `s`, `k` on all anchors | Level |
|---|---|---|---|
| c1 | box-union extent ≤ 0.50 % ⇒ negative | 700, 686 (0.980; LB 0.967) | L1 |
| c2 | box-union extent > 3.5 % ∧ bilateral core opacity = present ⇒ positive | 45, 41 (0.911; LB 0.793) | L1 |
| c3 | box-union extent > 3.5 % ∧ pleural effusion = present ⇒ positive | 38, 32 (0.842) | L2 |

**Learning.** Step 1: c1 and c2 are both L1 and still supported; c1 has the larger Wilson lower bound → `r_1 = c1`; 300 anchors stay uncovered. Step 2: c2 (L1) is disjoint from c1 and still matches 45 ≥ 30 uncovered anchors, ahead of c3 (L2) → `r_2 = c2`; 255 stay. Step 3: c3 (L2) still matches 30 ≥ 30 uncovered anchors, 24 of them positive → `r_3 = c3`; 225 stay, with 41 positive decisions, so the default is negative. The list contains positive rules, so the class-coverage guarantee is not triggered.

**Certification** on 440 pooled-validation anchors with the seed-17 bundle:

| Rule | Decides `m` | Agrees `k` | Precision (Wilson 95 % interval) | Tier |
|---|---:|---:|---|---|
| `r_1` IF extent ≤ 0.50 % THEN negative | 300 | 294 | 0.980 (0.957–0.991) | CERTIFIED |
| `r_2` IF extent > 3.5 % AND bilateral = present THEN positive | 14 | 12 | 0.857 (0.601–0.960) | PROVISIONAL |
| `r_3` IF extent > 3.5 % AND effusion = present THEN positive | 9 | 6 | 0.667 (0.354–0.879) | UNCERTIFIED |
| `r_0` default: negative | 117 | 90 | 0.769 (0.685–0.836) | PROVISIONAL |

**Inference.** A test case with reconstructed extent 4.2 %, bilateral core opacity absent and pleural effusion present skips `r_1` and `r_2` and is decided by `r_3`: decision positive, route `uncertified`. **Adequacy.** The negative class has a CERTIFIED rule and the positive class does not, so criterion 1 is reported as not met; the rulebook, its tiers and its routes are published unchanged.

### 11.13 Radiographic pattern templates (descriptive; no numeric alignment score)

`registry/pattern_templates.yaml` lists research templates written from Fleischner terminology by the research team (no clinician authorship): `PT_focal_opacity_single_band` (`opacity_core = present ∧ box_band_count = 1`), `PT_bilateral_opacity` (`opacity_core = present ∧ mask_box_bilateral = 1`), `PT_opacity_with_same_side_effusion` (requires effusion side; PadChest location labels only), `PT_no_opacity` (`opacity_core = absent ∧ box_union_fraction` in the lowest bin), `PT_cavitary_opacity` (`cavitation = present ∧ opacity_core = present`); unsupported: lobar consolidation, air bronchogram, central-versus-peripheral. For each template report whether any rule of the primary core rulebook (any tier) has an antecedent set that implies it (exact structural inclusion; a template term on an excluded antecedent such as `opacity_core` is evaluated on the rule's consequent instead), the count of such rules, their tiers and their coverage; unsupported templates remain unmatched. The P5 six-component alignment score and the P6 penalized similarity are not adopted in this study (Section 2.2).

---

## 12. Data splits, leakage prevention, and external testing

### 12.1 Unit of analysis

The **frontal image** is the analysis object: PadChest-GR releases one frontal image per study; RSNA has one image per examination; MIMIC contributes one selected image per study. All uncertainty intervals cluster by patient (PadChest-GR and MIMIC patient identifiers; RSNA patients through the official mapping). Rule discovery, the list learner and certification use one anchor study per patient (Section 11.1); every cell and seed has its own rows of A and B̂, never pooled.

### 12.2 Split plan and allowed uses [PRESPEC; Decisions D27, D30, D37]

| Partition | Source | Permitted estimation | Forbidden use |
|---|---|---|---|
| `train` | Official PadChest-GR training patients (≈ 70 % of studies) | Fine-tuning of the full-train and cross-fitted encoders (cloud processing under CPE-CXR-1, §12.5); the detector; fold-local transition transforms and hyperparameter search; full-train and cross-fitted transitions; the out-of-fold rule substrate `B̂^cf`; the reconstruction gate, feature ranking, Boolean calibrators and state thresholds; WEDD and snapping; discovery, the candidate ladder, the list learner and cross-validated certification (D37); development bootstraps | Any test- or external-driven choice |
| `validation_select` | Deterministic patient-level half of the official validation split | Learning-rate selection, early stopping, temperatures, `t_model` and `t_h` of every encoder, the detector score threshold, the cross-hardware check (cloud processing under CPE-CXR-1); after `FROZEN_RULES.json`, the ETM Pareto selection and rule certification as part of the pooled validation split | Any fit of the rule pipeline; use of its reference values or labels for rules before `FROZEN_RULES.json`; final reported performance |
| `validation_gate` | Remaining official validation patients | After `FROZEN_RULES.json` only: one-time rule certification as part of the pooled validation split (`validation_select` ∪ `validation_gate`, 455 studies; §11.8); locked-bundle readiness checks | Opening before `FROZEN_RULES.json`; tuning after tier outcomes; repeated searches; any cloud processing |
| `test` | Official PadChest-GR test patients (≈ 20 %) | Internal held-out evaluation only, after `FROZEN.json` | Preprocessing, calibration, selection, threshold search, rule induction or certification, model replacement; any cloud processing |
| `external_rsna` | Adult, patient-linked RSNA annotated images | Frozen transport evaluation after `FROZEN.json`; prespecified subgroup and error analysis | Fitting of `T`, calibration, cohort-level normalization, feature pruning, rule induction, crosswalk revision; any cloud processing |
| `external_mimic` | Locked 2,000-patient MIMIC frontal sample. *Deferred (§4.6): empty while `BLOCKED_DATA_ACCESS`; its outputs are `NE`. Returned 2026-10-20 (§4.6): the sample was frozen on 2026-10-21. If S18 cannot finish before S19, every output is `NE` with reason `BLOCKED_DATA_ACCESS` (D46). After S18, any endpoint whose reference, eligibility or estimation requirement is not met is still `NE` with its reason code (§3.5); acquisition or a completed S18 never makes every endpoint estimable* | Frozen transport evaluation of the 20 full-train bundles against observed report, scene-graph and mask-only references, on the workstation only | Same prohibitions; no MIMIC adaptation, pooled endpoint or whole-image opacity geometry reference; any cloud processing |
| `mimic_mscxr_selected_positive` | MS-CXR pairs joined to MIMIC images (inside or outside the sample). *Deferred (§4.6): empty; outputs `NE`. Returned 2026-10-20 (§4.6). If S18 cannot finish before S19, every output is `NE` with reason `BLOCKED_DATA_ACCESS` (D46). After S18, any endpoint whose reference, eligibility or estimation requirement is not met is still `NE` with its reason code (§3.5); acquisition or a completed S18 never makes every endpoint estimable* | Phrase-box localization diagnostics with a selected denominator, workstation only | Prevalence, general accuracy or geometry reconstruction claims; any cloud processing |

**Validation allocation.** Assign each official validation patient a stratum from development labels only: `positive` if any eligible study has `Y_pcgr_core = 1`, `negative` if every eligible study has observed `Y = 0`, otherwise `indeterminate`. Within each stratum sort by `SHA256("validation-v3|" + namespaced_patient_id)` ascending (ties by identifier); even ranks → `validation_select`, odd ranks → `validation_gate`; a singleton stratum goes to select. Freeze the manifest and counts before model search. Publish actual patient, study, image and class counts; never round nominal proportions into invented numbers. If a sub-partition cannot support a preregistered analysis, preserve the failure or issue a new protocol version. The cross-fitted outer folds of `train` (§8.1.5) use the 3.0.0 patient-grouped fold manifest, frozen and hashed at S01.

### 12.3 Leakage firewall and external protocol

- Every image, repeat, crop, augmentation, prior link and metadata row stays with its patient; no split by box, sentence, patch or slice. MIMIC DICOM, JPG, ImaGenome and MS-CXR references to one `dicom_id` are one image.
- `registry/estimator_partition_registry.csv` names every estimated object and its permitted fitting, selection and evaluation partitions: encoder weights per cell, seed and fold, CheXpert-pretrained weights, learning rates, calibrators, `t_model` and `t_h`, scaler, PCA, transforms, per-target λ, full-train and cross-fitted transitions, nonlinear hyperparameters, eligibility, the feature ranking, Boolean state thresholds, WEDD and snapped cut-points, granules, the candidate ladder, the list learner, certification tiers, ETM generators, guards, the mask QC threshold, the cross-hardware tolerances, the span and attribution configurations and the controls. Objects that are new in version 4.0.0 or whose partition roles changed appear as new rows with the suffix `_v4` (one row per encoder, cell, seed and fold); the 3.0.0 rows stay unchanged for provenance (only their forbidden lists gained `mimic_mscxr_selected_positive`, §2.5), and objects withdrawn in version 4.0.0 (the one-time rule gate and the `A_spatial` objects) receive a `_v4` row stating `withdrawn`. Where a `_v4` row exists, it supersedes the 3.0.0 row of the same object. `tests/test_leakage.py` rejects any intersection between fitting identifiers and test or external identifiers and any cross-fitted transition that saw its own fold. The shift-audit two-sample classifier (internal `validation_select` versus external latents `Z` of each cell's seed-17 bundle, MIMIC and RSNA) is an evaluation-only diagnostic carve-out: it alone may fit cohort membership on external latents, and it feeds no prediction, rule, threshold, model selection or frozen object, and the leakage test names it; it must never exempt encoder, mapper, detector, rule or threshold fitting, and the MIMIC and RSNA diagnostics stay separate, so external cohorts are never pooled [PI DECISION 2026-10-23, with integrator decision Q3; A7-CFG-20261023-K49; HG-8 approved 2026-10-28].
- Cache directories are keyed by split-manifest, fold-manifest, model, preprocessing and code hashes; a cache built with another fold's scaler is unusable.
- All reference **B** and `Y` live behind an evaluation-only loader that enforces the markers of §12.6; `tests/test_no_reference_at_inference.py` (a version 4.0.0 deliverable; §15.2 test 10) replaces **each** pooled-validation, internal-test, RSNA and MIMIC B/Y with sentinel values and asserts identical predictions, rule decisions and routes.
- Latent extraction for `validation_gate`, test, RSNA and MIMIC requires `FROZEN_ENCODERS.json`; reading their outcomes requires `FROZEN.json` (Sections 8.3, 12.6). Two source-specific semantic crosswalks (RSNA, MIMIC) are frozen before either external outcome is unblinded. While external B is deferred, the MIMIC crosswalk is completed from public documentation and frozen together with the RSNA crosswalk; a reactivated branch uses it unchanged (§4.6); MIMIC gold, silver, NLP and MS-CXR evidence are never merged into a consensus label.
- External reports are released **separately for RSNA and MIMIC**, per cell: (a) compatible observed semantic reconstruction (RSNA box and mask geometry and mask-assigned side; MIMIC report, scene-graph and mask-only features); (b) the frozen production rulebooks' routes, fidelity and balanced fidelity to the frozen predictor per certification tier on the full technically eligible cohort, and, for RSNA, the semantic support of the shared-geometry sensitivity's antecedents; (c) predictor and rule compatibility with the source's own endpoint; (d) reference availability, QC and shift; (e) MS-CXR phrase-box localization. They are never combined into one "pneumonia explanation accuracy". An external failure is a result, never an instruction to remove a feature and rerun. The planned MIMIC outputs mirror the RSNA external outputs exactly, with the same estimands, statistics, interval method and bootstrap count; MS-CXR localization is added, as a descriptive output; the inventory is checked like `EXPECTED_SCOPE`, with membership by the F3 rules of Section 13.3; no new statistical choices are introduced [PI DECISION 2026-10-22; A7-SCI-20261022-K47; HG-8 approved 2026-10-28].
- RSNA is restricted to age > 18 from NIH metadata with pediatric and missing-age exclusions reported; MIMIC adult restriction only with an authorized age join before hashing. `PA`/`AP` strata are mandatory where verified. Duplicate control: exact-file and decoded-pixel hashes within and across cohorts; the residual inability to prove cross-institution patient identity is reported.
- Shift audit: two-sample classifier AUROC (logistic regression on `Z` of the seed-17 bundle of each cell) between `validation_select` and each external cohort; per-target external bias of the frozen transition [INHERITED, P6].

### 12.4 Quality-control severity model [INHERITED from P6; PRESPEC]

| Check | Severity | Consequence |
|---|---|---|
| Unreadable or non-finite pixel data; identifier mismatch between annotation and image; annotation frame not matching decoded dimensions | critical (4) | Row excluded from all fitting and inference; counted in the flow diagram |
| CheXmask record missing or `dice_rca_mean < 0.70`; lung-area fraction < 0.05 or > 0.70 (pass on the inclusive interval [0.05, 0.70]); lung left/right area asymmetry `abs(AL − AR)/(AL + AR)` > 0.60 [PI DECISION 2026-10-22; A7-CFG-20261022-K07; HG-8 approved 2026-10-28] | high (3) | Tier `E3M` cells `QC_BLOCKED`; other features retained (feature-level exclusion) |
| `MONOCHROME1` inversion applied; letterbox padding > 25 % of the canvas; `AP` or `AP_HORIZONTAL` view | moderate (2) | Retained; stratifier and sensitivity |
| Pixel spacing absent; age or sex unavailable | informational (1) | Retained |

QC panels: 60 random images per split per cohort plus all high and critical cases, rendering the image, lung and heart mask overlays, reference boxes (PadChest-GR, RSNA) or ImaGenome objects and MS-CXR boxes (MIMIC), and registry values, into `artifacts/qc/panels/`; `artifacts/qc/manual_review.parquet` is initialized with `adjudication = pending_review`. Automated QC is computational triage, not radiologist adjudication. QC panels are built on the workstation only.

### 12.5 Processing locations and the cloud processing exception CPE-CXR-1 (Decision D30) [PRESPEC]

Version 4.0.0 processes a bounded, training-side subset of PadChest-GR in the cloud under the **cloud processing exception CPE-CXR-1**, recorded in `protocol/amendments.md` (October 14, 2026). It amends the rule "Never copy restricted data to cloud storage" of `docs/EXECUTION_ENVIRONMENT_SPEC.md` only within the limits below; operating details are in `docs/protocols/SOP-02_DATA_GOVERNANCE.md`.

| Data item | Workstation | Modal (`cxr-canvases`, `cxr-runs`; environment `cxr`) | Colab / Drive (no study use; late-18-October PI) |
|---|---|---|---|
| PadChest-GR `train` and `validation_select` canvases (letterboxed tensors), pseudonymous row keys, head labels and training boxes | yes | yes (CPE-CXR-1; `validation_select` content only after the signed tag and the OSF registration, in its own approved HG-9 manifest; see "Seals and first transfer" below) | no study use |
| PadChest-GR original image files, report text, patient and study identifiers, the key salt and the key-to-row map | yes | no | no |
| PadChest-GR `validation_gate` and `test`, in any form | yes | no | no |
| RSNA, in any form | yes | no | no |
| MIMIC family, in any form | yes (only after access, §4.6) | **never** | **never** |
| CheXpert-v1.0 images, 384² canvases and labels | yes | **never** (D49) | **never** |
| CheXpert-pretrained trunk weights and their fit records | yes (hashed) | yes (`cxr-canvases`; D49) | no study use |
| Checkpoints, fit records and stage records | yes (downloaded and hashed) | yes (`cxr-runs`) | no study use |
| Synthetic fixtures and code | yes | yes | no study use |

- **Keys.** Each uploaded row is keyed by an HMAC-SHA256 of its source identifier with a salt generated once at S03, which never leaves the workstation; no PadChest-GR identifier is uploaded.
- **MIMIC.** MIMIC images, reports and derivatives are processed only on the workstation, never in any cloud, under the PhysioNet Credentialed Health Data Use Agreement and PhysioNet's notice of September 24, 2025 on cloud use [G1].
- **CheXpert (D49).** The CheXpert Research Use Agreement (read October 14, 2026) allows a verbatim copy for personal, non-commercial research use, forbids distribution, publication, reproduction to others, link sharing, modification and derivative works, and does not mention cloud services or model weights. CheXpert images and canvases therefore stay on the workstation. The trunk weights are kept in the private, single-member Modal workspace only (late-18-October PI) for fine-tuning, on the PI's reading that they are not the Dataset (a governance decision, not a legal determination; written confirmation requested from Stanford AIMI for the record), and are never published.
- **Basis.** The recorded PadChest agreement reading supports only the PI-approved Modal processing exception. The former Colab/Drive extension is withdrawn; this is governance wording, not a new legal determination.
- **LLM services.** No restricted material is sent to any LLM service. Colab and Drive have no study use; the previous UI use rule is historical.
- **Ledgers and retention.** Record every Modal upload, download and deletion with hashes. Keep the latest verified resume checkpoint only (the previous atomic generation only until its replacement verifies), selected weights/fit record/metrics on completion; delete each wave after verified local and F: copies, and both volumes after Freeze 2. Record zero-volume listings in main/cxr. Keep the Colab ledger as history only. Bounded detached jobs; no cache volumes, deployed apps, schedules, keep-warm containers, Dicts or Queues.
- **Compute place.** All A extraction, ETM perturbation passes, attribution, rule discovery, certification and every evaluation run on the workstation (§8.3, §15.3).

**Seals and first transfer.** HG-9 is Modal-only and approves a concrete manifest, not a blanket destination. Before Freeze 1 no validation_select content is read or transferred; the initial package can contain accepted train inputs first, the exact pinned public ResNet-50 ImageNet V2 initializer for v3ref next, and both verified S05a seed-17 trunks last. Later validation_select transfer requires the tag/OSF marker and a matching approved manifest.

### 12.6 Sealing and unblinding preconditions (Decisions D21 rev., D37) [PRESPEC]

The evaluation-only loader and the stage runner enforce these preconditions from `configs/v4/gates.yaml`; each marker's hash enters every downstream manifest.

| Action | Precondition |
|---|---|
| Any use of `validation_select` (labels, canvases or outcomes) | Freeze 1: signed tag `protocol-v4.0.0` and the embargoed OSF registration; marker `PROTOCOL_TAG.json` |
| Latent extraction for `validation_gate`, test, RSNA or MIMIC | Freeze 2: `FROZEN_ENCODERS.json` |
| Opening `validation_gate`; use of `validation_select` reference values or labels for rule certification; reading `validation_select` reference geometry for the ETM Pareto selection | Rule freeze: `FROZEN_RULES.json` (end of S14) |
| Unblinding test or RSNA outcomes | Freeze 3: `FROZEN.json`; the RSNA and MIMIC crosswalks frozen |
| MIMIC evaluation | `FROZEN.json`, credentialing and the signed agreements by **6 November 2026** and S18 finished before S19 (§4.6, D46); otherwise `BLOCKED_DATA_ACCESS` and a follow-up paper |
| Any change to a value frozen by Freeze 1 | A dated row in `protocol/amendments.md`, a new tag `protocol-v4.0.x` and, after any unblinding, an explicit post hoc statement |

`validation_gate` is opened once. A failed precondition stops the stage; it is never bypassed by copying outputs between runs.

---

## 13. Metrics, statistical tests, confidence intervals, and ablations

### 13.1 Evaluation units and uncertainty [PRESPEC]

Primary averages are **patient-weighted** (mean of the within-patient mean of the case-level loss); study-level metrics are also published. For conditional targets the observed-reference patient population is stated. Uncertainty: 2,000 patient-cluster bootstrap replicates, seed 20260906, percentile 95 % intervals; identical resampled patient lists for paired differences; a 10,000-replicate sensitivity if primary interval endpoints are unstable. Report valid replicate counts; if fewer than 95 % are valid the interval is `NE` with support counts. For proportions with zero or all events supplement with Wilson intervals on the independent anchor sample. Uncertainty from patients, training seeds, pretraining seeds and rulebook refits is reported separately, never pooled. Every estimand is computed per cell; confirmatory and primary results use the seed-17 bundles, and contrasts between cells share each bootstrap patient draw.

### 13.2 Metric definitions

| Stage | Required metrics | Interpretation and denominator |
|---|---|---|
| Base prediction | Per cell and head: AUROC, average precision, sensitivity, specificity, balanced accuracy, F1, Brier, log loss, calibration intercept and slope, ECE | Against the source's reference label; prevalence and operating threshold reported; external calibration evaluated, not refitted |
| Localization | PadChest-GR and RSNA: detector AP at IoU 0.50 and 0.50:0.95, FROC sensitivity at 0.5, 1 and 2 false positives per image, center-point hit; exact grid attribution (grid cells) and Grad-CAM (all cells): pointing and energy inside the box against centre and uniform nulls (§13.5.4); MS-CXR: matched-box recall only with the selected denominator | One-to-one matching; complete localizable positives and valid negatives only where a complete inventory exists; no tissue Dice claim from rectangles |
| Continuous semantics | Section 9.6 set, per cell and seed | Original units; fractions also in percentage points; observed counts, missingness, range violations, projected and unprojected scores |
| Boolean and ordinal semantics | Brier, AUROC and AP when both classes exist, confusion matrix at the calibrated threshold; level MAE and Spearman for counts | Source uncertainty masked, never recoded |
| Geometry consistency | Sum of predicted band fractions versus predicted union fraction; range violations; centroid domain checks; mask-frame identities | Unconstrained predictions and decoded values both reported |
| Production rulebooks | Per route tier and overall: coverage, fidelity and balanced fidelity to the consequent, accuracy against `Y_pcgr_core`, faithful coverage; per rule: tier, ladder level, position, matched cases, precision with Wilson interval on discovery, cross-validated and validation rows, test coverage and fidelity; rule count, conditions per rule, tier and ladder composition, class coverage; CE; near-miss rate; reason-code counts; the three adequacy criteria (§3.3) and the CART, 1R and majority baselines on identical rows; cross-validated certification and stability (§11.7) | Consequent, route and tier in every row; the default route is "no certified rule evidence"; `N` = inputs with a valid A; a QC exclusion is counted in the flow, never as a rule decision |
| Decision span, attribution, controls | §13.5.3–13.5.5 | Per cell; seed 17 unless stated |
| External semantics | Per-feature errors, availability shift, view-specific errors, tier and contract status | Same algorithm does not erase reference differences; no pooling |
| ETM | Reconstruction, generator residuals, commutator defects, finite-action defect, transform rejection rate, flip defect | Actual transformed images; no zero-operator success; per cell, seed 17 |

For observed set `Q_j`:

\[
MAE_j = \frac{1}{|Q_j|}\sum_{i\in Q_j}|\widehat b_{ij} - b_{ij}|,\qquad RMSE_j = \sqrt{\frac{1}{|Q_j|}\sum_{i\in Q_j}(\widehat b_{ij} - b_{ij})^2},\qquad NRMSE_j = \frac{RMSE_j}{s_{j,train}}. \tag{E17}
\]

Patient-weighted counterparts are the primary versions. A target with zero training SD has no normalized error. Correlation is not agreement; bias and error are always shown. ECE uses ten equal-mass bins of predicted probability with realized bin counts published; calibration intercept and slope on an evaluation cohort are diagnostics recorded under `evaluation_only_statistics` and never applied to that cohort's predictions.

**Rulebook metrics (Decision D36).** Over the `N` inputs with a valid A, with `o(x)` the rulebook's decision, `τ(x) ∈ 𝒯 = {certified, provisional, uncertified, default}` the route (§11.9) and `d(x)` the consequent (`d_model`, `d_h` or the reference label):

\[
Cov_\tau = \frac{1}{N}\sum_x \mathbf 1\{\tau(x) = \tau\},\qquad \sum_{\tau\in\mathcal T} Cov_\tau = 1,\qquad CertifiedCoverage = Cov_{certified}, \tag{E18}
\]

\[
Fid_\tau = \frac{\sum_x \mathbf 1\{\tau(x)=\tau\}\mathbf 1\{o(x) = d(x)\}}{\sum_x \mathbf 1\{\tau(x)=\tau\}},\qquad Fid = \frac{1}{N}\sum_x \mathbf 1\{o(x) = d(x)\},\qquad Acc_\tau = \frac{\sum_{x: Y\ observed} \mathbf 1\{\tau(x)=\tau\}\mathbf 1\{o(x) = Y(x)\}}{\sum_{x: Y\ observed} \mathbf 1\{\tau(x)=\tau\}}, \tag{E19}
\]

\[
FaithfulCoverage_\tau = \frac{1}{N}\sum_x \mathbf 1\{\tau(x)=\tau,\ o(x) = d(x)\},\qquad CE = \frac{1}{N}\sum_x \mathbf 1\{\text{a later non-default rule with a different consequent also fires}\}, \tag{E20}
\]

\[
BF = \frac{1}{2}\left(\frac{\sum_x \mathbf 1\{o(x)=1,\ d(x)=1\}}{\sum_x \mathbf 1\{d(x)=1\}} + \frac{\sum_x \mathbf 1\{o(x)=0,\ d(x)=0\}}{\sum_x \mathbf 1\{d(x)=0\}}\right). \tag{E30}
\]

Balanced fidelity `BF` is computed overall (the adequacy criterion of §3.3 uses its patient-cluster bootstrap 95 % lower bound on internal test) and per route tier when both consequent classes occur in it (`NE` otherwise). Every rate is published with its numerator and denominator; covered metrics of an empty route are `NE`. A denominator reconciliation table lists attempted inputs, QC exclusions, inputs with a valid A, cases per route and reference-available outputs.

**Audit tax.** Compare rule and base reference accuracy on exactly the same cases (per route tier) and report coverage beside the difference; never subtract a tier's accuracy from whole-cohort base accuracy [P4 framing].

### 13.3 Tests, multiplicity and the ablation matrix

The co-primary hypotheses H1 and H2 are tested in fixed sequence by the paired bootstrap of Section 3.3; they belong to no Benjamini–Hochberg family (Decision D28). Exact McNemar may supplement paired error analysis for a prespecified pair of operating points on independent anchor patients. No independent-proportion tests on paired predictions; no image-level tests on repeated patients. Effect sizes and intervals precede p-values. [PI DECISION 2026-10-22; A7-CFG-20261018; A7-SCI-20261022-K12; HG-8 approved 2026-10-28: retain the prespecified bootstrap p-value formula, two-sided p = min{1, 2·min(#{θ* ≤ θ0}, #{θ* ≥ θ0}) / B_valid}, where B_valid is the valid replicate count (at least 95% of the prespecified count); a numeric zero is displayed as `p < 1/B_valid`, and BH uses 0. NE intervals have no inferential p, and descriptive outputs stay outside BH. An NE interval cannot reject under BH.] [PI DECISION 2026-10-22; A7-SCI-20261022-K13; HG-8 approved 2026-10-28: an `NE` member counts as p = 1 toward m and is never rejected.] The rulebook adequacy criteria are reported as met or not met, not tested. Benjamini–Hochberg control at 0.05 is applied within each prespecified family: (F1) per-feature reconstruction comparisons ridge versus mean, per cell; (F2) per-feature ridge versus nonlinear on the internal test set, with the exact F1 test row identities and eligibility, for the four factorial cells at seed 17: the full-train ridge transition against the frozen full-train mapper of Section 9.4, its five mapper seeds combined by mean error [PI DECISION 2026-10-23, Q17 and Q18; A7-SCI-20261023-F2SEEDS; HG-8 approved 2026-10-28]; the per-feature statistic is the §13.1 patient-cluster bootstrap and the two-sided bootstrap p-value of this section for the paired difference nonlinear minus ridge, behind the technical hold `PENDING_F2_DEFINITION` until the reviewed implementation exists; the train outer-fold numbers are descriptive; (F3) per-feature external transport, as two separate sub-families F3-RSNA and F3-MIMIC, each with its own Benjamini–Hochberg control (membership below); (F4) discretizer comparisons; (F5) rule-policy sensitivities; (F6) the key secondary tests on ρ at seed 17, five in all: the factorial contrasts other than H2 (the two backbone contrasts, the ResNet-50 bottleneck contrast and the interaction) and the superiority of `cnxt_grid` over the mean baseline (key secondary estimand 9; §3.3; amendment of October 18, 2026); (F7) cross-fit optimism, one test per cell; (F8) decision span, one random-subspace test per cell. Seed variance, pretraining-seed variance and the controls are descriptive. No merged ranking across families [INHERITED, P5].

**Membership and tests of families F3, F4 and F5 [PI DECISION 2026-10-22; A7-SCI-20261022-K22; A7-SCI-20261022-K23; A7-SCI-20261022-K24; HG-8 approved 2026-10-28].** (F3) Structure: two separate sub-families, F3-RSNA and F3-MIMIC, each with its own Benjamini–Hochberg control at q = 0.05, so that MIMIC cannot revise RSNA conclusions (Section 4.6). Members: an F3 member for a dataset must meet all three conditions: it is an internal F1/F2 ρ target; it is harmonizable to that dataset in the registry; and it has a supported (not `UNSUPPORTED`) evidence source for that dataset. Registry rows marked `UNSUPPORTED` are not members; metadata (`mask_ctr_proxy`) is never a member; block-D secondary features are members only if they are F1/F2 targets; where the registry and the SPEC disagree, both must support the member. Statistic: each member mirrors its internal F1/F2 test, with the same statistic, null value and direction, computed on the external rows and using the bootstrap p-value of this section; where a Boolean member has no internal analogue: AUROC, null 0.5 (a statistic only for an otherwise eligible member that lacks an analogous internal statistic; it creates no external-only member, and if no such member exists under the frozen inventory, zero applicable fallback members are reported; A7-REC-20261023-RECON). The MIMIC `E2C` agreement comparators are descriptive, outside Benjamini–Hochberg. Models: all four factorial cells, seed 17 only; MIMIC's 20 full-train bundles are reported descriptively (seed spread). Strata: PA vs AP, and ImaGenome gold vs silver, are descriptive splits, not separate members; the pooled external set is the member. H6 stays a named, prespecified single test with its own p, outside the Benjamini–Hochberg families; `opacity_core` label compatibility, per-tier rule fidelity, MS-CXR localization and the shared-geometry sensitivity are descriptive within F3 [A7-REC-20261023-RECON]; no hypothesis disappears. (F4) Members: the three comparators against the primary WEDD only: entropy-only, three-quantile and uniform WEDD; uniform WEDD sits in F4; the WEDD-settings grid and depth three are descriptive; weight 1.0 is reported once, as entropy-only. Test: for each comparator, the balanced-fidelity difference of its core rulebook against WEDD's: null 0, two-sided, with the bootstrap p-value of this section; cut stability, compactness, tiers and default-route rate are descriptive. Scope: core head, primary cell `cnxt_grid`, seed 17, evaluated on the internal test; every comparator rulebook is discovered and frozen in `FROZEN_RULES.json` together with the primary, before `validation_gate` opens. (F5) Members: only the "Rule policy" row, one factor at a time: q 4/12, 2 conditions, cap 6, L1-only ladder, strict-only granules and the shared-geometry set (the seven inferential F5 variants); the tier-bound variants 0.70/0.80 are descriptive, reported as certified counts on pooled validation [PI DECISION 2026-10-23, R04 confirmed; A7-SCI-20261023-R04W2B; HG-8 approved 2026-10-28]; the Mask tier, Rule substrate/certification, Reference definition and Symbolic source rows are descriptive. Test: as in F4, the balanced-fidelity difference against the primary policy, null 0, two-sided; core head, `cnxt_grid`, seed 17, internal test. Tier-bound variants change only certification, so they are descriptive, reported as certified counts on pooled validation. Every variant is frozen before `validation_gate` opens.

**Blocked MIMIC comparisons in F3 (PI decision, 20 October 2026; A7-SCI-20261020-1521).** While MIMIC is inaccessible, its planned comparisons retain their prespecified F3 identities and `BLOCKED_DATA_ACCESS` status and count in the planned Benjamini–Hochberg family size m. Use an internal never-reject placeholder of 1 only for adjustment arithmetic; it is not a measured or reported p-value. Adjust available comparisons using the full planned family membership. For blocked comparisons, the reported effect, interval, p-value, adjusted p-value/q-value and rejection decision are all null. Never silently remove unavailable members, describe them as negative or non-significant results, or let a typed NE convention set `blocked.rejected=false`. Existing typed NE handling is preserved separately. Independently bound expected-scope inventories and `PENDING_EXPECTED_SCOPE` holds remain required; this decision establishes no MIMIC access, inferential result or completed analysis. [PI DECISION 2026-10-22; A7-SCI-20261022-K22; HG-8 approved 2026-10-28: this rule is re-read to apply inside F3-MIMIC: blocked members count in F3-MIMIC's m as an internal p = 1, with public nulls.]

**Bootstrap p-values for the Benjamini–Hochberg families [PI DECISION 2026-10-22; amendment of October 18, 2026; D55; A7-SCI-20261022-K12; HG-8 approved 2026-10-28].** Sections 3.3 and 13 judge estimands by percentile intervals, and Benjamini–Hochberg needs a p-value. For a family member judged by the paired patient-cluster bootstrap of a quantity θ against its null value θ₀ (such as the F6 tests, with θ₀ = 0), the two-sided p-value is p = min{1, 2 · min(#{b : θ*_b ≤ θ₀}, #{b : θ*_b ≥ θ₀}) / B_valid} over the B_valid valid replicates of Section 13.1. It is below 0.05 when the 95 % percentile interval excludes θ₀ (up to interpolation at the interval's ends), so Benjamini–Hochberg can only make a claim harder than the unadjusted interval. F8 uses the permutation p-value of Section 13.5.3. When no valid replicate reaches θ₀ the formula gives p = 0, which is reported as "p < 1/B_valid"; Benjamini–Hochberg takes it as 0, and the claim still rests on the percentile interval.

| Axis | Frozen comparisons | Required output |
|---|---|---|
| Transition | mean, pseudoinverse, ridge, nonlinear mapper; per cell | matched per-feature losses, range failures, runtime, parameter count |
| Bottleneck and backbone (factorial) | `cnxt_grid`, `cnxt_gap`, `rn50_grid`, `rn50_gap` (§13.5.1) | ρ and its families, laterality AUROC and Brier, decision span, rulebook adequacy, per cell and seed |
| Pretraining (v3 reference) | `rn50_gap` versus `rn50_gap_v3ref`, seed 17 (Decision D40) | ρ and its families, core-head rulebook adequacy; descriptive, internal test only |
| Representation rank | PCA caps 32/64/128; no-PCA ridge if resources permit | rank, retained variance, condition diagnostics, reconstruction |
| Rule substrate | cross-fitted out-of-fold `B̂^cf` (primary) versus the encoder-conditional 3.0.0 ledger, primary cell; certification with the full-train B̂ (primary) versus `B̂^ens` and versus `validation_gate` alone | tier composition, adequacy criteria, route rates |
| Symbolic source | out-of-fold reconstructed B̂ versus measured-B oracle | separate rulebooks; tiers, coverage, fidelity, accuracy |
| Discretizer | Gaussian WEDD, entropy-only, three-quantile, uniform WEDD | cut stability, compactness, tiers, fidelity, default-route rate |
| WEDD settings | weight {0, 0.25, 0.5, 0.65, 0.75, 1}, bandwidth multiplier {0.5, 1, 2}, max bins {2, 3, 4} | one-factor-at-a-time around the primary configuration |
| Rule policy | `q` {4, 8, 12}; conditions {2, 3}; rule cap {6, 12}; ladder L1 only versus L1–L3; strict-only granules; shared-geometry predicate set; tier lower bound {0.70, 0.75, 0.80} | rule count, tier and ladder composition, per-class coverage, balanced fidelity, route rates, stability |
| Reference definition | three-token versus two-token core; official versus alternative box sets; negative policy tiered versus whitelist-only | label support, reconstruction, localization sensitivity |
| Mask tier | without (primary) versus with `E3M` features in the predicate set; zone threshold {0.05, 0.10, 0.20} | eligibility, tiers, coverage, fidelity |
| Training variability | fine-tuning seeds 17/23/42/101/202 per cell with fixed splits; ConvNeXt-Tiny pretraining seeds 17/23/42 | per-seed results and dispersion; no external-best selection |
| External shift | PA/AP, source class, localization completeness, evidence tier, available demographics | availability, failure counts, support-qualified errors |
| ETM | γ = 0 versus grid; translation versus rotation; ε half/default/double; per cell | joint fidelity–defect plots; transform validity failures |
| Controls | randomly initialized encoder; T on permuted B; rules on permuted consequents (§13.5.5) | ρ, tiers and balanced fidelity beside the trained cells |

Rulebook stability is specified in Section 11.7 (cross-validated certification, seed rebuilds and the 200-replicate downstream refit bootstrap); it is separate from the 500-replicate threshold bootstrap and the 2,000-replicate fixed-model bootstrap.

### 13.4 Failure-mode analyses

Stratify reconstruction and rule failures by cell, view, complete versus absent localization, finding phenotype, evidence tier, mask QC status, technical QC, predictor confidence decile, source class and route tier. Report confidently incorrect predictions, semantically plausible but model-unfaithful rules, high-tier rules with low semantic support (§11.8), and numerically stable but reference-inaccurate semantics. **Confounder audit:** enrichment of `support_devices_any` and of `E3M` QC failures among default-route and uncertified-route cases and among unfaithful decisions [P4 §5.5 semantic bottleneck]. **Threshold-within-error flag:** any snapped cut lying within the feature's out-of-fold MAE (on `B̂^cf`) of a registry cut or of a neighbouring cut is flagged `threshold_within_error = true` [P5 §5.2 lesson]. Subgroups with fewer than 30 patients or fewer than 10 outcomes are descriptive and underpowered, not fairness certification. A selected montage is not a reader study.

### 13.5 Key secondary estimands and required audits (Decisions D27–D29) [PRESPEC]

#### 13.5.1 Factorial contrasts, seed variance and pretraining variance

For cell `c` and fine-tuning seed `s`, `ρ_{c,s}` is the estimand of Section 3.3 on internal test with that bundle. The contrasts of §3.3 (backbone contrasts, the ResNet-50 bottleneck contrast and the interaction) are estimated at seed 17 with the paired patient-cluster bootstrap, all cells sharing each patient draw, and also as seed-paired means over the five seeds (each seed's contrast on the same draw) with their between-seed SD and range. Per cell, the mean, between-seed SD and range of `ρ_{c,s}` are reported. Pretraining variance: `ρ` and `Δρ` of `cnxt_grid` and `cnxt_gap` fine-tuned (seed 17) from ConvNeXt-Tiny pretraining seeds 17, 23 and 42, with their range (seeds 23 and 42, wave W2b, deferrable under §15; D55). Training and pretraining variability never replace the seed-17 bundle and are never pooled with patient uncertainty.

#### 13.5.2 Cross-fit optimism

Per cell (seed 17), `Δ_opt = ρ(full-train T) − ρ(B̂^ens)` on internal test (E26), with the paired bootstrap; a positive value means the full-train bundle reconstructs better than the cross-fitted ensemble on rows that neither saw. On train anchors, the **encoder-training optimism** compares the encoder-conditional 3.0.0 ledger of the full-train transition with `B̂^cf` (per-target relative MAE improvement and core-head AUROC on the same rows); in the training-split experiments the core-head AUROC was 0.997 on encoder-training rows versus 0.780 held out (`pilot/RESULTS.md`).

#### 13.5.3 Decision-span audit

Does the audited head's decision direction lie in the span of the concepts recovered by T? For cell `c` (seed 17), let `ŷ(x) ∈ ℝ^{l_e}` be the standardized reconstructions (E6) of the `l_e` targets that pass the data-support gates (§11.2; identical across cells) and `ℓ(x)` the core logit. Fit `ℓ̂(x) = β_0 + βᵀŷ(x)` by ordinary least squares on train rows and evaluate on internal test:

\[
R^2_{span} = 1 - \frac{\sum_{x\in test}\big(\ell(x) - \hat\ell(x)\big)^2}{\sum_{x\in test}\big(\ell(x) - \bar\ell_{test}\big)^2}. \tag{E31}
\]

**Null.** Draw `N_null ≥ 1,000` [PRESPEC] Haar-random orthonormal bases `Q_b ∈ ℝ^{r×l_e}` of the reduced latent coordinates `Z` (seed 20260924), replace `ŷ(x)` by `Q_bᵀ z(x)` and repeat the fit and evaluation to obtain `R²_b`. Report the percentile and a one-sided permutation p-value

\[
\pi = \frac{1}{N_{null}}\sum_{b}\mathbf 1\{R^2_b \le R^2_{span}\},\qquad p = \frac{1 + \sum_b \mathbf 1\{R^2_b \ge R^2_{span}\}}{1 + N_{null}}, \tag{E32}
\]

tested within family F8. As a descriptive companion, `η = ‖(I − P_W)w̃‖₂ / ‖w̃‖₂` is the share of the head weight vector, expressed in `Z` coordinates (`w̃ = V_rᵀ D_A w_K`), that lies outside the column space of `W`; no fixed cut-off is applied (the sister project's η ≤ 0.10 rule is not adopted; Section 2.5). The audit reads no reference B.

#### 13.5.4 Exact grid attribution and Grad-CAM against the boxes

On internal-test and RSNA images with complete, nonempty core-box localization, per cell (seed 17), let `β[r, q]` be the fraction of grid block `(r, q)` covered by the reference box union on the canvas and `M` a map on the 4 × 4 grid: the positive part `C⁺_core` of the exact grid attribution (E25; grid cells) or Grad-CAM summed over each block (all cells). With `M⁺ = max(M, 0)`:

\[
E(M) = \frac{\sum_{r,q} M^+[r,q]\,\beta[r,q]}{\sum_{r,q} M^+[r,q]},\qquad \mathrm{Hit}(M) = \mathbf 1\{\beta[\arg\max_{r,q} M] > 0\}. \tag{E33}
\]

Grad-CAM is also scored at full canvas resolution (energy inside the box union; pointing by the maximum pixel). Nulls: a **uniform** map (`E` equal to the mean of `β`) and a **centre** map (equal mass on the four central blocks; at full resolution an isotropic Gaussian at the canvas centre with SD 64 pixels [PRESPEC]); the transition-based semantic localization (reconstructed centroid and band fractions; §3.2 RQ6) and the detector are reported beside them. Differences from the nulls and between maps use the paired patient-cluster bootstrap. A map maximum outside the boxes is a result, not a defect of the box reference.

#### 13.5.5 Randomization and permutation controls

All on seed 17 and every cell unless stated:
- **Randomly initialized encoder:** each cell's architecture with random initialization (no ImageNet, no CheXpert, no fine-tuning; BatchNorm running statistics at their defaults); A extracted for train and test; full-train T fitted on train rows; ρ and the per-family reductions on test. It shows how much geometry is recoverable from architecture and image statistics alone.
- **Transition on permuted B:** T refitted with the rows of B permuted across train patients (200 permutations, seed 20260924; `configs/v4/audits.yaml`); ρ on test against the true reference.
- **Rules on permuted consequents:** the full symbolic chain of the core rulebook (cut-points, discovery, list learner) rerun with the out-of-fold decisions permuted across discovery anchors (200 permutations); the frozen certification criteria applied with the true pooled-validation decisions; tier composition and test balanced fidelity reported as a null distribution beside the real rulebook.

Controls are computed after Freeze 3 from frozen inputs, are descriptive, and never alter a rulebook, a gate or a tier.

---

## 14. Reproducibility and provenance

### 14.1 Repository layout (Decisions D20 rev., D33)

Files marked ● exist in this checkout; files marked ○ are implementation targets or are written by the pipeline. Work happens on branch `v4/restructure` with local commits; nothing is pushed without PI instruction.

```text
transition-matrix-x-ray/
  SPECIFICATION.md ●               # this protocol, version 4.0.0
  README.md ●  CONTEXT.md ●        # overview and domain glossary
  AGENTS.md ●  CLAUDE.md ●         # short, identical agent guides; not protocols (D33)
  docs/adr/0001-three-cohort-frozen-audit.md ●  0002-v3-design-interview-decisions.md ●
  docs/adr/0003-docker-desktop-linux-container-runtime.md ●   # realization of D18 on the workstation
  docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md ●   # binding record of version 4.0.0
  docs/protocols/README.md ●                    # index of the operating procedures
  docs/protocols/SOP-01_COMPUTE.md ●            # devices, Modal operation, budget guard, workstation operating rules, cross-hardware check
  docs/protocols/SOP-02_DATA_GOVERNANCE.md ●    # CPE-CXR-1, pseudonymous keys, ledgers, sharing, incidents
  docs/protocols/SOP-03_MIMIC_ACTIVATION.md ●   # MIMIC access, cut-off and the workstation-only branch
  docs/protocols/SOP-04_FREEZE_AND_PREREGISTRATION.md ●   # Freeze 1, Freeze 2, the rule freeze, Freeze 3, OSF registration
  docs/protocols/SOP-05_RUN_PROVENANCE.md ●     # run ids, stage and fit records, ledgers, rulebook provenance
  docs/protocols/SOP-06_EXECUTION_SEQUENCE.md ● # stage graph S00–S20 with acceptance checks; supersedes the 3.0.0 execution plan
  docs/protocols/SOP-07_MANUSCRIPT_BUNDLE.md ●  # tables, figures, rulebook cards, crosswalks, MDPI bundle
  docs/knowledge_base/00_SESSION_START.md ●     # session-start knowledge base for agents
  docs/EXECUTION_ENVIRONMENT_SPEC.md ●          # workstation and container environment (amended by CPE-CXR-1)
  docs/INSTALLATION_AGENTS_PROMPT.md ●  docs/STRESS_TEST_AGENTS_PROMPT.md ●  docs/DATA_ACQUISITION_AGENTS_PROMPT.md ●   # multi-agent runbooks
  docs/certificates/ ●                          # CITI training records
  docs/history/SPECIFICATION_v3.0.0.md ●  SPECIFICATION_v2.0.0.md ●  EXPERIMENT_EXECUTION_PLAN_v3.md ●
  docs/history/AGENTS_strategy_draft_PadChest-RSNA.md ●  CLAUDE_strategy_draft_VinDr-MIMIC.md ●
  docs/history/EXECUTION_ENVIRONMENT_SPEC_v1.0.0.md ●  EXECUTION_ENVIRONMENT_SPEC_v2.0.0.md ●
  registry/
    semantic_registry.yaml ●       # Section 6 contract, version 3.0.0, with the display fields of D39
    reason_codes.yaml ●            # Section 11.9
    pattern_templates.yaml ●       # Section 11.13
    estimator_partition_registry.csv ●   # Section 12.3; 3.0.0 rows plus version 4.0.0 rows
  configs/                          # 3.0.0 base files, not edited by version 4.0.0
    study_v3.yaml ●  cohorts.yaml ●  splits.yaml ●  transition.yaml ●  wedd.yaml ●  rule_policy.yaml ●  etm.yaml ●  bootstrap.yaml ●  runtime.env ●
    base_model/classifier.yaml ●  base_model/detector.yaml ●  base_model/heads.frozen.yaml ○ (written at S01)
    source_bindings/{padchest_gr,rsna,mimic,chexmask}.json ●
    v4/                             # version 4.0.0 overlay (ADR-0004 annex)
      study_v4.yaml ●  rules.yaml ●  models.yaml ●  pretraining.yaml ●  finetune.yaml ●  cloud.yaml ●  audits.yaml ●  gates.yaml ●
  protocol/  amendments.md ●  decision_log.jsonl ○  source_review_manifest.json ○
  cloud/  modal_ledger.csv ●  colab_ledger.csv ●   # every Modal upload, download, deletion and wave; Colab ledger retained as history only
  notebooks/ ●                                     # Colab synthetic sandbox; S08 session notebook if the Colab CLI is not used (D53); S05 runs in the workstation container
  pyproject.toml ●  uv.lock ●  Dockerfile ●  compose.yaml ●  .dockerignore ●  .gitattributes ●  CITATION.cff ○  LICENSE ○
  scripts/verify_environment.py ●  scripts/data/ ●  scripts/stress/ ● (deterministic_ops.py)  scripts/host/ ● (gpu_isolation_check.ps1)
  src/cxr_audit/ ●                  # one package, one CLI: python -m cxr_audit.cli <stage-id>; stages S00–S20 (stubs where not yet implemented)
    cli.py  stages.py  config.py
    data/        padchest_gr.py  rsna.py  mimic.py  chexmask.py  chexpert.py  canvas.py  splits.py
    semantics/   registry.py  build_b.py  geometry.py
    models/      backbones.py  heads.py  factory.py  determinism.py  qualify.py
    train/       pretrain.py  lr_select.py  finetune.py  crossfit.py  detector.py
    cloud/       modal_app.py  colab.py  staging.py  allowlist.py  budget.py
    extract/     latents.py  attribution.py  etm_passes.py
    transition/  preprocess.py  transforms.py  ridge.py  metrics.py
    semtra/      wedd.py  roughsets.py  rules.py  production_rules.py  routes.py
    etm/  audits/ (decision_span.py, grid_attribution.py, controls.py, shift.py)  eval/ (estimands.py, bootstrap.py, multiplicity.py, synthetic_control.py, manuscript.py)   # audits/shift.py: the shift diagnostic (Q3; A7-CFG-20261023-K49)
    provenance/  hashing.py  manifest.py  fit_record.py  sealing.py  gating.py  alignment.py  status.py
  tests/ ●                           # version 4.0.0 suite (Section 15.2)
  pilot/ ●                           # frozen September 2026 train-split experiments; the record behind the BAITmp-2026 paper; never edited
  manuscript/conference/ ●  manuscript/journal/ ○ (S20)
  sources/ ●                         # P1–P6 as reviewed (Section 19.3)
  data/ (git-ignored)  restricted/{padchest_gr,rsna,mimic,chexmask,chexpert,licenses_and_access}/  manifests/  normalized/
  artifacts/<run_id>/ ○  PROTOCOL_TAG.json  FROZEN_ENCODERS.json  FROZEN_RULES.json  FROZEN.json  stage_record.json
    contracts/ qc/ semantics/ canvases/ checkpoints/ formal/ transitions/ crossfit/ reconstructed/ thresholds/ granules/
    rules/<cell>/seed<s>/<head>/ inference/ etm/ audits/ metrics/ figures/ manuscript_tables/
    artifact_status.json  claim_ledger.parquet  release_manifest.json
```

Source-to-result graph:

```text
raw images + annotations + patient links + CheXmask records + accepted access terms        CheXpert-v1.0 (pretraining only; workstation)
  -> source hashes, inclusion, split, fold and anchor manifests                               -> 384² canvases -> 4 pretraining runs (GTX 1080, FP32)
  -> native image validation, 512² canvases, QC severities                                       -> hashed backbone weights -> Modal only, after HG-9 (never published)
  -> [CPE-CXR-1: permitted canvases to Modal only after their sealing and HG-9 gates] -> lr-select, full-train and cross-fitted encoders, detector (Modal L40S); FP32
  -> checkpoints pulled and verified; cross-hardware check -> FROZEN_ENCODERS.json
  -> A per cell, seed and fold on the workstation + head outputs + d_model, d_h + grid attribution + Grad-CAM
  -> independent annotation, report, scene-graph, box and mask adapters -> B + M + Y + cell provenance
  -> full-train T (frozen bundle) and cross-fitted T_k -> Bhat (held-out rows) and Bhat_cf (out-of-fold train rows)
  -> semantic gate on Bhat_cf -> thresholds -> WEDD -> snapping -> S -> granules -> candidate ladder -> ordered list learner
  -> cross-validated certification -> FROZEN_RULES.json -> tiers on the pooled validation split -> FROZEN.json
  -> test and RSNA unblinded: H1 -> H2, routes per tier, adequacy criteria, baselines, span, attribution, controls
  -> generated tables, figures, rulebook cards and text macros -> manuscript claim ledger
```

ETM branches from paired transformed images and the frozen full-train seed-17 encoder of each cell into its own generators, operator and action metrics; it never alters a rulebook.

### 14.2 Provenance requirements

Every artifact manifest records artifact type and schema version, dataset release and version, ordered-row hash, source hashes, all parent-artifact hashes, code commit and dirty-tree status (dirty trees make a run ineligible for reporting, and every stage refuses to start on a dirty tree), configuration snapshot and hash (3.0.0 base and `configs/v4/` sections separately), seeds, package versions, hardware, driver and CUDA metadata, creation command, timestamp and status. Byte hashes and semantic-content hashes are both retained. A cell or column lineage record identifies the original annotation span, report sentence, scene-graph object, box identifiers, mask record and quality index, coordinate frame, algorithm version and eligibility reasons; estimated semantics record the cell, seed, fold, model, transition, transform and quantizer versions and never carry a reader tier.

**Version 4.0.0 records** (field lists in `docs/protocols/SOP-05_RUN_PROVENANCE.md`):
- **Run ids** `v4-<stage>-<cell>-<seed>-<fold>-YYYYMMDDTHHMMZ`, written to a `.partial` directory and promoted atomically.
- **Stage record** per run: command, inputs and outputs with hashes, configuration sections, the protocol tag in force, the partitions opened and the marker that allowed it, environment and device (backend `local` or `modal`; GPU model; read-back TF32 state; deterministic flags; execution forms), the GPU-isolation output for workstation GPU stages, seeds and the ledger rows appended.
- **Fit record** per trained network (pretraining, learning-rate selection, full-train, cross-fit, detector, qualification): cell, seed, fold, learning rate, input hashes, image and lock hashes, numerics, retries and resumes, the early-stopping trace on `validation_select`, the cloud-side (Modal) cross-hardware values, wall time, GPU time, cost and checkpoint hashes; no row keys.
- **Cloud ledgers:** `cloud/modal_ledger.csv` records transfers, deletions, waves, hashes, cost and credits read before each wave. `cloud/colab_ledger.csv` is retained as history only; no new study sessions or transfers.
- **Freeze markers** `PROTOCOL_TAG.json`, `FROZEN_ENCODERS.json`, `FROZEN_RULES.json`, `FROZEN.json` (§0, Freeze policy; §12.6), each hashed into every downstream manifest. Before them, the S05 recipe lock `protocol/S05_RECIPE_LOCK.json` (§8.1.3; D54) records the hashes S05 runs under; it sits outside the hash-linked chain and is hashed into the S05 fit records.
- **Rulebook provenance** in each `rulebook.json`: substrate hashes, predicates with raw and snapped cut-points, candidate-pool hash and counts per level and class, the learner trace with the deciding tie-break per step and any class-coverage replacement, caps used, certification statistics and the tier criteria hash (§11.8).

**Seeds [PRESPEC]:** fine-tuning 17 (primary bundle), 23, 42, 101, 202 (D26); CheXpert pretraining 17 per backbone, plus 23 and 42 for ConvNeXt-Tiny (D25); 20260906 (bootstraps); 20260924 (synthetic controls, random-subspace null, permutation controls). Set Python, NumPy and Torch seeds, `PYTHONHASHSEED`, deterministic Torch algorithms and cuDNN settings, disabled cuDNN benchmark, disabled TF32; record thread counts and the linear-algebra backend. Serialize Parquet with PyArrow, Snappy compression and no index; latents in Float32 with shape and identifier manifests; linear algebra in Float64; transition matrices in NPZ or safetensors plus human-readable JSON; no untrusted pickle. Content-addressed run directories with atomic promotion from staging; an interrupted run never leaves a completed manifest.

**Environment (Decisions D18 rev., D31).** Python 3.12 and one `uv.lock` (torch 2.14.0+cu126) used identically in the workstation's Docker image (digest-pinned, Docker Desktop with the WSL 2 back end, GPU through `--gpus all`; ADR-0003), the Modal image (same base digests; its `uv pip freeze` hash must equal the local one) with no Colab study installation (late-18-October PI). The cu126 builds run on sm_61 (GTX 1080), sm_80 (A100) and sm_89 (L40S, L4) but not on Blackwell, so Colab G4 is not used. Every manifest records the image identifier, the base-image digests, the Docker Desktop, WSL and kernel versions and the Windows NVIDIA driver version (workstation), the Modal image id, GPU name and UUID and driver version. Cohort data, caches and artifacts live in Docker volumes rather than on Windows drives. The repository is checked out with LF line endings, so frozen-file hashes and dirty-tree checks agree inside the container (ADR-0003). Manifests of GPU jobs also record the GPU-isolation pre-flight output, the deterministic execution forms in use (§8.1.4, §8.4), the microbatch and the peak reserved memory.

### 14.3 Replay boundary [INHERITED, P5; Decision D32]

Deterministic replay is claimed **from the frozen matrices A onward** under fixed inputs, configurations, seeds, pinned environment and numerical-thread controls. Bitwise replay of neural training across hardware is not claimed: fine-tuning on the L40S (D53, D55 (iv); PI decision recorded 2026-10-22, A7-SCI-20261022-K02; HG-8 approved 2026-10-28) and pretraining on the GTX 1080 (D49) are deterministic only on their own device and stack. Every A is therefore extracted on the workstation GPU from the downloaded, hashed checkpoints (D32), the cross-hardware check (§8.3) bounds the difference between the cloud and the workstation on `validation_select`, the frozen weights are distributed with their hash where the agreements allow, and the five-seed and pretraining-seed analyses quantify downstream sensitivity to retraining. The manuscript states this boundary.

On the workstation, extraction reruns bitwise only under GPU isolation (§15.3). The stress test found that a concurrent GPU context changes the summation order of whole output tiles, while an isolated repeat reproduced a 600-image training, matrix A and the downstream hashes exactly. Isolation is an operating rule; it does not widen the claim above. Rulebook files are byte-identical for identical inputs (§11.10).

### 14.4 Blocked-artifact protocol (never fabricate)

If any required resource or compute is unavailable, `python -m cxr_audit.cli status --blocked <reason>` writes `artifacts/<run_id>/artifact_status.json` with `status ∈ {BLOCKED_DATA_ACCESS, BLOCKED_COMPUTE}`, the blocked resources, the produced items (schemas, registry, tests, pipeline code) and the not-produced items, emits header-only previews and zero-byte `*.BLOCKED` markers in place of every data-bearing artifact, and never writes a file named `B_<cohort>.parquet`, `A_<cohort>.parquet`, `T_*` or a rulebook. The production-rulebook guarantee (D36) applies only when its inputs exist; a blocked rulebook is reported as `BLOCKED_DATA_ACCESS` or `BLOCKED_COMPUTE`, never replaced by a default-only rulebook. Synthetic fixtures run the code path without data and are never presented as cohort results. A Modal wave refused by the budget guard, or a Colab wave refused by the compute-unit guard (D53), is `BLOCKED_COMPUTE` until an amendment or the PI's shortfall decision.

### 14.5 Data-sharing policy

| Artifact | Sharing |
|---|---|
| Code, registry, configs, tests, synthetic fixtures | Public (MIT or Apache-2.0 code licence; not a data licence) |
| Transition operators, thresholds and snapped cut-points, `rulebook.public.json`, `rulebook.md`, rulebook tables and cards, pattern-template reports, aggregate metrics, figures | Public; contain no per-patient content |
| Canonical `rulebook.json` (holds one ID-free example trace per rule) | Restricted with the per-image artifacts; the public derivative `rulebook.public.json` removes only the `example_trace` fields (§11.10) |
| Per-image `B`, `A`, `Bhat`, `Bhat_cf`, `S`, route traces | Governed by each agreement: PadChest Research Use Agreement (no sharing), RSNA terms (attribution, no re-identification), PhysioNet DUA (no redistribution), CheXmask CC BY 4.0, CheXpert agreement (pretraining inputs only, kept on the workstation; D49). Publish only where permitted; otherwise provide reproducible construction instructions and offer access under the same agreements |
| Trained weights | CheXpert-pretrained weights and every model fine-tuned from them: never published or shared; the paper reports only their SHA-256 hashes (D49). Other trained weights (the reference cell `rn50_gap_v3ref`, the detector): published only where every agreement involved permits it (PadChest-GR); a PI decision at S20 |
| QC panels and example images | Not redistributed; regenerated by authorized users. Exception (PI decision, September 30, 2026): a publication figure may show at most six ID-free per-case audit traces without image pixels (released box coordinates, reconstructed and saliency summaries, a coarse normalized saliency grid and the actual routes), which the PI confirmed the PadChest Research Use Agreement permits; the private row mapping stays with the restricted artifacts. In version 4.0.0 the same limit of **six traces in total** covers the rulebook cards and tables: they show aggregate per-rule statistics, and any published trace is chosen per case role by the salted-hash, outcome-independent selection (PI decision M18-Q02, October 26, 2026) |

---

## 15. Implementation stage graph, acceptance tests and resources

**Scheduling (Decisions D34, D45, D46).** Execution is readiness-gated: each stage starts as soon as its predecessors' acceptance checks pass, through the experiments and the manuscript bundle. The PI set a **submission target of 30 November 2026** (D45). The full scope takes precedence: no required analysis is dropped or shortened to meet it, and the date slips instead, with the *Journal of Imaging* Special Issue deadline (29 June 2027) as the outer bound. The stored dates are the target, the MIMIC access cut-off (6 November 2026; D46) and the Special Issue deadline; target windows per stage are in `docs/protocols/SOP-06_EXECUTION_SEQUENCE.md` §2.1. The stage graph below is the implementation contract shared with the code (`python -m cxr_audit.cli stages`) and with the operating procedure `docs/protocols/SOP-06_EXECUTION_SEQUENCE.md`, which gives each stage's inputs, outputs, acceptance check, human gate and projected cost; it supersedes the milestones M0–M15 of version 3.0.0 and `docs/history/EXPERIMENT_EXECUTION_PLAN_v3.md`. Assign an integration and reproducibility lead independent of the model-development agent. No clinical staff role exists.

**Deferral rule [PRESPEC; amendment of October 18, 2026; D55].** Exactly one analysis may be deferred: **W2b**, the four pretraining-sensitivity fine-tunes of §8.1.3 (`cnxt_grid` and `cnxt_gap`, fine-tuning seed 17, initialized from the S05b trunks of ConvNeXt-Tiny pretraining seeds 23 and 42), with key secondary estimand 7, which only they feed. If the results freeze (S19) for H1, H2 and the key secondary estimands other than estimand 7 is not complete by **20 November 2026**, W2b moves to the first revision of this paper. Also, if on 20 November 2026 S19 is complete for H1, H2 and the key secondary estimands other than estimand 7 and only W2b is not complete, W2b moves to the first revision automatically, on the date alone, with no PI discretion to wait [PI DECISION 2026-10-22, A7-SCI-20261022-K15, as settled by PI DECISION 2026-10-23, A7-SCI-20261023-R04W2B; HG-8 approved 2026-10-28]; this is a deferral, not a removal: no result enters the decision, a machine-readable trigger for this case is future reviewed technical work, and the deferred W2b keeps the same supplementary marker and disclosure. It is then run with the frozen recipe and reported in that revision as a prespecified analysis completed after the test split was unblinded for the other estimands; it never changes a frozen object or a reported result. If W2b finishes before Freeze 2, its encoders go into `FROZEN_ENCODERS.json` with the others; only a deferred W2b uses the supplementary marker [PI DECISION 2026-10-22; A7-SCI-20261022-K45; HG-8 approved 2026-10-28]. If W2b's encoders are not in `FROZEN_ENCODERS.json`, a supplementary marker with their checkpoint hashes is written before any latent extraction for them [PI DECISION 2026-10-22; A7-SCI-20261022-K16; HG-8 approved 2026-10-28]. Nothing else is deferrable: the decision-9 audits (ETM, exact grid attribution with Grad-CAM, the detector), the controls, the seed replication and the v3 reference cell stay required, and if they are late, scope wins and the date moves (D45). The deferral depends on the date only, never on results, and the S19 record states whether W2b was completed or deferred.

| Stage | Name and content | Where | Gate before the stage | Acceptance (summary) |
|---|---|---|---|---|
| S00 | `env-verify`: one lockfile environment | workstation, Modal | none | verification and full tests pass; identical dependency hashes; no Colab study qualification |
| S01 | `cohort-build`: PadChest-GR cohort, splits, fold and anchor manifests, B tables, frozen head list; sealed values replaced by sentinels | workstation | none | contract and alignment tests pass; registry counts match; no sealed value readable |
| S02 | `canvas-cache`: 512² PadChest-GR canvases for all partitions; 384² CheXpert canvases | workstation (CheXpert included; D49) | CheXpert agreement accepted and read (for the CheXpert part) | canvases hashed; transforms recorded |
| S03 | `cloud-stage`: dry-run permitted Modal inputs, then upload only the approved hashes | workstation → Modal | HG-7/HG-8 policy and concrete HG-9; each input sealing gate | typed allowlist and linked manifests pass, exact bytes/hashes/destinations/cost approved, uploads ledgered |
| S04 | `qualify`: synthetic determinism and throughput per device, the ConvNeXt determinism qualification (§8.1.4), the S05 throughput and memory probe on the GTX 1080, the common fine-tuning microbatch per backbone and the synthetic L40S-to-GTX cross-hardware comparison | Modal L40S, workstation GTX 1080 | none | bitwise-repeatable synthetic fits per device; measured throughput and memory; tolerances proposed for Freeze 1 |
| — | **Freeze 1:** signed tag `protocol-v4.0.0` + embargoed OSF registration; `PROTOCOL_TAG.json` | human gate | S00–S04 pass; PI approval of this specification | tag verifies; OSF registration holds the PDF and file hashes |
| S05 | `pretrain-chexpert`: 4 runs, strict FP32, as S05a (the two seed-17 trunks) then S05b (ConvNeXt-Tiny seeds 23 and 42); trunk weights uploaded to Modal only after HG-9 (late-18-October PI) | workstation GTX 1080, any hour with power, 15-minute verified checkpoints (D54) | S05 recipe lock `protocol/S05_RECIPE_LOCK.json` (HG-8a; may precede Freeze 1; D54) | four fit records with weight hashes; the upload ledgered |
| S06 | `lr-select`: 4 cells × 3 learning rates, seed 17, `validation_select` | Modal | Freeze 1; S05a weights hashed (D54) | 12 fit records; selection rule applied exactly |
| S07 | `finetune-full`: 4 cells × 5 seeds (16 new runs), plus the 4 pretraining-sensitivity fine-tunes (§8.1.3) and the full-train fit of the v3 reference cell (D40); W2b is the only deferrable wave under the dated deferral rule (D55) | Modal L40S | S06 | 20 full-train encoders (and 4 sensitivity encoders) at the selected learning rates; 1 reference encoder at 1e-4 |
| S08 | `finetune-crossfit`: 4 cells × 5 seeds × 5 folds, plus the 5 folds of the v3 reference cell (seed 17; D40) | Modal L40S, pinned (D55 (iv); PI decision recorded 2026-10-22, A7-SCI-20261022-K02; HG-8 approved 2026-10-28) | S06; per-wave Modal cost guard | 100 encoders (+ 5 reference); each excludes its held-out fold (fold-manifest hash); every fit on the L40S |
| S09 | `detector-train`: Faster R-CNN, seed 17 | Modal | Freeze 1 | fit record and verified checkpoint |
| S10 | `checkpoint-pull`: per-wave SHA verification and F: backup, cross-hardware check; Freeze 2 after all required fits | Modal → workstation | S07–S09 and all required reference/sensitivity fits | all hashes/tolerances pass; delete backed-up wave files, then both volumes after Freeze 2; zero-volume checks in main/cxr |
| — | **Freeze 2:** `FROZEN_ENCODERS.json` | automatic, after S10 | S10 | — |
| S11 | `extract-latents`: A for every encoder and row (§8.3), head outputs, Grad-CAM and grid attribution maps; sealed outcomes stay sealed | workstation GPU, any hour with power, resumable units (D54) | Freeze 2 | hashes match the marker; row alignment; a re-extracted sample is bitwise equal |
| S12 | `transition-fit`: per cell and seed, full-train T and cross-fitted T_k; one out-of-fold B̂ for every train study | workstation CPU | S11 | every train study has exactly one `B̂^cf` row; no T_k saw its own fold |
| S13 | `semantic-gate`: data-support and reconstruction gates on the out-of-fold train rows (D37) | workstation | S12 | every feature's gate outcome recorded per cell and seed with its bootstrap bounds |
| S14 | `rule-discovery`: thresholds, WEDD, snapping, candidate ladder L1–L3, ordered production rulebooks, cross-validated certification, stability rebuilds, baselines; then `FROZEN_RULES.json` | workstation CPU | S13 | every in-scope head has an ordered rulebook ending in a default rule; caps hold; no excluded antecedent; byte-identical rerun |
| S15 | `etm`: seed 17 of each cell | workstation GPU + CPU | S11 (Pareto selection after `FROZEN_RULES.json`) | operators and diagnostics for all four cells |
| S16 | `rule-certify`: tiers on the pooled validation split with the seed-17 bundles | workstation | `FROZEN_RULES.json` | hashes inside `FROZEN_RULES.json` match; every rule has a tier; byte-identical rerun |
| — | **Freeze 3:** `FROZEN.json` (audit bundle) | automatic | S12–S16 | — |
| S17 | `evaluate`: unblind test and RSNA; H1 → H2; rulebook routes, adequacy criteria and baselines; secondary estimands; decision span, attribution, controls; detector inference | workstation | Freeze 3 | every estimand has a value with its interval or `NE` with a reason; all outputs trace to `FROZEN.json` |
| S18 | `mimic`: the 20 frozen full-train bundles on the MIMIC sample | workstation only | Freeze 3 + MIMIC access by 2026-11-06 (D46) and a dated amendment returning MIMIC to this paper (moved to the follow-up paper on 2026-10-18, D55; returned on 2026-10-20, §4.6); S18 prepares in parallel, but reads MIMIC outcomes only after the S17 (RSNA) conclusions are recorded [PI DECISION 2026-10-22; A7-SCI-20261022-K48; HG-8 approved 2026-10-28] | per §4.6 and SOP-03; otherwise `BLOCKED_DATA_ACCESS` and the follow-up paper |
| S19 | `results-freeze`: results freeze record | workstation | S17, and S18 (MIMIC was returned to this paper on 2026-10-20 under §4.6), or MIMIC recorded as `BLOCKED_DATA_ACCESS` if S18 cannot finish before S19 (D46); W2b completed or deferred under the deferral rule | complete, hashed, backed up; PI approval |
| S20 | `manuscript-bundle`: tables, figures, rulebook cards, CLAIM and STARD-AI crosswalks, MDPI submission bundle | workstation | S19 | every number resolves to the results freeze record |

**Human gates** (status in SESSION_START, SOP-06): CheXpert agreement/download; current Modal credit, usage ceiling and default $0 spend setting; signing key and signed protocol tag; OSF registration; the single final HG-7/HG-8 approval; manifest-specific Modal HG-9; standing local GPU grant and each wave cost guard. HG-3/HG-4/HG-11 are lapsed for study execution; no Colab/Drive action is required.

### 15.1 Command interfaces

```bash
python -m cxr_audit.cli stages                      # the S00-S20 graph with freezes and gates
python -m cxr_audit.cli S00 --run-id <run_id>       # every stage is addressable by id or name, e.g. S07 or finetune-full
python -m cxr_audit.cli cohort-build
python -m cxr_audit.cli canvas-cache
python -m cxr_audit.cli cloud-stage --dry-run
python -m cxr_audit.cli qualify
python -m cxr_audit.cli pretrain-chexpert           # in the workstation container, any hour with power, after the S05 recipe lock (D49, D54)
python -m cxr_audit.cli lr-select
python -m cxr_audit.cli finetune-full
python -m cxr_audit.cli finetune-crossfit
python -m cxr_audit.cli detector-train
python -m cxr_audit.cli checkpoint-pull
python -m cxr_audit.cli extract-latents
python -m cxr_audit.cli transition-fit
python -m cxr_audit.cli semantic-gate
python -m cxr_audit.cli rule-discovery
python -m cxr_audit.cli etm
python -m cxr_audit.cli rule-certify
python -m cxr_audit.cli evaluate
python -m cxr_audit.cli mimic
python -m cxr_audit.cli results-freeze
python -m cxr_audit.cli manuscript-bundle
python -m cxr_audit.cli status --blocked BLOCKED_DATA_ACCESS --resource <resource>
pytest -q
```

Options are provisional until each stage is implemented; `--help` governs. Stages that read sealed partitions verify the freeze markers of §12.6 before reading; evaluation receives read-only access to the frozen bundle; process-level separation or a restricted loader prevents reference access during inference.

### 15.2 Load-bearing acceptance tests (suite in `tests/`)

1. **Affine recovery:** on synthetic full-rank A and `B = A T_true + 1 b_trueᵀ`, unregularized fitting recovers predictions to relative error < 1e-10 in Float64; with per-target masks retaining full rank the intercept does not drift.
2. **SVD ridge equivalence:** (E5) agrees with a trusted regularized least-squares solver to relative tolerance 1e-8 under the mean-loss convention.
3. **Row alignment:** a permuted identifier table, duplicate identifier, missing image or mismatched row hash causes a hard failure; silent positional recovery is forbidden.
4. **Rectangle geometry:** exact union areas, band identities, centroids, spans and mask-zone fractions on hand-computed rectangles and masks; a box covering exactly one lung gives the expected side flags and fractions.
5. **Orientation:** synthetic images with a known patient-side marker yield the correct `mask_box_side_*` under both `MONOCHROME` settings and the documented orientation contract.
6. **Rough sets and ladder:** lower, upper and boundary sets match hand-computed sets on a tiny table; strict rules are flagged; candidates receive the correct ladder level (L1, L2, L3 or none) at the boundaries of E28; the pool is searched per consequent class.
7. **WEDD and snapping:** planted cuts on a synthetic generator with exact Gaussian mixtures are recovered within 0.02 IQR at zero noise; bins are right-closed at every cut; the uniform-kernel variant runs on the same fixture; cut-points are snapped to 2 significant figures in display units (or to a named level) **before** discovery and certification, collisions are merged as specified, and the printed threshold equals the applied one.
8. **List learner:** on hand-built pools, (a) the selection order follows the fixed level, then the Wilson lower bound on uncovered rows, support, fewer conditions and the lexical canonical key; (b) the cap of 12 rules and 3 conditions holds; (c) the class-coverage guarantee replaces the last rule when no positive rule was chosen and a positive candidate exists, and records `class_coverage_unattainable` when none can fire; (d) the default rule is the majority of the uncovered rows with ties to the negative class; (e) an empty pool yields the default rule alone, never an empty rulebook; (f) a rerun yields byte-identical `rulebook.json`, `rulebook.public.json` and `rulebook.md`.
9. **Tiers and routes:** E29 assigns CERTIFIED, PROVISIONAL and UNCERTIFIED at their boundaries (including 28/30 versus 26/30) with first-match counts; certification never changes, reorders or drops a rule; routes partition the cases with a valid A into `certified`, `provisional`, `uncertified` and `default`; a near miss never changes a decision; the default route carries the specified reason codes.
10. **No reference at inference** (`tests/test_no_reference_at_inference.py`, a version 4.0.0 deliverable): substituting every pooled-validation, held-out and external B and Y with sentinels leaves predictions, rule decisions and routes unchanged.
11. **Leakage and sealing:** the estimator-to-partition registry lists no test or external partition under fitting or selection; no cross-fitted transition saw its own fold; the evaluation-only loader refuses `validation_gate` before `FROZEN_RULES.json`, test and RSNA outcomes before `FROZEN.json`, and latent extraction for sealed partitions before `FROZEN_ENCODERS.json`.
12. **ETM:** column-major Kronecker equality, adjoint inner-product identity, fixed homogeneous row, analytic translation and rotation actions on polygons; on a synthetic exact-action linear generator the ETM solution reaches a finite-action defect below 1e-6 relative to the γ = 0 baseline **and** passes the fidelity gate (a shrinking operator is not a success).
13. **Synthetic end-to-end control:** a 10-d formal → 6-d semantic → 3-rule generator with known T and cuts (seed 20260924) recovers all three rules exactly, in order and with the correct default, at zero noise and reports degradation at semantic noise σ ∈ {0.03, 0.06, 0.10, 0.15, 0.20}; thresholds are recovered from the fitted discretizer objects, not proxies.
14. **Registry integrity:** the YAML registry validates; counts equal 75 features and 248 columns; every harmonization partner exists; every standard reference resolves; every antecedent-eligible feature (66) has `display_name`, `display_unit` and `display_levels`.
15. **No fabrication:** blocked mode writes no data-bearing artifact and no default-only substitute rulebook.
16. **Antecedent exclusions:** consequent columns, the D38 exclusions and their deterministic functions never appear as antecedents of the corresponding rulebook.
17. **Bottleneck and attribution:** the grid bottleneck yields 512 values in (channel, row, column) order with no bypass to the logits; E25 sums to `ℓ_h − b_h`; `avg_pool2d(4, 4)` partitions the 16 × 16 map exactly.
18. **Decision span:** on a synthetic latent whose head lies in a planted concept span, E31 is near 1 and the random-subspace null ranks it at the top; with a head orthogonal to the span, it does not.
19. **Cloud governance:** the CPE-CXR-1 allowlist rejects any object of `validation_gate`, test, RSNA, MIMIC, original files or identifiers; the budget guard refuses a wave whose projected cost would breach the cap.

### 15.3 Resource policy (Decisions D3 rev., D31, D49, D50, D53)

**Workstation and Modal, one lockfile.** The workstation (GTX 1080, 8 GB, Docker Desktop container; ADR-0003) runs every row an encoder never saw, every A extraction, the CPU stages, ETM, attribution, the controls, detector inference, MIMIC and the four CheXpert pretraining runs (S05, strict FP32; D49). Modal (workspace `radiukp`, environment `cxr`, app `cxr-train`, volumes `cxr-canvases` and `cxr-runs`) runs the learning-rate selection (S06), the full-train fine-tunes (S07), the cross-fitted fine-tunes (S08) and detector training (S09) on **L40S GPUs, pinned with no fallback**, in strict FP32 (at FP32 without TF32 the L40S gives about 91 TFLOPS for $1.95/h against about 19.5 TFLOPS on an A100). Every fine-tune therefore runs on one GPU type, and no hardware-bridge fit is run; no study run or study data uses Colab or Google Drive (Colab/Drive paragraph below) [PI DECISION late 2026-10-18: D55 (iv), Appendix B item 29g, amendment row of 2026-10-18 "S08 on the Modal L40S; hardware bridge struck"; A7-BG-20261018; confirmed 2026-10-22, A7-SCI-20261022-K02; HG-8 approved 2026-10-28]. *Historical (D53, superseded by item 29g): Colab (Google AI Pro) was to run the cross-fitted fine-tunes (S08) and the hardware-bridge fits on L4 GPUs, pinned with no fallback (sm_89; about 30 TFLOPS in strict FP32, 24 GB), from the private Drive folder `MyDrive/cxr-audit/`, and to remain the sandbox for code tests on synthetic data, with the platform boundary at the boundary between full-train and cross-fitted encoders; under D49 it was a sandbox only, and it was first planned for the four CheXpert pretraining runs on A100 with bf16.* Operating details: `docs/protocols/SOP-01_COMPUTE.md`.

**Budget [PI DECISION 2026-10-22; A7-BG-20261018; A7-BG-20261022-K21; HG-8 approved 2026-10-28].** Cumulative Modal cap $200 through submission, replacing $100; revisited by the PI after W1 (A7-BG-20261022-K21). Before each wave the guard (`cloud/budget.py`) requires committed + $10 reserve + 1.5 × the wave's unguarded projection <= cap, where committed is the reconciled actual charges (ledger `wave_reconciled` and `charge` rows) plus the in-flight (outstanding) reservations, that is, the unguarded projections of submitted waves not yet reconciled, each counted once; and, credits only, $10 reserve + 1.5 × the in-flight reservations + 1.5 × the wave's projection <= the credits remaining read from the Modal dashboard just before the wave, which the guard does not reduce again by reconciled charges; under the credits-only rule a wave without that reading is refused. The cap is a planning limit enforced by this guard before submission, not a provider billing cutoff, and it grants no spending permission [A7-REC-20261023-RECON]. All 138 fine-tunes and S09 are on Modal L40S. S08 alone is projected at 32–54 L40S-hours; whole-program planning $110–186 is not a reserved budget or measured cost. Replace projections with S04 timings and dated rates before each wave. Shortfall means BLOCKED_COMPUTE and a PI decision, never silent scope reduction. No MRI reservation.

**Credits and storage [A7-BG-20261018].** Default spend limit stays $0. Compute stops when credit is exhausted; volume storage can continue accruing. SOP-01 §3.1 records the 18 October dashboard facts and requires current headroom before each wave. Use detached, bounded functions, no cache volumes/deployed apps/schedules/minimum containers/Dicts/Queues. Keep latest verified resume only; on completion selected weights, fit record and metrics only. Per-wave S10 verifies SHA-256 and F: backup before deletion; after Freeze 2 delete both project volumes and record zero volumes in main and cxr. A named-wave spending exception needs explicit PI decision and a subsequent reset; none is granted here.

**Colab/Drive [late-18-Oct PI].** No study runs or study data; HG-11 lapses. No Drive folder is needed or created. HG-9 approves only explicitly listed Modal uploads. Decision-35 compute-unit plans are historical and superseded.

**Workstation GPU [PROJECTED].** About **15–25 GTX-1080 hours** for A extraction, ETM perturbation passes, attribution, the cross-hardware check, the controls and MIMIC, plus **42.17 GTX-1080 hours and loading, monitoring and checkpoint overhead** for the four CheXpert pretraining runs (D49; projected from synthetic S04 measurements on 17 October 2026, §8.1.3), run at any hour the workstation has power unless the PI says the MRI sister project needs the GPU (D54; it was night or weekend slots), as interruptible jobs: S05 checkpoints every 15 minutes, and S02, S11, S15 and S17 run as resumable units, because cuts of up to about 8 hours a day are possible and the workstation has no backup power.

**Execution on the workstation (September 26, 2026; operating rules now in SOP-01 §5.4).**
- **GPU isolation:** every workstation GPU job (probes, extraction, attribution, ETM passes, detector inference) runs alone, with no other GPU activity, after `scripts/host/gpu_isolation_check.ps1` exits 0. CPU-only work may run beside it only with the GPU hidden from its container.
- **Memory:** out-of-memory must raise rather than spill into system memory (`configs/runtime.env`).
- **Data loading:** DataLoader memory is not pinned.
- **Decompositions:** they run in Float64 on the CPU.
- **Probes:** before any training wave, measure peak memory, throughput and projected wall time on the target device and set only microbatch and chunk sizes from those measurements; stream external images from authorized storage and retain manifests and activations rather than caching all MIMIC pixels. The MIMIC sample stays fixed regardless of runtime; a compute failure is `BLOCKED_COMPUTE`. A smoke subset is never the published cohort.

---

## 16. Expected tables, figures, rulebook cards, supplementary artifacts, and matrix files

All assets are generated at S20 by `cxr_audit.eval.manuscript` from the frozen results record (S19); none is hand-typed. Procedure: `docs/protocols/SOP-07_MANUSCRIPT_BUNDLE.md`.

| Asset | Required content and provenance |
|---|---|
| Table 1 | Methodological reconciliation and distinct contribution relative to P1–P6 and the `[MRI-P2]` precedent (Sections 2.2–2.5) |
| Table 2 | Actual flow for PadChest-GR (train with its five outer folds, `validation_select`, `validation_gate`, the pooled validation split, test), RSNA and the MIMIC sample with the MS-CXR stratum separate; patients, studies, images, views, label support, localization completeness, mask QC, exclusions; CheXpert pretraining inputs counted separately as a non-study source |
| Table 3 | Final registry: supported and unsupported status, display names, reference availability, evidence tiers, cross-cohort compatibility |
| Table 4 | Primary reconstruction (`cnxt_grid`, seed 17): per-feature results versus mean, pseudoinverse and the frozen full-train nonlinear mapper (five mapper seeds combined by mean error; Section 9.4) with units and CIs; the family aggregate ρ, the H1 decision and, if tested, the H2 decision |
| Table 5 | The factorial: ρ and its families per cell (seed 17 and five-seed mean, SD and range), Δρ, the backbone contrasts and the interaction, cross-fit optimism, pretraining-seed range, decision span (E31–E32), laterality AUROC |
| Table 6 | Predictor and detector results per cell, head and view, separately from semantic and rule results, including calibration |
| Table 7 | **The primary production rulebook** (`cnxt_grid`, core head, seed 17): every rule in order with its sentence, Boolean form, tier, ladder level, validation matched cases, precision and Wilson interval, and test coverage and fidelity; the default rule; the adequacy criteria; the baselines |
| Table 8 | Production-rulebook metrics for every in-scope rulebook (four core rulebooks, the auxiliary rulebooks of `cnxt_grid`, the label companion and the oracle): rule count, tier and ladder composition, coverage, fidelity and balanced fidelity per route tier, adequacy criteria, CART, 1R and majority baselines, cross-validated certification, seed and fold stability; denominator reconciliation |
| Table 9 | RSNA and MIMIC transport in separate panels with non-identical label contracts, evidence strata, per-tier routes and fidelity of the frozen rulebooks, and the MS-CXR localization result (MIMIC `NE` while deferred) |
| Table 10 | Ablations: discretizer, rank, feature budget, rule policy, rule substrate, negative policy, mask tier; ETM per cell in its own panel; the randomization and permutation controls |
| Table 11 | Failures and non-estimable results: ineligible features and classes, default-only rulebooks, `class_coverage_unattainable`, unmet adequacy criteria, `NE` metrics, thresholds within error |
| Figure 1 | Artifact and evidence flow: the factorial, the cloud boundary (CPE-CXR-1), A on the workstation, tiered reference B, full-train and cross-fitted reconstruction, S, ladder, list learner, certification, routes, freeze markers |
| Figure 2 | Cohort flow and split diagram with the outer folds, the pooled validation split, untouched RSNA and MIMIC branches and the MS-CXR overlap |
| Figure 3 | The semantics-ready network: backbone, 1 × 1 projection, 4 × 4 grid on the 512² canvas, exact linear head and the exact grid attribution, beside the GAP cells |
| Figure 4 | **The primary rulebook card** (one page; §11.10) |
| Figure 5 | Source-to-reference geometry, pixel-free (D47): boxes, image-frame bands, mask zones, side assignment and missing-localization cases as schematics on an empty canvas frame; no radiograph pixels, no fabricated annotation |
| Figure 6 | Predicted versus reference geometry and residuals including poorly reconstructed features; Bland–Altman for the primary targets; ρ per cell and seed |
| Figure 7 | Route composition and coverage versus fidelity and balanced fidelity per tier for every core rulebook, beside the baselines and the permuted-consequent null |
| Figure 8 | Laterality confusion matrices (label-derived and mask-assigned references; internal and RSNA) and the flip-consistency defect distribution per cell |
| Figure 9 | Exact grid attribution and Grad-CAM energy inside the box and pointing against the centre and uniform nulls, per cell; at most six ID-free per-case traces without pixels (§14.5) |
| Figure 10 | Decision span: observed R² against the random-subspace null per cell |
| Figure 11 | WEDD candidate objectives, bootstrap cut stability and snapping beside simpler discretizers |
| Figure 12 | External shift and failure summaries, pixel-free (D47): aggregate failure tables and distributions, including confident predictor errors and unverifiable references; no radiograph pixels |
| Figure 13 | ETM reconstruction versus action-defect Pareto curves and reference-transform validity checks per cell |

**Rulebook cards.** The main text shows the card of the primary core rulebook (Figure 4) and its full table (Table 7). The supplement shows one card and one table for every other in-scope rulebook: the three comparator core rulebooks, each auxiliary rulebook of `cnxt_grid`, the label companion, the oracle and the shared-geometry sensitivity, plus the stability rebuilds as rule-set comparisons. Cards follow the layout of §11.10 and show aggregate per-rule statistics; the per-rule example traces stay in the restricted canonical files.

Qualitative cases are chosen by a documented sampling policy (one distinct held-out patient per prespecified case role, selected within the role by a salted hash, independently of the outcome), never cherry-picked, and number at most six in total (§14.5). Restricted text is redacted and dataset permissions govern published images.

**Supplementary release:** dictionaries, source label and location mappings, the negative-sentence whitelist, B artifacts subject to permissions, the A extraction specification per cell, split, fold and sample hashes, masks, fitted T, T_k and intercepts, the encoder-conditional diagnostic ledgers, WEDD candidates, raw and snapped cuts, S matrices, granule memberships, candidate pools, `rulebook.public.json`, `rulebook.md` and cards of every rulebook, route logs (aggregate where per-case content is restricted), bootstrap seed lists, configurations, tests and completed crosswalks. The artifact status vocabulary is `SPECIFIED`, `SCHEMA_READY`, `UNIT_TESTED_SYNTHETIC`, `BLOCKED_DATA_ACCESS`, `BLOCKED_COMPUTE`, `NOT_CREATED`, `BUILT`, `INELIGIBLE`, `EVALUATED`, `RELEASED`; a default-only rulebook after real discovery differs from an absent rulebook because data were never mounted.

---

## 17. Risks, limitations, unsupported claims, and mitigation

| Risk or limitation | Mitigation and reporting boundary |
|---|---|
| Opacity is not a confirmed infectious diagnosis | Descriptive, annotation-specific endpoint names; no etiology, treatment or clinical-pneumonia inference [S1–S4] |
| Recent release, older acquisition | State PadChest-GR's 2014–2017 acquisition and RSNA's NIH provenance; no contemporary-technology claim |
| Annotation omission and non-random localization | `NOT_LOCALIZABLE` state; observed-reference denominators; missing-localization fraction by finding and split |
| Boxes are not tissue masks; masks are algorithm outputs | Union area is rectangle geometry; `mask_opacity_lung_fraction` is an upper-bound proxy dependent on segmentation quality; quality gate and mask-quality-by-phenotype diagnostic; mask tier stays secondary (D7) |
| LLM-extracted negatives and normal-study negatives | Tiers `E2L` and `E2N` are separate from reviewed positives; whitelist-only sensitivity; tier reported in every negative-dependent metric |
| Auxiliary heads shape the latent space | The audited head is fixed; head list frozen from counts before training; auxiliary-head rulebooks are secondary and descriptive; a single-task encoder is not run in this study and is named as a follow-up |
| Single-image input versus richer reader context | Priors were shown to annotators; excluded as inputs; acknowledged limitation |
| Small development cohort and rare findings | Modest fixed architectures; support gates; rare-finding predicates may be ineligible; the rulebook always exists, but no number of certified rules is promised |
| Same image in A and in geometry | A uses pixels only; reconstruction is predictive association, not proof that the classifier uses the feature; the decision-span audit and the controls bound this claim |
| Annotation-defined negative endpoint | `Y = 0` means no qualifying positive in a complete inventory, not absence of all abnormality |
| Incompatible external endpoints | Related-label transport with caveats; no pooling |
| MIMIC evidence hierarchy and selection | Report NLP, gold, silver and MS-CXR kept in tiers with separate denominators; no adaptation |
| One external institution while external B is deferred (§4.6) | R-D4 deviation declared before the freeze; MIMIC outputs `NE`; claims limited to one external cohort with radiologist boxes (RSNA); no substitute cohort without a new protocol version; MIMIC moved to the follow-up paper on 18 October 2026 (D55; the PI's PhysioNet application under review), as a dated, unpooled extension with the frozen bundle; returned to this paper only by a dated amendment if access is archived by 6 November 2026 and S18 can finish before S19 (D46); returned to this paper on 20 October 2026 (§4.6) |
| Pretraining contamination | ImageNet initialization plus CheXpert-v1.0 pretraining (train split only; no patient overlap with PadChest-GR, RSNA or MIMIC; never evaluated); no chest-X-ray weights of undocumented provenance |
| CheXpert agreement terms | Agreement read on October 14, 2026 (D49): CheXpert images and canvases stay on the workstation; the trunk weights are kept in the private, single-member Modal workspace only (late-18-October PI) for fine-tuning on the PI's reading that they are not the Dataset (written confirmation requested from Stanford AIMI for the record); CheXpert-pretrained weights and every model fine-tuned from them are never published, and only their SHA-256 hashes are reported |
| Grid bottleneck may cost classification accuracy | Predictor metrics reported per cell; the bottleneck is judged on reconstruction (H2) and auditability, not on accuracy; no cell is dropped after outcomes |
| Grid cells are pooling positions, not isolated views | Receptive fields exceed the 128-pixel blocks; exact grid attribution is exact for the logit, not a segmentation; Grad-CAM and nulls reported beside it |
| ConvNeXt determinism on the L40S | Qualification at S04 on the L40S before Freeze 1; a failure is an amendment with an exactly equivalent execution form, never a silent switch |
| Cross-hardware differences (L40S fits, GTX 1080 extraction) | All A on one device (D32); cross-hardware check with frozen tolerances; replay boundary stated |
| Power cuts on the workstation (D54): scheduled and unannounced, up to about 8 hours a day, no backup power | S05 checkpoints every 15 minutes and at every epoch end, written atomically with SHA-256 sidecars on a host NTFS folder and verified on resume; resumable units for S02, S11, S15 and S17; a safe stop before scheduled cuts; S05 starts before Freeze 1 under a recipe lock and is split so that only the seed-17 trunks are on the critical path; buffer days in the schedule; a cut costs time, never a numeric setting, and a slip moves the date, never the scope |
| Schedule pressure against the 30 November 2026 target (D45) | Only W2b (the four pretraining-sensitivity fine-tunes, with key secondary estimand 7) is deferrable, to the first revision, if S19 for H1, H2 and the other key secondary estimands is not complete by 20 November 2026 (§15; D55), or, automatically on the date alone with no PI discretion (a deferral, not a removal), if on that date everything else is complete and only W2b is late (PI DECISION 2026-10-23; A7-SCI-20261022-K15 as settled by A7-SCI-20261023-R04W2B; HG-8 approved 2026-10-28; the same supplementary marker and disclosure; no result enters the decision; its machine-readable trigger is future reviewed technical work); every other analysis, the decision-9 audits included, stays required, and the date moves instead |
| Grid head and translation | The grid head is not translation-equivariant below the block size; an expected ETM finding, reported, not a defect |
| Linear misspecification | Mean and nonlinear baselines; bias and range failures reported; inspectability is not adequacy |
| Post-hoc rationalization | Fidelity to the predictor and agreement with references reported separately; no causal claim from a coefficient, a grid contribution or a rule |
| **Uncertified-heavy rulebooks** — the guarantee produces rules even where held-out evidence is weak | Every rule carries its tier and ladder level; routes, per-tier coverage and fidelity, the adequacy criteria, the baselines and the permuted-consequent null are reported together; only CERTIFIED rules are called certified; UNCERTIFIED and default-route decisions are described as uncertified rule decisions, never as evidence; no tier criterion, ladder level or cut-point is tuned on validation, test or external data |
| **Transfer from fold-encoder B̂ to the full-train B̂** — rules are discovered on `B̂^cf` from five cross-fitted encoders but certified and applied with the full-train bundle, whose reconstructions may be distributed differently | Certification on the pooled validation split measures exactly this transfer; the bin shares of every predicate under `B̂^cf` and under the full-train B̂ on validation rows are reported; tiers are recomputed with the cross-fitted ensemble `B̂^ens` as a sensitivity; the 3.0.0 substrate is a named ablation |
| Positive-class rules unlikely to reach 30 matched pooled-validation anchors (about 32 core-positive studies expected among 455 at the 7 % training core prevalence; the training-split experiments produced only negative-consequent rules) | The class-coverage guarantee places a positive rule whenever a positive candidate exists; its tier shows its support; adequacy criterion 1 is reported as not met when no positive rule is CERTIFIED; no relaxation of the tier criteria. The prespecified CERTIFIED-minority label (E34: `m_i` ≥ 15 and Wilson lower bound ≥ 0.60; amendment of October 18, 2026) shows weaker positive-class evidence and counts only toward the named sensitivity criterion 1-minority; positive rules may still fail it |
| Snapped thresholds differ from raw WEDD cuts | Snapping precedes discovery and certification, so the printed rule is the tested rule; raw and snapped values and every merge are logged |
| Many rulebooks across cells and heads | One primary rulebook (primary output 2); all others prespecified, secondary and reported in full; no post-test selection of the "best" rulebook or cell |
| Variable-precision and ladder wording | Non-strict and lower-ladder rules are never described as certain; the strict subset is flagged |
| Stability versus clinical invariance | Digital transforms are controlled tests; flips are not harmless where laterality matters |
| Rulebook incompleteness | Default and uncertified routes preserved and reported with reason codes; no hand-crafted rules injected |
| Zero-inflated geometry targets (93 % zero rows in the training-split experiments) penalize squared-loss reconstructions under MAE | Secondary RMSE-based relative reduction reported beside the primary (Section 3.3); the MAE-based primary estimand and its success criterion are unchanged |
| Default route presented as safe referral | Called "no certified rule evidence" only [P5] |
| Repeated tuning on validation or external data | `validation_select` roles fixed; `validation_gate` opened once after `FROZEN_RULES.json`; locked bundles; post-freeze changes are amendments, post hoc after unblinding |
| Cloud processing of restricted data | CPE-CXR-1 limited to training-side canvases with pseudonymous keys; allowlist, ledgers and deletion; `validation_gate`, test, RSNA and MIMIC never leave the workstation (§12.5) |
| Compute budget | $200 cumulative Modal cap (PI decision recorded 2026-10-22, A7-BG-20261022-K21; HG-8 approved 2026-10-28), current-credit guard with 1.5 factor/$10 reserve and explicit storage deletion; no Colab; shortfall goes to PI before launch |
| Privacy, access and redistribution | Follow each agreement; institutional determination; public availability is not ethical exemption; per-rule traces restricted; at most six ID-free traces published |
| Citation and impact overstatement | JIF, CiteScore and index coverage separated; a Special Issue is not a quality signal; unverified provider metrics stay unverified |

**Explicitly unsupported claims:** clinically validated; radiologist-level pneumonia diagnosis; safe autonomous triage; physician-approved rulebook; certified clinical rules (tiers certify fidelity to a model's decision on held-out patients, nothing else); causal explanation; that the classifier "uses" a reconstructed feature; confirmed bacterial or viral pneumonia; validated severity; lung involvement percentage as a clinical measurement; lobar localization from image thirds; air bronchogram; first-ever method.

---

## 18. Journal-fit strategy and manuscript framing (Decisions D4 rev., D35)

### 18.1 Venue evidence

| Venue | Verified scope and indexing | Citation evidence | Requirements and fit |
|---|---|---|---|
| **Journal of Imaging** (MDPI, eISSN 2313-433X), Special Issue **"Artificial Intelligence in Medical Imaging: Innovations and Challenges"** — primary (Decision D4 rev.) | Journal: image acquisition, processing and understanding including AI and medical imaging; publisher lists Scopus, ESCI, PubMed/PMC and Ei Compendex (ESCI is not SCIE; PubMed/PMC is not MEDLINE) [J1]. Special Issue: Guest Editor Dr. Zhao Yao (Hunan University); section Medical Imaging; keywords include "explainable AI (XAI)", "computer-aided diagnosis" and "clinical decision support"; **submission deadline 29 June 2027** [J10; on October 14, 2026 a browser session showed 30 June 2027 and a reader-service fetch 29 June 2027; the earlier date is stored] | 2025 JIF 3.8, Q2, rank 18/39 in Imaging Science and Photographic Technology (announcement 25 June 2026); 2025 CiteScore 7.3, Q1, rank 41/361 in Radiology, Nuclear Medicine and Imaging (8 June 2026) [J2] | Original research with reproducible methods; Word or LaTeX; no general length limit; ethics, data and code availability, funding, conflicts, author contributions and AI-use disclosure required; APC CHF 1,800 (recheck before commitment) [J3, J4] |
| Journal of Imaging Special Issue "AI-Driven Medical Image Processing: Progress and Challenges" — fallback, **proposed, not a PI decision** | Same journal; deadline 30 November 2027 [J11] | As above | Used only if the PI decides so; recorded as a dated amendment |

The IJIGSP fallback of version 3.0.0 is dropped (D4 rev.), together with its sources J5–J9. Journal of Imaging is the evidence-supported choice; a Q2 JIF position does not by itself meet a top-tier aspiration, and a Special Issue is a submission route, not a quality signal. This is a submission-fit judgment, not a guarantee of acceptance or citations. Recheck the Special Issue page, instructions and APC at submission and archive dated provider exports for any metric used in career documentation.

### 18.2 Contribution framing

**Authors (Decision D35):** Pavlo Radiuk, Oleksander Barmak, Iurii Krak.

Working title (PI-confirmed October 14, 2026; D44): **"Designing Chest X-Ray Classifiers for Auditable Production Rules: A Spatial-Bottleneck Transition-Matrix Study with Certified Rulebooks."** Narrative: the image-processing problem; annotation and label incompatibility; the semantics-ready network and the 2×2 factorial; the typed A/B/T/S architecture with evidence tiers; exact estimation and matched baselines; internal and external reconstruction with the smallest-effect decision (H1) and the bottleneck contrast (H2); laterality, localization, exact grid attribution and Grad-CAM against a detector; the decision-span audit and controls; the primary production rulebook with its certification tiers, routes and adequacy criteria against CART, 1R and majority baselines; explicit failure modes. Emphasize opacity-related radiographic interpretation, not autonomous pneumonia diagnosis, and fidelity to the model's decision, not clinical truth. Cite each source at its actual contribution boundary (P3 for ETM, P4 for the semantic-to-symbolic sequence, P5 for typed contracts and stability, P6 for QC and external freezing; `[MRI-P2]` as an internal design precedent only); treat P5 and P6 as reviewed manuscripts unless publication metadata is verified; never reproduce placeholder identifiers. The September 2026 pilot is cited as the development-stage record behind the BAITmp-2026 conference paper, not as a result of this study.

**Extended conference paper (Decision D48).** The journal paper is an extended version of the BAITmp-2026 workshop paper "Auditing chest X-ray explanations through evidence-typed transition matrices" (P. Radiuk, O. Barmak, I. Krak; CEUR-WS), which reported the September pilot. Under MDPI's rule for extended conference papers it is cited, noted on the first page, disclosed in the cover letter with a statement of what changed, and given a new title and abstract; its copyright status is recorded before submission, and no text is reused verbatim (a QA overlap check against the conference source). The extension is substantial: the purpose-built grid network in a 2×2 factorial with the v3 reference cell, CheXpert pretraining, five seeds with cross-fitting, sealed validation and test partitions, external RSNA evaluation (MIMIC optional, D46), certified production rulebooks and the required audits. Procedure: SOP-07 and `manuscript/journal/notes/conference_extension.md`.

### 18.3 Submission checklist (assembled at S20; `docs/protocols/SOP-07_MANUSCRIPT_BUNDLE.md`)

1. CLAIM 2024, STARD-AI (for the predictive estimand) and TRIPOD+AI (for the predictors) items completed with manuscript locations [S5–S7].
2. The no-new-clinician statement; reference-standard provenance per tier; access and redistribution restrictions (PadChest-GR, RSNA, PhysioNet, CheXmask, CheXpert); the ethics determination; the limitations of report-derived and LLM-extracted labels.
3. The CPE-CXR-1 statement (which data were processed in which cloud, keyed and deleted as recorded in the ledgers) and the MIMIC status (`BLOCKED_DATA_ACCESS` or the dated extension).
4. The OSF registration identifier and the protocol tag; the amendments log; every post hoc analysis labelled as such.
5. Every numerical statement traceable to `claim_ledger.parquet` and the results freeze record (S19).
6. The primary rulebook card and table in the main text, all other rulebook cards in the supplement; at most six ID-free traces; no radiograph pixels or row keys anywhere.
7. MDPI items: selection of the Special Issue in the submission system, data and code availability (stating that CheXpert-pretrained weights and every model fine-tuned from them are not released, only their SHA-256 hashes; D49), funding, conflicts, CRediT author contributions for the three authors, AI-use disclosure, APC confirmation; anonymization where the venue requires.

---

## 19. Final checklist and source registers

### 19.1 Requirement-to-section audit

`Specified` means an actionable requirement is present; it does not mean an experiment was executed.

| Requirement | Where implemented | Status |
|---|---|---|
| Six sources re-read with page-referenced verification | §2, §19.3 | Fact sheets produced; corrections applied (§2.3) |
| Lineage, incompatible definitions and inherited-versus-project constants | §2.2–2.3 | Specified |
| `[MRI-P2]` precedent and 3.0.0 errata | §2.5 | Recorded; errata corrected in place |
| Research question, outputs (reconstruction and the production rulebook), non-claims | §1, §3 | Specified |
| Fixed-sequence co-primary H1 → H2; rulebook adequacy criteria; key secondary estimands | §3.3, §13.5 | Specified (D28, D36) |
| Typed registry with tiers, states, units, transforms, roles and display fields | §6, `registry/semantic_registry.yaml` | 75 features, 248 columns; display fields on the 66 antecedent-eligible features |
| Dataset comparison with verified counts and the three-cohort decision plus auxiliary masks; CheXpert as pretraining-only source | §0, §4 | Specified; PadChest-GR, RSNA and CheXmask mounted; MIMIC deferred (§4.6); CheXpert not yet registered |
| Standards separated by category | §5 | Specified |
| Three B tables, adapters, verify-on-mount bindings, blocked behavior | §7 | Specified |
| 2×2 factorial, grid bottleneck, CheXpert pretraining, fine-tuning, full-train and cross-fitted encoders, detector, A on one device | §8 | Specified (D22–D27, D32) |
| Transition with correct intercept, masks, nested folds, comparators; cross-fitted out-of-fold substrate | §9 | Specified (D37) |
| Required ETM with laterality-preserving policy | §10 | Specified (D17 rev.) |
| Production rulebooks: WEDD, snapping, rough sets, ladder, list learner, certification tiers, routes, legibility, baselines | §11 | Specified (D36–D39) |
| Splits, leakage firewall, external protocol, QC, cloud processing exception, sealing | §12 | Specified (D30, D21 rev.) |
| Metrics, fixed-sequence test, multiplicity, ablations, decision span, attribution, controls | §13 | Specified (D28, D29) |
| Provenance, replay boundary, blocked protocol, sharing | §14 | Specified |
| Stage graph S00–S20, acceptance tests, resources and budget | §15 | Specified; suite in `tests/` |
| Assets, rulebook cards, risks, venue and authors | §16–18 | Specified (D4 rev., D35) |
| Decision provenance | §0.2, Appendix A, Appendix B, ADR-0002, ADR-0004 | Recorded |

### 19.2 Artifact-status declaration

```yaml
specification: 4.0.0_approved_by_PI_at_HG-8_2026-10-28
supersedes: 3.0.0_never_tagged_archived_docs_history_SPECIFICATION_v3.0.0
freeze_record: signed_tag_protocol-v4.0.0_plus_embargoed_OSF_registration_Freeze_1
research_scope: retrospective_research_only
new_healthcare_professional_involvement: prohibited
selected_cxr_datasets: [padchest_gr, rsna, mimic_cxr]
active_cxr_datasets: [padchest_gr, rsna]           # mounted since 2026-09-26
deferred_cxr_datasets: [mimic_cxr]                 # BLOCKED_DATA_ACCESS, section 4.6; inclusion cut-off 2026-11-06 (D46)
pretraining_only_sources: [chexpert_v1_0]          # full-resolution release (D49); agreement read 2026-10-14; downloaded/verified 2026-10-15 (A7-EC-20261018)
auxiliary_layers: [chexmask_1_0_0]
external_policy: two_independent_frozen_tests_external_b_deferred_section_4_6
mimic_patient_sample: 2000_label_blind_hash_selected
mimic_derivatives: [mimic_cxr_jpg_2_1_0, chest_imagenome_1_0_0, ms_cxr_1_1_0]
semantic_contract: {features: 75, metadata_context_columns: 23, total_typed_B_columns: 248, antecedent_eligible_with_display_fields: 66}
cells: [cnxt_grid, cnxt_gap, rn50_grid, rn50_gap]  # cnxt_grid primary; rn50_gap the 3.0.0 comparator
reference_cells: [rn50_gap_v3ref]                 # the literal 3.0.0 encoder, ImageNet-only, seed 17 (D40)
fine_tuning_seeds: [17, 23, 42, 101, 202]          # 17 = frozen primary bundle
planned_fine_tunes: {lr_select: 12, full_train_additional: 16, crossfit: 100, total: 128, pretraining_sensitivity: 4, v3_reference: 6, grand_total: 138}
execution_environments: {workstation: gtx1080_docker_desktop_incl_chexpert_pretraining_fp32, modal: cxr_l40s_fp32_lr_select_full_train_crossfit_detector, colab: no_study_runs}   # D49, D53
cloud_processing_exception: CPE-CXR-1
modal_budget_cap_usd: 200  # A7-BG-20261018; PI decision recorded 2026-10-22 (A7-BG-20261022-K21); HG-8 approved 2026-10-28
modal_credits_only: {spend_limit_usd: 0, wave_limit: min_200_and_credits_remaining, storage_reserve_usd: 10}   # D50
freeze_markers: {PROTOCOL_TAG.json: NOT_CREATED, FROZEN_ENCODERS.json: NOT_CREATED, FROZEN_RULES.json: NOT_CREATED, FROZEN.json: NOT_CREATED}
real_dataset_artifacts:
  B_padchest_gr.parquet: NOT_CREATED                # data mounted; a train-split reference table exists only inside pilot/
  B_rsna.parquet: NOT_CREATED
  B_mimic.parquet: BLOCKED_DATA_ACCESS
  chexpert_pretrained_weights: NOT_CREATED
  encoders_full_train_and_crossfit: NOT_CREATED
  A_matrices: NOT_CREATED
  fitted_transitions: NOT_CREATED
  production_rulebooks: NOT_CREATED
  empirical_metrics: NOT_CREATED                    # pilot train-split results only in pilot/RESULTS.md
access_dependent_bindings:
  padchest_gr_raw_schema: bound_2026_09_26_remaining_verify_on_mount_items_section_7_3
  rsna_patient_crosswalk: official_mapping_mounted_verify_before_patient_analysis
  mimic_joins: verify_versions_ids_coordinates_and_terms_after_access
  mimic_age_join: optional_authorized_mimic_iv_or_age_unknown
  chexmask_joins: verify_join_keys_and_mask_resolution_per_cohort
  chexpert_agreement: read_2026_10_14_images_local_only_trunk_weights_private_modal_never_published   # D49
publication_evidence_limit: {special_issue_page: fetched_2026_10_14_browser_session, fallback_special_issue: proposed_not_PI_decision}
```

### 19.3 Primary methodological source register (SHA-256 of the reviewed files, recomputed September 24, 2026)

| ID | Bibliographic identity and reviewed artifact | Pages | SHA-256 |
|---|---|---:|---|
| **P1** | Radiuk P, Barmak O, Manziuk E, Krak I. Explainable Deep Learning: A Visual Analytics Approach with Transition Matrices. *Mathematics* 2024;12(7):1024. DOI 10.3390/math12071024. `sources/01_Explainable-deep-learning.pdf` | 32 | `6fe241d84e8773c98eff3638d013fcbd5cf74f1fc99a02c5619c1219c1910881` |
| **P2** | Barmak O, Krak I, Yakovlev S, Manziuk E, Radiuk P, Kuznetsov V. Toward explainable deep learning in healthcare through transition matrix and user-friendly features. *Front Artif Intell* 2024;7:1482141. DOI 10.3389/frai.2024.1482141. `sources/02_Toward-explainable-deep-learning.pdf` | 13 | `4f85cb7b197a6a0526600854d58fec39383594a75a3dec088c5b8a999329fb4d` |
| **P3** | Radiuk P, Barmak O, Bedratyuk L, Krak I. Equivariant Transition Matrices for Explainable Deep Learning: A Lie Group Linearization Approach. Reviewed: author manuscript (main text February 16, 2026; supplement April 4, 2026). Published: *Mach Learn Knowl Extr* 2026;8(4):92, DOI 10.3390/make8040092 (Crossref, issued 2026-04-06); the published text was not compared. `sources/03_Equivariant-transition-matrices.pdf` | 37 | `dfa48d7625616f3ce58c74afadbbfa73080f2c2aa7e59cd5286eadc4d6727a33` |
| **P4** | Radiuk P, Barmak O, Krak I. SEMTRA: Global Semantic Transition and Rough-Set Rules for Auditable Post-Hoc Explainability. *Mach Learn Knowl Extr* 2026;8(7):181. DOI 10.3390/make8070181 (published 2026-06-29). `sources/04_SEMTRA.pdf` | 43 | `9995c16297235af37526da29699afc6addb2ded824657035e40ce2aee0a140e0` |
| **P5** | Radiuk P, Barmak O, Klymenko L, Krak I. CARDIA-X: Global Semantic Transition and Rough-Set Rules for Auditable Post-hoc Electrocardiographic Explainability. Author manuscript submitted to *AI* (MDPI), version September 6, 2026. `sources/05_CARDIA-X.pdf` | 60 | `5f4d7a9b0d8f11c667d8d9ffe54514557689bd7236519c7b280820991ce0798e` |
| **P6** | Radiuk P, Barmak O, Krak I. Explainable Deep Learning for Cardiac MRI: Transition-Matrix Semantics and Auditable Production Rules. Author manuscript, version September 2, 2026. `sources/06_XAI-CRI.pdf` | 28 | `ca42613d853f8b22e8fe1f25f6d2fba9762f2d9c97d94bbf778f8ef9b3474210` |

### 19.4 Dataset primary sources

- **D1** PadChest-GR official resource and access form: https://bimcv.cipf.es/bimcv-projects/padchest-gr/
- **D2** de Castro DC et al. PadChest-GR: A Bilingual Chest X-Ray Dataset for Grounded Radiology Report Generation. *NEJM AI* 2025;2(7), DOI 10.1056/AIdbp2401120; author manuscript v2 (3 September 2025) https://arxiv.org/html/2411.05085v2 (annotation instructions, splits, appendix tables A.1, B.1, E.1)
- **D3** PadChest Dataset Research Use Agreement: https://bimcv.cipf.es/bimcv-projects/padchest/padchest-dataset-research-use-agreement/ (clauses 4–7 re-read October 14, 2026: no clause on storage location or cloud processing; see G2)
- **D4** RSNA Pneumonia Detection Challenge 2018 official page with dataset description, images, annotations, the RSNA-to-NIH mapping and the terms of use: https://www.rsna.org/rsnai/ai-image-challenge/rsna-pneumonia-detection-challenge-2018
- **D5** Shih G et al. Augmenting the National Institutes of Health Chest Radiograph Dataset with Expert Annotations of Possible Pneumonia. *Radiol Artif Intell* 2019;1(1):e180041, DOI 10.1148/ryai.2019180041
- **D6** CheXpert: Irvin J et al. CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. *Proc AAAI Conf Artif Intell* 2019;33:590–597, DOI 10.1609/aaai.v33i01.3301590; dataset DOI 10.71718/y7pj-4v93. The full-resolution CheXpert-v1.0 release is the pretraining source of Decisions D25 and D49; the AIMI page, read October 14, 2026, no longer distributes CheXpert-v1.0-small: https://stanfordmlgroup.github.io/competitions/chexpert/ ; https://aimi.stanford.edu/datasets/chexpert-chest-x-rays
- **D7** CheXpert Plus: https://aimi.stanford.edu/datasets/chexpert-plus ; arXiv 2405.19538
- **D8** MIMIC-CXR 2.1.0: https://physionet.org/content/mimic-cxr/2.1.0/ ; Johnson AEW et al. *Sci Data* 2019;6:317, DOI 10.1038/s41597-019-0322-0
- **D9** MIMIC-CXR-JPG 2.1.0: https://physionet.org/content/mimic-cxr-jpg/2.1.0/ (page re-verified October 14, 2026: download by `wget` for credentialed users; PhysioNet Credentialed Health Data License 1.5.0); Johnson AEW et al. arXiv 1901.07042 (split sizes)
- **D10** VinDr-CXR 1.0.0: https://physionet.org/content/vindr-cxr/1.0.0/
- **D11** Nguyen HQ et al. VinDr-CXR. *Sci Data* 2022;9:429, DOI 10.1038/s41597-022-01498-w
- **D12** Chest ImaGenome 1.0.0: https://physionet.org/content/chest-imagenome/1.0.0/
- **D13** MS-CXR 1.1.0: https://physionet.org/content/ms-cxr/1.1.0/
- **D14** CheXmask Database 1.0.0 (CC BY 4.0): https://physionet.org/content/chexmask-cxr-segmentation-data/1.0.0/ ; Gaggion N et al. CheXmask: a large-scale dataset of anatomical segmentation masks for multi-center chest x-ray images. *Sci Data* 2024;11:511
- **D15** MIMIC-IV documentation for the age and sex linkage (`hosp.patients`, `cxr` module): https://mimic.mit.edu/docs/iv/
- **D16** Irvin J, Rajpurkar P, Ko M, et al. CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. *Proc AAAI Conf Artif Intell* 2019;33(01):590–597, DOI 10.1609/aaai.v33i01.3301590 (bibliographic citation added in version 4.0.0; the U-Ignore policy name follows this paper; not re-fetched)
- **D17** Smit A, Jain S, Rajpurkar P, Pareek A, Ng AY, Lungren MP. Combining Automatic Labelers and Expert Annotations for Accurate Radiology Report Labeling Using BERT (CheXbert). In: *Proc 2020 Conf Empirical Methods in Natural Language Processing (EMNLP)*. ACL; 2020:1500–1519, DOI 10.18653/v1/2020.emnlp-main.117 (metadata checked against Crossref on October 14, 2026)

### 19.5 Standards and reporting sources

- **S1** Bankier AA et al. Fleischner Society: Glossary of Terms for Thoracic Imaging. *Radiology* 2024;310(2):e232558, DOI 10.1148/radiol.232558
- **S2** Ellis SM, Flower C. The WHO Manual of Diagnostic Imaging: Radiographic Anatomy and Interpretation of the Chest and the Pulmonary System. WHO, 2006, ISBN 9241546778 (NLM 101298267; WHO page dated 16 June 2012)
- **S3** WHO Pneumonia Vaccine Trial Investigators' Group. Standardization of interpretation of chest radiographs for the diagnosis of pneumonia in children. WHO/V&B/01.35, 2001. https://iris.who.int/handle/10665/66956
- **S4** Batra K et al. ACR Appropriateness Criteria® Acute Respiratory Illness in Immunocompetent Patients: 2024 Update. *J Am Coll Radiol* 2025;22(5):S14–S35, DOI 10.1016/j.jacr.2025.02.014; narrative https://acsearch.acr.org/docs/69446/Narrative/
- **S5** Tejani AS et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. *Radiol Artif Intell* 2024;6(4):e240300, DOI 10.1148/ryai.240300
- **S6** Sounderajah V et al. The STARD-AI reporting guideline for diagnostic accuracy studies using artificial intelligence. *Nat Med* 2025;31(10):3283–3289, DOI 10.1038/s41591-025-03953-8; Author Correction *Nat Med* 2026;32(9):3493, DOI 10.1038/s41591-026-04570-9
- **S7** Collins GS et al. TRIPOD+AI statement. *BMJ* 2024;385:e078378, DOI 10.1136/bmj-2023-078378
- **S8** Vasey B et al. DECIDE-AI. *Nat Med* 2022;28:924–933, DOI 10.1038/s41591-022-01772-9

### 19.6 Journal evidence sources

- **J1** https://www.mdpi.com/journal/jimaging/about ; **J2** https://www.mdpi.com/about/announcements/17195 (JIF, 25 June 2026) and https://www.mdpi.com/about/announcements/16864 (CiteScore, 8 June 2026) ; **J3** https://www.mdpi.com/journal/jimaging/instructions ; **J4** https://www.mdpi.com/journal/jimaging/apc (J1–J4 confirmed through a reader proxy on September 24, 2026; MDPI blocks direct fetches)
- **J5–J9** withdrawn with the IJIGSP fallback (Decision D4 rev.); listed in `docs/history/SPECIFICATION_v3.0.0.md`
- **J10** Special Issue "Artificial Intelligence in Medical Imaging: Innovations and Challenges": https://www.mdpi.com/journal/jimaging/special_issues/G2EO0433XF (fetched October 14, 2026 through a browser session: Guest Editor, section, keywords, deadline 30 June 2027; a reader-service fetch the same day showed 29 June 2027, which is stored)
- **J11** Special Issue "AI-Driven Medical Image Processing: Progress and Challenges": https://www.mdpi.com/journal/jimaging/special_issues/D86F7USWR7 (deadline 30 November 2027 as recorded in ADR-0004; proposed fallback, not a PI decision)

### 19.7 Implementation documentation

- **M1** torchvision ResNet-50 and `ResNet50_Weights.IMAGENET1K_V2`: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet50.html
- **M2** torchvision Faster R-CNN ResNet-50 FPN builder and `FasterRCNN` base-class defaults: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn.html
- **M3** SciPy LSQR: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lsqr.html
- **M4** HybridGNet segmentation (CheXmask method): Gaggion N et al. *IEEE Trans Med Imaging* 2023;42(2):546–556
- **M5** Liu Z, Mao H, Wu C-Y, Feichtenhofer C, Darrell T, Xie S. A ConvNet for the 2020s. *Proc IEEE/CVF CVPR* 2022:11976–11986; arXiv 2201.03545 (bibliographic citation; not re-fetched)
- **M6** torchvision ConvNeXt-Tiny and `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`: https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.convnext_tiny.html (weight-file hash pinned in `configs/v4/models.yaml`)
- **M7** Selvaraju RR et al. Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *Proc IEEE ICCV* 2017:618–626, DOI 10.1109/ICCV.2017.74 (bibliographic citation; not re-fetched)
- **M8** Modal documentation and pricing: https://modal.com/docs and https://modal.com/pricing (rates snapshot of October 14, 2026 recorded in `configs/v4/cloud.yaml`; workspace and usage facts read from the account on October 14, 2026, ADR-0004; re-read before each wave)
- **M9** Google Colab: https://colab.research.google.com (AI Pro runtime list read from the account on October 14, 2026, ADR-0004: T4, L4, A100, G4, TPU v5e/v6e; H100 requires AI Ultra); since Decision D49 a synthetic sandbox only (400 compute units on October 14, 2026), (D53 assigned S08 and the bridge to L4; withdrawn late 18 October). Google Colab CLI (`google-colab-cli`, released June 2026; Linux and macOS)

### 19.8 Governance sources

- **G1** PhysioNet notice of September 24, 2025 on the use of credentialed data with cloud services, read with the PhysioNet Credentialed Health Data Use Agreement 1.5.0 (verified October 14, 2026); basis of "MIMIC never in any cloud" (§12.5)
- **G2** PadChest Dataset Research Use Agreement, clauses 4–7 (D3; verified October 14, 2026): no clause on storage location or cloud processing; basis of the CPE-CXR-1 reading (§12.5)
- **G3** OSF Registries: https://osf.io/registries (embargoed registration of Freeze 1; not yet created)
- **G4** ADR-0004 (`docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md`) and the operating procedures `docs/protocols/SOP-01`–`SOP-07`

---

## Appendix A. Design-interview record (September 24, 2026)

Each question was put with options and a recommended default; the principal investigator's answer is binding and mapped to a ledger identifier in Section 0.2. Answers revised by version 4.0.0 are marked "rev. v4" in the ledger; the version 4.0.0 interview is Appendix B.

| Question | Options offered | Answer | Ledger |
|---|---|---|---|
| Q1 Cohort scope | all three required; PadChest-GR + RSNA with MIMIC optional; PadChest-GR + MIMIC; re-open | All three required | D1 |
| Q2 Data held today | PadChest-GR; RSNA package; MIMIC-CXR-JPG; ImaGenome and MS-CXR | To be inventoried later (status October 14, 2026: PadChest-GR, RSNA with the NIH mapping and CheXmask mounted since September 26, 2026; MIMIC deferred, §4.6) | D2 |
| Q3 Compute | CPU-only; single GPU 8–24 GB; multi-GPU; cloud | Single GPU 8–24 GB | D3 |
| Q4 Venue | Journal of Imaging; IJIGSP; higher-tier imaging venue; undecided | Journal of Imaging | D4 |
| Q5 Predictor design | multi-label with audited core head (recommended); single-task core union; broadened opacity family; two audited heads | Multi-label, core head audited | D5 |
| Q6 Primary semantic family | geometry primary with laterality key secondary (recommended); geometry only; anatomical labels primary; co-primary | Geometry primary, laterality key secondary | D6 |
| Q7 Lung masks | admit as secondary algorithmic tier (recommended); keep ban; admit as primary; QC and side only | Admit as secondary tier | D7 |
| Q8 Negative evidence | released negatives + normal studies, tiered (recommended); whitelist only; released negatives only; inventory absence | Released negatives + normal studies, tiered | D8 |
| Q9 Encoder | ResNet-50 IMAGENET1K_V2 (recommended); DenseNet-121; both | ResNet-50 | D9 |
| Q10 Detector | required secondary (recommended); optional; drop | Required secondary output | D10 |
| Q11 Rule tier | variable precision β = 0.10 primary with strict flagged and gate 0.75 on 30 anchors (recommended); strict primary; τ = 0.80 rules; two co-primary | Variable precision primary | D11 |
| Q12 Primary test | superiority plus 10 % smallest effect (recommended); superiority only; linearity primary; rulebook primary | Superiority plus smallest effect | D12 |
| Q13 Rule consequent | d_model primary with label companion (recommended); label primary; both | d_model primary | D13 |
| Q14 Auxiliary heads | all categories ≥ 100 positives (recommended); thoracic only; core plus six fixed | All categories ≥ 100 positive training studies | D14 |
| Q15 WEDD | P4 Gaussian + P5 stability gate (recommended); P5 uniform; entropy-only primary | P4 Gaussian + stability gate | D15 |
| Q16 External laterality reference | mask-assigned side as algorithmic tier (recommended); internal only; image-half | Mask-assigned side | D16 |
| Q17 ETM | optional minimal preregistered (recommended); required; defer; expanded | Optional minimal | D17 |
| Q18 Runtime | Linux/WSL2 + uv + optional Docker (recommended); Windows native; conda; HPC Apptainer | Linux/WSL2, uv, optional Docker | D18 |
| Q19 Deliverables | spec + registry/configs + test skeletons (recommended); spec only; spec + executable kernels | Spec + registry/configs + test skeletons | D19 |
| Q20 File plan | replace SPECIFICATION.md and refresh README/CONTEXT/ADR (recommended); new file beside v2; move drafts | Replace in place | D20 |
| Q21 Preregistration | OSF/Zenodo registration (recommended); git tag only; none | Git tag freeze only | D21 |
| Q22 Shared understanding | confirmed; confirmed with notes; not yet | Confirmed, proceed to drafting | — |

---

## Appendix B. Version 4.0.0 design record (October 14, 2026)

Questions 1–20 were settled in a structured design interview with the principal investigator on October 14, 2026, each put with options and a recommended default; item 21 records the PI's production-rule instruction of the same day, and item 22 the PI's second round of answers later that day. The binding answers are mapped to ADR-0004 decisions and ledger identifiers (Section 0.2); the options offered are not reproduced here.

| Question | Topic | Binding answer | Notes | ADR-0004 / ledger |
|---|---|---|---|---|
| Q1 | Design basis | Version 4.0.0 with a purpose-built, semantics-ready network as the primary audited model; the 3.0.0 encoder kept as comparator | Re-asked after a clarification | 1 / D22 |
| Q2 | Venue | *Journal of Imaging* Special Issue "Artificial Intelligence in Medical Imaging: Innovations and Challenges" | Chosen after the PI asked the agent to review all open *Journal of Imaging* Special Issues; the fallback Special Issue is the agent's proposal, not a PI decision | 2 / D4 rev. |
| Q3 | Bottleneck | Spatial grid | — | 4 / D24 |
| Q4 | Backbone | ConvNeXt-Tiny | The agent flagged that changing backbone and bottleneck together would confound any comparison with the 3.0.0 encoder | 3 / D23 |
| Q5 | Model set | 2×2 factorial of backbones and bottlenecks | Resolves the confound flagged at Q4 | 3 / D23 |
| Q6 | Fitting design | Full-train encoders plus a cross-fit check | Later extended by item 21b (rule substrate) | 7 / D27 |
| Q7 | Pretraining | CheXpert | Pretraining-only source | 5 / D25 |
| Q8 | Seeds | Five seeds for all cells | — | 6 / D26 |
| Q9 | Hypotheses | Fixed-sequence H1 → H2 | — | 8 / D28 |
| Q10 | Audits | All four: decision span, exact grid attribution with Grad-CAM, randomization and permutation controls, ETM; detector kept | — | 9 / D29, D17 rev. |
| Q11 | Cloud data | Training-side data only (CPE-CXR-1) | — | 10 / D30 |
| Q12 | Colab role | CheXpert pretraining plus a synthetic sandbox | Superseded by item 24a (synthetic sandbox only), then by item 27a (S08 on the L4 plus the sandbox) | 11 / D31 |
| Q13 | Budget | $250 cumulative cap | Item 24b adds the credits-only rule; item 27a lowers the cap to $100 | 11 / D31 |
| Q14 | MIMIC | Inclusion cut-off 28 February 2027 | Superseded by item 23b (6 November 2026) | 13 / D1 rev. via §4.6 |
| Q15 | Freeze | Signed tag plus embargoed OSF registration | — | 14 / D21 rev. |
| Q16 | Repository | New package `cxr_audit`; `pilot/` frozen | — | 15 / D33 |
| Q17 | Documentation | Protocols and knowledge base plus a code scaffold | — | 15 / D20 rev., D33 |
| Q18 | GPU sharing | The MRI project first; X-ray GPU jobs at night (since D54: at any hour with power unless the MRI project needs the GPU) | — | 11 / D31 |
| Q19 | Scheduling | No dated obligations: "do not store any specific date obligations for now … as soon as everything is ready, we proceed with each sequential step without delay" | Only external dates are stored (Special Issue deadline, MIMIC cut-off); amended by item 23a (submission target 30 November 2026) | 16 / D34 |
| Q20 | Authors | Pavlo Radiuk, Oleksander Barmak, Iurii Krak | — | 17 / D35 |

**Facts recorded from the accounts, not put as questions (October 14, 2026).** Modal: workspace `radiukp` (owner), CLI token valid, image builder 2025.06; October 2026 metered usage $94.06, of which $48.09 L40S time and $38.14 volumes, fully covered by credits; environment `cxr` created October 14, 2026. Google Colab (AI Pro): runtimes T4, L4, A100, G4 (RTX PRO 6000 Blackwell) and TPU v5e/v6e; H100 requires AI Ultra.

**Item 21: the production-rule instruction (after the interview, October 14, 2026).** The PI's words: "Insist on producing a legible rulebook. Make sure that the whole specification, v4, truly produces the necessary rulebook, and make every possible effort to adjust everything to produce the required rules. Make all necessary modifications, clarifications, and improvements to make this as explicit and transparent as possible. The goal here is to produce production rules."

*Agent's objection.* Tuning thresholds, gates or data choices on the data until rules appear would invalidate certification, because the rules would then be fitted to the evidence meant to certify them. The agent proposed instead to guarantee that a rulebook is always produced and to carry honesty in prespecified certification tiers. The PI accepted the objection and chose the recommended option in each of the four follow-up questions:

| Item | Question | Answer (recommended option) | Ledger |
|---|---|---|---|
| 21a | Rule form | An ordered decision list of positive-form IF–THEN rules ending in a default rule; candidates from variable-precision rough sets on the ladder L1–L3; a deterministic sequential-covering list learner with a class-coverage guarantee; certification tiers on held-out patients; routes by tier; adequacy criteria reported as met or not met, with CART, 1R and majority baselines | D36 |
| 21b | Rule data | Discovery on the cross-fitted out-of-fold train rows; certification on the pooled validation split with the full-train seed-17 bundle; test as the final evaluation of frozen, tier-labelled rulebooks; amends revision R1 | D37 |
| 21c | Rule scope | Core-head rulebooks in all four cells; one per auxiliary head in `cnxt_grid`; the label and measured-B oracle companions as ordered lists; antecedents never restate the consequent | D38 |
| 21d | Legibility | At most 12 rules plus the default and 3 conditions per rule; registry display names and units; cut-points snapped before certification; sentence, Boolean form, tier, ladder level and statistics per rule; `rulebook.json`, `rulebook.md`, a LaTeX table and a one-page card; byte-identical outputs | D39 |

*Refinements recorded later the same day by the coordinating agent.* The class-coverage guarantee appends the best positive candidate when the list is below the cap and replaces the last rule added when the list is at the cap (ADR-0004 decision 18 as updated). The per-rule example trace of D39 is reconciled with the PI decision of September 30, 2026 (at most six ID-free traces in a publication): per-rule traces stay in the restricted canonical `rulebook.json`, and published cards and tables show aggregate statistics with at most six traces in total (§11.10, §14.5); the PI confirmed this reconciliation in item 22b.

**Item 22: second round (October 14, 2026, later the same day).** The PI answered the open points of the agent's report and a four-question interview on the CheXpert pretraining settings, choosing the recommended option each time:

| Item | Question | Answer | Ledger |
|---|---|---|---|
| 22a | The v4 comparator `rn50_gap` is CheXpert-pretrained, so it is not the pilot's encoder | Add the literal 3.0.0 encoder (ImageNet-only ResNet-50, GAP) as the reference cell `rn50_gap_v3ref`: seed 17, one full-train and five cross-fitted fits (6 fine-tunes, about $4) | D40 |
| 22b | Published example cases | Per-rule example traces only in the restricted `rulebook.json`; at most six ID-free traces in the paper, per the PI decision of September 30, 2026 | D41 |
| 22c | CheXmask features in rules | Kept out of the primary rules; used only in the named sensitivity analysis | D42 |
| 22d | Pretraining optimizer, schedule and length | AdamW 1e-4, weight decay 1e-4, effective batch 64, 5 % warm-up then cosine decay, 3 epochs; one recipe for both backbones | D43 |
| 22e | Pretraining checkpoint | The last epoch; CheXpert validation scored for reporting and a sanity floor (mean AUROC ≥ 0.80 over the five competition observations), never for selection | D43 |
| 22f | Pretraining augmentation | Intensity only, as in fine-tuning; no geometric transforms and no flips | D43 |
| 22g | Colab budget | At most 100 compute units for S05 | D43 |
| 22h | Smaller defaults | Confirmed: Modal 4 CPU / 16 GiB and the other container settings of SOP-01 §3.2, safety factor 1.5, $40 storage reserve, ConvNeXt stochastic depth 0.1, CART minimum leaf 20, the working title | D44 |

*Operational record, not a protocol decision.* On the PI's instruction ("I do not want to store them"), the MRI project's Modal volumes `tmmri-neural-cache` and `tmmri-neural-runs` (environment `main`) were deleted on October 14, 2026, after the agent verified that every file existed on the workstation (all 2,736 run files already mirrored; the 99 cache files exported to the MRI project's `outputs/cloud/`). Modal billing was $0 in every month from October 2025 to September 2026; October 2026 usage was covered by credits.

**Item 23: third round (October 14, 2026, later the same day).**

| Item | Question | Answer | Ledger |
|---|---|---|---|
| 23a | Dates | "We are tight with the dates": submission no later than 30 November 2026. Asked what gives way under pressure, the PI chose "Full scope; date may slip" | D45 |
| 23b | MIMIC | "Save the MIMIC for this paper, but make it optional. If you receive the MIMIC dataset on time, we will process it and will include the results in this paper. If there is a delay with the MIMIC, we will postpone it to Paper 2." The agent set "on time" to access by 6 November 2026 and S18 finished before S19 | D46 |
| 23c | Pixel figures | "Let it be as you propose": pixel-free Figures 5 and 12 | D47 |
| 23d | Conference paper | MDPI's extended-conference-paper rule applies to the BAITmp-2026 paper | D48 |

The Special Issue deadline is stored as 29 June 2027, the date the live page showed through a reader service; a browser session the same morning had shown 30 June 2027.

**Item 24: fourth round (October 14, 2026, later the same day).** Facts checked that day:
- The Stanford AIMI portal (https://aimi.stanford.edu/datasets/chexpert-chest-x-rays) offers only the full CheXpert-v1.0 release (`CheXpert-v1.0.zip`, 471 GB); the downsampled `CheXpert-v1.0-small` is no longer distributed. The page shows the dataset DOI 10.71718/y7pj-4v93.
- The CheXpert Research Use Agreement allows "a verbatim copy … for personal, non-commercial research use"; it forbids distributing, publishing or reproducing the data to others and sharing the download link, and says "You must not modify … or create derivative works". It does not mention cloud services or model weights.
- Modal: $120.00 of credits ($98.52 from a K-Dense grant valid to April 30, 2027; $21.48 of goodwill credit expiring October 31, 2026); dashboard usage limit $120 and spend limit $0. Colab: 400 compute units available.

| Item | Question | Answer | Ledger |
|---|---|---|---|
| 24a | Where CheXpert and the pretrained weights may be held, given the agreement | "Local only; don't wait": CheXpert images and canvases stay on the workstation; S05 runs on the GTX 1080 in strict FP32 from the full-resolution release; the trunk weights go to the private Modal workspace without waiting for Stanford, whose written confirmation is requested for the record; CheXpert-pretrained weights and every model fine-tuned from them are never published (SHA-256 hashes only); Colab becomes a synthetic sandbox; HG-4 and HG-11 lapse. Supersedes Q12 and item 22g | D49 |
| 24b | Modal billing | "Ensure that no additional charges are billed to my Modal account": every wave within the $250 cap and the credits remaining, spend limit kept at $0, storage reserve $10 (supersedes the $40 of item 22h), and a PI decision before any wave that the credits cannot cover | D50 |

The PI's reading that the trained trunk weights are not the Dataset is a governance decision, not a legal determination; the email to Stanford AIMI (__PIXTRA_CONTACT_C38CB8335607__) seeks written confirmation for the record.

**Item 25: the downloaded release (October 14, 2026, evening).** Facts checked that evening: the portal's download is an Azure container holding four batch zips (`CheXpert-v1.0 batch 1 (validate & csv).zip` with the validation images, `valid.csv` and `train.csv`; batches 2–4 with the train images), the label files `train_cheXbert.csv` and `train_visualCheXbert.csv`, and a README that recommends the CheXbert labels over the CheXpert-labeler labels. `train.csv` and `train_cheXbert.csv` both code 1/0/−1/blank; `train_visualCheXbert.csv` is binary.

| Item | Question | Answer | Ledger |
|---|---|---|---|
| 25a | Which training labels S05 uses (the release ships three sets) | "CheXbert (Recommended)": `train_cheXbert.csv`; the 14 observations, U-Ignore and blank masking unchanged | D51 |

**Item 26: blank labels (October 15, 2026).** Facts measured that day on the downloaded release (`scripts/data/verify_chexpert_release.py`, aggregates only): with blanks masked, the CheXbert labels give `No Finding` 21,124 positives and no negatives, Atelectasis 33,862 positives and 730 negatives, and Pleural Other 3,959 and 138. Irvin et al. [D16] train on labels that are "either 0 (negative), 1 (positive), or u (uncertain)": blanks count as negatives and only u is masked.

| Item | Question | Answer | Ledger |
|---|---|---|---|
| 26a | How S05 treats blank (not-mentioned) CheXbert labels | "Blanks as negatives (Recommended)": blank → 0, −1 masked (U-Ignore), pretraining only; study endpoints unchanged | D52 |

**Item 27: compute split (October 16, 2026).** The PI asked to spend at most about $100 on Modal and to run the rest on Google Colab. Facts checked that day: the all-Modal projection is about $160 (SOP-01 §3.8) against $120.00 of credits, of which $21.48 expires on October 31, 2026; Colab AI Pro offers the L4 (sm_89, about 30 TFLOPS in strict FP32), the A100 (about 19.5) and the T4 (about 8); community measurements put the L4 at about 1.7 compute units per hour (March 2026), older ones near 4.8, and Google publishes no rate table. The agent recommended running all fine-tuning on one GPU type (the Colab L4) with Modal on standby, because a split puts a hardware difference inside at least one reported comparison.

| Item | Question | Answer | Ledger |
|---|---|---|---|
| 27a | How fine-tuning is split between Modal and Colab | "Split: ≤ $100 Modal, rest Colab": Modal cap $100; the full-train encoders (S06, S07) and the detector (S09) on the L40S; the cross-fitted encoders (S08) on the Colab L4; the hardware difference stated as a limitation. The hardware bridge (4 fits) is the PI's proposal, retained in the review draft on 16 October 2026; the old A7 approval is held and HG-7/HG-8 remain open | D53 |
| 27b | Whether the MRI project still needs the shared Modal credits before 30 November 2026 | "No, MRI needs none" | D53 |

**Item 28: local compute under power cuts (October 17, 2026).** The PI reported daily attacks and power cuts (the PI's queue line had a 3-hour cut that day; up to about 8 hours a day without power is possible) and asked to start the workstation experiments well before 22 October, with time to prepare and buffers for outages. Facts checked that day: S05 saved a checkpoint only at each epoch end (about 2 GTX-1080 hours for a ConvNeXt-Tiny epoch [PROJECTED]); the remaining workstation GPU work is bound to the workstation by D49, D30 and D32; Colab's settings on the PI's account show no AI-hiding option, and the Colab FAQ documents none. The agent recommended the four options below.

| Item | Question | Answer | Ledger |
|---|---|---|---|
| 28a | May S05 start before Freeze 1, once the PI approves only its recipe? | "Yes, after a recipe lock" | D54 |
| 28b | When may the X-ray work use the GTX 1080 until it is done? | "Any hour with power" (unless the MRI project needs it) | D54 |
| 28c | What backup power the workstation has | "None" | D54 |
| 28d | How HG-4 closes without an AI-hiding option | "Replace with a use rule": Colab CLI only (else a code-only notebook), Gemini never invoked, route ledgered | D54 |

**Item 29: risk-mitigation decisions after S05a (October 18, 2026).** After S05a completed and the risk review of the same day, the PI chose every item of a structured interview; the shared record is `docs/knowledge_base/MITIGATION_PLAN_2026-10-18.md`, whose §3.4 lists the scientific items below. They take effect through the amendment rows of October 18, 2026 and the PI's single A7 approval (HG-7/HG-8); the operational items of that record (code streams, integration, backups, cloud measurements) are not protocol decisions. The questions put are not reproduced here.

| Item | Topic | Decision (record §3.4) | Ledger |
|---|---|---|---|
| 29a | Precision of H1 | A simulation of H1's precision from the pilot's saved results (read only) at the v4 test size, added as design justification (§3.6) | D55 |
| 29b | H1 and a weaker claim | H1 unchanged (95 % lower bound of ρ(`cnxt_grid`) > 0.10); a new key secondary estimand, lower bound of ρ(`cnxt_grid`) > 0, in the existing BH family (F6) | D55 |
| 29c | Positive-class rules below 30 matched anchors | A prespecified CERTIFIED-minority label for the positive consequent class only (`m_i` ≥ 15 and Wilson lower bound ≥ 0.60), shown as weaker evidence and counted only toward a named sensitivity version of adequacy criterion 1; E29 and the primary criterion unchanged | D55 |
| 29d | Hardware bridge | Kept: four seed-17 L4 fits (HG-8) [superseded later the same day by item 29g: struck] | D53, D55 |
| 29e | MIMIC | Moves to the follow-up paper now (`BLOCKED_DATA_ACCESS`; the PhysioNet application is under review); reversible if access arrives by 6 November 2026 [quote aligned to D46; PI DECISION 2026-10-22; A7-SCI-20261022-K33; HG-8 approved 2026-10-28]; no S18 code meanwhile | D46, D55 |
| 29f | What gives way if results are late | Only W2b (the four pretraining-sensitivity fine-tunes) is deferrable: if S19 for H1, H2 and the key secondary estimands is not complete by 20 November 2026, W2b moves to the first revision of the same paper; the decision-9 audits stay required; otherwise scope wins and the date moves *[cross-reference added 2026-10-25: if only W2b is late on 20 November 2026, it moves to the first revision automatically, on the date alone (§15 deferral rule; PI DECISION 2026-10-23, item 1.2 of the FINAL record 20261023-1243; A7-SCI-20261023-R04W2B; HG-8 approved 2026-10-28)]* | D45, D55 |
| 29g | Where S08 runs, and the hardware bridge (PI, late on October 18, 2026) | "All right, let's move S08 back to Modal again." S08 (the 100 cross-fitted fine-tunes and the 5 v3-reference folds) on the Modal L40S with the same image, recipe and strict FP32 as S06 and S07; the hardware bridge struck, because every fine-tune runs on the L40S; Colab runs no study fits. The budget decisions of the same message (Modal cap, no MRI reservation, storage) are recorded in their own rows | D53, D55 |

---

**End of specification.** All empirical claims remain conditional on executing the frozen pipeline with authorized data on the declared hardware. The required outcome is a reproducible and falsifiable audit that always delivers the prespecified production rulebooks with their certification tiers, and that reports explicit ineligibility, non-estimability or lack of certification wherever the evidence does not support a feature, class, rule or route.
