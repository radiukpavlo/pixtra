# ADR-0004: Version 4.0.0 design decisions from the October 14, 2026 interview

**Status:** accepted by the principal investigator (PI) on 2026-10-14; binding for `SPECIFICATION.md` 4.0.0.
**Supersedes:** the v3.0.0 values of decisions D3, D4, D5, D9, D17, D18, D20 and D21 (ADR-0002) where they conflict with this record. Every other v3.0.0 decision (cohorts, registry, estimand definitions, rule policy, statistics, sealing) carries over unchanged.

## Context

- `SPECIFICATION.md` 3.0.0 was never tagged. No `protocol-v3.0.0` tag exists, and every amendment row says "pending at M0". The PadChest-GR `validation_select`, `validation_gate` and `test` partitions, RSNA and MIMIC have never been unblinded. The only executed experiments are the September pilot on the PadChest-GR train split (`pilot/`).
- The pilot showed four things:
  - The pooled 2048-d ResNet-50 vector "does not encode position". The primary geometry estimand was ρ = −0.043 (−0.074, −0.015), and the primary geometry rulebook was empty in every fold under the amended gate.
  - Fit-row diagnostics are grossly optimistic: core-head AUROC was 0.997 on encoder-training rows versus 0.780 held out.
  - With ImageNet initialization and 3,185 training studies, the classifier is modest.
  - The full mandatory v3 compute fits in about 7–12 GTX-1080 hours.
- The PI asked for the following:
  - develop network semantics: design the whole neural architecture and extract every needed feature from the model, following the sister project's MRI Paper 2 design (`__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-mri\docs\NEURAL_ENCODER_EXPERIMENT_PROTOCOL.md`, specified there but not yet executed);
  - use Modal and Google Colab (AI Pro) alongside the local workstation;
  - restructure the repository for the definitive journal paper;
  - fully document the protocols.
- Two questions were answered from the code and the accounts rather than put to the PI:
  - **Modal:** workspace `radiukp` (owner), CLI token valid, image builder 2025.06. The MRI project used about $94 in October 2026: $48 of L40S time, CPU and memory, and $38 for its two volumes. Credits covered all of it.
  - **Colab:** the AI Pro runtime offers T4, L4, A100, G4 (RTX PRO 6000 Blackwell) and TPU v5e/v6e. H100 needs AI Ultra.

## Decisions (D-numbers continue the v3 ledger; "rev." marks a revised v3 decision)

1. **Design basis (D22).**
   - `SPECIFICATION.md` 4.0.0 replaces 3.0.0 in place; 3.0.0 is archived as `docs/history/SPECIFICATION_v3.0.0.md`.
   - A purpose-built, semantics-ready network is the primary audited model. The v3 encoder (ResNet-50, global average pooling, linear head) is retained as a mandatory comparator, so the pilot's negative finding is also tested on sealed data.
   - Cohorts, partitions, registry, the primary estimand ρ (§3.3 of v3), the rule policy, the statistics and sealing carry over from v3.
   - The v4 changes are pilot-informed, made on train-split data only, and therefore not post hoc.
2. **Venue (D4 rev.).**
   - Target: *Journal of Imaging* (MDPI, ISSN 2313-433X), Special Issue **"Artificial Intelligence in Medical Imaging: Innovations and Challenges"**. Guest Editor: Dr. Zhao Yao, Hunan University. Section: Medical Imaging. Keywords include "explainable AI (XAI)", "computer-aided diagnosis" and "clinical decision support". Submission deadline: 29 June 2027 (the live page read through a reader service on 14 October 2026; a browser session the same day showed 30 June, so the earlier date is stored). Submission target: 30 November 2026 (decision 27). URL: https://www.mdpi.com/journal/jimaging/special_issues/G2EO0433XF.
   - Fallback (proposed, not a PI decision): Special Issue "AI-Driven Medical Image Processing: Progress and Challenges", deadline 30 November 2027, https://www.mdpi.com/journal/jimaging/special_issues/D86F7USWR7.
   - The IJIGSP fallback of v3 is dropped.
3. **Model set (D23; replaces D5/D9 encoder wording).** A 2×2 factorial over the backbones {ResNet-50, ConvNeXt-Tiny} and the bottlenecks {global average pooling (GAP), spatial grid}:

   | Cell ID | Backbone (torchvision weights) | Bottleneck → A | dim A | Role |
   |---|---|---|---|---|
   | `cnxt_grid` | ConvNeXt-Tiny, `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`, then CheXpert pretraining | spatial grid | 512 | **primary** |
   | `cnxt_gap` | ConvNeXt-Tiny, as above | GAP + the pretrained LayerNorm | 768 | isolates the bottleneck effect |
   | `rn50_grid` | ResNet-50, `ResNet50_Weights.IMAGENET1K_V2`, then CheXpert pretraining | spatial grid | 512 | isolates the backbone effect |
   | `rn50_gap` | ResNet-50, as above | GAP (post-ReLU) | 2048 | **v3 comparator** |

   Each cell has its own A, T, thresholds and rulebook, and latents are never pooled across cells. The audited head stays the v3 core union {alveolar pattern, consolidation, infiltrates}. The auxiliary heads stay as in D14.
4. **Spatial-grid bottleneck (D24).**
   - Last-stage feature map (ResNet-50 `layer4`: 2048×16×16; ConvNeXt-T `features`: 768×16×16, at a 512² input) → `Conv2d(C, 32, 1, bias=False)` → `BatchNorm2d(32)` → `ReLU`.
   - `avg_pool2d(kernel=4, stride=4)` is a deterministic, exact 4×4 grid on a 16×16 map; `adaptive_avg_pool2d` is not used.
   - **A** = flatten(32×4×4), ordered (channel, row, column), giving 512 values.
   - Head `Linear(512, H)` with bias, and no bypass, skip or second path to the logits.
   - Masks are never a network input. Grid cells are positions on the 512² letterboxed canvas, the same image frame as the box-geometry targets.
5. **Pretraining (D25; amends the v3 §0 cohort rule; amended by decision 31).**
   - CheXpert (Stanford AIMI) is admitted as a **pretraining-only source**: the full-resolution CheXpert-v1.0 release, because CheXpert-v1.0-small is no longer distributed (decision 31). It is never evaluated, never enters A, B or T, and is not a study cohort.
   - Data: frontal images (AP/PA) of the train split only; 14 observations; uncertain labels (−1) masked out of the loss (U-Ignore); blank = unobserved (masked; amended by decision 34: blank trains as negative).
   - Input: a 384² letterboxed canvas with the same intensity pipeline as fine-tuning.
   - One run per backbone with a GAP + linear head on the 14 labels, seed 17. Two extra ConvNeXt-T pretraining seeds (23, 42) form a pretraining-variance sensitivity.
   - Numerics and place: strict FP32 on the workstation GTX 1080 (decision 31; was bf16 mixed precision on Colab). The pretrained weights become a hashed input artifact.
   - Leakage: CheXpert shares no patients with PadChest-GR, RSNA or MIMIC. Weights of undocumented provenance remain forbidden.
   - Recipe: fixed by decision 25 (D43).
6. **Fine-tuning recipe (D26).**
   - Carried over from v3 §8.1–8.2: 512² letterbox, per-image 0.5/99.5 percentile scaling, intensity-only augmentation ×[0.95, 1.05], no flips, AdamW, weight decay 1e-4, constant schedule, effective batch 32, ≤ 40 epochs, early stopping on `validation_select` core-head AP (patience 8, min Δ 1e-4).
   - Numerics: strict IEEE FP32, TF32 disabled, deterministic algorithms.
   - Learning rate: chosen per cell from {3e-5, 1e-4, 3e-4} by `validation_select` core-head AP, using seed 17 on the full train split, then fixed for every other seed and fold of that cell.
   - Seeds: {17, 23, 42, 101, 202}. Seed 17 is the frozen primary bundle.
7. **Fitting design (D27).**
   - Primary: one encoder per cell and seed, trained on the full PadChest-GR train split. T is fitted on its train-row latents, as in v3 §9.3. The reconstruction gate, WEDD cut-points and rule discovery use the cross-fitted out-of-fold rows instead (decision 19, D37).
   - Gates and evaluation use only rows the encoder never saw (`validation_select`/`validation_gate`, `test`, RSNA, MIMIC), per amendment R1.
   - Required sensitivity: 5 cross-fitted encoders per cell and seed, trained on the v3 patient-grouped outer folds. Each predicts B̂ for its own held-out fold, and the held-out predictions are averaged in B-space, never in latent space. This measures the cost of encoder-training optimism to T.
   - Count: 4 cells × 5 seeds × (1 + 5) = 120 fine-tunes, plus 8 learning-rate selection runs, giving **128**, plus 4 pretraining-sensitivity fine-tunes (the ConvNeXt-T cells initialized from pretraining seeds 23 and 42), **132**, plus the 6 fits of the v3 reference cell (decision 22), **138 in total**.
8. **Hypotheses (D28; extends D12).** Fixed-sequence co-primary at α = 0.05, with no multiplicity correction needed:
   - **H1:** `cnxt_grid` seed 17 has the v3 primary estimand ρ (patient-weighted relative MAE reduction over the six box-geometry targets, family-averaged) with a test-set paired patient-cluster bootstrap 95 % lower bound > 0.10.
   - **H2** (tested only if H1 holds): Δρ = ρ(`cnxt_grid`) − ρ(`cnxt_gap`) has a lower bound > 0.
   - The backbone contrasts, the interaction, the seed variance and the cross-fit optimism are key secondary estimands under Benjamini–Hochberg within prespecified families.
   - [Amended 18 October 2026 (decision 37; D55; amendment row of 2026-10-18): plain superiority of `cnxt_grid`, the 95 % lower bound of ρ > 0, is added as key secondary estimand 9, the fifth test of BH family F6, outside the fixed sequence. H1 (lower bound > 0.10) and H2 are unchanged.]
9. **Required audits (D29; D10 unchanged; D17 rev.).** Required, not optional:
   - **Decision-span audit:** whether each audited head's decision direction lies in the span of the concept directions recovered by T. Reported as the held-out R² of the head logit on the reconstructed concepts, against a null of random subspaces of equal dimension. It is not MRI's fixed η ≤ 0.10 cut-off.
   - **Exact grid attribution:** the per-cell logit contributions of the grid models, compared with Grad-CAM for all four cells, against the radiologist boxes (pointing, energy inside the box, centre and uniform nulls).
   - **Randomization and permutation controls:** a randomly initialized encoder, T fitted on permuted B, and rules fitted on permuted labels.
   - **ETM:** promoted from optional to required, with the v3 scope (translation, small rotation, generator residuals, finite-action defect) plus the flip-consistency diagnostic.
   - **Detector:** the Faster R-CNN detector stays required.
10. **Data governance, cloud processing exception CPE-CXR-1 (D30).**
    - Only training-side derived canvases (letterboxed tensors, pseudonymous row keys, no original files and no report text) and their labels may be processed in the cloud: PadChest-GR `train` and `validation_select` (CheXpert was admitted here until decision 31 kept it on the workstation).
    - `validation_gate`, `test`, RSNA and MIMIC never leave the workstation. All A extraction, ETM perturbation passes and attribution for these rows run locally.
    - MIMIC is processed only on the workstation, never in any cloud, per PhysioNet's DUA and its notice of 24 September 2025.
    - Cloud volumes hold only CPE-CXR-1 data. They are deleted after publication or on PI request (decision 32: right after the verified checkpoint pull), and every upload and deletion is ledgered.
    - CheXpert: superseded by decision 31. CheXpert images and the canvases derived from them never leave the workstation; only the CheXpert-pretrained trunk weights go to Modal (and, since decision 35, to Colab and the private Drive folder).
    - Locations: the Modal volumes and, since decision 35, Colab L4 runtimes and the private Drive folder `MyDrive/cxr-audit/`.
    - The environment spec's rule "Never copy restricted data to cloud storage" is amended accordingly.
11. **Compute (D3 rev., D18 rev., D31; amended by decisions 31, 32, 35 and 36).**
    - **Modal:** environment `cxr` in workspace `radiukp`. GPU **L40S pinned, no fallback**. Strict FP32 throughout fine-tuning; at FP32 the L40S gives about 91 TFLOPS for $1.95/h, versus about 19.5 TFLOPS on an A100. Since decision 35 it runs S06, S07 and S09; S08 moved to the Colab L4.
    - **Budget:** a cumulative **$100 hard cap** through submission (decision 35; it was $250), plus a projected-cost guard that refuses any wave that would breach it. All spend goes to `cloud/modal_ledger.csv`. Decision 32 also caps every wave by the credits remaining and keeps the spend limit at $0.
    - **Colab (AI Pro):** S08 and the hardware bridge on the L4, pinned, in strict FP32, under a compute-unit guard, plus the synthetic sandbox (decision 35; under decision 31 it was a sandbox only, and before that it also held the four CheXpert pretraining runs on A100 in bf16).
    - **Workstation (GTX 1080, Docker Desktop container):** every row the encoder never saw, all A extraction, the CPU stages, MIMIC and the CheXpert pretraining (S05, decision 31). On the local GPU the MRI project has priority; X-ray GPU jobs run in night or weekend slots after `scripts/host/gpu_isolation_check.ps1` exits 0. Since decision 36 they may run at any hour the PC has power unless the PI says the MRI project needs the GPU, and every workstation job is interruptible.
    - **One environment:** a single `uv.lock` (CPython 3.12, torch 2.14.0+cu126) is used in the Docker image, the Modal image and the Colab install. The cu126 builds run on sm_61, sm_80 and sm_89 but not on Blackwell (G4), so G4 is not used.
12. **A extraction on a single device (D32).**
    - Every A matrix (train rows included) is extracted on the workstation GPU from the downloaded, hashed checkpoints. Fit rows and evaluation rows therefore share one device.
    - The replay boundary stays "from the frozen matrices A onward".
    - A cross-hardware check compares the `validation_select` metrics computed on Modal with their local recomputation, with a tolerance frozen at the protocol tag.
13. **MIMIC (D1 rev. via §4.6).**
    - Frozen bundles only, all 20 full-train encoders, workstation only.
    - Inclusion cut-off: credentialing and the signed agreements for MIMIC-CXR-JPG 2.1.0, MIMIC-CXR 2.1.0 (reports), Chest ImaGenome 1.0.0 and MS-CXR 1.1.0 must arrive by **6 November 2026** (decision 28; was 28 February 2027), and S18 must finish before the results freeze. Otherwise MIMIC is reported as `BLOCKED_DATA_ACCESS`/`NE` in this paper and moves to a follow-up paper.
    - The MIMIC pipeline and crosswalk are built and tested on synthetic fixtures before access, and frozen before RSNA is unblinded.
    - [Amended 18 October 2026 (decision 37; D55; amendment row of 2026-10-18): MIMIC moves to the follow-up paper now (`BLOCKED_DATA_ACCESS`; the PI's PhysioNet application is under review). Superseded: MIMIC optional for this paper until the cut-off. Current: in the follow-up paper unless the PI returns it by a dated amendment after access by 6 November 2026, with S18 able to finish before S19; no S18 code is written meanwhile.]
14. **Freeze and preregistration (D21 rev.).**
    - A signed, annotated tag `protocol-v4.0.0` covers `SPECIFICATION.md`, `registry/` and `configs/`.
    - An embargoed **OSF registration** holds the SPEC PDF and the tag's file hashes.
    - Both are completed before any `validation_select` use.
    - Exception (decision 36): S05, which reads only CheXpert, may start before the tag under the S05 recipe lock (`protocol/S05_RECIPE_LOCK.json`); the OSF registration discloses it.
    - Two later freezes follow:
      - **Encoder freeze** (`FROZEN_ENCODERS.json`): checkpoint hashes of all fine-tuned encoders. It precedes any latent extraction for `validation_gate`, `test`, RSNA or MIMIC.
      - **Audit-bundle freeze** (`FROZEN.json`): encoders, transitions, thresholds, rulebooks and the rule-gate outcomes. It precedes any `test`, RSNA or MIMIC unblinding.
    - `validation_gate` opens only after `FROZEN_RULES.json`. At that point it serves the pooled-validation rule certification of decisions 18–19, which replaces the v3 rule-gate role.
15. **Repository and documentation (D20 rev., D33).**
    - New package `src/cxr_audit/` with one CLI and a stage pipeline.
    - `pilot/` frozen in place as the record behind the BAITmp-2026 paper.
    - `CLAUDE.md` and `AGENTS.md` become short, identical agent guides. The historical strategy drafts move to `docs/history/`.
    - Operating procedures go in `docs/protocols/`; the session-start knowledge base is `docs/knowledge_base/00_SESSION_START.md`.
    - Work happens on branch `v4/restructure`, with local commits and no push without PI instruction.
16. **Scheduling (D34; amended by decision 27).** Each step starts as soon as its predecessor's acceptance checks pass, through the experiments and the manuscript bundle. Stored dates: the submission target (30 November 2026, decision 27), the MIMIC access cut-off (6 November 2026, decision 28) and the Special Issue deadline (29 June 2027, the outer bound).
17. **Authors (D35).** Pavlo Radiuk, Oleksander Barmak, Iurii Krak.

### Production-rule decisions (PI instruction of 2026-10-14, after the interview)

The PI instructed that v4 must insist on a legible rulebook of production rules and make every possible effort to produce the required rules, as explicitly and transparently as possible. The agent objected to one approach: tuning thresholds on the data until rules appear invalidates certification. The PI then chose the four options below, all of them the recommended ones.

18. **Production rulebook guarantee (D36; supersedes v3's "a technically valid empty rulebook is an acceptable outcome" for in-scope heads).**
    - **What is always produced.** For every in-scope audited consequent (decision 20), the pipeline must emit a **production rulebook**: an ordered decision list of IF–THEN production rules over named semantic predicates of B̂, ending with an explicit **default rule**. Every case is therefore covered.
    - **What still applies.** An empty rulebook is no longer an acceptable final deliverable for an in-scope head. `BLOCKED_DATA_ACCESS` and `NE` still apply when the inputs do not exist.
    - **Honesty through certification tiers.** Each rule carries a certification tier, assigned on the pooled validation split with the frozen full-train seed-17 bundle and its decisions `d_model`. All criteria are prespecified in `configs/v4/rules.yaml` and never tuned on evaluation data.

      | Tier | Criterion on the pooled validation split |
      |---|---|
      | **CERTIFIED** | ≥ 30 matched cases and Wilson 95 % lower bound of precision ≥ 0.75 (the v3 D11 values) |
      | **PROVISIONAL** | not CERTIFIED, ≥ 10 matched cases and point precision ≥ 0.75 |
      | **UNCERTIFIED** | everything else, including the default rule unless it meets a criterion above |

    - **Routes.**
      - A case's route is the tier of the first rule it fires: `certified`, `provisional`, `uncertified` or `default`.
      - Coverage, fidelity and balanced fidelity are reported per tier and overall.
      - The v3 reason codes are kept for accounting; a case reaching the default route counts as "no certified rule evidence".
    - **Candidate ladder.** Variable-precision rough-set discovery (β = 0.10) builds the candidate pool on a prespecified ladder, searched separately for each consequent class (positive and negative):

      | Level | Confidence | Support | Note |
      |---|---|---|---|
      | L1 | ≥ 0.90 | ≥ 30 | v3 D11 |
      | L2 | ≥ 0.80 | ≥ 30 | |
      | L3 | ≥ 0.70 | ≥ 20 | |

      Every rule records its level.
    - **Sequential-covering list learner** (deterministic). At each step it takes, from the candidates still supported on the uncovered discovery rows, the one with the highest ladder level. Ties are broken in this order:
      1. Wilson lower bound of precision on the uncovered rows;
      2. support;
      3. fewer conditions;
      4. lexical order of the predicate names.

      It appends that rule, removes the covered rows, and stops at the cap (decision 21) or when no candidate qualifies.
    - **Default rule.** The default is the majority consequent of the uncovered discovery rows; ties go to the negative class.
    - **Class-coverage guarantee.** If any positive-consequent candidate exists at any level and the list would otherwise contain no positive rule, the best positive candidate is appended when the list is below the cap, or replaces the last rule added when the list is at the cap.
    - **Stability.** Cross-validated certification runs the learner on 4 folds' rows and evaluates it on the 5th, giving cross-validated fidelity and coverage per tier and the rule-set Jaccard across folds and seeds.
    - **Rulebook adequacy criteria.** Prespecified and reported as met or not met; they are not hypothesis tests:
      - at least one CERTIFIED rule for each consequent class;
      - test balanced fidelity to `d_model` with a 95 % lower bound ≥ 0.70;
      - certified coverage reported with its CI.

      Baselines, all on the same predicates: CART of equal size (≤ 12 leaves), 1R, and the majority class.

      [Amended 18 October 2026 (decision 37; D55; amendment row of 2026-10-18): a positive-consequent rule that is not CERTIFIED but decides `m_i` ≥ 15 pooled-validation anchors with a Wilson 95 % lower bound ≥ 0.60, under the same first-match counting, is labelled CERTIFIED-minority (SPEC E34). The label is not a tier, is reported as weaker evidence and counts only toward the named sensitivity criterion 1-minority. The tiers, the routes and the three criteria above are unchanged.]
19. **Rule substrate (D37; amends R1 of 2026-09-29).**
    - **Out-of-fold rows.** The reconstruction gate, the WEDD cut-points, the candidate ladder and the list learner use the train split's **cross-fitted out-of-fold rows**. For fold k, encoder E_k is trained without fold k. T_k is fitted on E_k's latents of its own training rows, which mirrors deployment. T_k is then applied to fold k, so every train study gets one B̂ from an encoder that never saw it.
    - **Out-of-fold decisions.** E_k's core-head decision is thresholded at E_k's own max-F1 point on `validation_select`.
    - **Certification and test.** Certification uses the **pooled validation split** (`validation_select` ∪ `validation_gate`, 455 studies). The test set is the final evaluation of the frozen, tier-labeled rulebooks.
    - **Ensemble sensitivity.** Validation and test B̂ come from the full-train seed-17 encoder; the B-space average of the five fold encoders is a sensitivity analysis.
    - **Partition roles.** `validation_select` keeps its roles: learning-rate selection, early stopping, temperature and decision threshold. It enters rule certification only as part of the pooled split, after the rulebooks are frozen.
    - **Seeds.** The primary rulebooks use seed 17. Seeds 23, 42, 101 and 202 rebuild the rulebooks for stability analysis only.
20. **Rule scope (D38).**
    - **Rulebooks.** Production rulebooks for the core head in all four cells (seed 17), and one for each auxiliary head (D14) in `cnxt_grid` (seed 17). The v3 reference cell's core head also gets a descriptive rulebook (decision 22).
    - **Companions.** The v3 label rulebook and the measured-B oracle rulebook (D13) take the same ordered-list form for the core head of the primary cell.
    - **Antecedent exclusions.** Antecedents never include a feature that defines or restates the consequent: for the core head, the alveolar-pattern, consolidation and infiltrate assertions; for each auxiliary head, its own finding assertion and that finding's location tokens.
    - **Inference.** Auxiliary-head rulebooks are secondary and descriptive.
21. **Legibility (D39).**
    - **Size limits.** At most **12 rules plus the default**, and at most **3 conditions** per rule.
    - **Predicate form.** Positive form only: a state equals a named level, or a quantity lies in a right-closed bin (`≤ t`, `> t` or `in (t₁, t₂]`; integer counts print as `≤ k` or `≥ k`). "Absent" is a state, not a negation. Negated compounds are not allowed.
    - **Names and thresholds.** Predicate names and units come from new registry fields `display_name`, `display_unit` and `display_levels`. Continuous cut-points are snapped **before** certification, to 2 significant figures in natural units or to the registered named level, so the printed rule is exactly the rule that was tested.
    - **Each rule is published with:**
      - an English sentence;
      - its formal Boolean form;
      - tier and ladder level;
      - support, confidence and Wilson CI on the discovery, cross-validated and validation rows;
      - coverage and fidelity;
      - one example case trace without IDs, kept only in the restricted `rulebook.json`; the paper shows at most six such traces in total (decision 23).
    - **Output files per head.**
      - `rulebook.json`, which is canonical;
      - `rulebook.md`;
      - a LaTeX table;
      - a one-page rulebook card for the paper.
    - **Determinism.** The same inputs give byte-identical rulebook files.

### Second-round decisions (PI answers later on 2026-10-14)

22. **v3 reference cell (D40).**
    - **Why.** The v4 comparator `rn50_gap` is CheXpert-pretrained and uses the v4 learning-rate selection, so it is not the pilot's encoder.
    - **What.** The literal v3 encoder is added as the reference cell `rn50_gap_v3ref`: ResNet-50 with `ResNet50_Weights.IMAGENET1K_V2` only (no CheXpert pretraining), the GAP bottleneck (A = 2048), and the v3 recipe at its fixed learning rate 1e-4.
    - **Fits.** Seed 17 only: one full-train and five cross-fitted fits, 6 fine-tunes, about $4.
    - **Scope.** Outside the factorial, H1/H2 and the required audits. It gets its own A, T, gates and a descriptive core-head rulebook, certified on the pooled validation split and evaluated on internal test only. The descriptive pretraining contrast ρ(`rn50_gap`) − ρ(`rn50_gap_v3ref`) at seed 17 is the bridge from v4 to the pilot.
23. **Example traces (D41).** One ID-free example trace per rule, kept only in the restricted canonical `rulebook.json`. Published cards, tables and figures show aggregate per-rule statistics and at most six ID-free traces in total, per the PI decision of 30 September 2026.
24. **Mask tier in rules (D42).** CheXmask-derived block-D (`E3M`) features stay out of every primary predicate set. They enter only the named sensitivity analysis "with `E3M` features".
25. **Pretraining recipe (D43; completes decision 5; place and budget amended by decision 31, labels fixed by decisions 33 and 34).**
    - One recipe for both backbones: AdamW, peak learning rate 1e-4, weight decay 1e-4, effective batch 64, linear warm-up over 5 % of the steps, then cosine decay to zero; 3 epochs.
    - Checkpoint: the last epoch; no early stopping.
    - Monitoring: the CheXpert validation split (frontal images) is scored after each epoch for reporting and for a sanity floor. A final mean AUROC below 0.80 over the five competition observations stops the stage as a defect to debug, never a reason to re-tune.
    - Augmentation: intensity only, as in fine-tuning; no geometric transforms and no flips. ConvNeXt stochastic depth 0.1.
    - Budget: at most 100 Colab compute units for the four runs (lapsed with decision 31: about 20–25 GTX-1080 hours for the four runs, measured at S04). [18 October 2026, A7-EC-20261018: Superseded S05 estimate 20–25 hours; current qualified synthetic S04 projection 42.17 hours plus loading, monitoring and checkpoint overhead (S05a 16.46, S05b 25.71).]
26. **Confirmed defaults (D44).** Modal containers at 4 CPU / 16 GiB with the other container settings of SOP-01 §3.2; budget-guard safety factor 1.5 and a $40 storage reserve ($10 since decision 32); ConvNeXt stochastic depth 0.1; CART baseline minimum leaf 20; the working title of SPEC §18.

### Third-round decisions (PI answers later on 2026-10-14)

27. **Submission target (D45; amends decision 16).** Submit no later than **30 November 2026**. Stages stay readiness-gated and start as soon as their predecessors' checks pass. The full scope takes precedence: no required analysis is dropped or shortened to meet the date; the date slips instead, with the Special Issue deadline (29 June 2027) as the outer bound. Target windows: SOP-06 §2.1. [Amended 18 October 2026 (decision 37; D55): the only exception to scope over date is the W2b deferral rule.]
28. **MIMIC optional (D46; amends decision 13).** MIMIC enters this paper only if PhysioNet credentialing and the four agreements are archived by **6 November 2026** and S18 finishes before the results freeze (S19). Otherwise it is `BLOCKED_DATA_ACCESS`/`NE` in this paper and moves to a follow-up paper. The choice depends on dates only, never on results. (The PI said "if you receive the MIMIC dataset on time"; the agent set "on time" to these two conditions.) [Amended 18 October 2026 (decision 37; D55; amendment row of 2026-10-18): superseded, MIMIC optional for this paper; current, MIMIC in the follow-up paper now, returned to this paper only by a dated amendment if both conditions can still be met.]
29. **Pixel-free figures (D47).** SPEC §16 Figures 5 and 12 become pixel-free displays: geometry schematics on an empty canvas frame and aggregate failure tables. No radiograph pixel appears in the paper or the supplement.
30. **Extended conference paper (D48).** The journal paper is an extended version of the BAITmp-2026 workshop paper "Auditing chest X-ray explanations through evidence-typed transition matrices" (CEUR-WS). MDPI's rule applies: cite it, note it on the first page, record the copyright status, disclose it in the cover letter with a statement of what changed, use a new title and abstract, and reuse no text verbatim (QA overlap check). Procedure: SOP-07 and `manuscript/journal/notes/conference_extension.md`.

### Fourth-round decisions (PI answers later on 2026-10-14)

31. **CheXpert stays on the workstation (D49; amends decisions 5, 10, 11 and 25).**
    - **Facts checked on 14 October 2026.**
      - The Stanford AIMI portal (https://aimi.stanford.edu/datasets/chexpert-chest-x-rays) now offers only the full CheXpert-v1.0 release (`CheXpert-v1.0.zip`, 471 GB). The downsampled `CheXpert-v1.0-small` is no longer distributed.
      - The Research Use Agreement allows "a verbatim copy … for personal, non-commercial research use". It forbids distributing, publishing or reproducing the data to others and sharing the download link, and it says "You must not modify … or create derivative works". It does not mention cloud services or model weights.
    - **Images stay local.** CheXpert images, and every image derived from them (the 384² canvases), stay on the workstation and never go to Modal, Colab or Google Drive. CPE-CXR-1 no longer admits CheXpert data. The Drive folder `MyDrive/cxr-audit/` is no longer needed, so human gate HG-4 lapses (it returns with decision 35, for S08 only).
    - **S05 runs locally.** The four pretraining runs use the workstation GTX 1080 in strict FP32 (Pascal, compute capability 6.1, has no bf16), in night or weekend slots (MRI priority, GPU isolation check; since decision 36 at any hour with power, after a recipe lock that may precede Freeze 1), from the full-resolution release with the same canvas pipeline (long side 384).
      - The decision-25 recipe is otherwise unchanged: AdamW 1e-4, weight decay 1e-4, effective batch 64 through accumulation, 5 % warm-up then cosine decay, 3 epochs, the last checkpoint, the CheXpert-validation sanity floor 0.80, intensity-only augmentation.
      - Estimate: about 20–25 GTX-1080 hours for the four runs (about three nights), measured at S04. [18 October 2026, A7-EC-20261018: Superseded S05 estimate 20–25 hours; current qualified synthetic S04 projection 42.17 hours plus loading, monitoring and checkpoint overhead (S05a 16.46, S05b 25.71).]
      - No bf16 is used anywhere in the study any more. The 100 Colab compute-unit cap for S05 lapses, and so does HG-11 (Colab sessions).
    - **Weights go to Modal; nothing is published.** The PI judges that the trained trunk weights are not the Dataset, and that keeping them in the private, single-member Modal workspace for fine-tuning is personal research use. They are uploaded without waiting for Stanford.
      - An email to Stanford AIMI (__PIXTRA_CONTACT_C38CB8335607__) asks for written confirmation, for the record.
      - CheXpert-pretrained weights, and every model fine-tuned from them, are never published or shared. The paper reports only their SHA-256 hashes, and its code and data availability statement says so.
    - **Colab becomes a sandbox only.** Colab is only the synthetic-code sandbox (400 compute units available on 14 October 2026). It never holds study data. (Superseded by decision 35: Colab L4 runtimes and the private Drive folder now hold the CPE-CXR-1 data for S08; CheXpert images and canvases still never go there, and HG-4 and HG-11 return.)
    - **Citations.** Irvin J. et al., "CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison", AAAI 2019; dataset DOI 10.71718/y7pj-4v93 (shown on the AIMI page).
32. **Modal is paid from credits only (D50; amends the budget of decision 11).**
    - **Facts on 14 October 2026.** $120.00 of credits: $98.52 from a K-Dense grant valid to 30 April 2027, and $21.48 of goodwill credit expiring 31 October 2026. The dashboard usage limit is $120, and the spend limit is $0 (no card charges).
    - **Rule**, following the PI's instruction "ensure that no additional charges are billed to my Modal account":
      - **Cap.** The $250 project cap (lowered to $100 by decision 35) stays as the upper bound, but every wave is also capped by the credits remaining: the guard refuses a wave unless committed spend + storage reserve + projection × 1.5 ≤ $250 and storage reserve + projection × 1.5 ≤ credits remaining (the dashboard figure already nets out past spend). The credits remaining are read from the dashboard before each wave and entered in the ledger. [18 October 2026, A7-EC-20261018: Superseded guard RHS $250; current RHS $100 under decision 35; credits-remaining guard unchanged.]
      - **Spend limit.** It stays $0.
      - **Storage reserve.** It drops from $40 to $10, because the volumes are deleted right after the checkpoint pull.
      - **Shortfall.** If the projection measured at S04 shows that the 138 fine-tunes do not fit the credits, the PI decides before the wave whether to add credits. Scope is never cut silently.

### Fifth-round decision (PI answer later on 2026-10-14)

33. **CheXpert training labels and release layout (D51; completes decision 25).**
    - **Facts checked on 14 October 2026.** The portal's download is an Azure container, copied verbatim with AzCopy: four batch zips (batch 1 holds the validation images, `valid.csv` and the CheXpert-labeler `train.csv`; batches 2–4 hold the train images), the label files `train_cheXbert.csv` and `train_visualCheXbert.csv`, and a README that recommends the CheXbert labels. `train.csv` and `train_cheXbert.csv` code 1/0/−1/blank; `train_visualCheXbert.csv` is binary.
    - **Labels.** S05 trains on `train_cheXbert.csv` (Smit A. et al., EMNLP 2020, DOI 10.18653/v1/2020.emnlp-main.117), the provider's recommendation. The 14 observations and U-Ignore are unchanged (blank coding: decision 34); the frontal filter uses the file's Frontal/Lateral and AP/PA columns, and the radiologist-labelled `valid.csv` stays the monitoring set.
    - **Layout.** The release is kept read-only in `__PIXTRA_DRIVE_ROOT_4EAC808749FA__\cxr-chexpert`. S02 reads the zips directly, without unpacking, and records the SHA-256 of each of the seven files.
    - **Verified on 15 October 2026.** The download completed and was moved to `__PIXTRA_DRIVE_ROOT_4EAC808749FA__\cxr-chexpert`, made read-only and mounted read-only in the container at `/chexpert`. A full pass (`scripts/data/verify_chexpert_release.py`) hashed every byte and checked the CRC-32 of all 223,650 files in the zips: 223,414 train images (64,540 patients) and 234 validation images (200 patients), every labelled path present in the zips. `train_cheXbert.csv` lists the same images as `train.csv` but puts `No Finding` last, so S05 reads the columns by name. The SHA-256 values and the counts are pinned in `configs/v4/pretraining.yaml`.

### Sixth-round decision (PI answer on 2026-10-15)

34. **Blank CheXpert labels in pretraining (D52; amends decisions 5, 25 and 33).**
    - **Facts measured on 15 October 2026** on the downloaded release (`scripts/data/verify_chexpert_release.py`, aggregates only). In `train_cheXbert.csv` a blank means "not mentioned in the report"; with blanks masked, the CheXbert labels give `No Finding` 21,124 positives and no negatives, Atelectasis 33,862 positives and 730 negatives, and Pleural Other 3,959 and 138. Irvin et al. (AAAI 2019), whose U-Ignore approach and validation AUROCs underlie decision 25's recipe and its 0.80 sanity floor, train on labels that are "either 0 (negative), 1 (positive), or u (uncertain)": blanks count as negatives, and only u is masked.
    - **Decision.** S05 trains blank labels as negatives (0). Uncertain labels (−1) stay masked (U-Ignore), and 1 and 0 are unchanged, so all 14 heads see negatives.
    - **Scope.** Pretraining only. CheXpert is never evaluated, so the study-wide rule that blank never maps to negative (SPECIFICATION.md §6.7) still governs every study endpoint: PadChest-GR, RSNA and MIMIC.

### Seventh-round decision (PI answers on 2026-10-16)

35. **Compute split: Modal at most $100, the cross-fitted fine-tunes on the Colab L4 (D53; amends decisions 10, 11, 31 and 32).**
    - **Facts on 16 October 2026.**
      - The SOP-01 projection for the all-Modal programme is about $160: about $94 for the 138 fine-tunes at 0.3 L40S-hours each, plus the detector, the qualification runs, the 1.5× rerun allowance, the $10 storage reserve and egress. Of the $120.00 of credits, $21.48 expires on 31 October 2026, almost certainly before the first fine-tuning wave, which leaves the $98.52 K-Dense grant. The PI can spend at most about $100 on Modal, and the MRI project needs no Modal credits before 30 November 2026 (PI). [18 October 2026, A7-EC-20261018 review correction: $160 total = about $150 compute with the 1.5 factor + $10 reserve + rounded egress; unchanged historical arithmetic. A7-BG-20261018 supersedes the former MRI reservation with no reservation and proposes a $200 cap pending HG-8.]
      - Colab AI Pro offers the L4 (Ada Lovelace, sm_89 like the L40S; about 30 TFLOPS in strict FP32, 24 GB), the A100 (about 19.5 TFLOPS) and the T4 (about 8 TFLOPS). Community measurements of March 2026 put the L4 at about 1.7 compute units per hour, and older ones near 4.8; Google publishes no rate table. Units expire 90 days after they are granted. The balance was 400 units on 14 October 2026.
    - **Decision (PI): split the fine-tuning between Modal and Colab, with Modal at most $100.**
      - **Modal cap.** The cumulative cap drops from $250 to **$100**. Credits only, the $0 spend limit, the $10 storage reserve and the 1.5 safety factor are unchanged: the guard refuses a wave unless committed spend + storage reserve + projection × 1.5 ≤ $100 and storage reserve + projection × 1.5 ≤ the credits remaining. [18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): Old $100 replaced by draft $200, pending PI confirmation at A7; default spend limit $0, $10 reserve and 1.5 factor retained. Storage may still accrue after compute stops; no MRI credit reservation.]
      - **Boundary: full-train encoders on Modal, cross-fitted encoders on Colab.** The Modal L40S runs S06 (12 learning-rate runs), S07 (16 further full-train runs, the 4 pretraining-sensitivity fine-tunes and the full-train fit of the v3 reference cell) and S09 (the detector): 33 fine-tunes, about $22 projected, about $41 with the detector, the qualification runs and the 1.5 factor, and about $51 with the storage reserve [PROJECTED]. The Colab L4 runs S08: the 100 cross-fitted fine-tunes and the 5 folds of the v3 reference cell, about 95 L4-hours, since the L4 is about 3× slower than the L40S in strict FP32 [PROJECTED]. S07 and S08 both depend only on S06, so they run at the same time. [18 October 2026, A7-EC-20261018: S08 alone: 105×0.9=94.5 L4-hours (about 95); bridge: 4×0.9=3.6 (about 4); combined 98.1 (about 98). The about-100 combined figure is coarse rounding, not a different fit count.] [18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): Old Colab S08 allocation superseded: all 105 S08 fits on Modal L40S alongside S07, same image/recipe/strict FP32. Estimate 32–54 L40S-hours, roughly half a day elapsed with parallel capacity; qualification replaces this projection.]
      - **Why this boundary.** Every factorial and primary comparison is among full-train encoders, all on the L40S: the four cells, the five seeds, the backbone and bottleneck contrasts and their interaction, the pretraining-seed sensitivity and the v3 reference encoder. Every comparison among cross-fitted encoders is on the L4. Only the quantities that relate the two kinds cross the boundary: the cross-fit optimism, and the step from the cross-fitted rule substrate (D37) to the full-train bundle. The paper states this as a limitation. [18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): Old hardware-split limitation withdrawn: all fine-tunes now use L40S.]
      - **Hardware bridge [PROPOSED by the PI; retained in the review draft on 16 October 2026; HG-8 approval pending].** The seed-17 full-train fit of each of the four cells is repeated on the Colab L4: 4 fits, about 4 L4-hours, outside the 138 study fine-tunes. They are compared with their L40S twins on `validation_select` only (head AUROCs and the reconstruction ρ of each encoder's full-train transition), never enter a bundle, a rulebook or an evaluation, and are listed as bridge-only in `FROZEN_ENCODERS.json`. The per-cell differences are reported beside the cross-fit optimism and the seed spread as the observed platform differences for seed 17; one pair per cell does not establish equivalence across seeds. The agent recommends retaining the PI's proposal. The time is projected until S04 measures it, and the compute-unit guard applies to the bridge wave. Retaining the bridge does not approve A7 or authorize execution. [18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): Old four-fit bridge struck by the PI; no bridge-only encoder exists.]
      - **Same numerics on both platforms.** Strict FP32, TF32 off, deterministic algorithms and the one `uv.lock` (cu126 runs on sm_89). Colab study runs are pinned to the L4 with no fallback: a runtime whose GPU is not `NVIDIA L4` refuses to start, and the A100, T4, G4 and TPU are never used for study runs. The ConvNeXt determinism qualification (S04) runs on both GPUs. One microbatch per backbone, set at S04 to fit the 24 GB L4, is used on both platforms, because ResNet-50's BatchNorm statistics depend on it. [18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): Old L4 pin/qualification withdrawn; one microbatch per backbone across all L40S fine-tunes; the final microbatch bound remains an A7 decision.]
      - **Compute-unit guard.** Before each Colab wave the PI reads the compute-unit balance. The wave is refused unless projected units × 1.5 ≤ the balance, with the units per L4-hour measured at S04 from the balance before and after a synthetic run. A shortfall goes to the PI before the wave (buying units is a card charge, so only the PI decides); scope is never cut. The projection for S08 and the bridge is about 170–470 units (250–710 with the 1.5 factor), against 400 units plus any monthly AI Pro grant [PROJECTED]. [18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): Old Colab guard lapsed; no study jobs or data on Colab/Drive.]
    - **CPE-CXR-1 extends to Colab (amends decisions 10 and 31).** [18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): Old Colab/Drive extension withdrawn. HG-9 permits only its enumerated Modal objects; no study folder is required.]
      - **Destinations.** The Modal volumes and, from now on, Colab L4 runtimes and one private Drive folder, `MyDrive/cxr-audit/`, in the PI's Google AI Pro account. The data are unchanged: the PadChest-GR `train` and `validation_select` canvases, pseudonymous keys and labels (`validation_select` labels only after Freeze 1) and the CheXpert-pretrained trunk weights, plus the S08 and bridge checkpoints and fit records.
      - **Reading.** The same as for Modal (SOP-02 §2.1 and §2.3): processing in the PI's own single-user account, with nothing shared, is personal research use. The folder is shared with nobody.
      - **Never on Colab or Drive:** CheXpert images and canvases, `validation_gate`, `test`, RSNA, MIMIC, and any per-image B, A or result table.
      - **LLM services.** Colab's generative AI features are hidden on the account before the first upload, and no Gemini feature (in Colab or Drive) is used on the folder or the notebooks (SOP-02 §7). Run logs print aggregates only. (Decision 36 replaces "hidden" with a use rule, because the account offers no hiding control.) [18 October 2026, A7-EC-20261018: Superseded hiding requirement; current decision-36 use rule: CLI first, generated code-only notebook run without editing only after failed CLI test, no Gemini on study data, route ledgered.]
      - **Retention.** The Drive folder is deleted, and the Drive trash emptied, right after S10 has pulled and verified every checkpoint; runtime disks are released at the end of each session. Every upload, download and deletion goes to `cloud/colab_ledger.csv`.
    - **Operation.** S08 runs in waves. Each fit writes an epoch checkpoint to the Drive folder and resumes from it after a dropped session. The Google Colab CLI (released June 2026; Linux and macOS) is tried from inside the Docker container on synthetic data at S00 and S04; if its sign-in does not work, the PI starts notebook sessions in the browser. [18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): Old Drive resume procedure superseded: bounded detached Modal calls, latest verified resume checkpoint, selected outputs at completion, per-wave local/F: hash verification before deletion; both volumes deleted after Freeze 2.]
    - **Human gates.** HG-4 returns: the private Drive folder, Colab's generative AI features hidden (since decision 36: the use rule), and 2-Step Verification on the Google account. HG-11 returns: Colab sessions (or the CLI sign-in) for S08, and the compute-unit balance before each wave. HG-7 now covers Colab and Drive as well as Modal. [18 October 2026, A7-EC-20261018: Superseded hiding requirement; current decision-36 use rule: CLI first, generated code-only notebook run without editing only after failed CLI test, no Gemini on study data, route ledgered.] [18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): Old Colab/Drive prerequisites lapsed; HG-7 covers Modal-only governance and HG-11 lapses. HG-9 still blocks every upload until manifest-specific PI approval.]
    - **Schedule.** S08 on Colab takes about a week of sessions instead of a few hours on Modal, so the 30 November target gets tighter. The full scope still takes precedence over the date. [18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): Old Colab week superseded: S08 on Modal alongside S07. Full scope still takes precedence over the submission target.]

### Eighth-round decision (PI answers on 2026-10-17)


36. **Local compute under power cuts: S05 before Freeze 1 under a recipe lock, outage-proof workstation jobs, the GPU at any hour with power, and a use rule for Colab's AI features (D54; amends decisions 11, 14, 25, 31 and 35).**
    - **Facts.**
      - The PI works in Ukraine. The regional distribution company publishes hourly power-cut schedules per queue line (the PI's line, 5.1, was off for 3 hours on 17 October 2026), and attacks cause unannounced cuts. Up to about 8 hours a day without power is possible.
      - The workstation has no backup power, so every cut is a sudden power loss.
      - As written, S05 saved a checkpoint only at the end of each epoch, about 2 GTX-1080 hours for ConvNeXt-T [PROJECTED]. A cut could lose up to an epoch, and with short power windows an epoch might never finish.
      - The remaining workstation GPU work cannot move to a cloud: S05 (about 20–25 hours) is bound by the CheXpert agreement (decision 31), and S10, S11, S15, S17 and S18 (about 15–25 hours) by CPE-CXR-1 and the single extraction device (decision 12). [18 October 2026, A7-EC-20261018: Superseded S05 estimate 20–25 hours; current qualified synthetic S04 projection 42.17 hours plus loading, monitoring and checkpoint overhead (S05a 16.46, S05b 25.71).]
      - Colab's settings on the PI's account show no option to hide generative AI features (checked on 16 October 2026 and confirmed by the PI; a query sent through Help → Send feedback on 17 October has no answer), and the Colab FAQ documents none.
    - **Decision (PI answers on 17 October 2026; SPEC Appendix B, item 28):**
      - **S05 may start before Freeze 1, after a recipe lock** ("Yes, after a recipe lock"). S05 reads only CheXpert and never a PadChest-GR, RSNA or MIMIC row, so it can unseal nothing. Before its first optimizer step:
        1. the S04 workstation probe has entered the microbatch and the accumulation steps in `configs/v4/pretraining.yaml`;
        2. the PI approves the S05 recipe: decisions 5, 25, 31, 33, 34 and this decision, SPEC §8.1.3 and `configs/v4/pretraining.yaml` (gate HG-8a);
        3. the agent writes the marker `protocol/S05_RECIPE_LOCK.json` (the commit; the SHA-256 of `configs/v4/pretraining.yaml`, of the S05 code files and of the pinned release list; the PI's approval text) and records it in a dated row of `protocol/amendments.md`. A signed tag `s05-recipe-lock-v4` by the PI is recommended, not required.

        S05 refuses to start without the marker, or when a hash in it no longer matches. After the lock the recipe changes only through a dated amendment row, and a change after any S05 step restarts the affected runs from their ImageNet start. The OSF registration at Freeze 1 states that S05 began before the registration, under the locked hashes, and that its only outputs were the trunk weights and the CheXpert-validation monitoring values. Every other gate stands: `validation_select` and every fine-tune still wait for Freeze 1.
      - **Input-QC clarification approved later on 17 October 2026.** Verbatim PI approval: "Approve the S05 QC eligibility clarification" ([record](../knowledge_base/S05_QC_ELIGIBILITY_PROPOSAL.md)). S05 uses all frontal inputs passing the existing SPEC §8.2 QC rules, with confirmed failures in one hashed local exclusion ledger shared by all four fits and every resume. Raw release counts remain unchanged; eligible and excluded counts are reported separately. The cache manifest and ledger are bound into the recipe lock. Integrity errors, unexplained exceptions and non-reproducing failures stop the pipeline; no placeholder enters training. Three epochs cover every eligible training image once; monitoring covers eligible official frontal validation images and undefined required AUROC stops the run. Numeric and model settings do not change. This clarification follows the local identification of a zero-percentile-span input, before S05 or any study evaluation. Uploads remain blocked until HG-9.
      - **S05 in two parts.** S05a (ResNet-50 seed 17 and ConvNeXt-T seed 17) runs first, because S06 and every main fine-tune need only these two trunks. S05b (ConvNeXt-T seeds 23 and 42, the pretraining-variance sensitivity) follows and may run beside S06–S08; only the four sensitivity fine-tunes (wave W2b) wait for it. Each part's trunk weights are uploaded when that part finishes.
      - **Outage-proof workstation jobs.** No numeric setting changes; only the checkpoint cadence and the resume mechanics do.
        - S05 writes a checkpoint every 15 minutes of training (at an optimizer-step boundary) and at every epoch end: model, optimizer, scheduler, RNG state and the position within the epoch. Each is written to a temporary file, flushed, renamed and then given a SHA-256 sidecar; the last two are kept. A resume loads the newest checkpoint whose hash verifies, otherwise the one before.
        - The epoch's sample order is derived from (seed, epoch) and each image's intensity scale from (seed, epoch, image index), so a resumed run sees the same images in the same order with the same augmentation. S05 stays seeded but not bitwise reproducible (the numerics of `configs/v4/pretraining.yaml`), and the hashed trunk remains the artifact of record. The fit record counts the resumes and the training time lost.
        - A safe stop (`docker stop`, which sends SIGTERM) writes a checkpoint at the next step boundary; the PI runs it before a scheduled cut.
        - Checkpoints go to a host folder on NTFS (a bind mount), not into Docker Desktop's virtual disk, which a sudden power loss is more likely to damage. Completed trunk weights are copied to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` the same day.
        - S02, S11, S15 and S17 run as resumable units (canvas shards; one encoder and one partition at a time), each written atomically and skipped once complete. One host command resumes the queue after power returns, after the GPU isolation check.
      - **The GPU at any hour with power** ("Any hour with power"). Until the X-ray workstation GPU work is done, X-ray jobs may use the GTX 1080 at any hour the PC has power, not only at night and at weekends, unless the PI says the MRI project needs it. The isolation check still runs before every job and still refuses while any other container runs. HG-10 becomes a standing grant that the PI can withdraw.
      - **A use rule replaces "Colab's generative AI features hidden"** ("Replace with a use rule"; amends decision 35): [18 October 2026, A7-EC-20261018: Superseded hiding requirement; current decision-36 use rule: CLI first, generated code-only notebook run without editing only after failed CLI test, no Gemini on study data, route ledgered.]
        1. study work on Colab (S08, the bridge, and every transfer to or from the Drive folder) runs only through the Google Colab CLI from the workstation container, with no notebook editor; if the S00 CLI test fails, it runs through a code-only notebook that the agent generates and the PI runs without editing;
        2. no Gemini or other generative AI feature of Colab or Google Drive is invoked on the folder, its files or the study notebooks;
        3. the route used is recorded for the S00 test and for every wave in `cloud/colab_ledger.csv`.

        HG-4 closes on these three rules together with the 2-Step Verification and the Restricted, owner-only, empty folder verified on 16 October 2026. If Google later documents a control that hides or disables the AI features, it is switched on.
    - **Why.** S05 is the longest workstation job and the only one before S06 on the critical path. Starting it under a lock uses the days of the A7 review without letting anything that touches study data move ahead of the registration. Splitting S05 takes about 12–14 GPU hours of sensitivity runs off the critical path. Frequent, verified checkpoints bound the loss from a cut to about 15 minutes, which matters more than any reordering when there is no backup power. The use rule keeps the intent of the old condition (no generative AI touches study data) through the route the work takes, since the control the condition named does not exist on this account.
    - **Schedule.** The targets of decision 27 stand. S05a can start about 20 October instead of after Freeze 1. The days gained become outage buffers (about 23–24 October before Freeze 1, 2–4 November before Freeze 2, and 2 days before the results freeze), not an earlier date.
    - **Human gates.** New: HG-8a, the PI's approval of the S05 recipe before the lock. HG-4 closes under the use rule. HG-10 becomes the standing grant above.

**Implementation measurement, 17 October 2026 (existing S04 rule; no new design decision).** The clean-start S04 pretraining qualification selected microbatch 16 with accumulation 4 for both backbones. The synthetic projection is 42.17 GTX-1080 hours plus loading, monitoring and checkpoint overhead: S05a 16.46 and S05b 25.71. This supersedes the older planning estimates in decisions 25, 31, 35 and 36 above; the approved training recipe is unchanged. Evidence: `cloud/qualification/s04_pretraining_gtx1080_20261017_scheduler_fix.json`; dated row in `protocol/amendments.md`.

### Ninth-round decisions (PI answers on 2026-10-18)

37. **Risk-mitigation decisions after S05a (D55; amends decisions 8, 13, 18, 27, 28 and 35).** After S05a completed and the risk review of 18 October 2026, the PI chose every item of a structured interview (`docs/knowledge_base/MITIGATION_PLAN_2026-10-18.md`). The scientific items, drafted by stream 3 and reviewed by Codex, take effect only through the amendment rows of 18 October 2026 and the PI's single A7 approval (HG-7/HG-8):
    - **Precision of H1.** A simulation of H1's precision from the pilot's saved results (read only; `pilot/` is never imported) at the v4 test size is added to SPEC §3.6 as design justification (`scripts/analysis/h1_precision_sim.py`; `protocol/qualification/h1_precision_sim_20261018.json`).
    - **H1 and a weaker claim.** H1 is unchanged (95 % lower bound of ρ(`cnxt_grid`) > 0.10). A new key secondary estimand, the lower bound of ρ(`cnxt_grid`) > 0, is the fifth test of the existing BH family F6 at q = 0.05; it is outside the fixed sequence and never gates H2.
    - **CERTIFIED-minority.** A label for the positive consequent class only (`m_i` ≥ 15 and Wilson lower bound ≥ 0.60, the same first-match counting as E29), shown as weaker evidence; it counts only toward a named sensitivity version of adequacy criterion 1. E29 and the primary criterion are unchanged, and certification still never changes, reorders, re-snaps or drops a rule.
    - **S08 on Modal; hardware bridge struck.** Later on 18 October 2026 the PI moved S08 (the 100 cross-fitted fine-tunes and the 5 folds of the v3 reference cell) back to the Modal L40S, with the same image, recipe and strict FP32 as S06 and S07 (amends decision 35). Every fine-tune now runs on one GPU type, so the four-fit hardware bridge, kept in the interview, has nothing to measure and is struck, and the hardware-split limitation is withdrawn. Colab runs no study fits. The Modal cap, the end of the MRI reservation, the storage rule and the Colab and Drive rules are amended by their own rows of 18 October 2026.
    - **MIMIC.** Moves to the follow-up paper now (`BLOCKED_DATA_ACCESS`; the PI's PhysioNet application is under review). Reversible if access arrives in time (decision 28's 6 November 2026 cut-off); no S18 code is written meanwhile. RSNA remains the external cohort (declared deviation R-D4).
    - **Deferral rule.** Only W2b (the four pretraining-sensitivity fine-tunes) is deferrable. If the primary and key secondary results (S19 for H1, H2 and the key secondary estimands) are not complete by 20 November 2026, W2b moves to the first revision of the same paper. The decision-9 audits (ETM, grid attribution and Grad-CAM, the detector) stay required. Otherwise scope wins and the date moves.
    - **Human gates.** HG-7 and HG-8 are approved once, on the final amended text.

## Consequences

- **Compute.** About 138 fine-tunes at about 0.3 L40S-hours each, plus the detector, the qualification runs and a 1.5× rerun allowance, cost about $150 of Modal compute; storage of about 50 GB until publication adds about $40 (decision 32: the volumes are deleted right after the checkpoint pull, the storage reserve is $10, and Modal is paid from credits only). Decision 35 splits the programme: 33 full-train fine-tunes and the detector on Modal (about $51 with the reserve, under a $100 cap) and the 105 cross-fitted fine-tunes plus 4 bridge fits on the Colab L4 (about 100 L4-hours). Workstation GPU time for extraction, ETM, attribution and MIMIC is about 15–25 GTX-1080 hours, plus 42.17 hours and loading, monitoring and checkpoint overhead for CheXpert pretraining (synthetic S04 projection measured 17 October 2026 under decision 31; supersedes the original 20–25-hour estimate), in night slots (since decision 36 at any hour with power, as interruptible jobs). [18 October 2026, A7-EC-20261018: The $150 figure is the projected compute subtotal with the 1.5 factor; current comparable all-Modal total is about $160 including $10 reserve and rounded egress, not a changed cap. S08 alone: 105×0.9=94.5 L4-hours (about 95); bridge: 4×0.9=3.6 (about 4); combined 98.1 (about 98). The about-100 combined figure is coarse rounding, not a different fit count.]
- **New human gates:**
  - CheXpert registration, and reading its agreement for cloud storage (read on 14 October 2026; decision 31);
  - an OSF account and the embargoed registration;
  - the signed protocol tag;
  - PhysioNet credentialing and the per-dataset DUAs;
  - confirmation of the Modal spending limit in the dashboard ($0, credits only; decision 32);
  - the private Drive folder with Colab's generative AI features hidden (HG-4; since decision 36, the use rule), and the Colab sessions and compute-unit balance for S08 (HG-11; decision 35); [18 October 2026, A7-EC-20261018: Superseded hiding requirement; current decision-36 use rule: CLI first, generated code-only notebook run without editing only after failed CLI test, no Gemini on study data, route ledgered.]
  - the PI's approval of the S05 recipe before its lock (HG-8a; decision 36).
- **Engineering risks:**
  - ConvNeXt depthwise-convolution and LayerNorm backward passes must pass the deterministic-algorithms qualification on the L40S and on the L4 before the freeze; a failure is an amendment, not a silent switch;
  - Colab L4 availability is not guaranteed and sessions can drop, so S08 depends on epoch checkpoints in Drive and a deterministic resume (decision 35);
  - the grid head interacts with translation equivariance (an expected ETM finding, not a defect);
  - CheXpert pretraining adds a third data agreement;
  - power cuts of up to about 8 hours a day with no backup power: every workstation job is interruptible, with S05 checkpoints every 15 minutes on a host folder, verified on resume, and buffer days in the schedule (decision 36).
- **v3 artifacts.** The pilot code and results stay unchanged. The root test skeletons are rewritten against `cxr_audit`. The v3 configs are versioned under `configs/` with a v4 overlay; frozen values change only through `protocol/amendments.md`.

## Annex: implementation contract (names shared by the SPEC, the procedures and the code)

**Package and CLI.**
- Package `src/cxr_audit/`. CLI `python -m cxr_audit.cli <stage-id> [options]`.
- `python -m cxr_audit.cli stages` lists the stage graph.

**Cells.** `cnxt_grid` (primary), `cnxt_gap`, `rn50_grid`, `rn50_gap` (v3 comparator). Reference cell outside the factorial: `rn50_gap_v3ref`, the literal v3 encoder (decision 22).

**Seeds.** 17 (primary bundle), 23, 42, 101, 202. Pretraining: 17, plus 23 and 42 for ConvNeXt-T only.

**v4 configuration overlay.** `configs/v4/`:
- `study_v4.yaml`: cells, seeds, hypotheses and references to the v3 configs.
- `rules.yaml`: production-rule candidate ladder, list learner, certification tiers, legibility caps, adequacy criteria (D36–D39).
- `models.yaml`: backbones, weights and their hashes, bottlenecks, heads.
- `pretraining.yaml`
- `finetune.yaml`
- `cloud.yaml`: Modal and Colab settings, budgets (dollars and compute units), rates snapshot.
- `audits.yaml`: decision-span, attribution, controls, ETM scope.
- `gates.yaml`: sealing and unblinding preconditions.

The v3 files under `configs/` remain the base and are not edited.

**Cloud names.**
- Modal: workspace `radiukp`, environment `cxr`. Volumes `cxr-canvases` (CPE-CXR-1 inputs and the CheXpert-pretrained trunk weights) and `cxr-runs` (checkpoints, fit records). App `cxr-train`. Ledger `cloud/modal_ledger.csv`.
- Colab: L4 runtimes for S08 and the hardware bridge, plus the synthetic sandbox (decision 35; it was a sandbox only under decision 31). Private Drive folder `MyDrive/cxr-audit/` (CPE-CXR-1 inputs, the trunk weights, S08 checkpoints and fit records). Ledger `cloud/colab_ledger.csv` (uploads, waves, fits, downloads, deletions and sandbox sessions).

**Freeze markers** (written to `artifacts/<run_id>/`):
- `PROTOCOL_TAG.json`: tag commit and the OSF registration id.
- `FROZEN_ENCODERS.json`
- `FROZEN_RULES.json`: encoders, transitions, cut-points, ordered rulebooks and tier criteria; written before `validation_gate` opens.
- `FROZEN.json`

**Stage graph.** Readiness-gated; a stage starts when its predecessors' acceptance checks pass.

| Stage | Name | Where | Gate before the stage |
|---|---|---|---|
| S00 | `env-verify` | workstation, Modal, Colab | none |
| S01 | `cohort-build`: PadChest-GR cohort, splits, B tables; sealed values replaced by sentinels | workstation | none |
| S02 | `canvas-cache`: 512² PadChest-GR canvases for all partitions; 384² CheXpert canvases | workstation (CheXpert included; decision 31) | CheXpert agreement accepted |
| S03 | `cloud-stage`: upload CPE-CXR-1 canvases and labels; ledger | workstation → Modal and the Drive folder (decision 35) | CPE-CXR-1 amendment row; HG-4 |
| S04 | `qualify`: synthetic determinism and throughput checks per device | Modal L40S, Colab L4, workstation GTX 1080 | none |
| — | **Freeze 1:** signed tag `protocol-v4.0.0` + OSF registration | human gate | S00–S04 pass |
| S05 | `pretrain-chexpert`: 4 runs, strict FP32, as S05a (the two seed-17 trunks) then S05b (ConvNeXt-T seeds 23 and 42); the trunk weights then go to Modal and the Drive folder | workstation GTX 1080, any hour with power (decisions 31 and 36) | S05 recipe lock `protocol/S05_RECIPE_LOCK.json` (HG-8a; may precede Freeze 1, decision 36) |
| S06 | `lr-select`: 4 cells × 3 learning rates, seed 17, `validation_select` | Modal | Freeze 1; S05a weights hashed (decision 36) |
| S07 | `finetune-full`: 4 cells × 5 seeds; plus the 4 hardware-bridge fits on the Colab L4 (decision 35) | Modal (bridge: Colab L4) | S06 |
| S08 | `finetune-crossfit`: 4 × 5 seeds × 5 folds | Colab L4 (decision 35) | S06; HG-11 |
| S09 | `detector-train`: Faster R-CNN, seed 17 | Modal | Freeze 1 |
| S10 | `checkpoint-pull`: download and verify hashes; then the Modal volumes and the Drive folder are deleted (decisions 32 and 35) | Modal and Drive → workstation | S07–S09 |
| — | **Freeze 2:** `FROZEN_ENCODERS.json` | automatic, after S10 | S10 |
| S11 | `extract-latents`: A for every encoder and every row; sealed outcomes stay sealed | workstation GPU, any hour with power, in resumable units (decision 36) | Freeze 2 |
| S12 | `transition-fit`: per cell and seed; full-train T and cross-fit T_k, giving one out-of-fold B̂ for every train study | workstation CPU | S11 |
| S13 | `semantic-gate`: reconstruction gate on the cross-fitted out-of-fold train rows (D37) | workstation | S12 |
| S14 | `rule-discovery`: WEDD on out-of-fold rows, candidate ladder L1–L3, ordered production rulebooks, cross-validated certification; then `FROZEN_RULES.json` | workstation CPU | S13 |
| S15 | `etm`: seed 17 of each cell | workstation GPU + CPU | S11 |
| S16 | `rule-certify`: certification tiers on the pooled validation split with the seed-17 bundle | workstation | `FROZEN_RULES.json` |
| — | **Freeze 3:** `FROZEN.json` (audit bundle) | automatic | S12–S16 |
| S17 | `evaluate`: unblind `test` and RSNA; H1→H2; rulebook adequacy and route metrics; secondary estimands; decision-span, attribution, controls | workstation | Freeze 3 |
| S18 | `mimic`: frozen bundles on the MIMIC sample | workstation only | Freeze 3 + MIMIC access by 2026-11-06 (decision 28) [since decision 37: and a dated amendment returning MIMIC to this paper] |
| S19 | `results-freeze`: results freeze record | workstation | S17 (+ S18 or MIMIC recorded as `BLOCKED`) |
| S20 | `manuscript-bundle`: tables, figures, CLAIM and STARD-AI crosswalks, MDPI submission bundle | workstation | S19 |
