# CXR transition audit language

This glossary fixes the meanings used by the authoritative [specification](SPECIFICATION.md) (version 4.0.0), its binding decision record [ADR-0004](docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md) and the [operating procedures](docs/protocols/README.md). It defines research concepts, not implementation fields. The first two sections carry over from version 3.0.0.

## Cohorts and evidence

**Development cohort**:
The selected PadChest-GR current frontal studies used for model development and internal testing.
_Avoid_: Training data for RSNA or MIMIC.

**External cohort**:
Either the patient-linked RSNA release or the label-blind 2,000-patient MIMIC-CXR sample, analyzed independently with a frozen PadChest-trained bundle.
_Avoid_: Pooled pneumonia cohort.

**MIMIC derivative**:
An annotation, label set, report, scene graph or rendering linked to a parent MIMIC-CXR image; it is not another image cohort.
_Avoid_: Additional dataset when counting image cohorts.

**Auxiliary algorithmic layer**:
CheXmask lung and heart masks with a published quality index, used only for the secondary mask-geometry tier and never as classifier input or as a study cohort.
_Avoid_: Radiologist segmentation; ground-truth lung mask.

**Evidence tier**:
The provenance class of a reference cell: existing reader, reviewed report label, LLM-extracted negative, normal-study negative, report NLP state, gold or silver scene graph, box geometry, mask geometry, metadata, unsupported.
_Avoid_: Confidence score.

**Reference state**:
The source-supported status of a semantic value: observed, uncertain, unmentioned, unsupported, not localizable, not applicable, quality blocked, or conflicting.
_Avoid_: Missing value flag.

**Opacity endpoint**:
A source-specific binary target defined by PadChest-GR's core finding inventory, RSNA's possible-opacity `Target`, or MIMIC's report-derived Lung Opacity state.
_Avoid_: Confirmed pneumonia diagnosis.

**Audited head**:
The core-union output of the multi-label predictor whose frozen decision the primary rulebook explains.
_Avoid_: Any auxiliary head; the whole network.

**Box geometry**:
Measurements of complete reference rectangle unions in the native image frame; not diseased-tissue or lung-area measurements.
_Avoid_: Lung involvement percentage, clinical severity.

**Mask geometry**:
Box-union measurements normalized by quality-gated CheXmask lung masks or partitioned by mask-derived thirds; an algorithmic upper-bound proxy, reported in its own tier.
_Avoid_: Anatomical lobe involvement; validated lung burden.

## Audit outputs

**Reconstructed semantic**:
A feature estimated from a frozen image representation by the fitted transition; it never inherits the evidence tier of a measured reference.
_Avoid_: Ground truth feature.

**Smallest effect of interest**:
The prespecified relative reduction in normalized geometric error (ten percent) that the transition must exceed with confidence for the primary claim.
_Avoid_: Clinical relevance threshold.

**Variable-precision rule**:
A rule discovered from a granule in which at most ten percent of anchor patients disagree with the majority decision; described as certain only when flagged strict.
_Avoid_: Deterministic rule; certain rule (unless strict).

**Rule activation**:
At least one eligible exact rule fires, including cases in which exact consequents conflict.
_Avoid_: Accepted coverage.

**Accepted coverage**:
The proportion of inference-eligible images receiving one unconflicted exact rule consequent.
_Avoid_: Any fired rule.

**Computational abstention**:
A reason-coded inability of the symbolic audit to emit an accepted exact consequent under its frozen policy.
_Avoid_: Clinically safe deferral.

**Audit tax**:
The difference between rule and predictor reference accuracy on exactly the same accepted subset, always reported beside coverage.
_Avoid_: Model inferiority.

**Reference standard**:
The dataset label or reader annotation against which outputs are compared; it carries its evidence tier and its known noise.
_Avoid_: Ground truth.

## Models and audits (v4)

**Cell**:
One combination of backbone and bottleneck in the 2×2 model factorial. Each cell has its own A, transitions, thresholds and rulebooks; latents are never pooled across cells.
_Avoid_: Model variant (when a cell is meant); pooled encoder.

**`cnxt_grid`, `cnxt_gap`, `rn50_grid`, `rn50_gap`**:
The four cells: ConvNeXt-Tiny with the spatial-grid bottleneck (primary, A = 512), ConvNeXt-Tiny with global average pooling (A = 768; isolates the bottleneck), ResNet-50 with the spatial grid (A = 512; isolates the backbone), and ResNet-50 with global average pooling (A = 2048; the version-3 comparator).

**`rn50_gap_v3ref`**:
The v3 reference cell: the literal version-3 encoder (ResNet-50, ImageNet-only, global average pooling, A = 2048, fixed learning rate 1e-4, seed 17), outside the factorial, the hypotheses and the audits; reported descriptively as the bridge to the pilot (ADR-0004 decision 22).
_Avoid_: calling it the v3 comparator (that is `rn50_gap`).

**Spatial-grid bottleneck**:
The last-stage feature map reduced by a 1×1 convolution to 32 channels, batch normalization and ReLU, then averaged over an exact 4×4 grid of the 512² letterboxed canvas; A is the flattened 32×4×4 grid, and a single linear head reads it with no bypass to the logits.
_Avoid_: Attention map; saliency.

**Exact grid attribution**:
The per-grid-cell contribution to a grid model's logit, read exactly from the linear head, compared with Grad-CAM and with the radiologist boxes.
_Avoid_: Saliency estimate (for the grid models).

**Decision-span audit**:
A test of whether an audited head's decision direction lies in the span of the concept directions recovered by the transition, reported as the held-out R² of the head logit on the reconstructed concepts against random subspaces of equal dimension.
_Avoid_: Faithfulness proof.

**Cross-fitted encoder sensitivity**:
Five encoders per cell and seed, each trained without one patient-grouped outer fold of the train split, whose transitions predict B̂ for their own held-out fold; it measures how much encoder-training optimism inflates the transition.
_Avoid_: Validation, cross-validation (for this training-side design); say "cross-fit" or "out-of-fold".

**Out-of-fold rule substrate**:
The train split's out-of-fold B̂ and decisions: for fold k, an encoder that never saw fold k and a transition fitted on that encoder's own training rows give one B̂ per train study. Semantic gating, cut-points and rule discovery use only this substrate.
_Avoid_: Fit-row (in-sample) reconstructions.

**CheXpert pretraining**:
Pretraining of each backbone on the frontal train images of the full-resolution CheXpert-v1.0 release (14 observations, uncertain labels masked) before fine-tuning, on the workstation GPU in strict FP32. CheXpert is a pretraining-only source: never evaluated, never in A, B or T, not a study cohort. Its images never leave the workstation, and the pretrained weights are never published.
_Avoid_: CheXpert cohort; external CheXpert test.

## Production rules (v4)

**Production rule**:
An IF–THEN rule whose antecedent is a conjunction of at most three positive-form predicates over named semantic states or snapped thresholds, and whose consequent is a decision class of an audited head.
_Avoid_: Explanation of a single case; negated compound conditions.

**Production rulebook**:
The ordered decision list of at most 12 production rules plus a default rule for one in-scope head; the first rule that fires decides. It is always produced for an in-scope head.
_Avoid_: "An empty rulebook is acceptable" (for in-scope heads); rule set (when order matters).

**Default rule**:
The final rule of a production rulebook, which fires when no other rule does; its consequent is the majority class of the uncovered discovery rows, ties going to the negative class. Its tier is UNCERTIFIED unless it meets a certification criterion.
_Avoid_: Fallback diagnosis.

**Certification tier**:
The label each rule receives on the pooled validation split with the frozen seed-17 bundle, under criteria fixed before any validation outcome is seen: CERTIFIED, PROVISIONAL or UNCERTIFIED.
_Avoid_: "Validated rule" for any rule that is not CERTIFIED.

**CERTIFIED**:
At least 30 matched cases and a Wilson 95 % lower bound of precision of at least 0.75 on the pooled validation split.
_Avoid_: Clinically validated.

**PROVISIONAL**:
Not CERTIFIED, at least 10 matched cases and a point precision of at least 0.75.
_Avoid_: Validated; certified.

**UNCERTIFIED**:
Every other rule, including the default rule unless it meets a criterion above.
_Avoid_: Validated; failed rule (it stays in the rulebook and is reported).

**Pooled validation split**:
`validation_select` ∪ `validation_gate` of PadChest-GR (455 studies), used to assign certification tiers after the rulebooks are frozen.
_Avoid_: Test set.

**Candidate ladder L1–L3**:
The prespecified levels of the rule-candidate pool, searched separately for each consequent class: L1 confidence ≥ 0.90 and support ≥ 30; L2 ≥ 0.80 and ≥ 30; L3 ≥ 0.70 and ≥ 20. Every rule records its level.
_Avoid_: Threshold tuning.

**Sequential-covering list learner**:
The deterministic procedure that builds a production rulebook: it repeatedly appends the highest-level candidate still supported on the uncovered rows (ties broken by Wilson lower bound, support, fewer conditions, then predicate name), removes the covered rows, and stops at the size cap or when no candidate qualifies.

**Class-coverage guarantee**:
If any positive-consequent candidate exists at any ladder level and the list would otherwise contain no positive rule, the best positive candidate is appended when the list is below the cap, or replaces the last rule added when the list is at the cap.

**Snapping**:
Rounding each continuous cut-point to 2 significant figures in natural units, or to the registered named level, before certification, so the printed rule is exactly the tested rule.
_Avoid_: Post-certification rounding.

**Rulebook card**:
The one-page, publication-ready display of one production rulebook, generated from its canonical `rulebook.json`: ordered rules, default rule, tiers, ladder levels, support, precision with Wilson CIs, coverage and fidelity.

**Route (v4)**:
The tier of the first rule a case fires: `certified`, `provisional`, `uncertified` or `default`. The default route counts as "no certified rule evidence".
_Avoid_: Diagnosis; safe deferral.

## Governance and execution (v4)

**CPE-CXR-1**:
The cloud-processing exception that lets only derived training canvases, pseudonymous keys and labels of PadChest-GR `train` and `validation_select`, be processed on Modal and, since ADR-0004 decision 35, on Colab L4 runtimes and in one private Drive folder; everything else, CheXpert images and MIMIC included, stays on the workstation.
_Avoid_: Cloud copy of the cohort.

**S05 recipe lock**:
The marker `protocol/S05_RECIPE_LOCK.json`, committed after the PI approves the S05 recipe (HG-8a): the commit, the SHA-256 of `configs/v4/pretraining.yaml`, of the S05 code files and of the pinned CheXpert release list, and the PI's approval text, with a dated amendment row (a signed tag `s05-recipe-lock-v4` is optional). It lets CheXpert pretraining start before Freeze 1, because S05 reads only CheXpert; S05 refuses without it or when a hash no longer matches, and the OSF registration discloses it (ADR-0004 decision 36).
_Avoid_: Freeze 0; pretraining freeze (it is not a freeze marker and unlocks S05 only).

**Freeze 1**:
The signed annotated tag `protocol-v4.0.0` over the SPEC, `registry/` and `configs/`, plus the embargoed OSF registration; marker `PROTOCOL_TAG.json`. It precedes any use of `validation_select` and every fine-tune; S05 needs only the S05 recipe lock (ADR-0004 decision 36).

**Freeze 2**:
The encoder freeze, marker `FROZEN_ENCODERS.json`. It precedes latent extraction for `validation_gate`, `test`, RSNA and MIMIC rows.

**`FROZEN_ENCODERS.json`**:
The Freeze 2 marker: the checkpoint hashes of every fine-tuned encoder and the detector, with their fit records and cross-hardware results.

**Rules freeze (`FROZEN_RULES.json`)**:
The marker written at the end of rule discovery: encoders, transitions, snapped cut-points, ordered rulebooks and tier criteria. It precedes the opening of `validation_gate` for certification.

**Freeze 3**:
The audit-bundle freeze, marker `FROZEN.json`: encoders, transitions, cut-points, tier-labeled rulebooks, certification outcomes, ETM and crosswalks. It precedes any `test`, RSNA or MIMIC unblinding.

**Wave**:
One batch of fine-tuning specifications submitted together to the Modal app `cxr-train` (cost-guarded) or run in Colab L4 sessions (S08; compute-unit-guarded), and ledgered.

**Projected-cost guard**:
The check that refuses to start a Modal wave if the ledgered spend plus the wave's projected cost would breach the $100 cumulative Modal cap (ADR-0004 decision 35).
_Avoid_: Budget estimate (the guard is a hard refusal).

**Compute-unit guard**:
The check that refuses to start a Colab wave unless its projected compute units × 1.5 are at most the balance the PI read before it (ADR-0004 decision 35). A shortfall goes to the PI; scope is never cut.

**Hardware bridge**:
The seed-17 full-train fit of each cell repeated on the Colab L4: 4 fits outside the 138 study fine-tunes, compared with their L40S twins on `validation_select` only and never used in a bundle, a rulebook or an evaluation (ADR-0004 decision 35; the PI's proposal, retained in the review draft; HG-8 approval pending; D53).
_Avoid_: The v3 reference cell (the bridge to the pilot).

**Ledger**:
An append-only CSV (`cloud/modal_ledger.csv`, `cloud/colab_ledger.csv`) recording every cloud upload, deletion, wave, fit and cost, with hashes and never row keys.
_Avoid_: Dashboard log (never evidence).

**Night slot**:
Until ADR-0004 decision 36, a night or weekend period that the PI granted for X-ray GPU jobs on the workstation, because the MRI project has priority on the GPU. Since decision 36, X-ray jobs may use the GPU at any hour the PC has power, unless the PI says the MRI project needs it (HG-10, a standing grant the PI can withdraw); a job still starts only after the GPU-isolation check exits 0.

**Safe stop**:
Stopping a running workstation job with `docker stop` (SIGTERM), through `scripts/host/safe_stop.ps1`, which the PI runs about 10 minutes before a scheduled power cut: S05 writes a checkpoint at the next optimizer-step boundary, and a unit-based stage leaves its unfinished unit to be redone. After power returns, `scripts/host/resume.ps1` runs the isolation check and continues the next unfinished unit (ADR-0004 decision 36).
_Avoid_: `docker kill` (it writes no checkpoint).

**Readiness-gated**:
Scheduling by acceptance checks instead of dates: each stage starts as soon as its predecessors' checks pass.
_Avoid_: Milestone date; deadline (other than the Special Issue deadline and the MIMIC cut-off).
