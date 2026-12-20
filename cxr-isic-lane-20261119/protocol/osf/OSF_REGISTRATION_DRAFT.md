# OSF registration draft: CXR-TRANS-AUDIT protocol 4.0.0 (Freeze 1)

**Status: DRAFT, NOT SUBMITTED.** Stream 3 (Claude) drafted this on 18 October 2026 for the PI and updated it on 21 October 2026 against the PI decisions and amendment rows recorded since 19 October (`protocol/osf/OSF_DRAFT_CHANGES_20261021.md` maps those changes to their sources), on 22–23 October 2026 against the PI's A7 interview decisions (rows A7-*-20261022-K01…K50, A7-REC-20261023-RECON and A7-SCI-20261023-R04W2B), on 25 October 2026 for the Freeze 1 package (M-22), and on 26 October 2026 for the foreknowledge and exposure correction FZ-1 (integrator ruling `reviews/20261026_S1_NORMAL1_and_FREEZE1_V1_V5_Codex_integrator_RULINGS.md`); the 25 and 26 October changes cite their sources inline. Nothing has been entered on OSF and nothing has been uploaded (HG-9 is open). The PI signs the tag `protocol-v4.0.0`, enters this text and submits the registration (SOP-04 §1.6). Fields marked **[PI]** need the PI's choice or a value that exists only at the freeze. Items marked **[OPEN]** need a decision before registration; the change file lists them as questions. Every number in this draft comes from `SPECIFICATION.md` 4.0.0 as amended through the PI decisions of 25 October 2026, from aggregate qualification records, from the aggregate counts of the MIMIC sample-freeze and acquisition records, or from the fixed whole-table transport aggregates of the S01 structural observations (M-13, M-18); none is a study result. PadChest-GR entity and split counts are nominal release-reported values, not observations (Foreknowledge). The PI confirmed the recorded readings of the A7 interview (Topics 1–14) on 22 October 2026; this remains a draft pending the final A7/HG-8 approval of the exact text, and HG-7, HG-9, the signed tag and this registration remain open.

## 0. Facts checked on OSF's own pages (18 October 2026)

| Fact | Source (URL), date checked | What the page says (paraphrased) |
|---|---|---|
| Template name and version | https://api.osf.io/v2/schemas/registrations/ (OSF API v2 listing of registration schemas), 18 Oct 2026 | Active templates include **"OSF Preregistration"** (schema version 4, id `697b72f611a8e98484c6139b`), "Secondary Data Preregistration" (version 3), "Open-Ended Registration" (version 3) and "Simulation Study Template" (version 1). |
| Template fields | https://api.osf.io/v2/schemas/registrations/697b72f611a8e98484c6139b/schema_blocks/, 18 Oct 2026 | Sections Overview, Research Design, Sampling, Variables, Analysis Plan and Other, with the questions used in §2 below. |
| Embargo of up to four years | https://help.osf.io/article/330-welcome-to-registrations, 18 Oct 2026 | A registration may be embargoed for up to four years, counted from its creation date. Ending an embargo early needs approval by all project administrators. |
| Automatic approval after 48 hours | https://help.osf.io/article/330-welcome-to-registrations, 18 Oct 2026 | A submitted registration is approved automatically after 48 hours unless the administrators act first; this does not apply to registrations submitted to a community-run registry. |
| Files are fixed after submission | https://help.osf.io/article/330-welcome-to-registrations, 18 Oct 2026 | Documents cannot be uploaded to or changed in a registration after it is submitted. The registration's responses can later be updated, but its files cannot. |

**Consequences for SOP-04.** The three `[TO VERIFY]` items of SOP-04 §1.6 steps 4–6 are now verified as above. The template recommended here is **OSF Preregistration** (version 4), because its fields match what the registration must carry: hypotheses, sampling plan, variables, analysis plan and inference criteria. SOP-04 §1.6 step 4 suggested "Open-Ended Registration" with only a summary until the Freeze 1 package; it now takes the form text from this draft's complete reviewed responses (§1–§2) and keeps the template, schema and live form-label check pending for the actual submission. The alternative for studies of existing data is "Secondary Data Preregistration" (version 3). Its fields (datasets used, data access, prior knowledge, effect size, statistical power) also fit, but it duplicates the foreknowledge statement. SOP-04 §5's "registration update if OSF offers one [TO VERIFY]": OSF allows updates to responses but not to files, so a `protocol-v4.0.x` amendment is uploaded to the OSF *project* and summarised in a registration update.

**Attached files (uploaded to the project before registering; SOP-04 §1.6 step 3).** `SPECIFICATION_v4.0.0.pdf`, `SPECIFICATION.md`, `tag_manifest_v4.0.0.sha256`, `tag_record.txt`, and `S05_RECIPE_LOCK.json` (S05 began before the registration). **[PI]** project URL and registration URL. The embargo end date is the exact date the PI sets and confirms with the eventual registration package (embargo entry below); no date is supplied in this draft.

**Embargo end date: [OPEN: set by the PI at OSF submission (M-21)].** On 25 October 2026 the PI chose to leave the embargo end date open until submission (`requests/20261025-1857_PI_Modal_acceleration_interview_FINAL.md`, SHA-256 `f2409804f97220f9e30603454284ddb8411ba8852a2ad241df46a6ad7b687992`, M-21: "Decide at submission": "Leave it open until I submit."). The exact date is entered and confirmed by the PI with the eventual exact OSF package; OSF allows at most four years from the registration's creation (§0). No question about the date or duration is open now: the PI's FINAL of 26 October 2026 (`requests/20261026-1435_PI_M18_A7_Q02_Q04_ACT01_FINAL.md`, SHA-256 `a6339d8862ef34252439dd7209a40899ceeace36a8a5b5218dbfc0f224f98051`, limits) records that M-21 stays "Decide at submission" and that "the earlier two-year statement stays history", and the integrator's disposition (`requests/20261026-1437_Codex_integrator_to_Stream3_M18_A7_PI_FINAL_ADOPTED_ACTIONS.md`, SHA-256 `b57347bf7d30dc38bcc43cc6954a7057fcf38040e34e6fb0212913d2254dc20f`) does not restore it as a current choice. This draft chooses no date or duration. History: the 22 October 2026 decision recorded two years, ending about November 2028, with the exact date to be confirmed by the PI at OSF submission (clarification `requests/20261023-0109_Claude_main_A7_interview_record_clarifications.md`, item 7; A7-REC-20261023-RECON, item 7). Historical record: the FINAL interview answers (SHA-256 `087518616b3466a02b11fa91b8145443f35b2cde5c9bef67d46b2c4b69622dca`, Topic 3, item 3) read "**OSF embargo end date:** 2 years after submission. Early release at S20 is unchanged." The recorder's clarification (`requests/20261023-0109_Claude_main_A7_interview_record_clarifications.md`, item 7) states that the question concerned the OSF registration embargo, that "after submission" in the answers file is the recorder's paraphrase and the record anchors only to "about Nov 2028", and that no absolute date was selected; whoever prepares the OSF submission computes the exact end date and asks the PI to confirm it there, with the eventual exact OSF package (integrator review item 7; A7-REC-20261023-RECON). SOP-04 plans to end the embargo early at submission (S20), so that reviewers can open it.

## 1. Title, description and contributors

- **Title:** CXR-TRANS-AUDIT: semantic transition matrices and certified production rules for auditing chest X-ray opacity classifiers (protocol 4.0.0)
- **Description:** Preregistration of `SPECIFICATION.md` 4.0.0 (signed tag `protocol-v4.0.0` at commit **[PI: commit hash]**). File hashes are in `tag_manifest_v4.0.0.sha256`. Retrospective research use only; no new clinical data or clinician involvement.
- **Contributors:** Pavlo Radiuk, Oleksander Barmak, Iurii Krak (SPEC §18; D35).

## 2. OSF Preregistration fields

### Overview

**Research questions or hypotheses.**

Co-primary hypotheses, fixed sequence at α = 0.05 (SPEC §3.3; D12, D28), on the PadChest-GR internal test split with fine-tuning seed 17:

- **H1.** The 95 % patient-cluster percentile-bootstrap lower bound of ρ(`cnxt_grid`) exceeds 0.10. ρ is the patient-weighted relative reduction in training-SD-normalized MAE of the ridge transition against the observed-training-mean baseline. It is averaged over three families of box-geometry targets: union area {`box_union_fraction`}, centroid {`box_centroid_x`, `box_centroid_y`} and bands {top, middle, bottom fractions}. `cnxt_grid` is a ConvNeXt-Tiny classifier with a 4 × 4 spatial-grid bottleneck.
- **H2** (tested only if H1 is accepted). The 95 % lower bound of Δρ = ρ(`cnxt_grid`) − ρ(`cnxt_gap`) exceeds 0: with the backbone fixed, the grid bottleneck reconstructs geometry better than global average pooling.

Key secondary estimands (SPEC §3.3). Items 1–3 and 9 are the five tests of Benjamini–Hochberg family F6, item 5 is family F7 (one test per cell) and item 6 is family F8 (one random-subspace test per cell), each at q = 0.05 within its own family (SPEC §13.3). Items 4, 7 and 8 are descriptive and belong to no Benjamini–Hochberg family:
1. the backbone contrasts;
2. the ResNet-50 bottleneck contrast;
3. the interaction;
4. seed variance over five fine-tuning seeds (descriptive);
5. cross-fit optimism;
6. the decision-span audit;
7. pretraining-seed variance (descriptive; the only deferrable analysis; see Analysis Plan);
8. the descriptive pretraining contrast against the 3.0.0 reference encoder;
9. **superiority of `cnxt_grid` over the mean baseline**: 95 % lower bound of ρ(`cnxt_grid`) > 0, the fifth test of family F6. It is outside the fixed sequence and never gates H2 (amendment of 18 October 2026).

Further falsifiable predictions H3–H7 (SPEC §3.4):
- **H3:** laterality AUROC ≥ 0.75.
- **H4:** affine adequacy.
- **H5:** certified route coverage ≥ 0.30 with fidelity ≥ 0.80.
- **H6:** transfer to RSNA, lower bound of ρ > 0.
- **H7:** ETM reduces the finite-action defect by ≥ 30 % at ≤ 5 % RMSE increase.

**Headline deliverable (not a hypothesis).** Each in-scope head always receives a production rulebook: an ordered IF–THEN list of at most 12 rules of at most 3 conditions, ending in a default rule. Each rule is labelled CERTIFIED, PROVISIONAL or UNCERTIFIED on the pooled validation split (SPEC §11.8, E29). Three rulebook adequacy criteria are reported as met or not met. A CERTIFIED-minority label for positive-consequent rules (E34) counts only toward a named sensitivity version of criterion 1.

**Foreknowledge of data or evidence:** *"Authors have observed the data, but have not performed the proposed analyses."* The PI confirmed this field **together with** the complete disclosure below, not the sentence alone (M18-Q03, "A — Confirm with disclosure"; `requests/20261026-1435_PI_M18_A7_Q02_Q04_ACT01_FINAL.md` (SHA-256 `a6339d8862ef34252439dd7209a40899ceeace36a8a5b5218dbfc0f224f98051`); integrator disposition `requests/20261026-1437_Codex_integrator_to_Stream3_M18_A7_PI_FINAL_ADOPTED_ACTIONS.md` (SHA-256 `b57347bf7d30dc38bcc43cc6954a7057fcf38040e34e6fb0212913d2254dc20f`)). The disclosure text below is drafted for the normal exact review; its exact bytes are not yet reviewed or accepted.

**Explanation of foreknowledge and managing unintended influences.**

What the authors have observed:
- **PadChest-GR train split.** It was observed in the September 2026 pilot behind the BAITmp-2026 workshop paper. That pilot fitted the 3.0.0 design (ImageNet-only ResNet-50 with global average pooling) with five-fold patient-grouped cross-fitting, and its train-split results informed pre-freeze revisions R1–R4 (`protocol/amendments.md`, 2026-09-29) and the H1 precision analysis (SPEC §3.6).
- **CheXpert, before this registration.** CheXpert pretraining (stage S05) ran before this registration under its recipe lock, on CheXpert data only (see Other).
- **The source schema.** The header of the hash-bound PadChest-GR master table was read in the pinned container under M-11 and M-12.
- **Limited, authorized whole-table processing of PadChest-GR fields (M-13, M-18).** Under the dated PI-authorization records A7-REC-20261025-M13-WHOLE-TABLE-CENSUS and A7-REC-20261026-M18-Q01-NORMAL-SYNTAX, approved local code, run on the workstation in the pinned Linux container on the read-only, hash-checked release, has processed fields of the whole master table, including label, label-group and English-sentence fields and rows assigned to the outcome-sealed partitions (`validation_select`, `validation_gate`, test). It did so for bounded syntax and transport aggregates only, and reported only fixed whole-table aggregate counts: no per-row value, row identifier, example or per-split output. The measured transport facts are 8,787 CSV transport records and 4,555 raw identity tuples; the actual identifier domains, joins, split membership and clinical membership remain UNBOUND (`requests/20261026-1223_Codex_integrator_to_S1_Stream2_Stream3_7C4FC375_M18_MERGE_AND_NEXT_ACTIONS.md`, SHA-256 `ee60e1ecabcbe90ec1e406158fda1c2cb8fa3095bef6a435927774e323bc59c3`). The latest fixed diagnostic (M-18, three predeclared full-field Normal-token text patterns in the label-group field) conserved the 8,787 CSV records within its fixed 108-cell domain. These observations are OBSERVED_NOT_ADMITTED syntax and transport evidence. They establish no scientific Normal or negative membership, no clinical label decoder, no validation of unique-entity, split or join counts, and no scientific S01 acceptance; they are not a scientific validation, and they did not open `validation_select` or any other sealed partition for modeling or analysis (integrator ruling `reviews/20261026_S1_NORMAL1_and_FREEZE1_V1_V5_Codex_integrator_RULINGS.md`, SHA-256 `4f7f44b002b2c5cfc80065e940919eb760628dce889272f014bfdc5b5cd3090f`, FZ-1).
- **Nominal design counts, not observations.** The PadChest-GR counts used in this registration (4,555 frontal studies; train 3,185, validation 455, test 915; a patient-grouped official split in which no patient spans splits) are nominal values reported by the release and its paper and carried in SPEC §4. No source observation made for this study validates the unique study, image or patient counts, the split sizes or the absence of patient overlap; the 8,787 CSV records and 4,555 raw identity tuples above are transport facts, not entity counts.

- **MIMIC catalogs, as aggregate counts only.** PhysioNet access was verified on 20 October 2026. On 21 October 2026 the 2,000-patient sample was drawn by the rule of SPEC §4.3 from the official MIMIC-CXR catalogs (image metadata, split, image-file and study-identifier lists) and the MIMIC-IV 3.1 patient ages, with no label file present. It was frozen by commit `e6ddb55702e8444f76bf1f39e78157c4735ee571` before any label, report text or derivative was downloaded (`protocol/mimic_sample_freeze.json`, SHA-256 `852014a3dfd718caa88b84dfcc80c52548f1dfc6847c335a36254b37ab2e47bc`). The label and image files were then acquired to the workstation on the same day (`docs/protocols/S18_ACQUISITION_2026-10-21.md`, commit `ca4628b`). This catalog, sample and acquisition work was label-blind, and no use of MIMIC outcomes is authorized by it.

What the authors have not observed:
- No outcome, label value or model output of `validation_select`, `validation_gate` or test has been reported, viewed or analysed per record or per split, and none has been used for modeling, selection, thresholds or any registered analysis. The only processing of fields in those rows is the whole-table aggregate syntax and transport processing disclosed above, which is not described here as "no label field has been read".
- No outcome, label or model output of RSNA has been read.
- No MIMIC label, report text, image or outcome has been read or analysed.
- None of the registered held-out analyses has been performed.

How unintended influence is controlled:
- The sealed partitions are opened only by code gated on hash-verified freeze markers (Other, below).
- The whole-table processing under M-13 and M-18 is bounded by its dated records: fixed aggregate outputs only, with no per-row, per-split or identifier output; the negative-row policy (D-A9, SPEC D8) is unchanged; and every outcome and modeling seal remains in force.
- The MIMIC sample was fixed label-blind, and MIMIC outcomes open only after `FROZEN.json`, at stage S18 on the workstation.
- CheXpert pretraining (S05) ran before this registration under a recipe lock (see Other).

### Research design

- **Study type:** *Other*: a retrospective computational study of existing, de-identified chest radiograph datasets; confirmatory analyses on sealed held-out partitions and production of tier-labelled rulebooks. The PI confirmed this wording (M18-Q04, "A — Confirm study type (Rec.)"; `requests/20261026-1435_PI_M18_A7_Q02_Q04_ACT01_FINAL.md` (SHA-256 `a6339d8862ef34252439dd7209a40899ceeace36a8a5b5218dbfc0f224f98051`)). It describes the design and attests no accepted data or result. **[Pending check: the form label against the actual OSF registration form when it is completed; no registration form is opened or completed by this record.]**
- **Intention for causal interpretation:** *No causal relationship inferred* (SPEC §17 lists causal explanation as an unsupported claim).
- **Blinding of experimental treatments:** *No blinding is involved* (no participants or treatments).
- **Additional blinding during research or analysis:** The evaluation partitions are sealed in code and open in a fixed order, each only after a hash-verified marker exists:
  - `validation_select` after this registration (`PROTOCOL_TAG.json`).
  - `validation_gate` (pooled certification) after `FROZEN_RULES.json`.
  - Test, RSNA and MIMIC after `FROZEN.json`.

  Latents for `validation_gate`, test, RSNA and MIMIC are extracted only after `FROZEN_ENCODERS.json`. Code refuses any earlier access (SPEC §12.6).
- **Study design:** A 2 × 2 factorial of backbones {ConvNeXt-Tiny, ResNet-50} × bottlenecks {4 × 4 spatial grid, global average pooling}, all CheXpert-pretrained, with five fine-tuning seeds per cell. There are full-train encoders (primary) and five-fold cross-fitted encoders (rule substrate and cross-fit sensitivity), plus the literal 3.0.0 encoder as a descriptive reference cell (SPEC §8.1). A matrix A of latents is extracted per encoder, and a ridge transition T maps A to the semantic table B (75 features). Production rulebooks are learned on cross-fitted out-of-fold train rows and certified on the pooled validation split. Test and RSNA serve for the final evaluation of the frozen bundles. Every fine-tune, full-train and cross-fitted, runs on NVIDIA L40S GPUs (Modal) in strict FP32; CheXpert pretraining (S05) runs on the workstation GTX 1080 in strict FP32, and every matrix A is extracted on the workstation from hash-verified checkpoints. No study step or study data uses Google Colab or Google Drive, and no hardware-bridge comparison is run (amendments of late 18 October 2026).
- **Randomization:** No randomized treatment. All random processes are seeded and recorded: fine-tuning seeds {17, 23, 42, 101, 202} (17 is the primary bundle), pretraining seeds, bootstrap seed 20260906, and the fold manifest frozen at S01.

### Sampling

- **Data collection procedures.** No new data are collected. The study cohorts are:
  - **PadChest-GR**, official release, development and internal test, with its official train / validation / test split. Validation is divided into `validation_select` and `validation_gate`, as SPEC §12.2 specifies. Source authority for the release, decided by the PI as source owner (`requests/20261025-1857_PI_Modal_acceleration_interview_FINAL.md`, SHA-256 `f2409804f97220f9e30603454284ddb8411ba8852a2ad241df46a6ad7b687992`; no frozen value changes):
    - **Columns (M-11, M-12).** The header row of the exact BIMCV `master_table.csv.zip`, identified by its SHA-256 in the retained hash inventory of the original files, is the authority for its own column names; no external column document is required. It is read in the pinned Linux container from a read-only mount, with the file's SHA-256 checked before and after the read (draft row A7-DOC-20261025-M11-HEADER-AUTHORITY).
    - **Membership (M-14), conditional.** Study membership and partitions come from the official split column of the hashed release plus the registered SPEC §12.2 recipe for the `validation_select`/`validation_gate` sub-split; no separate owner membership file is used. This applies only if the hashed release has such a split column: if it is absent or ambiguous, membership stays unresolved and goes back to the PI, and no column, membership, partition, salt or ratio is invented (conditional draft row A7-DOC-20261025-M14-RELEASE-SPLIT).
    - **Technical QC (M-16).** No owner (BIMCV) technical-QC or disposition records exist. The registered automated technical QC of stage S02 (decode, canvases, CheXmask binding) is the QC record, with every pending or failed disposition retained; no clinical adjudication gate is added.
  - **RSNA Pneumonia Detection Challenge annotated release**, external test A, with the official RSNA-to-NIH mapping.
  - **MIMIC-CXR family**, external test B: MIMIC-CXR-JPG 2.1.0, the MIMIC-CXR 2.1.0 reports, Chest ImaGenome 1.0.0 and MS-CXR 1.1.0, with MIMIC-IV 3.1 for adult age. The PI returned it to this paper on 20 October 2026 (SPEC §4.6; amendment rows of 20 October 2026). It is evaluated at stage S18 on the workstation only, with the frozen bundles of the 20 full-train encoders and the frozen crosswalk. It is reported as a separately dated extension, never pooled, and its results do not revise conclusions drawn from the internal test or RSNA (SPEC §4.6).

  Auxiliary layers and sources:
  - **CheXmask** masks, an auxiliary algorithmic layer.
  - **CheXpert-v1.0**, used for pretraining only. Its frontal train images stay on the workstation, and it is never evaluated.

  Data use follows each provider's agreement and the cloud processing exception CPE-CXR-1 (SPEC §12.5). Only training-side derived canvases and labels may be processed, in the PI's private Modal workspace. No study data go to Google Colab or Google Drive, and `validation_gate`, test, RSNA and MIMIC never leave the workstation.
- **Sample size.** PadChest-GR, nominal release-reported design counts (SPEC §4): 4,555 frontal studies (4,459 patients): train 3,185 (3,123 patients), validation 455 (pooled for certification), test 915. No source observation made for this study validates these unique entity or split counts or the absence of patient overlap; the measured transport facts so far are 8,787 CSV records and 4,555 raw identity tuples, with actual domains, joins and membership UNBOUND (Foreknowledge, above). The test split is expected to hold about 62 localized core-positive studies (6.8 % in the pilot). RSNA: every eligible image under the frozen eligibility rules of SPEC §4 and §12; H6 uses rows with complete boxes; the count is reported in the flow table. MIMIC: the label-blind sample of 2,000 adult patients (MIMIC-IV 3.1 `anchor_age` > 18), 6,973 frontal studies with one image each (AP 4,213; PA 2,760), frozen on 21 October 2026. The `mimic_mscxr_selected_positive` stratum uses the MS-CXR pairs joined to MIMIC images inside or outside the sample: 1,047 images, 1,020 of them outside the sample. Analysable counts after input QC are reported in the flow table.
- **Sample size rationale.** The sample is fixed by the official splits. SPEC §3.6 justifies H1's criterion against it with a simulation calibrated to the pilot's saved aggregates. With 915 test studies, the expected half-width of the 95 % interval of ρ(`cnxt_grid`) is 0.042–0.054 at a true ρ of 0.10. H1 has power 0.80 from a true ρ of about 0.20 (least favourable transfer model). Key secondary estimand 9 has power 0.80 from about 0.09 unadjusted, and from 0.11 in the Benjamini–Hochberg worst case. The pilot's ρ was −0.043 (−0.074 to −0.015) with the 3.0.0 encoder. A non-accepted H1 is therefore a plausible outcome; it will be reported as such, and the criterion is not tuned.
- **Starting and stopping rules.** None: the cohorts are fixed and fully analysed. The only date-dependent rules are these:
  - MIMIC returned to this paper on 20 October 2026 by dated amendment, with access verified before the 6 November 2026 cut-off. It stays in only if S18 finishes before the results freeze (S19); otherwise it is `BLOCKED_DATA_ACCESS` in this paper (D46).
  - W2b is deferred to the first revision if the results freeze (S19) for H1, H2 and the key secondary estimands other than estimand 7 is not complete by 20 November 2026. If everything else is complete by 20 November 2026 and only W2b is late, W2b moves to the first revision automatically, on the date alone, with no PI discretion to wait (PI decisions of 22 and 23 October 2026; final HG-8 pending). This is a deferral, not a removal: every other analysis stays required, the same supplementary marker and disclosure apply, and no result enters the decision; a machine-readable trigger for this case is future reviewed technical work.

  Both rules depend on dates, never on results.

### Variables

- **Manipulated variables.** The model conditions of the factorial:
  - backbone (ConvNeXt-Tiny, ResNet-50);
  - bottleneck (4 × 4 grid, global average pooling);
  - fine-tuning seed;
  - for the ConvNeXt cells, the pretraining seed (W2b).

  The transition estimator (mean, pseudoinverse, ridge, nonlinear) and the discretizer and rule-policy settings are prespecified ablations (SPEC §13.3).
- **Measured variables.**
  - The six primary box-geometry targets of PadChest-GR's radiologist boxes.
  - Core-finding laterality (`core_left`, `core_right`, `core_bilateral`) from radiologist-reviewed location labels.
  - The 75-feature semantic table B (SPEC §6; registry `registry/semantic_registry.yaml`).
  - The classifier's head outputs and decisions `d_model` at the development-calibrated threshold. The head set is frozen only when every selected source category maps exactly to registry tokens. An uncovered exact finding label leaves its category unresolved and refused; no label or category is dropped, no negative is inferred and no crosswalk is invented. Every S06–S09 fit, including the core head, waits until all selected mappings resolve, and removing a category needs a separate dated amendment (PI decisions of 20 October 2026; SPEC §3.1). The authority for which finding labels belong to each selected category (whole heads) is the public Table A.1 of the PadChest-GR paper (arXiv:2411.05085v1; pinned excerpt SHA-256 `f78c1191c77a6cf4fb104459a9d772f2ddeb0a204fe458fd30aff43185119e58`). The table comes from the paper and is not authenticated against the release; labels it does not cover stay refused, nothing is invented, and every selected category is kept (`requests/20261025-1857_PI_Modal_acceleration_interview_FINAL.md`, M-15; draft row A7-DOC-20261025-M15-TABLE-A1-AUTHORITY).
  - Negative labels follow the registered negative policies unchanged: primary `tiered_negatives_v3` (reviewed negative sentences, the released negative-sentence labels and Normal studies) and the sensitivity `whitelist_only` (SPEC D8; registry `negative_policies`). Negative sentences do not establish all-category absence, and missing labels or boxes do not establish negatives; no route is added or removed, and the released negative-sentence and Normal-study negatives are used only after their original-source encoding is established and every existing read and acceptance prerequisite holds (PI decision D-A9, `requests/20261024-1431_PI_D-A1_negative_row_policy_FINAL.md`, and its clarification `requests/20261024-1520_PI_D-A9_scope_clarification_D8_unchanged_FINAL.md`; draft row A7-REC-20261024-D-A9). The route to that encoding is an aggregate structural census of the whole master table, run in the pinned container, which reports aggregate pattern counts only: no row identifiers, per-row values or per-split breakdown (M-13); D-A9 is unchanged. The census and the M-18 Normal-token syntax diagnostic completed so far are syntax observations only: they have not established that encoding, and scientific S01 acceptance remains open.
  - The latents A (SPEC §8.3).
  - Grid attribution and Grad-CAM maps.
  - Detector outputs.
  - On RSNA: boxes and mask-assigned side.
  - On MIMIC: the report-derived, Chest ImaGenome scene-graph and mask-only references, and the MS-CXR phrase boxes of the selected stratum (SPEC §12.2).
- **Indices.**
  - ρ_j, ρ_fam and the aggregate ρ (SPEC §3.3), and Δρ (E21).
  - The RMSE-based secondary aggregate.
  - Per-rule `m_i`, `k_i` and Wilson bounds, with tiers (E29) and CERTIFIED-minority (E34).
  - Balanced fidelity to `d_model` (E30).
  - Route coverage and fidelity per tier.
  - Decision-span R² and its random-subspace percentile.
  - Grid-attribution energy inside the box and pointing.
  - ETM finite-action defect.

### Analysis plan

- **Statistical models.**
  - Per cell and seed, a full-train ridge transition T from A to the B targets, with cross-fitted T_k giving one out-of-fold reconstruction per train study (SPEC §9).
  - Production rulebooks:
    - variable-precision rough-set candidates on the ladder L1–L3;
    - a deterministic sequential-covering list learner with a class-coverage guarantee;
    - cut-points from Gaussian WEDD, snapped before discovery (SPEC §11).
  - Baselines on the same predicates: CART (≤ 12 leaves), 1R and majority class.
- **Transformations.**
  - Targets are normalized by the training SD.
  - Patient-weighted averaging: the mean of within-patient means.
  - Snapping of cut-points to two significant figures or registered levels.
  - The other preprocessing steps of SPEC §8.2 and §9.
- **Inference criteria.**
  - H1 and H2 are judged in fixed sequence by two-sided 95 % percentile intervals from 2,000 paired patient-cluster bootstrap replicates (seed 20260906). For H2, both cells share the same patient draws. No correction is needed.
  - Key secondary tests use Benjamini–Hochberg at q = 0.05 within families F1–F8 (SPEC §13.3). The bootstrap-judged families use the bootstrap p-value consistent with the percentile interval: two-sided p = min{1, 2·min(#{θ* ≤ θ0}, #{θ* ≥ θ0}) / B_valid}, where B_valid is the number of valid bootstrap replicates. A numeric zero is displayed as p < 1/B_valid, and BH uses 0. NE intervals have no inferential p, and descriptive outputs stay outside BH. An NE member counts as p = 1 toward m and is never rejected (PI decisions of 22 October 2026; final HG-8 pending).
  - **Blocked members and the expected scope.** If MIMIC's planned F3 comparisons are unavailable at the results freeze, they keep their F3 identities and `BLOCKED_DATA_ACCESS` status and count in the planned family size m of the F3-MIMIC sub-family. An internal never-reject placeholder of 1 enters only the adjustment arithmetic, the available members are adjusted over the full planned membership, and the blocked members' reported effect, interval, p-value, q-value and rejection are all null (PI decision of 20 October 2026, re-read on 22 October 2026 to apply inside F3-MIMIC, final HG-8 pending; SPEC §13.3). The results freeze also binds an expected-scope inventory derived from the frozen definitions, so that every planned member of every family is reported as estimated, `NE` or `BLOCKED_DATA_ACCESS` and none is dropped (SPEC §13.3). F1 and F2 compare every target that passes the data-support gates (SPEC §3.3), identical in every cell; the reconstruction-gate subset is reported as a sensitivity. F3 is two separate sub-families, F3-RSNA and F3-MIMIC, each with its own Benjamini–Hochberg control at q = 0.05, so that MIMIC cannot revise RSNA conclusions. An F3 member for a dataset is an internal F1/F2 ρ target that is harmonizable to that dataset in the registry and has a supported (not `UNSUPPORTED`) evidence source for it; metadata is never a member. Each member mirrors its internal F1/F2 test (same statistic, null value and direction) on the external rows; a Boolean member without an internal analogue uses AUROC, null 0.5 (a statistic only for an otherwise eligible member that lacks an analogous internal statistic; it creates no external-only member, and if no such member exists under the frozen inventory, zero applicable fallback members are reported; A7-REC-20261023-RECON). All four factorial cells, seed 17 only. Within F3 (D-F3d, D-F3e), PA vs AP and ImaGenome gold vs silver are descriptive splits; the MIMIC E2C agreement comparators, MIMIC's 20 full-train bundles, `opacity_core` label compatibility, per-tier rule fidelity, MS-CXR localization and the shared-geometry sensitivity are descriptive; H6 stays a named, prespecified single test with its own p, outside the families. F4 compares entropy-only, three-quantile and uniform WEDD against the primary WEDD by the balanced-fidelity difference of each comparator's core rulebook against WEDD's (null 0, two-sided); the WEDD-settings grid, depth three, cut stability, compactness, tiers and default-route rate are descriptive. F5 tests only the "Rule policy" row, one factor at a time (q 4/12, 2 conditions, cap 6, L1-only ladder, strict-only granules and the shared-geometry set: the seven inferential variants; PI decision of 23 October 2026, R04 confirmed), by the balanced-fidelity difference against the primary policy (null 0, two-sided); tier-bound variants change only certification, so they are descriptive, reported as certified counts on pooled validation; the Mask tier, Rule substrate/certification, Reference definition and Symbolic source rows are descriptive. F4 and F5 use the core head, primary cell `cnxt_grid`, seed 17 and the internal test. Every comparator rulebook is frozen in `FROZEN_RULES.json` together with the primary, and every F5 variant is frozen, before `validation_gate` opens (SPEC §13.3; PI decisions of 22 and 23 October 2026; final HG-8 pending).
  - Certification tiers and the CERTIFIED-minority label use fixed criteria: CERTIFIED needs m ≥ 30 and Wilson LB ≥ 0.75; PROVISIONAL needs m ≥ 10 and precision ≥ 0.75; CERTIFIED-minority needs a positive consequent, m ≥ 15 and Wilson LB ≥ 0.60.
  - No threshold or criterion is tuned on evaluation data.
- **Data inclusion and exclusion.** Adult frontal studies passing the input-QC rules of SPEC §8.2, with the official split assignment. Exclusions are counted by split and reason. The cohort, input size and every frozen value are never changed after outcomes are seen.
- **Missing data.**
  - Conditional targets use observed-reference denominators, and missing or indeterminate labels are masked.
  - A quantity with an empty denominator, unsupported reference, or fewer than 95 % valid bootstrap replicates is reported as `NE` with a reason code, never as zero.
  - The aggregate ρ needs at least two estimable families and two targets; otherwise it is withdrawn and feature-level results are reported.
- **Other planned analysis.** Required audits (decision 9):
  - ETM;
  - exact grid attribution with Grad-CAM in all four cells;
  - the decision-span audit;
  - randomization and permutation controls;
  - the Faster R-CNN detector comparison.

  Sensitivities and ablations are those of SPEC §13.3, including cross-fitted-ensemble and `validation_gate`-only certification. **Deferral rule:** only W2b (the four pretraining-sensitivity fine-tunes and key secondary estimand 7) may move to the first revision of the same paper, under the date rule above. Everything else is required, and the date moves instead.

### Other

**Context and additional information.**

*CheXpert pretraining before this registration (disclosure required by ADR-0004 decision 36; SOP-04 §1.0).* CheXpert pretraining (stage S05) began on 17 October 2026 at 18:40:05 UTC (21:40:05 Kyiv), the start of its first fit, ResNet-50 seed 17 (`protocol/qualification/s05a_resnet50_completion_20261018.json`, `fit_started_utc`), before this registration, under the recipe lock `S05_RECIPE_LOCK.json`:
- recipe commit `f08bd92d5d4cbe29c72fe98f545574abc14574dd`;
- marker SHA-256 `c7f6d1acc6446b24bd3e3bf768f92cbedf93f6a4e76305786f69d5268d16d8c6`.

The lock fixes the hashes of the pretraining configuration, the pretraining code and the CheXpert release files. S05 read only CheXpert data. Its only outputs were the pretrained trunk weights and the CheXpert-validation monitoring values:
- **S05a** (ResNet-50 seed 17; ConvNeXt-Tiny seed 17) completed and was verified on 18 October 2026 (`protocol/qualification/s05a_resnet50_completion_20261018.json`, `protocol/qualification/s05a_convnext_completion_20261018.json`).
- **S05b** (ConvNeXt-Tiny seeds 23 and 42) started on 18 October 2026. Both fits completed and passed their completion checks: seed 23 on 19 October and seed 42 on 20 October 2026 (`protocol/qualification/s05b_convnext_seed23_completion_20261019.json`, `protocol/qualification/s05b_convnext_seed42_completion_20261020.json`).

All four S05 fits record this lock's SHA-256 and a passed lock verification, and all completed before this registration.

The first launch under a superseded lock stopped before any training step because of a configuration-key defect; that lock is retained and disclosed in `protocol/amendments.md`.

Disclosure text for the registration summary (SOP-04 §1.6 step 4), filled from these records: "CheXpert pretraining (stage S05) began on 17 October 2026, before this registration, under the recipe lock S05_RECIPE_LOCK.json (commit f08bd92d5d4cbe29c72fe98f545574abc14574dd; SHA-256 c7f6d1acc6446b24bd3e3bf768f92cbedf93f6a4e76305786f69d5268d16d8c6), which fixes the hashes of the pretraining configuration, the pretraining code and the CheXpert release files. It read only CheXpert data; its only outputs were the pretrained trunk weights and the CheXpert-validation monitoring values."

*Freeze markers.* Each marker is hashed into every downstream manifest (SPEC §0):
- `PROTOCOL_TAG.json`: this registration plus the signed tag.
- `FROZEN_ENCODERS.json`: before latent extraction for the sealed partitions.
- `FROZEN_RULES.json`: encoders, transitions, cut-points and ordered rulebooks, written before `validation_gate` opens.
- `FROZEN.json`: the audit bundle, before test and RSNA are unblinded.

Learning-rate selection (S06) early-stops on `validation_select` labels, which open only after this registration, so S06 starts only after Freeze 1; the text and files for Freeze 1 are prepared in parallel with stages S01–S03, with no protocol change (`requests/20261025-1857_PI_Modal_acceleration_interview_FINAL.md`, M-19).

Changes to frozen values after this registration need a dated row in `protocol/amendments.md` and a signed tag `protocol-v4.0.x`. They are labelled post hoc if any relevant outcome was already visible.

*Deviations declared before this registration.*
1. **MIMIC.** By the PI's decision of 18 October 2026, MIMIC-CXR external test B was moved to a follow-up paper. On 20 October 2026 the PI returned it to this paper (SPEC §4.6; amendment rows of 20 October 2026):
   - PhysioNet credentialing was approved on 19 October and CITI training on 20 October, and all five data use agreements are signed;
   - the first probe with all five resources OK ran on 20 October 2026 at 20:35:33 Kyiv time, before the 6 November cut-off;
   - the sample was frozen label-blind on 21 October 2026 and the files were acquired the same day (foreknowledge, above).

   S18 runs only after `FROZEN.json` and must finish before the results freeze; otherwise MIMIC is `BLOCKED_DATA_ACCESS` in this paper and moves to the follow-up paper. S18 prepares in parallel, but reads MIMIC outcomes only after the S17 (RSNA) conclusions are recorded (PI decision of 22 October 2026; final HG-8 pending).
2. **R-D4.** The design asks for two external institutions with different reference systems. While MIMIC remains in this paper, both are planned: RSNA (box-based) and MIMIC (report-based). If MIMIC ends `BLOCKED_DATA_ACCESS`, the deviation declared in SPEC §4.6 applies, and claims are limited to one external cohort with radiologist boxes (RSNA). **[OPEN]** SPEC §4.1 (R-D4) and §4.6 still state the deviation without this condition (change file, question Q2).

*Not claimed.* Clinical validation, diagnosis, triage safety, physician-approved rules, causal explanation. Tiers certify fidelity to a model's decisions on held-out patients, nothing else (SPEC §17).
