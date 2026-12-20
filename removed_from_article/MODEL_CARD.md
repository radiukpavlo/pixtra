# PIXTRA model card

Header time: 2026-11-25T09:18:36Z. Model card, revision 2.

The internal decision record, 25 November 2026, confirms the final table map.
This card contains zero performance values.

## 0. How to read this card

Every statement carries one evidence class:

- [EVIDENCED-CODE] stated by source code at the pinned commit (what the code does).
- [CONFIG] stated by a pinned config file (what a run is set up to do; not proof that a run happened).
- [PROTOCOL] stated by SPECIFICATION.md or ADR-0004 as a prespecified plan or rule (protocol-only).
- [POINTER] stated by the results-pipeline sources or the archive pointer list (where something is reported).
- [UNKNOWN] not settled by any named source; listed again in section 10.

[POINTER] The internal decision record, 23 November 2026, names the framework PIXTRA. The article is titled
"PIXTRA: From Pixel Attribution to Production Rules in Medical Image Classifiers". Its registered protocol
used the working name CXR-TRANS-AUDIT. The internal decision record, 24 November 2026, also names the bundle PIXTRA.

This card claims no fit, freeze, upload or release as having occurred, except where a pinned config itself records
an artefact; such cases are marked [CONFIG] and were not verified against run records (none were opened).

## 1. Sources (all read-only; git with --no-optional-locks; git blob id given per file)

Repository transition-matrix-x-ray at commit 226a3379525c933f91e189f384f0a11b5446f899:

- SPECIFICATION.md (blob e9f354d7a26a7fed3b24891c673579682eaab474): sections 1.5, 4.3, 4.6, 8.1, 8.2, 8.4, 11.10, 12.2, 12.5, 13.2, 14.5, 17.
- docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md (blob d105a12559318bd613d77da3dc7a934c85585269):
  decisions 3, 4, 5, 10, 22, 23, 31, 35.
- configs/v4/models.yaml (blob 8d67af692d46b9c97b2844d9d791dd35d5493b78).
- configs/v4/pretraining.yaml (blob 4257a33ec2aad5f555d9620ee82bdf6c3eb851d1).
- configs/v4/finetune.yaml (blob db1b3e793e6cded0723bc797c0385b8cc69e7424).
- src/cxr_audit/models/backbones.py (blob 4c6ba24f3bcb31e12416067bfcb70492d30084a2).
- src/cxr_audit/models/factory.py (blob d604b255667037831f0ce93013cdd12345ebc2aa).
- LICENSE (blob 73b3f45bc8459c6cf45faae8109ac4841ebe05c8).

Repository transition-matrix-x-ray at commit 6a0dbecf462275e8d40d34df298317fc37b24f1d:

- pilot/configs/prelim01.yaml (blob f57cf8dacc668328ef15aafee76d9e4000bbe48d), sections scope, folds, imaging and
  classifier. This is the configuration pin named by the pipeline README's prelim_inputs record.
  In the archive, this configuration is the same blob at cxr-results-pipeline-20261119/pilot/configs/prelim01.yaml.

Repository cxr-isic-lane-20261119 at commit 2e28f06770753f236948ca06a247713033235481:

- LICENSE (blob 73b3f45bc8459c6cf45faae8109ac4841ebe05c8; the same blob as above).
- isic/configs/isic2017.yaml (blob 8c661f9147868099ad7ab663adf148a816a254a8).
- isic/configs/isic2017_ham10000.yaml (blob 6b15cc914c15e2dc780e364a69e1d373c6114492).
- isic/isic2017/train.py (blob 0e5bacf3a6443e8d018822304b37de4fdaa01eaa).

Repository cxr-results-pipeline-20261119 at commit 04b7c9e213ba66fd4123162cfbc052a600c30138
(table naming and mapping only):

- results_pipeline/README.md (blob 5908b8b467f6fd8634609d5c9dd33d6e696e26f7).
- results_pipeline/manuscript_slots.py (blob 7e47f503341c7c9e6f876316559beb60cee7ca91).
- results_pipeline/slots_cxr.py (blob 280b1665f96a3e142f60aa1f70e5f2be0dd5e86a).
- results_pipeline/slots_isic.py (blob e77061eb54420d18d34da9dbe8040a49d81d9ec3).
- results_pipeline/supp_tables.py (blob 7220b8bb08ff95d0609215eb159b35450a33c162), isic_cbm and isic_grid_ablation.
- results_pipeline/contracts.py (blob f20c1be3f2094ea94d55d9c7b83ce5773fc186ef), NEW_FITS_MAIN.
- LICENSE (blob 73b3f45bc8459c6cf45faae8109ac4841ebe05c8).

The project's internal coordination record confirms the article-to-archive pointers, the final printed
table numbers, the framework and bundle names, and the supplementary ISIC source pins.
The ISIC code and configuration sources below are pinned by name and Git blob.

Reading method: named code, configurations, the project's internal coordination record and the article's
pinned references.bib (SHA-256 5d3dfa8fc894748d1d83a716e0f8f159a8dd2e7ffa115c5fc34842a03ed4ea1d).
The preliminary configuration was used for design and training settings.

## 2. Archive context

- [POINTER] The project's internal coordination record quotes supply.tex:257. The code archive includes
  environment files, model cards and software qualification records.
- [POINTER] The project's internal coordination record quotes main.tex:743 on restricted reviewer access
  to the Zenodo record and public release with a DOI at acceptance. The record status remains [UNKNOWN].

## 3. Architecture and model variants

### 3.0 Models behind the article's results

- [POINTER, CONFIG] CXR preliminary 2 x 2: ResNet-50 and ConvNeXt-Tiny, each with GAP and a grid bottleneck
  (rn50_gap, rn50_grid, cnxt_gap, cnxt_grid). All four use the S05 CheXpert trunk at seed 17 and classifier
  seed 17. The pipeline identifies their aggregate releases as the CXR results source. The run configuration
  is development-stage, with the protocol's reserved cohorts and held-out partitions sealed. Its declared
  training procedure appears in section 6.1.
- [CONFIG, EVIDENCED-CODE] ISIC 2017: four ImageNet-initialized cells from the factory with the audited
  melanoma head and a seborrheic keratosis head. Seed 1 is primary. Seeds 2 and 3 are sensitivity only.
  HAM10000 is an exploratory external evaluation of the seed-1 full-train cells without a retraining claim.

### 3.1 Shared structure [EVIDENCED-CODE: factory.py, backbones.py; CONFIG: models.yaml]

- Each model is trunk -> bottleneck (the latent A) -> one Linear layer with bias -> logits. factory.py docstring:
  logits are computed only as head.linear(latent); there is no path from trunk to logits that bypasses A.
- Backbones (torchvision builders called with weights=None; weights loaded only from a local file whose SHA-256
  matches the pinned value; nothing downloaded at run time):
  - ResNet-50, init enum ResNet50_Weights.IMAGENET1K_V2, trunk conv1..layer4, 2048 channels, 16 x 16 map at a
    512-pixel canvas. Default deterministic execution form "subsample_then_conv1x1_stride1" for the three stride-2
    1x1 downsample convolutions of layer2-layer4 (same function, same parameters; state-dict keys gain a .conv level).
  - ConvNeXt-Tiny, init enum ConvNeXt_Tiny_Weights.IMAGENET1K_V1, trunk "features", 768 channels, 16 x 16 at 512;
    stochastic depth 0.1 (torchvision default, inactive in eval mode); the pretrained classifier[0] LayerNorm2d is
    kept for the GAP bottleneck only.
- Bottlenecks [CONFIG: models.yaml bottlenecks; PROTOCOL: SPEC 8.1.2, ADR-0004 decision 4]:
  - GAP: tensor mean over H and W (ResNet-50: of the post-ReLU layer4 map; ConvNeXt-Tiny: then the pretrained
    LayerNorm2d). A has 2048 (ResNet-50) or 768 (ConvNeXt-Tiny) values.
  - Grid: Conv2d(C, 32, kernel 1, no bias) -> BatchNorm2d(32) -> ReLU -> avg_pool2d(kernel 4, stride 4), an exact
    4 x 4 grid on the 16 x 16 map; adaptive pooling forbidden; A = 512 values ordered (channel, row, column).
    Each grid cell is a pooling position on the letterboxed 512-pixel canvas (128 x 128-pixel block), not an
    isolated view of that block, because receptive fields are larger. Masks never enter the network.
  - Head: Linear(A, H) with bias; no bypass, skip or second path (models.yaml head.bypass_skip_or_second_path).
  - Grid cells support exact per-cell logit contributions (factory.py AuditCell.cell_contributions; models.yaml
    head.exact_grid_attribution).

### 3.2 Model cells [EVIDENCED-CODE: factory.py CELLS, REFERENCE_CELLS]

- cnxt_grid: ConvNeXt-Tiny + grid, A = 512, role "primary".
- cnxt_gap: ConvNeXt-Tiny + GAP, A = 768, role "bottleneck_contrast".
- rn50_grid: ResNet-50 + grid, A = 512, role "backbone_contrast".
- rn50_gap: ResNet-50 + GAP, A = 2048, role "v3_comparator".
- rn50_gap_v3ref: ResNet-50 + GAP, A = 2048, role "v3_reference", init "imagenet_only"; outside the 2 x 2
  factorial, the hypotheses and the required audits [PROTOCOL: SPEC 8.1.1; ADR-0004 decision 22].

### 3.3 Variants by study [mixed classes, as marked]

- CXR v4 protocol models [PROTOCOL: SPEC 8.1; CONFIG: finetune.yaml]: the four cells above with CheXpert-pretrained
  trunks, plus rn50_gap_v3ref with ImageNet-only initialisation. Planned fits: per cell, five fine-tuning seeds
  (finetune.yaml seeds) with full-train and 5-fold cross-fitted encoders, plus a pretraining-variance sensitivity
  and the six reference-cell fits (SPEC 8.1.5 counts). At 226a337, finetune.yaml selected_lr is null for all four
  factorial cells ("set at S06"); no named source evidences that these fine-tunes ran [UNKNOWN].
- CXR pretraining trunks [CONFIG: pretraining.yaml runs; models.yaml chexpert_pretrained_init]: four planned runs
  (ResNet-50 seed 17; ConvNeXt-Tiny seeds 17, 23, 42) with a GAP + linear 14-label head that is discarded. models.yaml
  holds pinned SHA-256 and byte entries for four trunk files, with a comment attributing them to completion records.
  Those records were not opened, so completion is CONFIG-stated only.
- CXR localisation baseline [PROTOCOL: SPEC 8.4]: Faster R-CNN, ResNet-50 FPN backbone (ResNet50_Weights.IMAGENET1K_V1,
  models.yaml detector_initializers), one foreground class; never shares weights with the classifiers. Whether it
  was fitted is not stated by the named sources [UNKNOWN].
- CXR preliminary 2 x 2 [POINTER, CONFIG]: section 3.0 characterizes the run behind the article.
  CXR v4 protocol fine-tuning design is specified separately above.

- ISIC 2017 models [CONFIG: isic2017.yaml; EVIDENCED-CODE: train.py]: the same four cells, built by the v4 factory
  (train.py build_isic_cell calls cxr_audit.models.factory.build_cell) from hash-pinned ImageNet public weights,
  "no CheXpert trunk"; two heads (Y_melanoma as the audited core head 0, Y_seborrheic_keratosis); RGB input.
  Labelled "exploratory, not pre-registered". Seed 1 is primary; seeds 2 and 3 are a sensitivity only (no pooling,
  no seed selection, no test). Prediction variants: full, ensemble (mean of fold logits), full_tta, ensemble_tta
  (dihedral D4, 8 views, mean logit); primary_classifier: full.
- ISIC HAM10000 external evaluation [CONFIG: isic2017_ham10000.yaml]: the seed-1 full-train models of the four cells,
  variant full; labelled "exploratory, post hoc; not a registered test". No retraining is stated.
- Supplementary ISIC variants [POINTER: results_pipeline/README.md, new_fits mapping]: a concept-bottleneck
  comparison on the two backbones reports classification and pattern-concept results. The grid ablation
  compares 2 x 2, 4 x 4 and 8 x 8 pooling grids, with the 4 x 4 seed-1 cells from the main ISIC study.
  Deletion and insertion compare exact-grid ordering with Grad-CAM. The pipeline names these contrasts.
  The six supplementary fit source pins follow in section 3.4.
- ISIC fit completion and weight-release status remain unverified by these inputs. The card binds the
  declared methods and reporting locations.

### 3.4 Supplementary concept-bottleneck and grid-variant source pins

[POINTER] The project's internal coordination record binds the Table S10 concept-bottleneck and Table S11
grid-ablation fits to cxr-isic-newtrain-20261120. The entry point selects each variant by cell name.
Its upstream fit-start program is isic/steps/newtrain_fit_start.py.

- Seed 1: commit 3ba7cf3f7b580dc4b83a89ea5118a4f81a7cd6ee, isic/steps/newtrain_fit.py blob
  4b28604d9f56dbbb0e6348a38f3f7ef12d2e4b8c, fit-start blob 40a4a9fd33430d3f52029e1ea79515064497085d.
- Seeds 2 and 3: commit 461e63188b5586cecbe57e119b7885f7d47e13e6, isic/steps/newtrain_fit.py blob
  90dd4b980db35d4d1de0d85ff2b69b3abd2b0cae, fit-start blob 14481b27b947d9c4dd2db5b0212c3aca4a920c56.
- All six share isic/newtrain/models.py (blob 32770274cbcf407671a9a1af2b84522e1ca27f2e) and
  isic/configs/isic2017_newtrain.yaml (blob 9735ab747e50000572392db818c40d21922023cd) at both commits.
- All six map to the new_fits release of 21 November 2026 for seeds 1, 2 and 3.
  RELEASE.json SHA-256 89f99f31ca71198d16626157eeac13c0831edf10c57a3d15a4a14fe39f1f4384.

| Cell | Comparison | Model definition | Config section |
| --- | --- | --- | --- |
| cnxt_cbm | supp_isic_cbm | CBMHead | cells.cnxt_cbm and cbm |
| rn50_cbm | supp_isic_cbm | CBMHead | cells.rn50_cbm and cbm |
| cnxt_grid2 | supp_isic_grid_ablation | GridHeadG(2) | cells.cnxt_grid2 |
| cnxt_grid8 | supp_isic_grid_ablation | GridHeadG(8) | cells.cnxt_grid8 |
| rn50_grid2 | supp_isic_grid_ablation | GridHeadG(2) | cells.rn50_grid2 |
| rn50_grid8 | supp_isic_grid_ablation | GridHeadG(8) | cells.rn50_grid8 |

The project's internal coordination record supplies the seed-to-commit binding.

Main-study comparator definitions [CONFIG, EVIDENCED-CODE]: isic/configs/isic2017.yaml classifier.cells
(blob 8c661f9147868099ad7ab663adf148a816a254a8) and isic/isic2017/train.py build_isic_cell
(blob 0e5bacf3a6443e8d018822304b37de4fdaa01eaa) in cxr-isic-lane-20261119 at
2e28f06770753f236948ca06a247713033235481. Both blobs equal those at f6ff535. These pins describe
the code and declared model definitions.

- supp_isic_cbm: for ConvNeXt-Tiny, cnxt_grid and cnxt_gap. For ResNet-50, rn50_grid and rn50_gap.
  The pipeline pairs concept-bottleneck contrasts against the main-study cells of the same backbone and seed.
- supp_isic_grid_ablation: cnxt_grid and rn50_grid supply the main-study 4 x 4 comparisons.
  The standalone 4 x 4 rows use seed 1, and contrasts pair by backbone and seed.
The deletion and insertion archive table uses that same new_fits release.

## 4. Intended use and out-of-scope use

Intended use [PROTOCOL: SPEC 1.5, 17; ISIC config labels]:

- Research audit of image classifiers: the outputs are audit artefacts (latent matrices, transition weights,
  per-feature fidelity tables, rulebooks, route statistics), not diagnostic outputs.
- Reproducible research baselines for that audit; SPEC 8.1.1: "not claims about the best current chest radiograph
  model".
- ISIC 2017 and HAM10000 work: exploratory (and, for HAM10000, post hoc) analysis only.

Out of scope [PROTOCOL: SPEC 1.5 and the "Explicitly unsupported claims" line of SPEC 17]:

- SPEC section 17 excludes the following claims: "clinically validated; radiologist-level pneumonia diagnosis;
  safe autonomous triage; physician-approved rulebook; certified clinical rules (tiers certify fidelity to a
  model's decision on held-out patients, nothing else); causal explanation; that the classifier \"uses\" a
  reconstructed feature; confirmed bacterial or viral pneumonia; validated severity; lung involvement percentage
  as a clinical measurement; lobar localization from image thirds; air bronchogram; first-ever method."
  Clinical diagnosis, etiology, treatment and triage are outside the intended use.
- Reading rule tiers as clinical correctness: a tier states fidelity to the model's decision on held-out patients;
  default or uncertified routes carry "no certified rule evidence" and are not safe deferral.
- Causal or physiological readings of transition weights, grid contributions or rules; the claim that a classifier
  "uses" a reconstructed feature.
- Treating grid cells as segmentations, or a detected rectangle as segmentation or etiology (SPEC 8.4 policy).
- Redistribution or reuse of the CheXpert-pretrained trunks or anything fine-tuned from them (section 8).

## 5. Training data by dataset and split role

CXR v4 protocol [PROTOCOL: SPEC 4.3, 12.2; CONFIG: pretraining.yaml, finetune.yaml]:

- CheXpert-v1.0 (Stanford AIMI, full-resolution release): pretraining only. Frontal AP and PA images of the CheXpert
  train split; 14 observations from train_cheXbert.csv; uncertain (-1) masked (U-Ignore); blank trained as negative.
  The official CheXpert validation split (frontal) is monitoring and a sanity floor only and selects nothing. Never
  evaluated as a study cohort; never in A, B or T. Stated to share no patients with PadChest-GR, RSNA or MIMIC.
  Images and canvases stay on the workstation.
- PadChest-GR (development cohort): released current frontal image per study, official split.
  - train: fine-tuning of full-train and cross-fitted encoders; the detector; transitions; rule substrate and
    rule discovery.
  - validation_select (deterministic patient-level half of the official validation split): learning-rate selection,
    early stopping, temperatures and thresholds; never final reported performance.
  - validation_gate (remaining validation patients): opened once after FROZEN_RULES.json, for rule certification.
  - test: internal held-out evaluation only, after FROZEN.json.
- RSNA (external_rsna): adult, patient-linked, frontal annotated images; frozen transport evaluation only.
- MIMIC-CXR family (external_mimic, mimic_mscxr_selected_positive): deferred by SPEC 4.6; outputs NE while blocked;
  workstation-only transport evaluation if returned. Its status in the article is [UNKNOWN] from named sources.
- CheXmask: auxiliary mask layer for secondary E3M targets only; never a classifier input.
- ImageNet: source of the torchvision initial weights only.

CXR preliminary 2 x 2 [CONFIG: prelim01.yaml]: PadChest-GR official train only. Five outer folds give
development hold-outs. Each outer development part has deterministic fit, select and gate roles. The official
validation and test partitions, RSNA and MIMIC-CXR are sealed in this configuration. The audited core head
specified for the CXR protocol is Y_pcgr_core (SPEC 3.1 and 8.1.7; finetune.yaml heads.audited).

Dataset source pointers: the PadChest-GR publication (NEJM AI 2025, arXiv:2411.05085v2) and Irvin et al.
(2019) for CheXpert are named in SPEC. The HAM10000 config cites Harvard Dataverse
doi:10.7910/DVN/DBW86T, version 4.

- ISIC 2017 challenge: Codella et al. (2018), doi:10.1109/ISBI.2018.8363547 (bibliography key Codella2018Skin).
- CheXpert dataset: Irvin et al. (2019), doi:10.71718/y7pj-4v93 (bibliography key Irvin2019CheXpertDataset).

ISIC [CONFIG: isic2017.yaml, isic2017_ham10000.yaml]:

- ISIC 2017 challenge, official TRAIN split: 5-fold grouped cross-fitting (groups from a duplicate-image hash, never
  patient or lesion independence) plus one full-train fit per cell; fold-internal select and gate roles.
- ISIC 2017 official validation split: images hash-audited label-free before fits; labels opened after all fits;
  used for full-train temperature and threshold (adjustments block) and boolean decoder fitting.
- ISIC 2017 official test split: a single opening after the freeze receipt (sealing block).
- HAM10000 (Harvard Dataverse, version 4): external evaluation only, melanoma ("mel") against all other dx classes;
  primary subset "non_linked", sensitivity "full".

## 6. Preprocessing

CXR [PROTOCOL: SPEC 8.2; CONFIG: finetune.yaml input, models.yaml input]:

1. Pinned decoder; DICOM LUTs and PhotometricInterpretation honoured; PNG and JPEG read as stored.
2. Per-image robust intensity: 0.5th to 99.5th percentile of valid pixels, clip to [0, 1].
3. Aspect-preserving resize to long side 512 (384 for CheXpert pretraining), centred letterbox with zero padding,
   never a centre crop.
4. Grey replicated to 3 channels; ImageNet mean and std normalisation.
5. Views PA, AP, AP_HORIZONTAL kept as strata; unknown stays UNKNOWN.
6. Training augmentation intensity-only: scale factor uniform in [0.95, 1.05]; no flips, no geometric transform.
- Numerics [CONFIG]: fine-tuning strict FP32, TF32 disabled, deterministic algorithms; pretraining strict FP32 on
  the workstation GPU, seeded but deterministic_algorithms false (pretraining.yaml numerics comment: "not bitwise
  reproducible; the hashed trunk is the artifact of record").

ISIC [CONFIG: isic2017.yaml imaging, classifier; EVIDENCED-CODE: train.py CanvasRGBSet, normalise_rgb]:

- RGB, 512-pixel canvas, divide by 255 (no per-image percentile scaling), bilinear antialiased resize, centred
  zero-pad letterbox, ImageNet mean and std.
- Training augmentation: one dihedral D4 element plus an intensity factor in [0.95, 1.05], seeded per
  (seed, epoch, row).
- Strict FP32, TF32 off, deterministic algorithms (train.py set_determinism).

### 6.1 Declared training procedures

- [CONFIG] CXR preliminary 2 x 2 (prelim01.yaml classifier): AdamW, learning rate 1e-4 and weight decay 1e-4,
  effective batch 32, up to 30 epochs, patience 6 and minimum improvement 1e-4. The learning rate is fixed
  in this configuration. Preprocessing uses a 512-pixel centered, zero-padded letterbox, bilinear antialiasing,
  intensity percentiles 0.5 and 99.5 and ImageNet normalization. Training scales intensities from 0.95 to 1.05.
- [CONFIG, PROTOCOL] CheXpert pretraining (pretraining.yaml, SPEC 8.1.3): masked binary cross-entropy with
  logits and AdamW. Peak learning rate and weight decay are 1e-4 each. The first 5% of optimizer steps use
  linear warm-up followed by cosine decay to zero. Effective batch 64, three epochs and last-epoch trunk.
  Monitoring does not select an epoch.
- [CONFIG, PROTOCOL] CXR v4 fine-tuning (finetune.yaml, SPEC 8.1.4): masked, unweighted per-head binary
  cross-entropy and AdamW with weight decay 1e-4, constant per-cell learning rate chosen by the protocol,
  effective batch 32, at most 40 epochs. Select by core-head average precision on validation_select with
  patience 8 and minimum improvement 1e-4. Fit per-head temperature and the core max-F1 threshold there.
- [CONFIG] ISIC 2017 (isic2017.yaml classifier): AdamW with learning rate and weight decay 1e-4 each,
  effective batch 32, at most 30 epochs. Fold select-role core-head average precision controls early stopping
  with patience 6 and minimum improvement 1e-4. Full-train epochs equal the median fold best epoch plus one.

## 7. Performance references (zero values)

[POINTER] The project's internal coordination record confirms all 27 rows of the printed label map against the final article sources:
main.tex 6061b1e19c161fc5f05b478c9bbbeb9bd2198cca0a3db66f53afa400da2d8ea0,
supply.tex c08168317013aed984a9a37077ea94856e8cfd9e499576120ad6905fc31b2846.
The concept-bottleneck and grid-ablation table ids print as S10 and S11, respectively.

| Model or comparison | Article or supplement pointer |
| --- | --- |
| ISIC 2017 primary (seed 1) | Table 3 (tab:isic) |
| CXR preliminary 2 x 2 | Table 4 (tab:prelim) |
| ISIC additions and HAM10000 | Table 5 (tab:additions) |
| ISIC target and classifier variants | Tables S3 and S4 (tab:supp_isic_targets, tab:supp_isic_variants) |
| Preliminary CXR auxiliary and eligibility analyses | Tables S5 and S6 (tab:supp_cxr_aux_auroc, tab:supp_cxr_eligible_only) |
| ISIC and CXR rulebook summaries | Tables S8 and S9 (tab:supp_isic_rulebooks, tab:supp_cxr_rulebooks) |
| ISIC concept bottleneck and grid ablation | Tables S10 and S11 (tab:supp_isic_cbm, tab:supp_isic_grid_ablation) |
| HAM10000 external evaluation | Table S12 (tab:supp_isic_ham10000) |

[POINTER] For moved tables use the archive path. ISIC seed sensitivity is in
removed_from_article/tables/supp_isic_seeds.tex. ISIC attribution and paired contrasts are in
removed_from_article/tables/supp_isic_attr_benchmark.tex and supp_isic_attr_paired.tex. ISIC localization and
deletion/insertion are in removed_from_article/tables/supp_isic_localization.tex and supp_isic_grid_deletion.tex.
CXR attribution, paired contrasts and pointing are in removed_from_article/tables/supp_cxr_attr_benchmark.tex,
supp_cxr_attr_paired.tex and supp_cxr_pointing.tex. The archive also carries the corresponding .md table files.

Metric definitions are in SPEC section 13.2 (CXR) and the isic2017.yaml analysis block (ISIC).

## 8. Licences and release constraints

Code [EVIDENCED: LICENSE files]:

- transition-matrix-x-ray and cxr-isic-lane-20261119: MIT License (identical blob), copyright 2026, holder as in the
  file. SPEC 14.5: code, registry, configs, tests and synthetic fixtures public under an MIT or Apache-2.0 code
  licence, "not a data licence".
- cxr-results-pipeline-20261119: MIT License, byte-identical to the two licences above at the pinned commits.

Data [PROTOCOL: SPEC 14.5, ADR-0004 decisions 10 and 31; CONFIG: pretraining.yaml, ISIC configs]:

- PadChest(-GR): Research Use Agreement, no sharing of per-image artefacts.
- RSNA: terms with attribution and no re-identification.
- MIMIC: PhysioNet DUA, no redistribution; workstation-only processing.
- CheXmask: CC BY 4.0.
- CheXpert-v1.0: Stanford Research Use Agreement accepted by the PI; verbatim personal copy, no distribution, no
  link sharing; images and canvases workstation-only.
- ISIC 2017: licence gate is a PI reading of the licence page before download; the licence terms themselves are not
  in the named sources [UNKNOWN]. Figures use only per-image CC-0 or CC-BY licensed train images.
- HAM10000: CC BY-NC 4.0; analysis only, never in a figure.
- Cloud processing exception CPE-CXR-1 (ADR-0004 decision 10, SPEC 12.5): only PadChest-GR train and
  validation_select canvases and labels may be processed in the cloud; validation_gate, test, RSNA and MIMIC never
  leave the workstation.

Weights:

- torchvision ImageNet weights: pinned by file name, SHA-256 and bytes in models.yaml; their licence terms are not
  stated in any named source [UNKNOWN].
- [PROTOCOL] CheXpert-pretrained trunk weights may be held only in the private Modal workspace and the
  private Drive folder, for fine-tuning only. The weights are never published (SPEC 8.1.3; pretraining.yaml
  output; ADR-0004 decisions 31 and 35).

- Other trained CXR weights (rn50_gap_v3ref, the detector): published only where every agreement involved permits
  it; a PI decision at S20 [PROTOCOL: SPEC 14.5]. No such decision is evidenced here [UNKNOWN].
- CXR preliminary 2 x 2 weights: release status [UNKNOWN].
- ISIC 2017 trained weights: no release rule in the named sources [UNKNOWN]. isic2017.yaml paths.results comment:
  "aggregates only; the only folder copied back".
- Example traces: keep one ID-free text trace per rule in the restricted canonical rulebook. Published
  cards, tables and figures use aggregate per-rule statistics and at most six ID-free traces across the
  manuscript and supplement, one per prespecified case role (SPEC 11.10 and 14.5).

## 9. Limitations [PROTOCOL: SPEC 17 unless marked]

- Opacity is not a confirmed infectious diagnosis; dataset label, radiographic finding and clinical diagnosis are
  kept apart.
- Single-image input although annotators saw priors; boxes are not tissue masks; masks are algorithm outputs.
- Small development cohort and rare findings; auxiliary heads shape the latent space.
- Same image feeds A and the geometry targets: reconstruction is predictive association, not proof of use.
- Grid bottleneck may cost classification accuracy; grid cells are pooling positions; the grid head is not
  translation-equivariant below the block size.
- Pretraining contamination is bounded by CheXpert train-split-only pretraining with stated no patient overlap.
- Cross-hardware differences between fit and extraction devices; pretraining is not bitwise reproducible [CONFIG].
- One external CXR institution while MIMIC is deferred (SPEC 17 row on external cohort B).
- ISIC: exploratory, not pre-registered; HAM10000 post hoc; duplicate-image groups do not establish patient or lesion
  independence (isic2017.yaml grouping.independence_claim) [CONFIG].
- CXR article results are preliminary, single-seed and development-stage (README caption label and prelim01.yaml).

## 10. Remaining qualifications and scope

- The final article build confirms the printed numbers. An archive-only table keeps its archive path.
- Supplementary ISIC fit code and config pointers are in section 3.4. Their runtime values are outside this card.
- The external ImageNet-weight and ISIC 2017 dataset licence terms, actual release status of any model weights,
  CXR v4 fine-tuning/detector/MIMIC execution, ISIC fit completion, independent S05 completion evidence and the
  frozen auxiliary-head list are outside the evidence verified here. The declared controls remain in sections
  3, 5, 6 and 8.
