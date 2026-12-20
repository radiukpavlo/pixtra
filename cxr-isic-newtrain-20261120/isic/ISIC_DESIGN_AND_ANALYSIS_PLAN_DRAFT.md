# ISIC 2017 exploratory 2x2 study: design and analysis plan (DRAFT, revision 1)

Status: DRAFT for the tier-B review. Written by the ISIC code lane (claude-opus-5-5) under PI FINAL 20261119-0911 and
allocation 20261119-071300Z. Revision 0 was committed as 2ed4ded (clock 07:24:16Z). Revision 1 fixes the Codex
review reviews/20261119-073213Z_PI0911_ISIC_PHASE1_2ed4ded_CODEX_REVIEW.md (H1, H2, M1, M2, M4, M5, M7, L2) and
applies the integrator's ruling O1 = PORT (20261119-073245Z). Clock read 2026-11-19T07:49:59Z before this write.
Revision 2 (clock read 2026-11-19T08:05:27Z) records PI FINAL 20261119-1000 (licence confirmed; figure images CC0 or
CC BY only) and the integrator's download go 20261119-080100Z: sections 2.1 and 2.2, O3 and A.8 (the fixed,
outcome-independent figure rule). It also answers review reviews/20261119-080333Z_..._CODEX_REVIEW.md (clock read
2026-11-19T08:22:55Z): section 4 (distance over all 64 orientation pairs), section 10 stages 3-4 (validation
admission by the full completion verifier; the audit bound to its inputs and required by every fit), A.8 (count,
cells and folds, ties, empty sets).
This file approves nothing. It becomes binding for this study only when the review has passed and the integrator
has entered the dated amendment row on main (FINAL items 9, 10). No fit runs before both, the smoke fit included.

Label in every output, table and figure: **"exploratory, not pre-registered"** (FINAL item 10). Nothing here changes
SPECIFICATION.md 4.0.0, the registered CXR hypotheses H1 and H2, OSF registration aydj7, the S05 freeze or any lock.
The CXR analyses keep priority on the local GPU and on review capacity (FINAL "Actions").

Machine-readable values: `isic/configs/isic2017.yaml`. Every analysis choice is fixed there (blocks `grouping`,
`folds`, `adjustments`, `analysis`, `sealing`). Appendix A explains them. Adapter: `isic/isic2017/adapter.py`
(tests: `isic/tests/test_isic2017_adapter.py`, synthetic only).

## 1. Purpose and question

The CXR study asks two things. Can a classifier's internal representation A be mapped, by a transition matrix, to
understandable features B? Does a spatial grid bottleneck carry that geometry better than global pooling? The ISIC
study repeats the same 2x2 on a public image dataset whose understandable features experts marked on the image
itself. So the chain "pixel attribution -> understandable visual features -> transition -> rules" can be shown with
real images (FINAL items 6, 14, 17).

Exploratory questions. None is a hypothesis test or has a success criterion; each gives estimates with 95 % intervals.

- **Q1 (geometry; the analogue of CXR H1):** does each cell's transition A -> B reconstruct the superpixel-derived
  geometry of the four dermoscopic patterns better than the training-mean baseline (rho_ISIC, A.3)?
- **Q2 (bottleneck; the analogue of CXR H2):** with the backbone fixed, does the grid bottleneck reconstruct that
  geometry better than GAP? (delta rho = rho(grid) - rho(GAP), per backbone.)
- **Q3 (pixel attribution):** how much of the exact grid attributions and of Grad-CAM falls on the lesion and on the
  superpixel-derived pattern regions, and how do the two compare (A.6)?
- **Q4 (rules):** can each cell's melanoma decision be expressed as an ordered IF-THEN rulebook over the decoded
  pattern features? With which fidelity and gate-certified coverage (section 9)?
- **Q5 (classification):** the base performance of each cell (melanoma and seborrheic keratosis AUROC), as context.

## 2. Data

### 2.1 Dataset and licence

- **Source:**
  - ISIC 2017 challenge "Skin Lesion Analysis Towards Melanoma Detection", data page
    https://challenge.isic-archive.com/data/ (2017 section);
  - task pages landing/2017/42 (Part 1), /43 (Part 2) and /44 (Part 3);
  - read 2026-11-19 with the agent's own identity (FINAL 1500).
  - Download links: https://isic-archive.s3.amazonaws.com/challenges/2017/<file name>.
- **Citation required by the page:** Codella N, Gutman D, Celebi ME, Helba B, Marchetti MA, Dusza S, Kalloo A,
  Liopyris K, Mishra N, Kittler H, Halpern A. "Skin Lesion Analysis Toward Melanoma Detection: A Challenge at the 2017
  International Symposium on Biomedical Imaging (ISBI), Hosted by the International Skin Imaging Collaboration
  (ISIC)". arXiv:1710.05006.
- **Licence: confirmed by the PI** (FINAL 20261119-1000 decision 1, PI step b). ISIC 2017 may be downloaded and
  used for training and analysis. Figure images come only from CC0 or CC BY items; no CC BY-NC image appears in the
  paper or the supplement (A.8). The facts behind the decision:
  - The data page labels the 2017 rows "CC-0".
  - The ISIC Terms of Use say the site database and the annotations are CC0, but each IMAGE carries the
    "Contributor License" its contributor chose: CC0, CC BY or CC BY-NC (Terms 3.1, 4.2, 4.3). Images may be used
    "only in conjunction with the applicable Contributor License". The annotation CC0 does not license the
    background photograph.
  - Figures: a real image appears in the paper only with a verified per-image licence compatible with the
    journal's CC BY article licence (CC0, or CC BY with attribution and a notice of modification). An image whose
    licence is unresolved or incompatible is withheld. A PI decision alone cannot replace licence rights.
  - The selection rule for figure images is fixed now (A.8). Raw image archives are never part of a code release.
- **Gate: passed.** PI step b (FINAL 20261119-1000) and the integrator's go (20261119-080100Z): one local download
  to __PIXTRA_DRIVE_ROOT_82179DA17054__/isic2017-data/ on the PC (2.2).

### 2.2 Files and published identities

All twelve files of the three official splits are needed. The page publishes rounded sizes only and **no byte counts
and no checksums**.

Identity rule:
- **The reference download is local** (integrator go 20261119-080100Z): each of the 12 files fetched once, one at a
  time, with plain `curl -fL` and its default user agent (own identity, PI FINAL 1500), to __PIXTRA_DRIVE_ROOT_82179DA17054__/isic2017-data/raw/.
  Per file: URL, HTTP status, bytes, SHA-256, UTC start and end; per ZIP: member count, total uncompressed bytes and
  the SHA-256 of the central-directory listing in the format of `download_isic2017.zip_listing` (name, size, CRC-32).
  The full listings stay in __PIXTRA_DRIVE_ROOT_82179DA17054__/isic2017-data/records/; no per-image content enters a request or review.
- These identities are pinned in `isic/manifests/isic2017_download_manifest.json` and in `isic/configs/isic2017.yaml`
  (`data.files.*.sha256`, `bytes`) by a reviewed commit before any cache step.
- **Test files stay unextracted and unread** on the PC: the test image ZIP and the test Part 1-3 files are hashed and
  listed (central directory) only. Their content is read once, in the test-opening job (section 10).
- The MeluXina download (`download_isic2017.py --download`) must reproduce the pinned bytes, SHA-256 and listing
  hashes; any difference stops the study. If MeluXina has no outbound HTTPS, copying the local archives there is an
  upload and needs its own decision (MeluXina plan, M5).
- `download_isic2017.verify` (and so `--extract`) refuses while any pin is null or differs from the receipt; the
  cache step runs only on verified, extracted files.

Files:
- Train (2000 images; published per diagnosis: 374 melanoma, 254 seborrheic keratosis, 1372 nevus):
  - `ISIC-2017_Training_Data.zip` (5.8GB): 2000 JPEG images and 2000 superpixel PNGs, plus a metadata CSV (not used);
  - `ISIC-2017_Training_Part1_GroundTruth.zip` (9MB): lesion masks;
  - `ISIC-2017_Training_Part2_GroundTruth.zip` (710KB): dermoscopic feature JSON;
  - `ISIC-2017_Training_Part3_GroundTruth.csv` (43KB): diagnoses.
- Validation (about 150 images):
  - `ISIC-2017_Validation_Data.zip` (878MB);
  - `ISIC-2017_Validation_Part1_GroundTruth.zip` (559KB);
  - `ISIC-2017_Validation_Part2_GroundTruth.zip` (51KB);
  - `ISIC-2017_Validation_Part3_GroundTruth.csv` (3KB).
- Test (about 600 images; the names say "Test_v2"):
  - `ISIC-2017_Test_v2_Data.zip` (5.4GB);
  - `ISIC-2017_Test_v2_Part1_GroundTruth.zip` (18MB);
  - `ISIC-2017_Test_v2_Part2_GroundTruth.zip` (210KB);
  - `ISIC-2017_Test_v2_Part3_GroundTruth.csv` (13KB).
- Total about 12.1 GB compressed. Downloads use plain curl or Python urllib only; no agent web tool fetches a data
  file. The local copy stays on C: (not F:, not under __PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub, not under __PIXTRA_DRIVE_ROOT_82179DA17054__/cxr-*).

### 2.3 Published formats (implemented by the adapter)

- **Image** `ISIC_<7 digits>.jpg`, RGB. The challenge removed EXIF, so there is no EXIF transpose. Any mode other
  than RGB stops.
- **Part 1 mask** `ISIC_<id>_segmentation.png`:
  - the page writes `_Segmentation`; either case is accepted;
  - 8-bit single channel, values 0 and 255 only, same size as the image, non-empty.
- **Part 2 superpixel map** `ISIC_<id>_superpixels.png`: RGB; index = R + (G << 8) + (B << 16).
- **Part 2 feature JSON** `ISIC_<id>.json`:
  - `ISIC_<id>_features.json` is also accepted; there must be exactly one per image;
  - exactly the archive keys `pigment_network`, `negative_network`, `streaks` and `milia_like_cyst`, as seen in the train-only, read-only survey of 2026-11-19 (`milia_like_cyst` maps to the unchanged slug `milia_like_cysts`; the challenge page words them as network, negative network, streaks and milia-like cysts);
  - the four values are nonempty, equal-length lists of integer 0/1 (their length is N);
  - booleans, strings, nulls and nested values are refused;
  - a superpixel index >= N stops.
- **Part 3 CSV:** image id, melanoma 0/1, seborrheic keratosis 0/1.
  - An `image_id,melanoma,seborrheic_keratosis` header is accepted; values may be written 0.0/1.0.
  - Both values 1 stops. Nevus is the remaining class.
- **Matching:** per split, the image ids of Part 3, the images, the superpixel maps, the masks and the feature files
  must be the same set. Other file names (e.g. the metadata CSV) are listed, never read.
- **Decoding failures:** every decoding or parsing failure raises the adapter's error with the file name.
- **Not yet confirmed against the real files** (they are gated): the exact Part 2 file suffix, a header in Part 3,
  the case of `_segmentation`. A mismatch stops the cache step; the fix is a reviewed adapter change, not a
  workaround.

## 3. Labels, heads and splits

- **Heads:** two sigmoid heads, matching the challenge's two binary tasks.
  - Head 0 `Y_melanoma` is the audited core head: it gives the model decision d_model and the rules.
  - Head 1 `Y_seborrheic_keratosis` is auxiliary.
  - The 3-class diagnosis is kept for stratification and reporting.
- **Splits:** the official train / validation / test are used as published. Membership is never changed, even for
  detected cross-split duplicates (section 4).
  - **train (2000):** cross-fitting (folds, section 4), the full-train fits, the transitions, the decoders, the
    discretisation and rule discovery.
  - **validation (about 150):** selection, thresholds and calibration of the full-train fit and its variants; the
    Boolean decoder thresholds of the full-train rulebook; and a descriptive agreement check of that rulebook
    (section 9). Never used for training, early stopping or feature choice. Its images are hashed before the fits
    (label-free; A.9). Its labels and annotations are read only after all 24 seed-1 fits are complete and every
    seed 2-3 fit that runs has ended (section 5.3).
  - **test (about 600):** opened ONCE, in a single job, after the freeze receipt (section 10). That job also runs the
    test duplicate audit.
- **Per-fold `gate` role:** the independent rule-certification sample of each fold (section 9). The official
  validation split is NOT an independent certification sample, because it is reused for calibration and decoder
  thresholds. Tiers measured on it are reported as descriptive agreement only, never as "CERTIFIED".

## 4. Grouping, duplicates and folds (official TRAIN split; review H1)

- **What is and is not claimed:**
  - ISIC 2017 publishes no patient or lesion identifier, only image id, approximate age and sex. Patient or lesion
    independence therefore CANNOT be established.
  - The study claims only independence of DETECTED image-duplicate groups.
  - Undetected same-lesion images (e.g. different crops, zoom or acquisition of the same lesion) remain a residual
    leakage risk. It is stated as a limitation of this exploratory study in the methods and the deviations table.
- **Duplicate detection:**
  - Two images are linked when the Hamming distance of their 256-bit difference hashes is at most 10.
  - The hash is computed on a 16 x 16 grey grid of the canvas content area. It is computed in all 8 orientations of
    D4, and the distance is the minimum over ALL 64 orientation pairs (8 of one image against 8 of the other), so
    rotated and reflected copies are linked, and the distance does not change when either image or both are
    rotated or reflected (`adapter.dhash_bits_d4`, `d4_distance`; review 080333Z H1). The horizontal difference
    hash after an anisotropic resize is not D4-equivariant, so no pair is skipped.
  - Groups are the connected components (`adapter.group_ids`).
  - Cropped, re-lit or re-acquired images of the same lesion are not reliably detected by this hash. No reliable
    detector for them is available here, and that is stated plainly.
  - Explicit lesion links may be added only from a published source; none is known for 2017.
  - A group larger than 12 images stops the cache step (the threshold would be merging unrelated images).
  - Reported counts: the group-size distribution, and groups whose members carry conflicting diagnoses. A group's
    stratum is its most severe diagnosis; no image is relabelled.
- **Cross-split links (label-free; split membership never changes):**
  - **train-validation:** before the fits, the validation IMAGES only (no Part 1, 2 or 3) are hashed and compared
    with train (`adapter.cross_split_links`). Reported: the number of linked validation images and pairs.
  - **train-test and validation-test:** computed inside the single test-opening job by the frozen code, with the
    same threshold. Nothing about test is looked at earlier. The audit cannot change any model, threshold or rule,
    because all of them are frozen before that job.
  - **Policy:**
    - every validation and test estimate is reported on the full official split (primary) and on the "clean subset"
      without images linked to train (sensitivity), both fixed now;
    - a link count is reported, never acted on;
    - an image id present in two splits stops the study.
- **Folds:**
  - The pilot 01 rule, with the group in place of the patient (`adapter.assign_folds`).
  - Groups are stratified by their most severe diagnosis (melanoma > seborrheic keratosis > nevus). Within the
    stratum they are ordered by the salted SHA-256 of the group id (`isic2017-outer|`) and dealt round-robin into 5
    outer folds.
  - Inside each fold's development part, the same ordering under `isic2017-role|` gives:
    - `select`: rank mod 10 = 0, about 8 % of train;
    - `gate`: rank mod 10 = 1, about 8 %;
    - `fit`: about 64 %.
  - The fold itself is `heldout` (20 %). Each image is held out exactly once.
  - Malformed input is refused: null or duplicated ids, null groups, unknown diagnoses, a bad hash width, or invalid
    rank settings. Every image must end with one outer fold and one valid role per fold.
  - **Admission:** in every fold, at least 150 / 15 / 15 / 50 melanoma images in fit / select / gate / heldout; else
    stop. Expected sizes: fit 1280, select 160, gate 160, heldout 400 images, about 75 melanoma held out per fold.
  - A firewall refuses any validation or test row in the fold step.

## 5. Images and models

### 5.1 Pre-processing

- RGB is kept (no grey replication) and divided by 255. There is no per-image percentile scaling; that is a CXR rule.
- Aspect-preserving resize to a long side of 512 px (PIL bilinear with antialiasing), then a centred zero-padded
  letterbox to 512 x 512.
  - The grid bottleneck needs the 16 x 16 last-stage map of a 512-px canvas. Row 0 is the canvas top, column 0 its
    left edge.
  - ISIC images are mostly 4:3 landscape, so most canvases have top and bottom padding.
- ImageNet mean and std, per channel.
- **Region coverage (review M5):**
  - The lesion mask and each pattern region R_p (section 7) are mapped to the canvas as the EXACT fraction of each
    canvas pixel's area that the region covers (separable exact interval overlap, `adapter.overlap_matrix`). Total
    area is preserved. PIL BOX is not used.
  - Coverage is stored at 64 x 64, as exact 8 x 8 block means of the 512-px coverage. The 16 x 16 and 4 x 4 map
    resolutions are exact block means of that.
- Cache: canvases as uint8 (N, 512, 512, 3), about 1.6 GB for train.

### 5.2 The 2x2 cells

The four v4 cells are built by the reviewed factory `cxr_audit.models.factory.build_cell`, with `weights_path` set to
the ImageNet file. This is a read-only, side-effect-free import of `src/` (not `pilot/`), allowed by the O1 ruling and
listed in each return. The CXR prelim runs used the CheXpert trunks instead; FINAL item 6 forbids those here.

- `cnxt_grid`: ConvNeXt-T, grid, A = 512.
- `cnxt_gap`: ConvNeXt-T, GAP + pretrained LayerNorm2d, A = 768.
- `rn50_grid`: ResNet-50, grid, A = 512.
- `rn50_gap`: ResNet-50, GAP, A = 2048.
- **Grid bottleneck:** 1 x 1 conv to 32 channels, BatchNorm, ReLU, exact 4 x 4 average pool. Logits come only through
  A and one linear layer, so each grid cell's contribution to the logit is exact.
- **Weights:** public, ImageNet-pretrained only; pinned in `configs/v4/models.yaml`, hashed 2026-10-14.
  - ResNet-50: torchvision `ResNet50_Weights.IMAGENET1K_V2`, file `resnet50-11ad3fa6.pth`,
    https://download.pytorch.org/models/resnet50-11ad3fa6.pth, SHA-256
    `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`, 102540417 bytes.
  - ConvNeXt-T: torchvision `ConvNeXt_Tiny_Weights.IMAGENET1K_V1`, file `convnext_tiny-983f1562.pth`,
    https://download.pytorch.org/models/convnext_tiny-983f1562.pth, SHA-256
    `983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d`, 114419221 bytes.
  - No timm weights, no CheXpert trunk, no restricted data, no CXR-derived weights.
  - The files are downloaded once on MeluXina, hash-verified (the factory refuses a mismatch) and never fetched at
    run time.
- **Execution form:**
  - the v4 factory's deterministic ResNet downsample form;
  - strict FP32: TF32 off, deterministic algorithms;
  - ConvNeXt stochastic depth 0.1.

### 5.3 Training recipe (the prelim01 recipe; seed 1 primary, seeds 2-3 sensitivity)

- **Optimisation:**
  - seed 17 (seed 1, the declared primary run); seeds 2 and 3 use 117 and 217 (PI FINAL 20261119-1526 decision
    2; rule 17 + 100 (n - 1)), with the same folds and every other setting; AdamW, learning rate 1e-4, weight decay
    1e-4;
  - effective batch 32: the microbatch comes from the A100 memory probe and is accumulated to 32; the last group of
    an epoch is normalised by its own length;
  - at most 30 epochs, patience 6, min delta 1e-4;
  - early stopping on the AP of the melanoma head on the fold's `select` role;
  - masked BCE over both heads, unweighted;
  - no learning-rate search (a deviation, as in prelim01).
- **Augmentation:**
  - A random element of the dihedral group D4: identity, three rotations by 90 degrees, and four reflections. It is
    seeded per (seed, epoch, row), together with the intensity factor drawn from [0.95, 1.05].
  - Why flips are allowed:
    - Dermoscopic images have no anatomical laterality and no canonical orientation: the dermatoscope is placed at
      an arbitrary rotation, and the diagnosis does not change under rotation or reflection.
    - The CXR prohibition of flips (laterality, SPECIFICATION 10.5) does not apply.
    - The amendment row records this explicitly against FINAL item 13's general "no left-right flips" wording, which
      item 13 itself relaxes for ISIC.
  - Not used: colour jitter, crops and scale changes.
  - Rotations by 90 degrees and reflections map the square canvas and the 4 x 4 grid onto themselves exactly, so no
    interpolation is introduced (the zero padding moves with the image).
- **Full-train fit:**
  - all 2000 train images;
  - a fixed number of epochs: the median of the cell's five fold best epochs (an integer for five values) plus one;
  - fixed from the verified fold records before the fit.
- **Per-fit outputs and resume:**
  - The fit step's stages, receipts, resume and requeue are described in the MeluXina plan section 5.1 and
    implemented in `isic/steps/fit.py` (increment 2).
  - Outputs: best weights; A, logits and calibrated probabilities of every train image (identity view); Grad-CAM of
    the melanoma head and, for grid cells, exact grid contributions on the held-out fold; the cascading
    randomisation control (head; head + last stage) on held-out melanoma positives.
- **24 fits per seed:** 4 cells x (5 folds + 1 full) (FINAL item 8); 72 with seeds 2 and 3 (PI FINAL
  20261119-1526 decision 2). Seed 1 is the declared primary run: every primary estimate (rho_ISIC, delta rho, the
  factorial estimates, the localisation and rule summaries), decision record, rulebook and threshold comes from
  seed 1 alone. Seeds 2 and 3 are a sensitivity analysis only: per-seed cross-fitted estimates and their range
  (`isic/steps/analyze_seeds.py`), with no pooling, no seed selection and no hypothesis test. A seed 2-3 fit not
  finished by the not-run cut-off of 24 Nov 2026 06:00 UTC is reported as not run; a missing seed 2 or 3 never
  changes the seed 1 estimates. The validation and test openings stay single, after all fits that run.

## 6. Pipeline mapping and the CXR assumptions that change (review M1)

**Port rule (integrator decision O1):**
- ISIC code never imports from `pilot/` (nor from `pilot/steps`), and never adds `pilot/` to `sys.path` or
  `PYTHONPATH`. `pilot/` is unchanged.
- Each pilot function the study needs is PORTED into `isic/`. Each port carries a comment naming its source file,
  function and commit 6a0dbecf, and has its own synthetic tests.
- Pilot names below are provenance, not runtime dependencies.
- The only runtime import from outside `isic/` is the read-only model factory in `src/cxr_audit/models` (5.2).

Port register (owner: this lane):

- **Increment 2** (`isic/isic2017/common.py`, `train.py`, `cache.py`; `isic/steps/fit.py`, `cache.py`):
  - utilities: `StageStore`, atomic writes, hashing, `load_config`, `get_logger`, `environment`;
  - training: `CanvasSet` (made RGB), `EpochSampler`, `loader`, `masked_bce`, `fit_temperature`,
    `max_f1_threshold`, `predict`, `attribution_maps`, `reinit_`, `last_stage`, `set_determinism`, `normalise`
    (made RGB);
  - the fit step (from `s03_prelim_fold.py`) and the cache step (the counterpart of s01/s02).
- **Increment 3** (analysis):
  - from `transition.py`: `fit_latent`, `fit_targets`, `ridge_path`, `pinv_fit`, `inner_folds`, `RidgeFit`,
    `fit_ridge_nested`, `fit_mean`, `fit_pinv_all`;
  - from `semtra.py`: `fit_discretizer`, `apply_cuts`, `bootstrap_stability`, `fit_boolean_thresholds`,
    `boolean_states`, `discover_rules`, `wilson_interval`;
  - from `evaluate.py`: `auroc`, `average_precision`, `ece_equal_mass`, `calibration_slope_intercept`, the cluster
    bootstrap.
  - Each is ported verbatim with the settings of the config's `analysis` block. The ports' tests reproduce the pilot
    tests' synthetic controls.
- **Not ported (not used):** the MLP transition comparator, the CXR semantics (registry, report text, CheXmask),
  the projection strata, and the pilot's report and figure steps.

Step map (CXR step -> ISIC step):

- **s00/s01** (cohort, labels, folds) -> the ISIC cache step: index, groups and folds (`adapter.build_split_index`,
  `group_ids`, `assign_folds`).
- **s02** (canvas cache) -> the ISIC cache step: RGB canvases, coverage maps, B, QC, D4 hashes
  (`adapter.process_record`).
- **s03** (GPU fold; `s03_prelim_fold.py`) -> `isic/steps/fit.py`: the same train/extract/attrib/rand stages and
  receipts; ImageNet init; RGB; D4 augmentation; two heads.
- **s04 to s17** (predictive, transition, SEMTRA, localisation, factorial, rule freeze, validation pass) -> ISIC
  analysis steps in increment 3, on the ported functions above, with the fixed settings of Appendix A.
- **New:** the label-free validation hash audit (before the fits), the validation pass, the freeze receipt and the
  single test-opening job (section 10).

CXR-specific assumptions that change (each is a code change in the ISIC steps, tested on synthetic data):

- **Label sets:** PadChest-GR core tokens, the `Normal` label group and auxiliary heads chosen by train prevalence ->
  the two fixed ISIC heads.
- **Semantics:** the PadChest registry, report-sentence blocks A-D, the negative-sentence whitelist, E2L tiers and side
  labels -> targets computed from the Part 1 and Part 2 annotations (section 7). No text.
- **Frame and image checks:** 16-bit greyscale PNG modes, IHDR/`png_header`, per-image percentile scaling and
  grey-to-3-channel replication -> 8-bit RGB JPEG, /255, three real channels; mask and superpixel size equal to the
  image.
- **Grouping:** `patient_id` -> the detected-duplicate `group_id`. One anchor per patient -> one anchor per group:
  the image with the smallest SHA-256 of `isic2017-anchor|` + image id.
- **Geometry targets:**
  - radiologist boxes, box union fraction, lung bands and CheXmask lungs -> superpixel-derived pattern regions inside
    the lesion mask, their centroids and peripheral share;
  - the lesion mask replaces CheXmask as the anatomical context.
- **Laterality and flips:** prohibited for CXR -> allowed for ISIC (5.3, 11). The ETM flip-consistency diagnostic is
  not run for ISIC.
- **Partitions and seals:** PadChest `validation_select` / `validation_gate` / `test`, RSNA, MIMIC -> ISIC validation
  and test with the stage rules of section 10. The per-fold `gate` role is the independent certification sample.
- **Support-device confounder audit, CXR projection strata (PA/AP), the S05 CheXpert trunk identity, and the C0
  rebuild receipt against pilot 01 pins:** not applicable. Replaced by the download receipt (2.2) and the cache
  receipt.
- **D47 pixel rule:**
  - For CXR: no radiograph pixel anywhere.
  - For ISIC: figures may show real images with attribution overlays and pattern masks (FINAL item 14), subject to the
    per-image licence (2.1, A.8).
  - Agents never view restricted images. The ISIC images are public, but per-image values stay out of git.
- **Restricted-data rules:** PadChest RUA / MIMIC DUA handling does not apply to ISIC, but the project rules still
  hold: no per-image table, data file, checkpoint or evidence log in git; only aggregates leave MeluXina.

## 7. Understandable features: the targets B (review L2)

The understandable features are **superpixel-derived pattern regions**, not expert pixel outlines:
- The Part 2 annotations mark a pattern as present somewhere within a SLIC superpixel.
- Filling every positive superpixel, then clipping it to the Part 1 lesion mask, gives a reproducible proxy region.
- Area, centroid and peripheral-share targets inherit the superpixel resolution error.
- This wording and limitation is carried into the maps, figures and conclusions. No claim of sub-superpixel expert
  localisation is made.
- The Part 1 lesion mask is a pixel segmentation and is distinguished from these proxies.

Targets are computed per image at native resolution (`adapter.semantic_targets`):
- Inputs: the lesion mask L (Part 1) and the four pattern masks (Part 2: the union of the superpixels marked 1).
- The region of pattern p is **R_p = pattern mask AND L**. Pixels of a superpixel outside L are counted in the QC
  record only.
- The localisation targets of A.6 are the SAME regions R_p (review M4).
- Coordinates are normalised to the 512 canvas, the frame of the grid.

The targets:
- **Lesion family** (reported separately, never in rho_ISIC): `lesion_area_fraction` (of the image),
  `lesion_centroid_x`, `lesion_centroid_y`.
- **For each pattern p** in {pigment_network, negative_network, streaks, milia_like_cysts}:
  - presence family: `<p>_present` (1 if R_p is non-empty), a Boolean target;
  - area family: `<p>_area_in_lesion` = |R_p| / |L| (0 when absent; observed);
  - centroid family: `<p>_centroid_x`, `<p>_centroid_y` (unobserved and masked when absent);
  - periphery family: `<p>_peripheral_share`, the share of R_p in the peripheral band (unobserved when absent). The
    band is the lesion pixels within 0.25 x the largest inner distance to the lesion border.
- **Count:** 23 targets in total, 4 Boolean and 19 continuous. Estimability rules are in A.3.
- **Expected sparsity:** streaks and negative network are uncommon in ISIC 2017, so their centroid and periphery
  targets may be NE. That is reported, never imputed.

## 8. Endpoints (all exploratory; exact definitions in Appendix A)

- **Q1:** rho_ISIC per cell, cross-fitted on train (pooled out-of-fold), and once on test with the full-train
  transition; the RMSE analogue beside it (A.3).
  - Reading aid only, not a test: "the lower bound exceeds 0.10" is described as "meets the CXR H1 criterion
    analogue". Nothing is called confirmed.
  - A nonpositive rho means "no MAE improvement over the specified mean baseline for this procedure". It does not mean
    that A contains no recoverable information.
- **Q2:** delta rho, grid minus GAP, for ConvNeXt-T (the primary contrast, as CXR H2) and for ResNet-50.
  - Computed on identical targets, families and groups, with a paired bootstrap (A.3).
  - Reported whatever Q1 shows (no gatekeeping in an exploratory study).
- **Presence decoding:** per pattern, the AUROC and Brier of the transition's Boolean score against `<p>_present`.
  The lesion family's MAE ratio is reported as a positive-control diagnostic.
- **Q3:** the mass share and pointing of Grad-CAM (all cells) and of the exact grid contributions (grid cells), on the
  lesion and on each R_p.
  - Baselines: a centre point and a uniform map.
  - Paired grid-minus-Grad-CAM differences at 4 x 4.
  - The randomisation control (A.6).
  - A failed randomisation control is evidence against that attribution procedure's faithfulness, not a general
    statement about the model.
- **Q5:** classification and calibration per cell and per variant (A.7), cross-fitted on train (fold-select
  calibration) and once on test.

## 9. Rules procedure and the decision order (review H2)

There is one decision definition, frozen before any rule is fitted:
**d_model = 1 if sigmoid(L0 / T0) >= t_model**, where L0 is the melanoma logit.
- T0 and t_model are written to a hashed decision record before the transition, decoders or rules of that model are
  fitted.
- The decision is never re-derived afterwards. Any later change to T0 or t_model is refused by the code (the freeze
  receipt binds the hash).

**Fold rulebooks** (cross-fitted; the primary rules analysis, with an independent gate). Dependency order inside
fold f:
1. **Train** on `fit`; early stopping on `select`.
2. **Decision record:** T_f (per head) and t_model_f (max-F1 of head 0) fitted on `select`; d_model_f frozen.
3. **Transition** on `fit` rows (A.2). Boolean decoder thresholds on `select` against the reference presence (never
   against d_model).
4. **Discretiser cuts and stability** on `fit` anchors; **rule discovery** on `fit` anchors with consequent
   d_model_f (A.5). Feature values on fit rows are the inner out-of-fold ridge predictions.
5. **Rulebook frozen:** ordered rules plus the default rule, hashed.
6. **Gate (once):** each rule's agreement with d_model_f on the fold's `gate` rows gives its tier: CERTIFIED,
   UNCERTIFIED or PROVISIONAL (A.5). The tiers never change the rulebook.
7. **Held-out routes:** fidelity of the frozen book's decision to d_model_f, gate-certified coverage, and the
   baselines on identical predicates and rows.

**Full-train rulebook** (the one evaluated on test). Dependency order:
1. **Train** on all train rows (fixed epochs).
2. **Decision record:** after all 24 seed-1 fits, the validation pass fits T0 and t_model on the official validation
   split (variant `full`); d_model frozen.
3. **Transition** on all train rows. Boolean decoder thresholds on validation, against the reference presence.
4. **Cuts, stability and rule discovery** on train anchors with consequent d_model.
5. **Rulebook frozen and hashed.**
6. **Validation agreement:** each rule's agreement on validation is reported as DESCRIPTIVE AGREEMENT. Validation was
   already used in steps 2-3, so these numbers carry no independent certification guarantee, and the word CERTIFIED
   is not used for them.
7. **Freeze receipt.**
8. **Test (once):** fidelity of the book's decision to d_model with its interval, coverage by rules, and the D36-style
   criteria 1-3 reported as met / not met with this caveat. Baselines: CART (at most 12 leaves), 1R and the majority
   class.

Every rule carries its tier or agreement label. A rule that is not gate-CERTIFIED is never called validated.

## 10. Freeze order, sealing and the one-time test opening (review M7)

Stages, each gated by the previous one's receipt:
1. **Plan and config pass the tier-B review;** the integrator enters the dated amendment row on main.
2. **Download** (after PI step b and the integrator's go).
   - Early checks are limited to archive bytes, SHA-256 and ZIP listings. No image or annotation is decoded.
   - The hashes are pinned by a reviewed commit.
3. **Train cache:** index, D4 hashes, groups, folds, admission counts, canvases, coverage, B.
   - The cache step refuses test, and refuses validation unless the full completion verifier confirms all 24 current
     seed-1 study fits, BEFORE listing or opening any of their files (reviews M7, B-M1). The verifier
     (`steps/fit.verify_study_complete`) rebuilds each fit's expected identity (recipe, config, code, inputs,
     microbatch choice, device; smoke none; the full-train plan from the five verified fold records) and requires
     the exact member set with every member re-hashing equal. Missing or changed outputs, a wrong study or recipe,
     smoke receipts and placeholder receipts are refused. Its summary is bound into the validation cache receipt.
4. **Validation duplicate audit** (label-free): validation images only are decoded and hashed and compared with
   train; counts reported. No Part 1, 2 or 3 of validation is read.
   - Its receipt binds the train cache receipt, the grouping settings and canvas size, the audit code, and the
     validation images (ordered ids and per-image file SHA-256).
   - **Every fit requires it** (review B-M3): the smoke fit, each study fit and the memory probe refuse to start
     while the audit is missing, stale or altered (`cache.verify_audit` in `fit.load_inputs`); the audit's hash is
     bound into each fit identity.
5. **Smoke fit** (separate tree), **then the 20 fold fits, then the 4 full-train fits.**
6. **Cross-fitted train analyses:** A.3-A.7 and the fold rulebooks of section 9.
7. **Validation pass (single opening):**
   - Validation labels and annotations are opened once.
   - It computes the decision records, decoder thresholds and variant calibrations, the full-train rulebooks and
     their descriptive validation agreement.
   - It writes the opening records described below.
8. **Freeze receipt:** the config hash, code commit and every weight hash; and, for each variant, the temperatures,
   thresholds, transitions, decoders, cut points, rulebooks and labels, all hashed; and the SHA-256 of the figure
   selection record (A.8), made before the first fit.
9. **Test opening, once:**
   - One job checks the freeze receipt, then writes `TEST_OPENING_STARTED.json` atomically BEFORE its first test file
     access.
   - Inside that one job it runs the test duplicate audit, the test cache, and every test estimate of sections 8-9 for
     all cells and variants.
   - It writes aggregates only, then `TEST_OPENING_COMPLETED.json`.

Recovery:
- A STARTED record without COMPLETED (crash, pre-emption, node failure) is never treated as permission to retry.
- The study stops. A rerun needs a written integrator decision with a deviation row; the absence of a completion
  record never implies retry permission.
- A bug found after the opening is fixed in the open; both the original and the corrected numbers are reported,
  under a new deviation row.
- The validation pass uses the same STARTED / COMPLETED rule.

The low-level adapter functions are unguarded utilities. The guarded entrypoints (the cache, audit, validation-pass
and test-opening steps) enforce these rules before any protected file is opened. Each refusal has a synthetic test in
its increment.

## 11. Post-training adjustments (FINAL item 13, built in for ISIC)

- **Variants:** `full`, `ensemble` (the mean of the five fold models' logits), `full_tta` and `ensemble_tta`.
  - Each variant gets its own per-head temperature and its own max-F1 threshold, fitted on the official validation
    split.
  - The primary reported classifier per cell is `full`; the others are the planned levers.
- **Out-of-fold metrics and fold rules** use each fold's own `select` temperature and threshold, never the
  validation values.
- **Temperature:** per head, binary NLL, T in [0.05, 20], bounded scalar search on log T.
- **Threshold:** max-F1 of head 0 over the unique calibrated probabilities, ties to the larger threshold. A set
  without both classes stops.
- **Test-time augmentation:**
  - The 8 views of D4, logits averaged, then the variant's own validation temperature. There is no left-right-flip
    restriction for dermoscopy; the reasoning is in 5.3.
  - TTA is used for predictions only. Matrix A, the transitions, the decoders, the rules and all attribution maps
    use the identity view, because the grid representation is position-bound.
- No other lever exists.

## 12. If the results are weak (FINAL item 12, applied to ISIC; pre-committed before any result)

- Every estimate of sections 8-9 is reported unchanged with its interval, whatever its size or sign, in the paper's
  exploratory ISIC subsection. Q1 and Q2 are reported in the same form as CXR H1 and H2.
- Only the levers of section 11 are used. After any held-out, validation or test number has been seen, none of the
  following changes: the recipe, epochs, augmentation, targets, families, grouping threshold, feature list, rule
  parameters or seeds. There is no extra seed or hyperparameter search to rescue a result, and no second test
  opening.
- A weak or null result is reported as an audit finding (see the readings of rho and the randomisation control in
  section 8). An empty or default-only rulebook means "no gate-certified rule explains the melanoma decision".
- The method story (pixel attribution -> understandable features -> transition -> rules) is carried by the public
  study and the pixel-level analyses together with the CXR audit. The figures use licensed real images (A.8).
- Before the first study fit, the smoke fit may reveal bugs; they are fixed by a reviewed change and listed. After the
  first study fit, any change is a deviation row with its reason and both results.

## 13. Outputs and records

- **What leaves MeluXina:** aggregates only (JSON summaries per cell, factorial tables, aggregate figure data) and the
  figure panels selected under A.8. No per-image table, prediction file, map, checkpoint, data file or evidence log
  enters git or any LLM service.
- **Deviations-table rows** (paper):
  - "exploratory, not pre-registered";
  - ImageNet initialisation (CXR uses CheXpert trunks);
  - D4 augmentation and TTA (CXR: none);
  - validation reused for calibration and decoders, with descriptive agreement instead of certification for the
    full-train book;
  - detected-duplicate grouping instead of patients, with the residual leakage risk;
  - superpixel-derived proxy regions;
  - one primary seed (seed 1), with seeds 2 and 3 as a sensitivity analysis only (per-seed estimates and their
    range); this replaces "a single seed", superseded by the register row of 19 Nov 2026 before any ISIC fit.
- **Residual limitations, stated in the paper:**
  - the primary intervals omit training-seed variability; seeds 2 and 3, where run, give a per-seed range only;
  - duplicate clusters do not identify patients;
  - the small validation split limits calibration and rules;
  - clustered fixed-model bootstrap intervals omit training uncertainty;
  - superpixel labels are coarse;
  - the study is not a confirmatory replication of CXR H1 and H2.
- **Acknowledgement:** EuroHPC JU / MeluXina (FINAL item 2).

## 14. Open questions

- **O1:** decided by the integrator (20261119-073245Z). PORT; never import `pilot/`. Applied in section 6.
- **O2 (integrator):** the duplicate rule (D4-minimised 256-bit difference hash, threshold 10, maximum group 12),
  the cross-split policy (report counts; clean-subset sensitivity; split membership kept) and the admission minima.
  Accept, or require a different rule.
- **O3: decided** by PI FINAL 20261119-1000 decision 1: figure images CC0 or CC BY only, with attribution; the
  selection rule is fixed in A.8 and runs once before the first fit.
- **O4 (integrator):** a validation split of about 150 images (about 30 melanoma) gives wide intervals for
  calibration, and no independent certification. Proposal: accept this as is, using the fold gate roles for
  certification and descriptive agreement on validation. Test rows are never borrowed.

## Appendix A. Frozen analysis specification (review M2; config block `analysis`)

### A.1 Ported functions

Every function named here is a verbatim port of the pilot function of the same name at commit 6a0dbecf, made in
increment 3. Its numeric settings are those below and in the config. No unnamed default is used: a setting not listed
is the function's own default at 6a0dbecf, and the port's tests pin it.

### A.2 Transition (per fold on `fit` rows; for the full-train fit on all train rows)

- **Latent:** `fit_latent`.
  - Drop zero-variance columns; standardise with the fit rows' mean and SD (ddof 1).
  - PCA by SVD, keeping the smallest rank reaching 0.99 cumulative variance, capped at 128 and at n - 1.
- **Targets:** `fit_targets`.
  - Booleans are unscaled.
  - Continuous targets are centred and scaled by the observed fit rows' mean and SD (ddof 1); a constant target gets
    s = 1.
- **Ridge:** `fit_ridge_nested`, per target.
  - Lambda grid {0, 1e-6, 1e-4, 1e-2, 1e-1, 1, 10}; 4 inner folds grouped by `group_id` (salt `isic2017-inner|`).
  - Inner score: unweighted MAE (continuous) or Brier (Boolean) on observed rows. Ties go to the larger lambda.
  - A target is fitted only with at least 10 observed fit rows; then the model is refit on all fit rows.
- **Comparators:** the observed-fit mean (`fit_mean`) and the pseudoinverse (`fit_pinv_all`; SVD cutoff
  max(n, p) eps s_max). The MLP comparator is not run.

### A.3 rho_ISIC and delta rho

- **Error per target j:** group-weighted MAE over the pooled out-of-fold held-out rows with an observed reference.
  Each group's observed rows share a total weight of 1. The baseline prediction of a row is its own fold's unweighted
  observed-fit mean.
- **Ratios:**
  - rho_j = 1 - MAE_ridge,j / MAE_mean,j, computed on the pooled rows (the ratio of pooled MAEs, not a mean of fold
    ratios);
  - rho_fam is the mean of rho_j in the family;
  - rho_ISIC is the mean over the estimable families among {area, centroid, periphery}.
- **Estimability:**
  - target j is estimable only if it is fitted in all five folds, has observed held-out rows from at least 20 groups,
    and MAE_mean,j > 0; otherwise it is NE and is never imputed;
  - a family is estimable with at least one estimable target;
  - the aggregate needs at least two estimable families and two estimable targets, else NE, with target-level results
    reported.
- **Reporting SD** (normalised MAEs only; it cancels in rho_j): the observed fit rows' SD with ddof 0.
- **RMSE analogue:** the same with group-weighted RMSE.
- **delta rho:** both cells are recomputed on the targets and families estimable in BOTH cells.
- **Bootstrap:**
  - 2,000 replicates, seed 20260906, resampling groups among the pooled held-out rows; fitted models are held fixed;
    paired (the same draw for ridge and mean, and for both cells of delta rho).
  - A replicate with a zero denominator is NE and is counted.
  - The 95 % percentile interval is reported when at least 95 % of the replicates are finite, else the interval is NE.
- **Test version:** the same definitions on test rows with the full-train transition and the full-train fit means.

### A.4 Boolean decoders

- The score of `<p>_present` is the ridge prediction.
- `fit_boolean_thresholds`: the Youden threshold (ties to the smallest score) and a central 20 % uncertainty band,
  fitted against the reference presence on `select` (fold) or on validation (full).
- `boolean_states` gives present / absent / uncertain.

### A.5 Rules

- **Decision:** d_model (section 9).
- **Anchors:** one per group among the fit rows.
- **Feature values:** inner out-of-fold ridge predictions for the fit rows; refit-transition predictions elsewhere.
- **Discretiser:** `fit_discretizer`, `wedd_gaussian_mm_v1`, max 3 bins, depth 2, min gain 1e-3 bits, w 0.65,
  min_leaf max(10, ceil(0.02 N)).
- **Stability:** `bootstrap_stability`, 500 group replicates, seed 20260906, tolerance 0.10 IQR, recurrence >= 0.60;
  only retained cuts are used.
- **Discovery:** `discover_rules`, beta 0.10, minimum antecedent 30, minimum confidence 0.90, at most 4 conditions and
  50 rules, ranked as that function ranks them.
- **Default rule:** the majority d_model of the uncovered anchors, ties to negative.
- **Fold gate tiers:**
  - CERTIFIED if matched >= 30 and the Wilson 95 % lower bound of agreement with d_model >= 0.75;
  - UNCERTIFIED if matched >= 30 and the bound is < 0.75;
  - PROVISIONAL if matched < 30.
- **Baselines:** CART (sklearn, at most 12 leaves, min leaf 30, gini, random_state 0, on the same symbols) and 1R (the
  best single attribute, ties in registry order), both fitted on fit anchors; and the majority class.

### A.6 Localisation

- **Maps:**
  - Grad-CAM = ReLU(sum over channels of the mean-gradient-weighted last-stage map), 16 x 16, head 0.
  - Grid contributions are the signed 4 x 4 contributions to the head 0 logit; their positive part is used for mass.
  - Maps are never interpolated: region coverage is block-averaged to the map's resolution (16 x 16 or 4 x 4).
- **Mass share (primary):** sum(positive map x coverage) / sum(positive map). Zero positive mass is NE and counted.
- **Pointing:** the argmax cell (ties to the lowest row-major index) is a hit when its region coverage is > 0.
- **Regions:** the lesion, and each R_p on the images where it is present.
- **Baselines:** a centre point and a uniform map, with the same rules.
- **Randomisation control:** the head, then the head + the last stage, re-initialised with seed 1017, one repeat.
  Reported as the change from the trained model with an interval; no pass or fail threshold.

### A.7 Classification and calibration

- AUROC and AP per head; for head 0, the Brier score, equal-mass ECE with 10 bins, the calibration intercept and slope,
  and sensitivity and specificity at the variant's threshold.
- A degenerate set (one class) gives NE.
- Cross-fitted versions pool the folds' held-out rows with each fold's own select calibration.

### A.8 Figures

PI FINAL 20261119-1000 decision 1 and FINAL 0911 item 14. Revision 2 replaces the revision 1 rule, whose roles
(true/false positive, true/false negative) depended on model outcomes.

- **Outcome-independent by construction.** The selection reads only the official train labels (Part 3), the Part 2
  feature files and the per-image licence. It reads no prediction, map, score or fit result, and it runs **once,
  before the first fit** (the smoke fit included). Its record is hashed into the freeze receipt.
- **Pool:** the official train images. Validation and test images never appear in a figure.
- **Strata:** the three diagnoses of Part 3: melanoma, seborrheic keratosis, nevus.
- **Pattern requirement:** at least one of the four patterns has a Part 2 value 1 on at least one superpixel.
- **Order:** within each stratum, ascending SHA-256 of `isic2017-figures|` + ISIC ID (the config salt).
- **Licence (the source of record):** the ISIC Archive API v2 image record,
  `GET https://api.isic-archive.com/api/v2/images/<ISIC_ID>/`, fields `copyright_license` and `attribution`.
  - The field names were checked on one record on 2026-11-19: `ISIC_0000000` gives `CC-0` and `Anonymous`.
  - Eligible values: exactly `CC-0` or `CC-BY`. Any other value (`CC-BY-NC`, missing, unknown) skips the image.
  - From each response only `isic_id`, `copyright_license`, `attribution`, the HTTP status, the UTC retrieval time and
    the SHA-256 of the response body are kept. The response's clinical fields are not stored.
  - Queries are made one at a time from the PC, with plain curl or urllib and the default user agent (own identity,
    PI FINAL 1500). Only images reached in the walk below are queried.
  - A refusal or error is UNREACHABLE. It is reported, and no real image is used in a figure until it is resolved.
    It is never worked around.
- **Walk:** for each stratum, follow the order and take the first 4 eligible images.
  - The first 2 are the main-paper images (6 in all).
  - Images 3-4 are supplement-only (6 more).
  - Every image queried is recorded, eligible or not.
  - **Ties:** two different ISIC IDs giving the same salted SHA-256 is not expected; if it happens, the smaller ISIC
    ID comes first.
  - **Empty or short strata:** if a stratum has fewer than 4 eligible images, all that exist are used (main first)
    and the shortfall is reported. If none is eligible, that stratum has no real-image panel. The licence condition
    is never relaxed, and no image from another stratum or split is substituted.
- **Cells and folds:** every train image is held out in exactly one outer fold, so every train image is a candidate.
  Each selected image is shown for all four cells, each from the image's own outer-fold held-out fit; the full-train
  fits and the fold `fit`/`select`/`gate` roles are never used for a figure map.
- **Panels:** for each selected image and each of the four cells, the cross-fitted held-out map of the image's own
  outer fold, whatever the prediction.
  - The caption states the label, the prediction and the variant.
  - No image is replaced because its map, prediction or overlay looks unfavourable.
  - Overlays are labelled "superpixel-derived pattern regions".
- **Figure-source table:** ISIC ID, licence, attribution, retrieval time. CC BY items are credited in the caption,
  with a modification notice (resized, padded to the square canvas, overlays added).
- **No CC BY-NC image appears anywhere,** paper or supplement. No image leaves the cluster before its licence is
  recorded under this rule.

### A.9 Sealing

As section 10 and the config block `sealing`.
