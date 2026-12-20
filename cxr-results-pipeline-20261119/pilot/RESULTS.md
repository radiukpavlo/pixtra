# Pilot 01 — results summary (development-stage, cross-fitted)

Run 2026-09-28/29 on the official PadChest-GR `train` split only (3,185 studies, 3,123 patients); validation, test,
RSNA and MIMIC stayed sealed. Every number below is a pooled held-out estimate over five patient-grouped folds
(each study held out exactly once) with 2,000-replicate patient-cluster bootstrap intervals, unless stated. Source
files: `pilot/results/pilot01/*.json`. Items marked **post hoc** were added after the primary result had been seen.

## 1. Cohort and base classifier (`cohort_summary.json`, `predictive_metrics.json`)

- 224 core-positive studies (7.0 %: alveolar pattern 96, consolidation 32, infiltrates 106), 1,023 normal studies;
  PA 2,973, AP-horizontal 161, AP 38, unknown 13; median age 64 (IQR 51–74); 52.5 % female.
- Per fold: fit 2,031–2,042 studies (141–143 positives), select 252–262, gate 252–256 (18 positive patients), held-out 633–643.
- CheXmask: 3,023 records, 3,022 pass Dice-RCA ≥ 0.70, 3,015 pass the orientation contract.
- Classifier (ResNet-50, 17 heads): stopped after 11–19 epochs (best 4–12). Core head held-out AUROC **0.767**
  (0.729–0.803), AP 0.277, sensitivity 0.38 / specificity 0.95 at `t_model`, Brier 0.060 (prevalence 0.065), ECE 0.024.
  Within projection: PA 0.690, AP-horizontal 0.644 (prevalence 41 % vs 5 %) — part of the discrimination is projection.

## 2. Semantic reconstruction (`transition_metrics.json`)

- PCA hit the 128-component cap in every fold (89–94 % variance).
- **Primary estimand not met:** family aggregate ρ = **−0.043** (−0.074 to −0.015); union area −0.025, centroid −0.010,
  bands −0.092. Ridge lowers RMSE of extent targets by 3–9 % but not MAE (93 % zero rows); centroid worse on both.
- Pseudoinverse (n_fit < k) interpolates and fails by an order of magnitude on held-out rows.
- Finding presence: 26 of 30 block-A findings with AUROC ≥ 0.75 (core union 0.865, effusion 0.956, cardiomegaly 0.911,
  devices 0.96–0.99); raw-score Brier below prevalence for 18 of 30.
- Laterality (key secondary; 120 observed studies): left 0.668 (0.567–0.766), right 0.531 (0.409–0.643), bilateral 0.752;
  zones and lobes at chance.
- Linearity: MLP lowers pooled standardised MAE by 16–24 % in 5/5 folds, but is worse for `core_right` with CI
  excluding 0 → **not declared better** under the frozen criterion; the audit stays affine.

### Review checks (`review_checks.json`, post hoc)

- Block-A AUROCs contrast positives with normal or explicitly negated studies (core union: 224 vs 1,023; 1,938
  abnormal non-core studies are NOT_MENTIONED). On those rows the classifier's core probability reaches 0.839
  (0.805–0.870) against the transition's 0.865; against Y on all rows the transition score reaches 0.760 (0.721–0.795)
  against the classifier's 0.767 — the transition does not outperform its classifier.
- Eligible-only primary estimand (the protocol's definition; union area and middle band): ρ = −0.021 (−0.055 to 0.013).
- Primary rulebook per class: accepts 95.9 % of negative model decisions and 32.4 % of positive ones (all
  contradicted); a constant-negative rule would reach fidelity 0.925 on all images.
- Grad-CAM pointing, image level: 9 of 216 (4.2 %); transition centroid inside a box: 40 of 216 (18.5 %).

## 3. Localisation versus Grad-CAM (`localization_metrics.json`, `gradcam_diagnostics.json`)

- 216 held-out boxed core positives (210 patients). Centroid error: mean position 0.203, transition 0.208, Grad-CAM 0.399.
- Pointing: Grad-CAM argmax inside a core box 3.8 % (random point 8.7 %); transition centroid inside a box 18 %.
- Band-share TV distance: transition 0.31, Grad-CAM 0.77. Side AUROCs of both methods ≈ 0.5–0.67, differences n.s.
- **Post hoc:** 63 % of Grad-CAM mass in the upper image quarter; lung mass share 0.215 vs 0.242 expected if uniform;
  axis swap does not help (not an orientation bug); upper-quarter mass does not depend on devices.

## 4. Confounder audit and optimism (`predictive_metrics.json`, `optimism.json`) — **post hoc**

- Among 1,938 abnormal core-negative studies, the core probability separates the 142 with a support device:
  AUROC 0.78 (0.73–0.82); `d_model` false positives 28.9 % with devices vs 5.2 % without.
- Encoder-training optimism (median over folds, fit rows vs held-out): classifier core AUROC 0.997 vs 0.780;
  reconstructed core union AUROC 1.000 vs 0.876; union-area ρ +0.137 vs −0.051; box count +0.238 vs −0.002.
  Position shows no gap (not encoded even in-sample): core_left AUROC 0.67 vs 0.74.

## 5. Symbolic audit (`semtra_metrics.json`)

- Primary geometry book: 14 eligible rules over 5 folds, all single-antecedent (4 strict, 10 variable-precision), all
  with consequent 0 ("reconstructed extent ≈ 0 ⇒ no core opacity"). Coverage **0.911** (0.903–0.922), covered fidelity
  **0.973** (0.967–0.979), covered accuracy 0.947, audit tax +0.013; no conflicts, no soft matches; **positive decisions
  never accepted** (gate parts hold only 18 positive patients; ≥ 30 matched anchors needed).
- Discretisers: three-quantile 31 rules, coverage 0.937; uniform WEDD 0.911; entropy-only 0.853 — WEDD not superior.
- Internal-rich book: coverage 0.44, rules on normal-study cues ("cardiomegaly absent", "aortic elongation absent").
- Measured-B oracle: coverage 0.948, fidelity 0.947, accuracy 0.981.

## 5b. Review follow-up, 2026-09-30 (`gate_replay/semtra_metrics.json`, `review_controls.json`, `visual_cases.json`) — **post hoc**

- **Gate replay** (amended reconstruction gate on each fold's `select` rows, criteria frozen before the run): no geometry
  target passed in any fold (select-row MAE improvements −0.23 to +0.05, none with a lower bound above 0); features eligible
  in at least one fold fell from 32 to 7 (opacity_core, pleural_effusion, cardiomegaly, aux_aortic_elongation,
  aux_scoliosis, support_devices_any, mask_lung_area_fraction). Primary geometry book: **empty in every fold**, all
  held-out images abstain (RULEBOOK_EMPTY). Internal-rich book: 10 rules, coverage 0.440, fidelity 0.977 (unchanged).
- **Rule accounting (original primary book)**: 2,902 accepted = 2,825 faithful negatives + 77 contradicted positives;
  coverage 0.911 (image-weighted CI 0.901–0.921; patient-weighted 0.913, 0.903–0.923), covered fidelity 0.973
  (0.967–0.979), faithful coverage of all images 0.887 (0.876–0.898), faithful coverage of positive decisions 0/238.
- **Geometry baselines**: the training median equals zero on the area targets (93 % zero rows); zero/median lower the
  extent MAE by 47–50 % versus the mean (median family aggregate +0.32, 0.28–0.36); ridge is worse than the median on every
  extent target. Least squares in the ridge's PCA space: aggregate −1.94 (−2.23 to −1.68); raw-space pseudoinverse −12.6.
- **Extent on the 216 boxed positives** (210 patients): ridge MAE 0.068 vs mean 0.080 vs zero 0.085 (union area);
  Spearman 0.49 (0.38–0.59) union area, 0.50 middle band, 0.38 upper, 0.27 lower band.
- **Block-A AUROC by negative tier**: normal-study negatives only 26/30 ≥ 0.75 (median 0.87; core union 0.87, 0.84–0.90);
  negated sentences (≥ 5 negatives, 8 findings) 6/8 ≥ 0.75 (median 0.81; core union 0.83, 0.78–0.88).
- **Grad-CAM controls** (216 images): pointing — transition centroid 40 (18.5 %), image centre 17 (7.9 %), mean position
  16 (7.4 %), Grad-CAM maximum 9 (4.2 %; 3.8 % patient-weighted). Centroid error: centre 0.215, mean 0.203, transition
  0.208, Grad-CAM 0.399. Band TV: uniform 0.46, transition 0.31, Grad-CAM 0.77. Code audit: Grad-CAM of the core logit on
  layer 4 equals the class-activation map (linear head on global average pooling); no implementation fault found.
- **Six case traces** (Figure 4 of the paper; roles A–F, salted hash, one patient per role, no pixels): A supported negative
  (941 eligible) and D abnormal with device (138) accepted faithfully; B unilateral positive (82) accepted as negative,
  faithful to a missed classifier decision; C bilateral (30) and E unboxed positive (8) abstain; F contradicted acceptance
  (77). Under the replay every case abstains.

## 6. Implications for the definitive study (decisions for the PI; nothing was changed in the protocol)

1. Compute reconstruction gates and WEDD cuts on **encoder-held-out** data (e.g. `validation_select`), not on the
   out-of-fold ledger of encoder-training rows — the latter is strongly optimistic (Section 4 above).
2. The positive class cannot pass a 30-anchor gate with ≈ 18 positive gate patients; decide whether to enlarge the gate
   partition, pool positives across validation sub-roles, or accept a one-class rulebook as the expected outcome.
3. The pooled 2048-d GAP vector does not encode position; spatial semantics need a spatially resolved representation
   (e.g. layer-4 grid features) as a registered sensitivity, if the PI wants localisation claims.
4. MAE is unfavourable for zero-inflated geometry; consider registering RMSE (or a hurdle decomposition: presence ×
   conditional extent) as a secondary estimand in a protocol amendment.
5. The exact-token location policy leaves laterality observed for 120 of 224 positives; lobe tokens carry side
   information and could be admitted by an amendment.
6. The core head responds to support devices and projection; the confounder audit should be preregistered for the
   definitive run.
