# D4 SECOND FINAL dated protocol amendment

Entered UTC: 2026-12-19T14:51:22.576855+00:00

Authority: PI FINAL1643 65c5bba943974542da5400585e99f7a83cfab0ef953d684af4eccd45b6b35165; applied-byte precheck 3b43185c1a557d9354cfa96691316a742589556bb721832ffd78030e53cd6b0d.
Exact reviewed PINSET: d176c914d174a31358a2600f4d9e8ba6063ef43a5fdfd5b14a850520244a33fd.

This is the one separately approved second attempt. Original submit-once claims and the failed first run remain intact. No retry or third attempt is authorized.
The first attempt used 492 allocated GPU-seconds. This attempt is bounded by 6720 allocated GPU-seconds, total ceiling 7212, expressly accepted by the PI. Hard wall 28 minutes; no requeue; latest finish 2026-12-20T10:00:00+00:00.

Per-image training replay arrays A.npy, rows.npy and probs.npy are read inside the task for the bitwise gate and never exported. No test, diagnosis or image payload is added. Four pinned source modules close the initializer imports; safe STOP tags do not carry values or paths. Numerical gates, tolerances, seeds, estimators and slot names remain unchanged.

The reviewed scope below is adopted verbatim; historical draft wording is not an independent authority.

Scope: reproduce original-grid semantic reconstruction and fit the same frozen
transition to a retained width-matched classifier's pre-pooling position map.
Both backbones, the existing five primary-seed outer folds, official training
cohort only. Classifier/calibration fits: zero. The map is post conv/BN/ReLU,
32×16×16, exact 4×4 block average and channel/row/column flattening to 512.
Classifier predictions still use its retained 32-dimensional global average.

Before any transition fit, all ten retained A32/probability/model-state identities
must replay bitwise in the bound task. Reproduce both admitted original-grid
full rho_mae semantic reports exactly before any control fitting. Any mismatch
stops the complete scope and publication; no tolerance change, exclusion,
substitute model, retry, requeue or new classifier fit is authorized.

Transition settings, per-fold fit/select/gate/heldout roles, inner group folds,
PCA/standardization, per-target lambda choice/refit, observed-fit mean baseline,
pooled group-weighted MAE skill, family/target eligibility, missingness and NE
rules remain as admitted. Primary sign is original grid minus input-matched
control on targets/families estimable in both, with the same bootstrap draws.
Bootstrap inference conditions on the retained classifiers and fitted transitions.
No AUROC, rule, case, held-out endpoint, external study or within-control contrast.

Six proposed numeric slots have the prefix r2-input-matched-{cnxt|rn50}-oof-:
rho-grid-common, rho-control-common and rho-grid-minus-control. Store estimates,
their paired/common-set percentile intervals and NE states, with standalone arm
summaries separately named. C038's actual predeclared branches remain root-owned;
this draft selects none and produces no public branch status. Equal input size
and coordinate layout do not imply identical trained representations.

One task, one bound GPU, eight frozen CPU threads, original eval batch 32;
00:28:00 hard wall and no automatic requeue/retry. The observed route charges
four allocated GPUs and one node: 1680 seconds bounds allocated GPU seconds at
6720 (28/15 allocated GPU-hours; root must also bind earlier D4 usage). Actual allocation/accounting and expected finish
must pass root review; this draft is not a timing measurement or launch envelope.

The root closes all actual paths, member/source/runtime pins, semantic-only
reference projections and admission witness. Claude main pre-checks that exact
final PINSET and operator package. The PI's separate GO and reviewed final
amendment, with timestamps/hash bindings, must precede one submission. This draft
cannot stand in for AMENDMENT_FINAL.md or any approval. Existing freezes, seals,
retention, privacy, ONE/alone, USD0/spend/upload/HG/sign/tag/OSF/push holds remain.
