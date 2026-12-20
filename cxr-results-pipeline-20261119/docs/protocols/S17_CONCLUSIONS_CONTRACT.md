# Post-S17 RSNA conclusions record: initial increment contract note

Status: AUTHORED_NOT_RUN source for root review. It corrects 56d9434d under the root R1-R5 disposition
(`9b1adf3b…`) of the required Codex desk review (`26f1c3de…`, REQUEST CHANGES) and folds the root 1255 host-test
correction. The child of a59baa91 adds the root 1455 (`f00df0a0…`) corrections C1-C4 of the desk closure review
(`58f15dce…`). The child of 04a6d96c adds the root 1606 (`c4e2a32d…`) corrections F1-F3 of desk review 1543
(`a37213aa…`) and keeps G1 as an explicit unresolved definition boundary. The child of 80de7b56 adds the root 1650
(`38a75ce0…`) relation joins of desk review 1629 (`2e7dc242…`). The child of a6c2195b implements the PI1822 D scope
correction granted by root 1901 (`3012e9e0…`, review `1f4433a3…`), which resolves G1. The child of 6f598841 folds
root 1924 (`0ac27383…`, review `a7d0ff76…`): the active basis advances to the PI1822 D successor.

Authority: integrator contract `cxr.s17-conclusions-source-contract/1` (2 Nov 2026, SHA-256 `8e248296…`), under PI
FINAL 1040 C, after the required complete-basis review (`ba82dee7…`) and the root R1-R5 basis disposition.

Basis:

- **Active (`BASIS`).** The PI1822 D successor: catalogue `228869f2…`, completion table `bbf2a7b5…`, seal `39f024e5…`.
  Its parent is the reconciled catalogue `b3fe5e05…`, completion table `97daa85a…`, seal `42c25703…`. The expansion,
  scope and record `catalogue_ref` must equal it.
- **Retained asset origin (`CASE_POLICY_TABLE_SHA256`).** The unchanged 99-case asset (`55f71a17…`) was built on the
  parent table `97daa85a…`, and its `basis_table_sha256` must equal that pin. The PI1822 D table carries exactly the
  same 99 permitted cases (root 1901/1924), so the asset keeps its honest origin while the active basis advances.
  This is not a second active basis: the full asset hash and the schema, count and case checks stay mandatory, with
  no fallback.

## What this increment is

`src/cxr_audit/stageio/s17_conclusions.py` is a separate post-S17 producer and admitting reader for the pre-MIMIC RSNA
conclusions record `cxr.rsna-conclusions/1`:

- `build_conclusions(binding, approved_scope, results, attachments, *, contract)`
- `write_conclusions(layout, record, *, contract)`
- `admit_conclusions(record_path, *, contract)`

It computes no metric and reads no data. It takes already-computed aggregate results. Each result is either a RESULT or
a typed NE whose `reason_code` is the exact root-selected `case_key` of `s17_conclusions_ne_cases.json` (99 cases, LF
asset `55f71a17…`, unchanged).

It is not `results_record/1` and not the S19 freeze. It changes no `evaluation.json` and is wired into no stage, CLI,
S17 dispatch or MIMIC step.

## Trusted context (closed)

The contract object has exactly these fields: `mode`, `fixture_root`, `scope {path, sha256}`,
`expansion {path, sha256}`, `binding_sha256`, `source_identity {source_contract_sha256, source_vector_sha256}` and
`adoption {path, sha256} | null`.

- Any mode other than `GENERATED_ONLY` refuses with `UNBOUND_ACTUAL_RUNTIME` before any file access.
- The scope, expansion, binding, source-contract and source-vector pins must be five distinct predecessors. The
  adoption pin must be none of them.
- Generated fixtures use explicit, independent generated predecessors. Actual values remain unbound.

## R1: independent complete expansion descriptor `cxr.rsna-scope-expansion/1` (closed)

The descriptor has exactly these fields: `schema`, `source_mode`, `partition`, `catalogue_ref`, `case_policy_sha256`,
`frozen_axes`, `f3`, `conditional_not_applicable` and `metrics`.

- **`frozen_axes`:**
  - `core_head`;
  - `auxiliary_heads` (nonempty, distinct, excluding the core head);
  - `target_sets {name: [targets]}`;
  - `route_tiers`, exactly `certified, provisional, uncertified, default`;
  - `rho_families`, exactly three families and six distinct targets;
  - `rho_subsets {R20, R73}`, inside those families and possibly empty;
  - `reason_codes`, the frozen registry reason codes (SPEC1409), nonempty and distinct; actual codes stay unbound.
- **`f3`:** `definition_sha256`, `approval_sha256` (distinct from each other, and equal to the bound
  `binding.f3_family_record`) and `members[]`. Each member has the closed fields `target` (token or null),
  `metric_id`, `role`, `value_domain`, `null`, `direction` (always `two_sided`), `population`, `estimand` and
  `allowed_case_keys`. An AUROC member uses null 0.5. R19 rows come only from these members: `f3_inferential` at four
  cells × seed 17, and `f3_member_statistic_bundle` at 20 bundles.
- **`metrics[]`:** each metric has the closed fields `catalogue_id`, `component`, `metric_id`, `role`, `value_domain`,
  `interval_required`, `reference_free`, `population`, `exposure`, `expand`, `estimand`, `allowed_case_keys` and
  `link`.
  - `expand` is `{head: none|core|auxiliary, target_set: name|null, tier: none|tiers|tiers_and_overall,
    strata: [tokens]|null}`.
  - `link` is `{catalogue_id, metric_id}`, and only for R72 (to R14) and R48 (to R11, R22 or R23).
- **`estimand`** (closed) has these fields:
  - `denominator_kind`, one of: observed_reference, matched_target, valid_a_n, route_occupancy, localization_energy,
    stratum, complement, class_support, pairs, cohort_class, families_targets, none;
  - `state_kind`, one of: continuous, reconstructed_boolean_state, raw_score, count_ordinal, route, rho_reduction,
    localization, cohort, accounting;
  - `normalized`, `family_reduction`, `paired` and `rate_required` (booleans);
  - `frame` (required exactly for R45-R48);
  - `anchor_sample` (only on R35/R43 rate rows).

### Expansion and scope matching

The reader expands every metric over its profile cells/seeds × heads × targets × tiers × strata, and every F3 member
over its two components. The scope (`cxr.rsna-approved-scope/1`, now with `expansion_sha256`) must be a bijection onto
that exact expansion:

- every expanded coordinate appears exactly once;
- each scope row's role, domain, interval, reference-free flag, population, estimand, exposure and case keys equal its
  metric's;
- R72 and R48 links name the exact seed-17 linked row.

Removing a whole metric, target, head, tier, stratum or complement refuses (`SCOPE`), even when the scope and results
are re-serialized and re-pinned.

### Settled requirements encoded literally in the source

A descriptor that misses any of these refuses with `EXPANSION`:

- Every result-bearing group is present, and each conditional group has metrics or a not-applicable entry, never both.
- R11 has exactly MAE, RMSE, median absolute error and signed bias, on one target set.
- R14 has at least Brier, AUROC, AP, `confusion_count` at the frozen calibrated threshold, calibration intercept and
  slope, `ece_10_equal_mass` and `ece_realized_bins` (SPEC1576-1579; catalogue R14).
- R15 has at least `count_level_mae` and `count_level_spearman` on the count/ordinal state.
- `confusion_count` is always reported for exactly the four cells true/false positive and false/true negative.
- R12 has exactly normalized MAE and RMSE.
- R13 has at least Pearson, Spearman, Lin CCC and the Bland-Altman bias and limits.
- R14 has at least Brier, AUROC and AP, including `opacity_core`.
- R23 has at least Brier, prevalence, AUROC and `confusion_count` at the frozen development thresholds. R24 has at
  least prevalence, AUROC and AP.
- R27 coverage, fidelity, BF and faithful coverage are reported overall and per tier.
- R34 is expanded per auxiliary head, with the same four metrics, plus route counts per tier, the conflict-encounter
  rate, `near_miss_count`, `reason_code_count` per frozen reason code, and the K40 `unprojected_route_count` per tier
  (SPEC1110, 1385-1425). Route counts alone are not K40: see F2 below.
- R45-R47 report exactly these roles and strata (SPEC1577, 1678-1684), on one complete nonempty core-box population:
  - R45 (grid cells): `map_energy` and `map_pointing` at `grid_4x4`; `energy_difference` for exact grid minus
    centre, minus uniform and minus Grad-CAM `grid_4x4`; `pointing_difference` for exact grid minus centre and minus
    Grad-CAM `grid_4x4` (PI1822 D);
  - R46 (all cells): Grad-CAM `map_energy` and `map_pointing` at `grid_4x4` and `full_canvas`;
  - R47 (all cells): `null_energy` for the centre and uniform nulls at both resolutions, and `energy_difference` for
    Grad-CAM minus each null at both resolutions; `null_pointing` for the centre null and `pointing_difference` for
    Grad-CAM minus centre, both at both resolutions (PI1822 D).
- R35 has exactly:
  - reference-free route counts per tier, coverage on full valid-A N, and the E20 conflict-encounter rate on full
    valid-A N (a route-occupancy denominator refuses);
  - `acc_tau_target` (matched Target) per tier and overall;
  - the SAME-CASE `audit_tax_same_case` (paired) with `audit_tax_coverage`, per tier and overall.
- R43, for each component, has exactly a stratum proportion and a complement proportion:
  - over default_route, uncertified_route and unfaithful_decision (mask QC), or over support_devices_any (device);
  - on one population, with intervals;
  - with no ratio.
- R48 displays every existing R11, R23 and (when applicable) R22 metric exactly once; a `linked_r11/r22/r23` token
  names that complete set, never one metric. Each row uses population `spec1678_seed17_complete_nonempty_box` and its
  linked metric's own estimand with frame `original_canvas` (no new localization statistic), and matches the linked
  domain, interval, reference-free flag, exposure, head, tier, strata and one target subset per linked target set.
- R72 is the `opacity_core` subset of R14. It has the same role, domain, interval, population and estimand, and its
  case keys map exactly R14.cN ↔ R72.cN.
- There is exactly one H6 MAE-rho row, and the R17 per-bundle rows are present.
- Role → domain/estimand rules hold (`ROLE_RULES`). Example: a proportion with `rate_required` must display its
  numerator and denominator.

## R2: case permissions and exact predicates

Organisation labels only choose the shared helper. A case is permitted on a metric only in its context:

| Label | Permitted only when |
|---|---|
| EMPTY | the denominator kind is not families_targets/none |
| BOOT | interval-bearing |
| ONE_CLASS | AUROC/AP |
| K38 | `reconstructed_boolean_state` (never raw score) |
| TRAIN_SD | `normalized` |
| RHO_LT2 | `family_reduction` and a non-AUROC domain, whatever the flag says |
| ROUTE | rate with a route/valid-A/observed/matched denominator |
| BF | `balanced_fidelity` |
| PAIRED | `paired` |
| K49 | `k49_oof_auroc` |
| DEVICE | `support_devices_any` |

Every NE fact set carries `context`, and it must equal the row context. The row context is `catalogue_id`, cell, seed,
head, target, population and bound `bundle_sha256`. Context witnesses (`reference_inventory`, `frozen_calibrator`,
`map_energy`, `rho_inventory`) must name the same context.

The predicates are:

- **EMPTY.** The explicit denominator `{kind, value}` must be the row's kind and must agree with the displayed support.
  Observed kinds use the observed rows and `valid_a_n` uses the eligible rows; a denominator is never inferred.
  - Zero map energy is NE only with nonempty localization support and an authenticated `sum(M+) = 0`.
  - An unsupported reference is NE only for reference denominators on non-reference-free rows, with an inventory
    witness in the same context.
- **ROUTE.** Numerator ≤ denominator ≤ valid-A N. Coverage uses the full valid-A N. An empty route with N > 0 is a
  RESULT of 0, not NE.
- **RHO_LT2.** The eligible inventory equals the frozen membership (R17/R18/R19) or the prescribed subset (R20/R73).
  A frozen empty subset satisfies "fewer than 2" when its witness exists.
- **Class, BF, paired and K49 counts** must sum to the displayed support.

A missing witness, input or authority refuses and is never NE.

## R3: shared R14/R72 measurement

An R72 display and its seed-17 R14 source are compared as follows:

- They must have equal provenance and an equal tag.
- RESULTs must be equal.
- NEs must use corresponding case keys, with equal scientific facts (excluding the row-bound context and witness ids)
  and equal descriptive points.

Each row keeps its own approved case key and row-bound witness. `failed_feature_manifest` entries are
`{row_id, case_key, linked_to}`. `AdmittedConclusions.ne_measurements` counts the linked pair once.

## C2: R48 population-qualified views

Each R48 row is the root-bound seed-17 SPEC1678 view of its linked metric. The binding holds one
`localization_view` context witness per row, at id `view_witness_id(row_id)`, with the closed fields `context`,
`source_row_id`, `frame`, `provenance` and `outcome`. The record check requires:

- the witness context is the R48 row context (catalogue, cell, seed 17, head, target, SPEC1678 population, bundle);
- `source_row_id` is the row's linked seed-17 measurement and `frame` is `original_canvas`;
- the row's provenance and whole outcome (support, payload, NE facts) equal the bound view;
- the row never points at the full-cohort linked measurement (same artifact and SHA-256), whatever its population
  string says;
- a RESULT's support never exceeds the linked full-cohort support.

The R48 view is its own row, so it is never counted with the linked R11/R22/R23 measurement.

## F1: confusion matrices

The four `confusion_count` cells of one matrix share its scientific identity, `matrix_key`: catalogue, component,
metric, head, target, tier, cell, seed and population. The record check requires:

- one tag: four counted cells, or one permitted NE case on all four, never mixed;
- one matrix provenance and one set of scientific conditions (unit, weighting) on both branches;
- on the NE branch, one case key with equal scientific facts and no point. No numeric sum or threshold is demanded,
  and each cell keeps its own case predicate and evidence;
- on the counted branch, one observed support, and TP+FP+FN+TN equal to the observed ROWS (not patients);
- on the counted branch, a bound `frozen_threshold` context witness at `threshold_witness_id(matrix_key)`. Its
  closed fields are `threshold_role` (R14/R72 `frozen_calibrated`, R23/R48 `frozen_development`), `frozen` (the
  selected binding frozen identity), `threshold_definition_sha256` and `matrix_provenance` (the four cells'
  provenance). A missing or wrong relationship refuses; it is never NE.

Counts stay nonnegative integers, and zero cells are legitimate. AUROC/AP one-class NE never erases defined counts.
The ECE and realized-bin slots prove presence only: actual bin membership, counts and calibration stay upstream bound
inputs.

## F2: K40 decision frames

SPEC1110 requires the unprojected route accounting AND the decision frames. Per auxiliary head, the binding holds
one `decision_frame_sensitivity` context witness at `k40_witness_id(head)`. Its closed fields are `context` (R34,
head, population), `sensitivity` (`K40_unprojected_symbolic_decision_frames`), and `projected` and `unprojected`. Each
role is `{role, frames_sha256, procedure_sha256}`, and the procedure reference is an upstream input. The record check
requires:

- both role references, with their exact role names;
- every projected `route_count` row of the head drawn from the projected frames, and every `unprojected_route_count`
  row drawn from the unprojected frames.

Frame content may be equal: projection can change no decision. Equal route totals with correctly bound different
frames are also valid. What refuses is wrong frame provenance despite equal totals, a swapped or missing role
reference, or a missing witness. None of these is NE. The sensitivity is named and descriptive, outside BH, with no
per-image frame payload; the producer is not authored here.

## F3: R48 reuse of an identical qualified measurement

The view witness also carries `source_qualification`, which is null or `{provenance, population, frame, target,
support}`.

- When an R48 row's artifact and SHA-256 equal its linked source's, the qualification must:
  - name the source provenance, the SPEC1678 population, `original_canvas` and the row target;
  - match the row and source support.
- The row must also be the identical result, or the same-family NE with equal scientific facts, and must carry the
  source's scientific conditions (weighting); no independent equivalence is bound. It is then counted once
  (`linked_to`).
- Missing or wrong proof refuses. A distinct view carries no qualification.

## PI1822 D: centre-only null pointing (G1 resolved)

Authority: PI FINAL `20261102-1822` (`3f1ae28c…`, exactly "D: centre only (Recommended)"), the sealed DATA successor
`20261102_stream3_S17_G1_PI1822_D_CATALOGUE_NE_CONTRACT_RECONCILIATION` (seal `39f024e5…`, catalogue `228869f2…`,
table `bbf2a7b5…`) and root grant 1901 (`3012e9e0…`, review `1f4433a3…`). `UNRESOLVED_DEFINITIONS` is now empty.

- **Kept.** Centre-null pointing at `grid_4x4` and `full_canvas`, and the paired pointing-to-centre differences (R45
  exact grid at 4x4; R47 Grad-CAM at 4x4 and full canvas). Every centre and uniform null energy and paired energy
  difference, actual-map energy and pointing, and the exact-grid-minus-Grad-CAM comparisons are unchanged.
- **Tie reading** (`POINTING_TIE_RULE`, descriptive only). The first maximum in row-major order, zero-based: grid
  centre (1,1), canvas centre (255,255); the canvas centre null is the Gaussian SD 64. The reader computes no hit.
- **Excluded** (`PI1822_EXCLUDED_POINTING`), keyed by catalogue + role + stratum, never by a bare stratum name:
  - R45 `pointing_difference` `exact_grid_minus_uniform`;
  - R47 `null_pointing` `uniform_grid_4x4` and `uniform_full_canvas`;
  - R47 `pointing_difference` `gradcam_grid_4x4_minus_uniform` and `gradcam_full_canvas_minus_uniform`.

  These are an explicit scope decision: not NE, not held, not a missing input and not silently omitted. The same
  `*_minus_uniform` strata stay required for `energy_difference`.
- **Rows.** The generated R45-R47 rows go from 96 to 78. That is 18 removed: five excluded slots per grid cell
  (one R45 and four R47) and four per GAP cell (R47 only).
- **Refusals.** An expansion naming an excluded slot refuses with `EXPANSION` and the PI1822 D reason. An excluded
  scope row under a correct expansion refuses with `SCOPE`. A missing centre pointing stratum, or any missing uniform
  null energy or energy difference, refuses with `EXPANSION` as incomplete.
- **Unchanged.** Estimands, case permissions, the 99-case asset, the R48 joins and actual-refusal-first.

## R4: arithmetic and inference joins

- A proportion's value must equal its rate's numerator/denominator. The denominator must match the support of its
  denominator kind.
- A Wilson supplement is `{method, lower, upper, anchor_sample, numerator, denominator}`. It must belong to the row's
  anchor sample and counts, at zero or all events, with the closed-form 95% Wilson bounds. It is only supplemental to
  the patient interval.
- Inferential tests are `{p, q, decision, inference}`, where inference is `{statistic, null, direction,
  valid_replicates, n_le_null, n_ge_null}`.
  - The statistic, null and direction must be the prescribed ones: H6 MAE-rho with null 0, or the F3 member's.
  - `valid_replicates` must equal the interval's.
  - p must be the K12 value `min(1, 2·min(n_le, n_ge)/B_valid)`.
  - H6: the decision is reject iff the lower bound exceeds the null, and a reject needs p ≤ 0.05 + 2/B_valid.
  - H6 stays outside BH. Only F3-RSNA seed-17 members form the BH family. An NE member enters m internally as p = 1 and
    is never rejected or exposed as a p/q.

## R5: detached adoption

`cxr.rsna-conclusions-adoption/1` binds the record bytes, scope, expansion, scientific binding, case policy,
`source_contract_sha256` and `source_vector_sha256`. A change to the contract or source vector invalidates an old
adoption, even when the record, scope and case bytes are equal. Record, scope or expansion self-adoption refuses, and
no hash of a runtime context that contains the adoption is ever bound.

## Known limits (honest)

- **Not run.** No import, compile, test, Ruff or runtime check ran. Root names the qualifying run.
- **Draft vocabulary.** Role names, denominator/state kinds and the R13/R14/R15/R23/R24/R27/R34 minimum role sets are
  drawn from the catalogue text. Root may rename them.
- **Authored C1 choices for root.** The R45/R47 allocation of the exact-grid and Grad-CAM contrasts and the K40
  sensitivity as per-tier route counts are drafted readings of SPEC1110/1577/1684, not new analyses. The null
  pointing scope is the PI1822 D decision above, not an authored choice.
- **Paired draws.** "Same draws for paired differences" cannot be checked from aggregate facts.
- **Upstream truth.** The predicates and joins check bound aggregate facts and witnesses, not the upstream computation.
  That belongs to U1-U8.
- **Not in this increment:** actual binding, scope, expansion, results and adoption values, MIMIC and U1-U8.
