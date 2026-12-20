# Changes to the OSF registration draft, 21 October 2026

**Status: DRAFT for the integrator's review.** Stream 3 (Claude) made these changes on branch `v4/stream3-analysis` under the PI's instruction of 21 October 2026 (coordination request `20261021-2215_PI_parallel_streams2_3.md`, stream 3 task 1). The draft was last changed in `8eb71c6` (19 October, 00:35). Every PI decision and amendment row recorded since then was checked against `v4/restructure` at `ca4628b`.

No scientific choice is made here. Each edit restates a recorded decision, a SPEC passage or an aggregate record. Where the record is silent or inconsistent, the draft says **[OPEN]** and the gap is listed under "Questions for the integrator". Nothing has been entered on OSF or uploaded, and no MIMIC row, identifier, report, label or image was read for this work.

## Edits to `protocol/osf/OSF_REGISTRATION_DRAFT.md` and their sources

1. **Status paragraph.** It now gives the update date, points to this file, defines **[OPEN]**, and names the sources of the new numbers: SPEC as amended up to 20 October and the aggregate MIMIC records.
   - Source: the PI instruction above.
2. **Foreknowledge: a new "MIMIC catalogs" item; "MIMIC has never been accessed" replaced.** The authors have now observed aggregate counts of the MIMIC catalogs used by the sampling rule. No MIMIC label, report text, image or outcome has been read.
   - Sources: amendment rows of 2026-10-20 (MIMIC requested in this paper; reactivation after the verified all-OK probe; the sample-before-report-text policy).
   - `protocol/mimic_sample_freeze.json` at `e6ddb55`: `label_files_absent_at_run: true`, `age_restriction: mimiciv_anchor_age_gt_18` and the aggregate counts. Its SHA-256 `852014a3…7ab2e47bc` was recomputed from the committed file.
   - `docs/protocols/S18_ACQUISITION_2026-10-21.md` at `ca4628b`: the freeze was committed before the first label payload, and acquisition completed.
3. **Influence control: a new MIMIC bullet.** The sample was fixed label-blind, and MIMIC outcomes open only after `FROZEN.json`, at S18.
   - Sources: SPEC §4.6 reactivation items 3–4 and §12.6; the SPEC §15 S18 row.
4. **Study design: no Colab or Drive study use, and no hardware bridge.**
   - Sources: amendment row 2026-10-18, "S08 on the Modal L40S; hardware bridge struck"; row A7-BG-20261018 (Colab/Drive study use prohibited); the SPEC §0 "Google Colab and Drive" bullet.
5. **Sampling: a new MIMIC-CXR family bullet, replacing the `BLOCKED_DATA_ACCESS` sentence.** It is evaluated at S18 on the workstation with the frozen bundles and crosswalk, and reported as a dated extension, never pooled.
   - Sources: amendment rows of 2026-10-20; SPEC §4.6 (20 October reactivation; items 4–5; inclusion cut-off); SPEC §12.2.
6. **Sampling: the data-use sentence** now names the private Modal workspace and excludes Colab and Drive.
   - Sources: as edit 4, and SPEC §12.5.
7. **Sample size: MIMIC counts.** 2,000 adult patients; 6,973 frontal studies with one image each (AP 4,213, PA 2,760); and the MS-CXR stratum of 1,047 images, 1,020 of them outside the sample.
   - Sources: the freeze record's `counts`, and the acquisition record (JPG phase).
8. **Starting and stopping rules: MIMIC returned.** It stays in only if S18 finishes before S19.
   - Sources: amendment rows of 2026-10-20; SPEC D46.
9. **Variables: the head-set rule.** Exact category mapping, no dropping, no inferred negative and no invented crosswalk; every S06–S09 fit waits; a removal needs a dated amendment.
   - Sources: rows A7-SCI-20261020-1521, A7-EC-20261020-1339 and A7-SCI-20261020-1450; SPEC §3.1, the "Exact source-category mapping" paragraph.
10. **Variables: the MIMIC references.**
    - Source: the SPEC §12.2 rows `external_mimic` and `mimic_mscxr_selected_positive`.
11. **Inference criteria: blocked F3 members, the expected scope, and an [OPEN] item.**
    - Sources: row A7-SCI-20261020-1521 and the SPEC §13.3 paragraph "Blocked MIMIC comparisons in F3", which also requires the bound expected-scope inventories.
    - The S19 contract `requests/20261021-1040_stream3_S19_expected_scope_contract_DRAFT.md` and its review `reviews/20261021-1040_stream3_S19_expected_scope_contract_DRAFT.md`, which accepted the mechanism only.
    - The open decisions are those of the contract (question Q1).
12. **Other: S05b completion** replaces the **[PI]** placeholder.
    - Sources: `protocol/qualification/s05b_convnext_seed23_completion_20261019.json` (fit ended 2026-10-19T05:32:54Z, `completed_and_verified`) and `protocol/qualification/s05b_convnext_seed42_completion_20261020.json`; the session-start record "S05b completed and backed up (20 October, 12:16 UTC)".
13. **Deviations: MIMIC rewritten, and R-D4 made conditional with an [OPEN] item.**
    - Sources: amendment rows of 2026-10-18 (D55 move) and 2026-10-20 (return); SPEC §4.6; SPEC §4.1, R-D4 (question Q2).

## Left unchanged, and why

- **§0, the OSF site facts.** They were checked on 18 October and not rechecked; recheck them before submission (SOP-04 §1.6).
- **The attached-file list.** No decision adds a file. Whether the MIMIC freeze record should be attached is not proposed.
- **Placeholders:** the **[PI]** S05 start-date placeholder, and the proposed bootstrap p-value, which is still pending A7.
- **The hypotheses and estimands:** H1–H7, the key secondary estimands, the deferral rule and the certification criteria. No decision since 19 October changed them.

## Amendment rows drafted on the same branch (`protocol/amendments.md`, for review)

- **A7-REC-20261021-MIMIC.** Records that reactivation conditions 2 and 3 of SPEC §4.6 were met in order, and that acquisition is complete. It changes no rule.
- **A7-EC-20261021-MIMIC.** Editorial consistency:
  - adds status annotations to SPEC's deferred-MIMIC text, at §0, D1, D46, D55, §4.6, the two §12.2 rows, the S18 and S19 rows, and the §17 row;
  - S19 now reads "S17, and S18, or MIMIC recorded as `BLOCKED_DATA_ACCESS` if S18 cannot finish before S19 (D46)";
  - the R-D4 text is left unchanged (Q2).
- **A7-SCI-20261021-SCOPE.** A placeholder that makes no change. It records the open PI decisions on F3–F5 and the target-eligibility source of F1/F2 (Q1).

The existing 20 October rows are preserved verbatim, as the log's practice requires.

## Questions for the integrator

- **Q1. This blocks registration.**
  - The registration must state the families it adjusts. SPEC §13.3 names F3, F4 and F5 without members, a statistic, a null value, a direction or a scope.
  - The F1/F2 target-eligibility source differs between the [PROPOSED] §3.3 clarification and the merged per-cell reading.
  - The PI's decisions D-F3a–f, D-F4a–c, D-F5a–c and D-F12 (contract 1040) are needed before Freeze 1. Under the PI's routing rule this is a blocker for you to raise with the PI, unless you judge part of it routine.
- **Q2. R-D4.** SPEC §4.1 (R-D4: "not met while external cohort B is deferred"), the §4.6 declared deviation and the §17 row still state the deviation without a condition. The draft says it applies if MIMIC ends `BLOCKED_DATA_ACCESS`. Please confirm that reading, or decide the wording.
- **Q3. Sampling inputs.**
  - The freeze record's `inputs` keys are `metadata`, `split`, `image_filenames`, `reports` and `mimiciv_patients`. The draft describes them as image metadata, split, image-file and study-identifier lists, and MIMIC-IV ages.
  - This follows the 20 October row ("index uses the official study-identifier catalog; report archive acquisition follows the committed sample freeze").
  - Please confirm that no report text was an input.
- **Q4. The freeze's `rule` field** cites "SPECIFICATION.md 3.0.0 Section 4.3". The 4.0.0 §4.3 differs from 3.0.0 only in its "Rejected alternatives" sentence, so the binding selection rule is the same. Is any record correction needed?
- **Q5. Tag for the reactivation.** SPEC §4.6 item 6 asks for a reactivation amendment row and a new tag `protocol-v4.0.x`. The reactivation precedes Freeze 1, so it enters `protocol-v4.0.0` itself. Please confirm.
- **Q6. S04 qualification row.** The paid S04 qualification of 20 October (the established detached-job timeout) has no amendment row. It is operational and outside stream 3's scientific scope, so it is noted for your A7 package, not drafted.
- **Q7. A7 package index.** `protocol/review/A7_PACKAGE_20261018.md` (your file) does not yet point to this change file or the three draft rows.

## Correction after the integrator review of `b5e7860`

- **D1** (`reviews/20261021_stream3_b5e7860_runner4_and_document_review.md`). The two SPEC §12.2 annotations and the draft row A7-EC-20261021-MIMIC said MIMIC outputs are `NE` only if S18 cannot finish before S19. They now state both facts:
  - the dated D46 fallback: every output is `NE` with reason `BLOCKED_DATA_ACCESS` if S18 cannot finish;
  - the per-endpoint `NE` of SPEC §3.5, which still applies after S18 whenever a reference, eligibility or estimation requirement is not met.

  No scope or statistical decision changed. The draft row is corrected in place, because it is not merged.
- The review's dispositions of Q1–Q7 are recorded there. This correction acts only on D1.
