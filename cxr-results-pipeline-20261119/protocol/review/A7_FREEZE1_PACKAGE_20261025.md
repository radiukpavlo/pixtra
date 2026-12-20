# Freeze 1 package: A7, HG-7 and HG-8 (current package)

**Status: DRAFT for the integrator's review. Nothing in it is approved.** Stream 3 drafted it on 25 October 2026 under PI decision M-22 (`requests/20261025-1857_PI_Modal_acceleration_interview_FINAL.md`, SHA-256 `f2409804f97220f9e30603454284ddb8411ba8852a2ad241df46a6ad7b687992`). HG-7, HG-8 and HG-9 are open. No tag, signature, OSF registration, upload or unsealing has happened. The integrator reviews and commits the final bytes; this tracked file is then the exact immutable text under review and is not filled in afterwards. The exact-text record (Section 8) and the PI approval record (Section 9) are separate, detached coordination/approval receipts that name the final reviewed commit and tree and the unchanged files' hashes, this package file's included.

This package supersedes `protocol/review/A7_PACKAGE_20261018.md` (status "NOT READY") as the current package. That file, the integrator's one-sitting decision package of 22 October (coordination `requests/20261022_FREEZE1_A7_PI_DECISION_PACKAGE.md`), the PI's interview answers (`requests/20261022_PI_A7_interview_answers.md`, SHA-256 `087518616b3466a02b11fa91b8145443f35b2cde5c9bef67d46b2c4b69622dca`) and `protocol/review/A7_RECONCILIATION_20261022.md` stay as the decision record; nothing here rewrites them.

## 1. What the PI decides, and when

| Gate | What the PI approves | When | Where |
|---|---|---|---|
| HG-7 | The final dated CPE-CXR-1 data-governance text (SOP-02 and `configs/v4/cloud.yaml` `cpe_cxr_1`) on an exact reviewed commit. It authorizes no upload. | Separately, as soon as its text is final (M-17) | `protocol/review/HG7_CPE_CXR_1_APPROVAL_TEXT.md` |
| HG-8 | The exact text of SPECIFICATION.md 4.0.0 and ADR-0004 and every A7 row of `protocol/amendments.md` listed in Section 3, on the final reviewed commit | Wednesday 28 October, a 2–3 hour block (M-20); the integrator delivers the final package by the evening of 27 October | this file |
| HG-9 | The first upload's dry run: a one-page summary and the SHA-256 of the full manifest (M-28) | After S01/S02 acceptance and HG-7 | not in this package |
| Tag and OSF | The PI signs `protocol-v4.0.0` and submits the OSF registration on the same day that S00–S04 pass and A7 is approved (M-29). The integrator supplies the numbered commands and the final OSF text | After HG-8 and the Section 7 prerequisites | `protocol/review/FREEZE1_TAG_AND_OSF_HANDOFF.md` |

S06 starts after Freeze 1 (M-19); no protocol change follows from that answer.

## 2. How to read the rows

- Every v4 row carries the tag `protocol-v4.0.0 (pending at Freeze 1)`. No row is approved until HG-8 on the exact final commit.
- "PI-decided" below means the PI's decision exists in a FINAL file. It does not mean the row's wording, its implementation or any acceptance is approved.
- Rows marked "(draft, stream 3, for Codex reconciliation)" are transcriptions awaiting the integrator's reconciliation; the integrator removes that marker in the final bytes.
- Historical rows and earlier answer-file hashes are kept as written.

## 3. A7 rows for HG-8, by decision source

| Decision source | Rows | Content |
|---|---|---|
| v4 base (13–17 Oct) | dated rows of 2026-10-13 to 2026-10-17 (no A7 IDs) | SPEC 3.0.0 → 4.0.0, ADR-0004 decisions through 36, S05 recipe lock and its approval (HG-8a, done 17 Oct) |
| A7 of 18 Oct | A7-EC-20261018 (two parallel variants retained as drafts), A7-BG-20261018, A7-CFG-20261018, and the six D55 rows of 2026-10-18 | editorial consistency; Modal-only governance and budget; E16/R4 and config readings; the six scientific amendments (decided through K02) |
| 19–21 Oct | A7-EC-20261019-0006, A7-SCI-20261020-1521, A7-EC-20261020-1339, A7-SCI-20261020-1450, the MIMIC reactivation rows of 20 Oct, A7-REC-20261021-MIMIC, A7-EC-20261021-MIMIC, A7-SCI-20261021-SCOPE | category-mapping completeness and whole-file withholding; MIMIC sample freeze and reactivation; family-scope placeholder (completed by K22–K25 and RECON) |
| 22 Oct taxonomy contract | the 2026-10-22 public-source taxonomy row (Table A.1 excerpt SHA-256 `f78c1191…5e`) | pinned public Table A.1 excerpt and relation diagnostics |
| 22 Oct interview, Topics 1–14 (PI-decided; direct confirmation in `A7_RECONCILIATION_20261022.md`) | A7-BG-20261022-K01 (HG-7 content, Topic 3); K02 (six amendments, Topics 4–5); K03–K06 and K18 (readings, Topics 7–8); K07–K11 (QC and engineering readings, Topic 7); K12–K13 (bootstrap p, NE in m, Topic 6); K14–K17 and K45 (deferral, W2b, supplementary marker, availability, Topics 5, 6, 8); K19–K21 (S04 timeout, per-fit bound, USD 200 cap, Topic 2); K22–K25 (F3–F5 and eligibility, Topics 9–11); K29 (S1 authority, Topic 14); K30 (F-1 validation delta, Topic 12); K31 (D-2 signer, Topic 3); K33 (Appendix B 29e); K38 and K40 (decoders DQ2/DQ4, Topic 12); K46–K50 (crosswalk, S18 and MS-CXR, Topics 12–13) | as listed in each row |
| 23 Oct reconciliation | A7-REC-20261023-RECON | R01–R10 wording reconciliation (Section 5) |
| PI FINAL 20261023-1243 | A7-SCI-20261023-R04W2B, A7-CFG-20261023-K43, A7-SCI-20261023-K46, A7-CFG-20261023-K49 | seven inferential F5 variants; automatic W2b deferral; nonlinear-comparator settings; MIMIC crosswalk; S18 registry rows |
| PI FINAL 20261023-1343 | A7-BG-20261023-REHEARSAL-RESTARTS (Q16), A7-SCI-20261023-F2SEEDS (Q17/Q18) | bounded restarts in the synthetic rehearsal; F2 on test with seed-17 units |
| Topic 2 confirmation (Stream 2) | A7-CFG-20261023-S04 | timeout 6,844 s; per-fit bound USD 17.25; L40S microbatches 16/16/8 |
| Source ruling of 24 Oct | A7-DOC-20261024-K49-INTERVAL-NE | interval NE semantics for K49 |
| PI FINALs 20261024-1431 and -1520 (D-A9) | A7-REC-20261024-D-A9 | conservative negative-row policy; registered negative policies unchanged |
| PI FINAL 20261025-1857 | A7-DOC-20261025-M11-HEADER-AUTHORITY (M-11, M-12; root-owned row, applied in main `cb4f030`, see below); A7-DOC-20261025-M15-TABLE-A1-AUTHORITY (M-15); A7-DOC-20261025-M13-M16-S01-S02-RECORDS (M-16, M-27 and the M-13 S01 routing; the M-13 census scope is the root-owned A7-REC-20261025-M13-WHOLE-TABLE-CENSUS, applied in main `cb4f030`, see below; K29 reconciliation); A7-REC-20261025-M21-EMBARGO (M-21). The M-6 synthetic rehearsal ceiling is not a protocol row: see "Isolated rehearsal contract record" below | header authority and container read; Table A.1 category authority; census route, QC record, standing local-read authorization; embargo date left open |
| PI FINAL 20261026-0823 (M18-Q01, option A) | A7-REC-20261026-M18-Q01-NORMAL-SYNTAX (root-owned row, applied in main `7c4fc375`; see below) | exactly three predeclared full-field Normal-token text patterns in `label_group`, reported only as whole-table count-conserving aggregates within 108 cells; no decoder, negative admission, identifiers or per-split output; D-A9 unchanged |
| PI FINAL 20261026-1435 (M18-Q02, Q03 and Q04 all A; ACT01 UNAVAILABLE), integrator disposition 1437 | A7-REC-20261026-M18-Q02-TRACE-SELECTION (draft, stream 3, for review; row SHA-256 with its LF `92e186e36d0f53d6797824eacf1e27684ff15f5b529d7d43baff65322df72659`) for SPEC §14.5 (Q02); Q03 and Q04 change only the OSF draft text, with no row; ACT01 records no key and no row | the published-trace selection wording for the existing limit of six ID-free traces in total; the OSF foreknowledge field with its complete disclosure; the OSF study-type wording (form-label check pending); the public-key prerequisite stays OPEN |
| PI FINAL 20261025-1857 M-17, with integrator ruling V-4 (26 Oct) | A7-REC-20261026-M17-HG9-TIMING (applied once on main `19a094e8f1ba0309d9ecde7087e7d49da9becd0e`; row SHA-256 with its LF `c51822d35dd84c1012729d701c8ec7a02a032fd3125a4102ac98ffbeb9977e22`, 1900 bytes; it supersedes the stream 3 draft `af4fac0b2df3248c6ea0ec5a0206e54507984169478b55cbc7b5ad5addef34c3`, the same row minus two draft/pending qualifiers, scope unchanged) | HG-9 initial-upload timing for the limited initial package only: its HG-7 approval and genuine signed `initial_upload` approval may precede HG-8, the tag and OSF; every `validation_read`/`validation_upload` endpoint keeps the signed tag and OSF chain; no duplicate PI signature; the verifier chronology changed only through Stream 2's separately reviewed narrow F-1 correction, merged with the row in `19a094e8`. It approves no upload, output, spending or validation content |

**A7-DOC-20261025-M11-HEADER-AUTHORITY and A7-REC-20261025-M13-WHOLE-TABLE-CENSUS are root-owned rows, APPLIED once each in main `cb4f030b318a5cb0ee993e4321b223eb275849ea` (tree `d655cf510de3a5c1d494b8183b59c27ae385615e`)** with S01's exact reviewed source (`requests/20261025-2355_Codex_integrator_to_Stream3_S01_CB4F030_ACTUAL_INTEGRATION_COVERAGE_AND_NEXT_ACTION.md`, SHA-256 `68bf39d921c9d8ad7a10d2a1edfa0b9dcaefc0b4ec31ca8c91e08ae8727f3fb0`; receipt `evidence/20261025_integrator_S01_5224be8_final/ACTUAL_S01_INTEGRATION_RECEIPT.json`, SHA-256 `a7b8c3520e3cc6617521d82222f4b28cfbcb8b6c69b764b5ba8f81efa5ec97ad`). Their applied row bytes are SHA-256 `da08cc12722370852ac22e36b579bb0a3ae556b94eaaada26d689de9bd9f2c99` (M-11: self-authoritative hashed master header; M-12 pinned Linux read-only, hash-before-and-after route) and `7c89ea4f82902706f925567cf1aa6e5523468728959b56c71ee072aa8baf15ff` (M-13: whole-table aggregate structural census across all splits, with its limits, D-A9 and the seals kept). This branch carries them only through its merge of `cb4f030`; it holds no second copy of either row and adds no parallel authorization: A7-DOC-20261025-M13-M16-S01-S02-RECORDS defers the census scope to the M-13 ID and keeps only the S01 routing, the M-16 QC record, M-27 and K29.

**The M18 integration baseline and the applied M-18 row.** The M18 integration baseline of main `v4/restructure` is `7c4fc375f5ff5a47f982a6a9d2e90cfb06d95afa` (tree `04a6b5375c30927ccb40c103e062f3434fe58b5d`; ordered parents `16fb93a68f9404516aec9703334545f06002e34f`, `bb561f0d4bbfe96d4448f7e39ab662e4a4240aad`), with `protocol/amendments.md` SHA-256 `ad473b50f221d892cf71c1216561e3137af26632bc71f737439f3f5a95cbfbb4` (`requests/20261026-1223_Codex_integrator_to_S1_Stream2_Stream3_7C4FC375_M18_MERGE_AND_NEXT_ACTIONS.md`, SHA-256 `ee60e1ecabcbe90ec1e406158fda1c2cb8fa3095bef6a435927774e323bc59c3`; receipt `evidence/20261026_integrator_S01_bb561f0_final/ACTUAL_BB561F0_M18_INTEGRATION_RECEIPT.json`, SHA-256 `7db6a2fb02cb16bb37a0609d01ba5611fbe8b00427ba4eedb71854cb7af09a8c`). It applies the root-owned row A7-REC-20261026-M18-Q01-NORMAL-SYNTAX (row SHA-256 `37ea5cdc0017ae0063dd099fd2b48a8fd69e68ea91faaabbf3148f673a3723a3`; PI FINAL `requests/20261026-0823_PI_M18_Q01_Normal_token_diagnostic_probes_A_FINAL.md`, SHA-256 `e4cdf3db039fd7ca553875a2d4662f5df2f8b19e1a5d4eddf9aa44a7efd59e2a`). This branch carries that row once and unchanged, only through its merge of `7c4fc375`; the M-11 and M-13 rows are unchanged in that main. The row records permission for the diagnostic's syntax scope only; it reports no result and grants no scientific S01 acceptance, gate or caller approval. This package's main base is `19a094e8` only (the M-17 line of the table above), not a later main: at the actual current-main composition, root must preserve the LG PLAN row committed on main `fad7d18e9119f3625aaed08a4b23112ac1b3823a` (row SHA-256 `8189e419a8c80e695584d277f60d70d5ea4d2666b108d7d4e9d4513712c897d7`, integrator review `reviews/20261027-0241_Codex_integrator_Stream3_8197AB0_FREEZE1_EXACT_SOURCE_RECORD_REVIEW.md`, N-2) and every other main change, and must not import this package's `19a094e8`-based `protocol/amendments.md` wholesale. This package does not carry that row.

Lineage, kept: the M-11 row was proposed in `evidence/20261025_integrator_S01_M11_5224be8_preparation/M11_ROW_EXACT_PROPOSED.md` (request `requests/20261025-2039_Codex_integrator_to_Stream3_M11_ROW_FAST_TRACK_OWNERSHIP_AND_A7_DEDUP.md`, SHA-256 `83a6b49c23154345d3466c3bfc11b5f6ed9bafdf63590f40a3999843ab382fd9`), and this branch dropped its own draft copy in `c25717e`. The M-13 row was proposed in `evidence/20261025_integrator_S01_source_record_APPROVE_M13_draft/M13_ROW_EXACT_PROPOSED.md` (request `requests/20261025-2048_Codex_integrator_to_Stream3_M13_CENSUS_RECORD_FAST_TRACK_DEDUP.md`, SHA-256 `1e1b742cbd35c263d5b56cd7ace02559acd7d8232fdf4d57d61f8a1890ee7e27`), and this branch narrowed its overlapping item in `55133c9`. The applied bytes equal the proposed hashes above.

**Isolated rehearsal contract record (Q16/M-6; not a `protocol/amendments.md` row).** Integrator ruling V-1..V-5 (`reviews/20261026_S1_NORMAL1_and_FREEZE1_V1_V5_Codex_integrator_RULINGS.md`, SHA-256 `4f7f44b0…3090f`), "M6 placement", moves the unmerged synthetic USD 5 row out of the core amendment proposal into this section, preserving its provenance and the M-6 total-allocation meaning; it implements 1908's separation and invents no new protocol-value change. The root drafted it as "a rehearsal-contract/A7 record candidate, separate from source authority and the real study cap" in `evidence/20261025_PI_Modal_acceleration_adoption/AMENDMENT_ROWS_M11_M15_DRAFT.md` (SHA-256 `9a0af40f4fd40e86bb964216c7364b75025b63d5cc784c265028009e495842bc`, lines 14 and 16); Stream 3 added the application-stable section wording. It was carried in `protocol/amendments.md` from `232cf92` to `db2c3c3` and is removed from that file in this package; those commits stay as history. Its exact bytes as committed at `db2c3c3` (SHA-256 with its LF `dd2f12969d702a2ab8ae3294c78693bec8b788b136155e41ba34e0a9b6f2a8c9`):

```text
| 2026-10-25 | protocol-v4.0.0 (pending at Freeze 1) | A7-BG-20261025-M6-REHEARSAL-CEILING; supplements A7-BG-20261023-REHEARSAL-RESTARTS; synthetic two-fit rehearsal contract | The Q16 bounded-restart synthetic rehearsal credit ceiling becomes USD 5.00 including setup/restart overhead. Credits only, cash spend limit USD 0, no study data, finite app timeouts and restart logging, exact implementation acceptance, other-vendor APPROVE and a fresh PI HG-16 credit read remain required. Provider-terms blocking is lifted for this synthetic rehearsal only. No real-wave budget/gate approval follows. | PI FINAL 20261025-1857, M-4 to M-6 and M-23, SHA-256 f2409804f97220f9e30603454284ddb8411ba8852a2ad241df46a6ad7b687992; other Q16 conditions unchanged | No new partition unblinded by this record; existing sealing and prior access record carried; verify factual access state at application | no |
```

It records a USD 5.00 credit ceiling, including setup and restart overhead, for the Q16 synthetic two-fit rehearsal only. It is not HG-8's real-study cap, a budget or gate approval, or a launch; every condition in the record and every other Q16 condition stands.

**Conditional, not in the set:** A7-DOC-20261025-M14-RELEASE-SPLIT (M-14). It is drafted in the root's evidence file `evidence/20261025_PI_Modal_acceleration_adoption/AMENDMENT_ROWS_M11_M15_DRAFT.md` (SHA-256 `9a0af40f4fd40e86bb964216c7364b75025b63d5cc784c265028009e495842bc`). It is applied only if a row is needed once S1 has observed the official split column in the hashed release, and never if that column is missing or ambiguous. In that case the actual point goes to the PI's daily batch (M-18), and no membership is invented.

**PI decisions with no row.** These are process, operational or scheduling decisions recorded in their FINAL files. They change no frozen value, and the integrator can add a row if it disagrees:

- D-A1 to D-A8 (24 Oct). D-A1, the PI as source owner, underlies the D-A9 and M-11 rows.
- M-1 to M-3, M-7 to M-10, M-18 to M-20 and M-22. M-12 is in the M-11 row; M-17's upload timing is in the M17-HG9 row; M-4 to M-6 and M-23 are in the isolated rehearsal record below.
- M-24 to M-26: W1+W4 together, and the conditional W1 go-ahead with the existing guard.
- M-28 (HG-9 form), M-29 (same-day tag and OSF) and M-30 to M-34.

## 4. Superseded or unapplied records kept as history

- **The 24 October 22:16 FINAL** (Q-RUNTIME, Windows-native header read; Q-PROFILE, H1 = PROFILE_UNAVAILABLE) is superseded by M-12 and M-11. Its prepared exception amendment is abandoned and was never applied; its evidence stays unchanged.
- **The 22 October embargo answer** ("2 years after submission") is kept. M-21 leaves the end date open until submission; the two-year statement is history, and the concrete value is confirmed with the actual submission package (Section 6, item 1).
- **The 23 October USD 1.00 rehearsal ceiling** (Q16) becomes USD 5.00 (M-6), recorded in the isolated rehearsal contract record (Section 3), not as a protocol row. Every other Q16 condition stands.
- **K29 (22 October)** is reconciled by the D-A9, M-11, M-13/M-16 and conditional M-14 rows. Its population item is unchanged.
- **The S1 v7 guard/owner/recorder chain** is superseded and archived under M-31. No row was ever drafted for it.

## 5. Reconciliation status

| Item | Disposition |
|---|---|
| R01 | This package is the single current package; the reconciliation and direct confirmation stay attached as the decision record. |
| R02–R04, R06–R08 | Transcribed in Stream 3 commits 547cee4, fb554fc, db8c76c, 7196794 and f2cc568 (integrator reviews of 23 October), now carried in this branch on top of main a28168d. |
| R05, R10 | Technical (F3 fallback enumeration, machine family definition, consumers); not a PI vote. Open for implementation before real S19. |
| R09 and the 7196794 "current-summary successor" items (a)–(e) | Addressed in this package: OSF header and attachments note, SPEC §15.3 (S08 on Modal L40S), D55 and Appendix B 29f cross-reference to the W2b exception, and the RECON row's embargo sentence (see the package diff). |

## 6. Open PI items (M-18)

State as of 26 October 2026 (integrator ruling `reviews/20261026_S1_NORMAL1_and_FREEZE1_V1_V5_Codex_integrator_RULINGS.md`, SHA-256 `4f7f44b002b2c5cfc80065e940919eb760628dce889272f014bfdc5b5cd3090f`, section "PI items and gates"; PI FINAL `requests/20261026-1435_PI_M18_A7_Q02_Q04_ACT01_FINAL.md` (SHA-256 `a6339d8862ef34252439dd7209a40899ceeace36a8a5b5218dbfc0f224f98051`); integrator disposition `requests/20261026-1437_Codex_integrator_to_Stream3_M18_A7_PI_FINAL_ADOPTED_ACTIONS.md` (SHA-256 `b57347bf7d30dc38bcc43cc6954a7057fcf38040e34e6fb0212913d2254dc20f`)). These are drafting and record decisions only: no HG-7, HG-8 or HG-9, signing, tag, OSF submission or upload follows from them.

1. **Embargo: deferred under M-21; no question now.** M-21 leaves the embargo end date open until submission ("Decide at submission": "Leave it open until I submit."). The 22 October two-year statement is kept as history only; no new date or duration is chosen, and the PI is not asked now to undo the deferral. The concrete value is obtained and confirmed with the actual submission package.
2. **Answered in PI FINAL 20261026-1435** (packet `requests/20261026-1338_Codex_integrator_M18_A7_Q02_Q04_FINAL_SUPPLEMENT_AND_PUBLIC_KEY_ACTION.md`, SHA-256 `9de8a25caa539c810f8d256627144f90b32e3ffe6a8a1e8c7564475a8857e8ab`; answer time 2026-10-26T14:34:38+02:00; no free text):
   - **M18-Q02 (K34) = A ("A — Confirm wording (Rec.)").** SPEC §14.5's wording "any published trace is chosen per case role by the salted-hash, outcome-independent selection" is confirmed for the existing limit of at most six ID-free traces in total, with no pixels; the PROPOSED marker is replaced by the dated draft row A7-REC-20261026-M18-Q02-TRACE-SELECTION. No salt, case-role definition or selection result is fixed, and no trace allowance is added.
   - **M18-Q03 (K28a) = A ("A — Confirm with disclosure").** The field "Authors have observed the data, but have not performed the proposed analyses." is confirmed together with the complete disclosure (the September 2026 version 3 pilot, S05 CheXpert pretraining, the label-blind MIMIC catalog, sample and acquisition work, the M-13 and M-18 whole-table processing, the 8,787-record diagnostic as syntax and transport evidence only, and the continuing seals). The disclosure bytes in the OSF draft are drafted for the normal exact review and are not yet reviewed or accepted.
   - **M18-Q04 (K28b) = A ("A — Confirm study type (Rec.)").** The study-type wording is confirmed; it describes the design, not acceptance. The form label is still to be checked against the actual OSF registration form.
3. **Public signing key: M18-ACT01 = UNAVAILABLE ("UNAVAILABLE now").** No public ssh-ed25519 line was provided. The matching-public-key and `configs/signing/allowed_signers` prerequisite stays OPEN for principal `__PIXTRA_CONTACT_E9188B746A90__` and fingerprint `SHA256:f3QHsayUjBFjZu8hsPZSSi3OchYFvGRjdJHrKeDWAyY`. A later public line must be independently fingerprint-matched and its exact `allowed_signers` record reviewed before use. No key is invented or substituted, and no signature or signing material exists. The missing key blocks the steps that require it, not unrelated drafting; these include the D-2 row, the manifest, the tag, the signed OSF attestation and every signed HG-9 approval.

## 7. Freeze 1 prerequisites this package does not satisfy

1. **The Stream 3 chain to `5d5cf6a` contains Freeze 1-scope content:**
   - SPEC;
   - `registry/estimator_partition_registry.csv`;
   - ten files under `configs/`;
   - the amendment rows above.

   The frozen tag needs it merged. Its source verdicts are APPROVE through `5d5cf6a`. This package's merge with main and its suite evidence are filed with the package.
   - **`1f1ea1e`** (`src/cxr_audit/stageio/nonlinear.py` `_differences`): accepted by the integrator as a narrow source-only correction (ruling, "1f1ea1e"): a key present on one side differs even when its value is null, and a canonical unequal mapping still yields a named difference. This is not a full-chain approval or reuse of the old full2, whose failing result stays NONPASS; other source, frozen-scope, record, document and package content and the final author and actual-tree process still need their normal exact review.
   - **Suite coverage** (ruling, "Coverage"). The 11 `-ra` skips are two separate sets. (a) 9 NOT_APPLICABLE_PLATFORM: 5 genuine Windows `CreateJunction` cases (MIMIC marker 1, checkpoint 3, seed-17 root 1) and 4 native-Windows UNC/device cases; their POSIX and symbolic-link branches run in the registered Linux container, which has no Windows privilege or API. Native Windows behaviour is NOT_QUALIFIED. (b) The 2 standing NotImplementedStage skips (S17, S18). The measured full10 stays reported as 3 e2e + 5,190 rest passes with 11 skips, not "2 skips". This classification is case-specific: it is not a skipped analysis, not a grant for native project tests on Windows, and it admits no old full and qualifies no tip by itself. Any additional unexplained skip or failure still blocks.
2. S00–S04 accepted. S01 needs:
   - real source acceptance under M-11 to M-16. **Done so far (structural, OBSERVED_NOT_ADMITTED):** S01's reviewed
     code and the M-11 and M-13 rows are merged in main `cb4f030`. The measured master header and the explicitly
     bound lexical census over the hashed release have completed in the pinned container and are verified as
     observed, not admitted (`requests/20261026-0037_Codex_integrator_to_Stream3_MEASURED_S01_STRUCTURE_DISPOSITION_AND_NEXT_WORK.md`,
     SHA-256 `25a71ba0fef1d36e1bf620ab16d944d7109c0227737016aaab76d19ded0793fc`; artifact manifest
     `evidence/20261026_S1_S01_measured_structure/MEASURED_STRUCTURE_ARTIFACTS.json`, SHA-256
     `5f806958780de8d08b4f9f60f808b726c69470c80d630811b265b351830bbd65`, binding 49 artifacts; root audit
     `evidence/20261026_integrator_S01_measured_structure_disposition/MEASURED_STRUCTURE_INTEGRATOR_AUDIT.json`,
     SHA-256 `a3a1876dce25a095f7c5ac7b52df4e4d601b714b720ac5892fedd8fcb4de02f2`). They establish role spelling and
     aggregate structure only: no study, image, patient, class, Normal or negative count and no split membership
     follows from them, and no outcome was evaluated. **Also completed (structural, OBSERVED_NOT_ADMITTED):** the literal
     census on the approved code `3cec643bbc2ec0b9f44e0a7240d43e385a760e9b` (tree `6d60c2ef…`)
     (`requests/20261026-0218_Codex_integrator_to_S1_Stream3_LITERAL1_MEASURED_DISPOSITION_AND_NEXT_S01_WORK.md`,
     SHA-256 `22dc1be9c300633f33cb4c48e5296d66b4838d641c88847c8b45a858a269eec1`; report SHA-256
     `9273e8beacacd315854ee01e2e0cd9f2fdb4d4444a4b6f838997d4dd2a080303`; author manifest SHA-256
     `8d0e11f6cd66f105773120d40545702b765533587d3b6e583ece2a36704b2563`; root audit
     `evidence/20261026_integrator_literal_observation_disposition/LITERAL_OBSERVATION_INTEGRATOR_AUDIT.json`, SHA-256
     `78f5b31fb224be4976b3d75e47a39b8933be7281951f18f2f526aebd370678d2`). Over 8,787 CSV records it observed two of
     the 135 fixed-schema cells (English text empty or non-empty; label and group text not decoded; boxes not
     role-bound), and each of the four fixed exact label spellings (`null`, `None`, `nan`, `NaN`) counted 0. These
     are exact whole-field spelling outcomes only: not nullness, missing-label meaning, category absence, Normal or
     negative counts, unique identifiers, split membership or a decoder. The root audit records a known lineage
     limitation (in 0218's exact words: "Actual0155/8d2bac2b and the actual approved3cec merge pre-existed the read"), recorded and not repaired by
     backfill or replay. M-34's scientific S01 milestone and Normal encoding stay OPEN; the applied M-11 and M-13
     rows are unchanged, and no new dated protocol-value row is needed. **Still OPEN:** scientific S01 and S02 acceptance; the
     physical decoder; authenticated source joins and E2L coverage (PRIMARY_E2L_COVERAGE_UNRESOLVED); split
     membership; image, geometry, mask and QC binding (boxes are not role-bound); whole-head, shared and HMAC
     admission; the real caller, signing and publication. M-18 Q01 is answered (PI FINAL 20261026-0823, option A) and
     recorded by the applied row A7-REC-20261026-M18-Q01-NORMAL-SYNTAX. The S01 Normal-token diagnostic code is merged
     in main `7c4fc375` (FINAL combined review APPROVE; qualifying merged full4: 5,335 passed, 2 standing skips).
     **Also completed (Normal1, OBSERVED_NOT_ADMITTED transport/syntax evidence only):** the first bounded Normal-text
     diagnostic ran once on that code and is ACCEPTED by the root only as OBSERVED_NOT_ADMITTED transport/syntax
     evidence (`reviews/20261026_S1_NORMAL1_and_FREEZE1_V1_V5_Codex_integrator_RULINGS.md`, SHA-256
     `4f7f44b002b2c5cfc80065e940919eb760628dce889272f014bfdc5b5cd3090f`, section "S1 Normal1"; S1 input
     `requests/20261026-1245_S1_Codex_to_integrator_7C4FC375_FIRST_M18_NORMAL_DIAGNOSTIC_PUBLIC_RESULT.md`, SHA-256
     `427fd4cbb2037cf4e45682cdff2b0d4ebf6ec852cff6ebc80b116fbe39555516`; public manifest SHA-256
     `51beea96d170e9975fc89d4969f97056b149fa65acd8e195aefafaf86b99350c`; public report SHA-256
     `1a0382eb965a5aa13a2bf9ece3a36229e03ab1fc1ca104737f1a03ba0abb828b`; root audit
     `evidence/20261026_integrator_inbox_111139/S1_NORMAL_PUBLIC_RESULT_AUDIT.json`, SHA-256
     `c5a35dc27dfc46f94e677624615e72f71eb350c1ff49dfaed8d835ac1d0c83ee`). It conserved 8,787 CSV records in 2
     occupied cells of the fixed 108-cell domain: 1,456 records whose group text exactly equals a predeclared Normal
     scalar text, with an empty English sentence, and 7,331 records with other group strings, which remain
     unresolved; label text is not decoded and boxes are ROLE_NOT_BOUND in both cells. These are the permitted fixed
     whole-table contingencies only: not scientific Normal membership, negative rows, E2L decoding, distinct entities,
     per-split counts or S01 acceptance. The exact call is complete and is not repeated. Scientific S01 stays OPEN;
     S1's next step is a generated-only physical-decoder/domain/split/consumer contract plan (same ruling).
     **Exposure (FZ-1).** These completed whole-table reads processed fields, including label, label-group and
     English-sentence fields, of rows in the outcome-sealed partitions, under M-13 and M-18, and reported fixed
     aggregates only (no per-row, per-split or identifier output). They opened no partition for modeling or
     analysis, and the package does not describe them as "no label field has been read"; the OSF foreknowledge
     disclosure states this exposure and separates it from the nominal release-reported entity and split counts
     (M18-Q03 confirmed with the complete disclosure; its exact bytes are pending review, Section 6);
   - S02 QC;
   - the whole selected heads;
   - S04 record acceptance.
3. HG-7, then HG-9 on the exact manifest hash (M-28). The M-17 timing for the limited initial package is accepted (ruling V-4) and recorded in the row A7-REC-20261026-M17-HG9-TIMING, applied on main `19a094e8` as `c51822d3` (draft `af4fac0b` superseded); Stream 2's narrow F-1 chronology correction in `src/cxr_audit/provenance/freeze_evidence.py` is in the same merge commit, and no duplicate PI signature is used in its place.
4. The F-1 trust root:
   - the D-2 row and the `configs/signing/allowed_signers` file;
   - `PRODUCTION_SIGNER` pinned by a reviewed commit (`src/cxr_audit/provenance/freeze_evidence.py`).
5. The tag manifest on the final commit, the PDF rendering, and SOP-04 aligned with the F-1 verifier (see the handoff file).

## 8. Exact-text record (template for a separate receipt; not filled in this file)

The table lists what root's separate, detached coordination/approval receipt records at the real final stage. That receipt names the final reviewed commit and tree and the SHA-256 of each listed file as it stands, unchanged, in that commit, including this package file. The values are never written into this file: doing so would change the bytes and the commit being named, and a file cannot carry its own hash. The `[integrator]` slots below therefore stay unfilled here; no value is supplied now.

| Item | Value |
|---|---|
| Final reviewed commit and tree | [integrator] |
| SPECIFICATION.md SHA-256 | [integrator] |
| ADR-0004 SHA-256 | [integrator] |
| protocol/amendments.md SHA-256 and row count | [integrator] |
| HG-7 text file SHA-256 | [integrator] |
| This package file SHA-256 | [integrator] |

## 9. PI approval record (template for a separate reply; blank in this file)

The PI's HG-7 and HG-8 decisions are given in a separate reply and recorded in a detached approval record that refers to the exact documents as read: the commit and tree and the SHA-256 values of Section 8's receipt. The reply is never inserted into this file or into the HG-7 document, because the inserted bytes would no longer be the bytes whose digest was approved. The `[PI]` slots below stay blank here.

| Gate | Decision | Exact commit/SHA approved | Date and time (Kyiv) | PI statement |
|---|---|---|---|---|
| HG-7 | [PI] | [PI] | [PI] | [PI] |
| HG-8 | [PI] | [PI] | [PI] | [PI] |
