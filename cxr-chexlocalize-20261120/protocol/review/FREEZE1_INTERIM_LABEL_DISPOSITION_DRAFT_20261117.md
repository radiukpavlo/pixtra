# Freeze 1: interim-label disposition table (SOP-04 section 1.1 check 11), as approved by the PI (P4)

Header time: 2026-11-17T17:15:08Z (clock read just before the first write). Author: Stream 3 (claude-opus-5-5), under the integrator's allocation 20261117-165826Z (deliverable 3) and PI FINAL 20261117-1854. Base: main f58790afb4fc585875ef0f48dbc368d83ec452a1. Revised 2026-11-17T18:41:38Z (clock read just before the revision) under PI FINAL 20261117-2039 item 3 and the integrator's request `requests/20261117-184100Z_standin_integrator_to_Stream3_P4_TOKEN_ONLY_COMMIT_ON_16988f3f_PI2039.md` (3925 B, `1bea9e9feaba0aee4970e78f56aa5b9fc160df13307c5aafc478f9d69441667f`). The draft version is the file at Stream 3 commit 916c793b (SHA-256 `519cf30afa19a8c927f1a276a3ff06708b211bba13882e8d550b2d6cbc195f41`).

**Status: APPROVED by the PI, except row 4** (PI FINAL `requests/20261117-2039_PI_P3_five_rows_reconfirmed_no_partition_opened_P2_accept_P4_labels_cloudyaml_kept_F10_in_principle_FINAL.md`, 6892 B, SHA-256 `a046e3671ad8d2c251969588efac0cdb1ba34b807640ed773029182125b233f1`, item 3: "Approve; cloud.yaml line kept"). Row 4 is now class H: configs/v4/cloud.yaml line 4 is kept byte for byte, so cloud.yaml's whole-file hash and its five references stay unchanged (PI FINAL 20261117-2004). The class-R edits go into ONE token-only commit, with ONE review, before the tag manifest (C6). That review also covers this revised table. (History: until this revision the status read "DRAFT. No frozen file is edited. The PI decides the table (P4).")

## The rule being applied

SOP-04 section 1.1 check 11 (line 81): "After HG-8, enumerate and resolve each substantive interim decision in frozen documents from the PI decision record. Preserve historical quotations and the permanent label definitions; a text grep is an inventory aid, not a requirement to erase every occurrence of PROPOSED. No silent resolution before approval". Evidence: "explicit disposition table: location, old text, PI decision, final text".

SOP-06 line 105 (Freeze 1): "every interim label in the frozen documents resolved into its final form as approved by the PI".

**The PI decision record** is HG-8, PI FINAL `requests/20261028-1250_PI_HG8_A7_text_APPROVED_e04c6efb_cap200_revisit_after_W1_FINAL.md` (SHA-256 `7924565470d9b367d8d3170ba1677545c1bc8070215b544a589d1acc81f0aad5`, as cited in amendments row 119). Row 119 (A7-REC-20261028-HG8-EXACT-TEXT) records it: "PI HG-8 APPROVE as is on exact main commit e04c6efb ... all 101 tracked texts and all 112 dated rows ... No text change requested. Earlier draft/pending/[PROPOSED] words remain row-date history". HG-7 was approved the same day (row 120). The $200 cap was confirmed, "to be revisited by the PI after W1".

**Inventory:** `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/evidence/20261117_S3_F1_PI1854/INTERIM_LABEL_INVENTORY_f58790af.txt` (64 lines, 10947 B, `50e0046ef188151a273d166ea239a422588a0dacaa0c53016a9bf823c27a682e`). Its argv is in `INTERIM_LABEL_INVENTORY_ARGV.txt` in the same folder. The scope is FROZEN_SCOPE (`freeze_evidence.py` line 385): SPECIFICATION.md, registry/, configs/, uv.lock, pyproject.toml, .python-version, Dockerfile, compose.yaml and ADR-0004. No label was found in registry/, uv.lock, pyproject.toml, .python-version, Dockerfile or compose.yaml. (That was the inventory result; rows 12-13 and 17 below later dispose of lines in registry/ and Dockerfile.)

**S05 lock and S04 check:** none of the files below is covered by `protocol/S05_RECIPE_LOCK.json`. Its file-level entries are 19 `src/` files plus the hashes of Dockerfile, uv.lock and the recipe `configs/v4/pretraining.yaml` (recipe_lock.py line 65). None of them is among the S04 report's `configs_sha256` keys either: detector, finetune, models. So applying the edits trips neither the S05 freeze nor the S04 qualification check. **Precondition for the editing commit:** the integrator checks that no accepted record binds the current SHA-256 of an edited file (for example with `git grep` of each file's current SHA-256). Done below ("Applied at 16988f3f").

## Table

Classes:
- **R**: resolve, a status label the HG-8 decision has made false;
- **H**: historical, kept;
- **P**: permanent label definition, kept.

| # | Location (f58790af; unchanged at 16988f3f) | Old text | PI decision | Final text | Class |
|---|---|---|---|---|---|
| 1 | SPECIFICATION.md lines 19, 65, 147, 166, 169, 171, 359, 493, 559, 567, 718, 801, 839, 842, 883, 933, 941, 943, 971, 1105, 1109, 1110, 1223, 1300, 1407, 1504, 1508, 1517, 1618, 1620, 1622, 1624, 1802, 1827, 1840, 1852, 1913, 1915, 1995, 2011, 2101, 2341, 2342 (43 lines; 49 occurrences: lines 933 and 1620 hold two, lines 1618 and 1827 hold three) | `final HG-8 pending` (inside the decision brackets or parentheses, for example `[PI DECISION 2026-10-22; A7-SCI-20261022-K25; final HG-8 pending]`) | HG-8 APPROVE as is, 28 Oct 2026 (FINAL 1250; row 119); table approved by PI FINAL 20261117-2039 item 3 | `HG-8 approved 2026-10-28`, with the rest of each bracket unchanged; for example `[PI DECISION 2026-10-22; A7-SCI-20261022-K25; HG-8 approved 2026-10-28]` | R |
| 2 | configs/etm.yaml:1; configs/v4/audits.yaml:11; configs/v4/rules.yaml:22, 90, 93; configs/v4/study_v4.yaml:106 (6 comment lines) | `final HG-8 pending` | same | `HG-8 approved 2026-10-28` | R |
| 3 | configs/v4/mimic_crosswalk.yaml:12; configs/v4/mscxr_localization.yaml:7; configs/v4/shift_audit.yaml:8 (3 comment lines) | `Final HG-8 pending.` | same | `HG-8 approved 2026-10-28.` | R |
| 4 | configs/v4/cloud.yaml:4 (the trailing comment of `cap_usd: 200.0`) | `# A7-BG-20261018 DRAFT: PI confirms $200 at HG-8; not launch approval` | kept byte for byte; resolved by HG-8 (PI FINAL 20261028-1250: USD 200 approved 28 Oct, to be revisited after W1); kept as hash-bound history, so cloud.yaml's whole-file hash and its five references stay unchanged (PI FINAL 20261117-2004); PI FINAL 20261117-2039 item 3 | unchanged | H |
| 5 | SPECIFICATION.md:5 | `**Status:** authoritative draft for PI review; to be frozen by the signed tag ...` | HG-8 (FINAL 1250); table approved by PI FINAL 20261117-2039 item 3 | `**Status:** approved by the PI at HG-8 (28 October 2026); frozen by the signed tag \`protocol-v4.0.0\` plus an embargoed OSF registration (Freeze 1).` The rest of the line is unchanged | R |
| 6 | SPECIFICATION.md:2321 (Appendix B decision row D53) | `... the old A7 approval is held and HG-7/HG-8 remain open` | none needed: a dated historical row, superseded by D55 (iv) and K02 (line 943) | unchanged | H |
| 7 | docs/adr/0004-...md lines 263, 266-272, 278-280 (11 occurrences) | dated annotations `[18 October 2026, A7-BG-20261018 and stream-3 amendment 4 (D55/ADR37 numbering pending HG-8): ...]`; line 263 `proposes a $200 cap pending HG-8`; line 266 `pending PI confirmation at A7` | none needed: the ADR is a dated decision record, and its 18 Oct annotations are history. HG-8 is recorded in row 119 | unchanged | H |
| 8 | docs/adr/0004-...md:269 | `**Hardware bridge [PROPOSED by the PI; retained in the review draft on 16 October 2026; HG-8 approval pending].**` | the bridge was removed by D55 (iv) and K02 (SPEC line 943: "The four-fit bridge is removed") | unchanged (history) | H |
| 9 | configs/v4/mimic_crosswalk.yaml lines 159, 170, 556, 576, 894, 900, 915, 921, 937, 943, 1051, 1054, 1060-1062 | quoted or settled decision texts containing "draft" or "drafted" (for example `''K46: update the draft and YAML to sections 3-4 ...''`; `rules 1-6 apply as drafted (item 4.4, reading 3)`) | none needed: verbatim quotations of decision records, or the settled wording "as drafted" | unchanged | H |
| 10 | SPECIFICATION.md:9 (definition) and the `[PROPOSED]` labels at lines 605, 622, 685, 917, 934, 979, 1038, 1207, 1234 | `**[PROPOSED]** marks the chest X-ray adaptation specified here`, and its uses | permanent label definition (SOP-04 check 11: "Preserve ... the permanent label definitions") | unchanged | P |
| 11 | SPECIFICATION.md:169 (Appendix B decision row D53, last sentence; found by the Codex freeze-commit review of 752ce8a4) | `Final scientific hardware amendment and HG-7/HG-8 approval are pending` | Q-F = B, item 1 (FINAL 2101) | `HG-7 (A7-REC-20261028-HG7-CPE-CXR-1) and HG-8 (A7-REC-20261028-HG8-EXACT-TEXT) were approved on 2026-10-28.` The rest of the row is unchanged | R |
| 12 | registry/semantic_registry.yaml:12 | `frozen_by: "git tag protocol-v3.0.0 (pending at milestone M0)"` | Q-F = B, item 2 (FINAL 2101): dated v3 header metadata; the v4 freeze identity is the signed tag plus the manifest; the registry SHA-256 stays as pinned in configs/v4/mimic_crosswalk.yaml:26 | unchanged | H |
| 13 | registry/semantic_registry.yaml:13 | `fleischner_glossary_ref: "Bankier AA et al. Radiology 2024;310(2):e232558 (page references to be filled at M0)"` | Q-F = B, item 2 (FINAL 2101), as row 12 | unchanged | H |
| 14 | SPECIFICATION.md:2081 (section 19.2, Artifact-status declaration) | `specification: 4.0.0_authoritative_draft_for_PI_review` | Q-S = A, S1 (FINAL 2108); the same stale status as row 5 | `specification: 4.0.0_approved_by_PI_at_HG-8_2026-10-28` | R |
| 15 | SPECIFICATION.md:2083 (section 19.2) | `freeze_record: signed_tag_protocol-v4.0.0_plus_embargoed_OSF_registration_pending_Freeze_1` | Q-S = A, S2 (FINAL 2108); mirrors row 5 | `freeze_record: signed_tag_protocol-v4.0.0_plus_embargoed_OSF_registration_Freeze_1` | R |
| 16 | configs/base_model/classifier.yaml:4-5 (trailing comments) | `filled 2026-09-25 ...; re-confirm at M0` | Q-S = A, S3 (FINAL 2108): M0 is a v3 milestone, superseded (SPEC section 15, line 1825: the stage graph "supersedes the milestones M0–M15 of version 3.0.0") | unchanged | H |
| 17 | Dockerfile:3 (comment) | `# Before M0, pin both defaults as name:tag@sha256:<digest> using:` | Q-S = A, S4 (FINAL 2108): dated history; the Dockerfile is S05-locked and protected | unchanged | H |
| 18 | configs/source_bindings/chexmask.json:26 | `"status": "pending PhysioNet access to MIMIC-CXR-JPG"` | Q-S = A, S5 (FINAL 2108): dated binding state, superseded by the PhysioNet approval of 19 October 2026 and by the MIMIC branch deferred under SPEC section 4.6 | unchanged | H |
| 19 | State vocabulary: configs/v4/cloud.yaml:37 `PI_CONFIRMED_RECORD_ACCEPTANCE_PENDING` (and its comment `measured_pending_review`); configs/cohorts.yaml:30 `reactivated_pending_label_blind_sample`; configs/v4/mimic_crosswalk.yaml `c1: pending` (line 36 and the F3 rows); `PENDING_NONLINEAR_SETTINGS`, `PENDING_F2_DEFINITION` (configs/v4/nonlinear_comparator.yaml:14, 52), `PENDING_XHW_TOLERANCE`, `RULE_FROZEN_VALUES_PENDING` (configs/v4/xhw_tolerance.yaml:5, 8); `pending_review` (SPECIFICATION.md:268; configs/cohorts.yaml:72) | identifiers and run-time holds | Q-S = A, S6 (FINAL 2108): state vocabulary, not interim prose | unchanged | P |
| 20 | History, quotation and rule text: SPECIFICATION.md lines 75, 136, 271, 278, 559, 914, 1622, 1724, 1825, 2034, 2219, 2221; docs/adr/0004-...md lines 8, 114, 299, 322 | words such as "drafts", "M0", "placeholder", "pending at M0" (quoted) | Q-S = A, S7 (FINAL 2108): kept | unchanged | H |

(History: in the draft at 916c793b, row 4 was class R with the proposed final text `# A7-BG-20261018; $200 confirmed at HG-8 2026-10-28, revisited after W1; not launch approval`. The PI did not approve that edit.)

**Totals (as approved):**
- 58 occurrences of "final HG-8 pending" or "Final HG-8 pending" (49 in SPEC, 9 in configs), plus SPEC line 5: **59 class-R edits** on 53 lines (44 in SPECIFICATION.md, 9 in configs), in 8 files (SPECIFICATION.md and 7 YAML files).
- 14 class-H locations (rows 4 and 6-9).
- 10 class-P labels.

(History: the draft totals were 60 class-R edits and 13 class-H locations.)

Each class-R edit changes only the status words. No decision, value, criterion or reference changes. In the YAML files every edit is inside a comment.

## Applied at 16988f3f

- **Base:** the integrator's freeze line, commit 16988f3fbedce18fd23bbaeeda4cdf28c99fc4f3 (tree 287e13f96139c65f652bc95d62fde54389025909), fetched from `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-integrator-step0-20261114` (branch `standin/v2-xhw-overlay-20261117`). Stream 3 branch: `stream3/p4-interim-labels-20261117`.
- **Between f58790af and 16988f3f** only these files changed: cloud/qualification/training_step_qualification.json, configs/v4/models.yaml, the new configs/v4/xhw_tolerance.yaml, six src/ files and seven tests. None of them is in the table.
- **Re-located at 16988f3f (git grep):** every location of rows 1-3 and 5 is on the same line as at f58790af.
  - SPECIFICATION.md has 49 occurrences on the 43 lines of row 1.
  - The 9 config lines of rows 2-3: etm.yaml 1; audits.yaml 11; rules.yaml 22, 90, 93; study_v4.yaml 106; mimic_crosswalk.yaml 12; mscxr_localization.yaml 7; shift_audit.yaml 8.
  - SPEC line 5 holds the status text of row 5.
  - configs/v4/cloud.yaml line 4 holds the row-4 text, kept.

**The hash-binding check** (SHA-256 of each file's git blob at 16988f3f; `git grep -I -F` of the full hash and of its 12-hex prefix over the whole tree at 16988f3f, which includes protocol/, protocol/qualification/, cloud/, manuscript/ and docs/):

| File to edit | Bytes | SHA-256 at 16988f3f | Hits (full or 12-hex) |
|---|---|---|---|
| SPECIFICATION.md | 431695 | `e747b67d197aa1044a09f34c24f056622126dcac87c293ddf8238cf9b3fbefe3` | manuscript/journal/reports/notes/methods_facts/02_network_transition_etm.md:3 (the known provenance note; ruling needed) |
| configs/etm.yaml | 1919 | `90faf0aa02c4de9ff81afec630d96974698a7ae02d57d5d4a1ce4ddf0314f95b` | none |
| configs/v4/audits.yaml | 2132 | `4bfd5b425fe2006b5a6b71a13a5a342e57aed5b13ec1b24518ec79cf8b87654b` | none |
| configs/v4/rules.yaml | 6980 | `ad7702b1e3fb275a98ad5c4484b2efbd65ace4dfe9c0bc92d14237f6aedac18a` | none |
| configs/v4/study_v4.yaml | 8203 | `1ac0bbb022e1fce5a25f36e236d9417a7a54e639382a603a059d97139a505267` | none |
| configs/v4/mimic_crosswalk.yaml | 51385 | `1a6e030ed567e3a4c4ba6caa6486b8c7a218ea32555b7ad75e8743fa12269b33` | none |
| configs/v4/mscxr_localization.yaml | 1893 | `a36719c055069b63d54ea11b4576ff017289f868a0907021dd7b59e063badb4c` | none |
| configs/v4/shift_audit.yaml | 2726 | `9b40695b1e50e64a6a7e46aaf13c20eb13c8d7c595f3c12bda88a708162af119` | protocol/amendments.md:107 (the known dated row A7-DOC-20261024-K49-INTERVAL-NE; stays as history; ruling needed) |

**An extra probe, with 8-hex prefixes** (not asked; done because records often cite hashes this short):
- No new hit for the 7 YAML files.
- For SPECIFICATION.md (`e747b67d`), six more hits, all manuscript notes or knowledge-base pages. Each cites SPEC 4.0.0 as approved at HG-8 (commit e04c6efb) or as the source of a methods note:
  - manuscript/journal/reports/notes/methods_facts/01_data_registry_splits.md:3;
  - manuscript/journal/reports/notes/methods_facts/03_rules_metrics_statistics.md:3;
  - manuscript/journal/reports/notes/source_map.md:12;
  - manuscript/knowledge_base/00_SESSION_START.md:21;
  - manuscript/knowledge_base/03_SECTION_BLUEPRINT.md:18;
  - manuscript/knowledge_base/04_WORKFLOW_AND_PROMPTS.md:25.
- None is an accepted stage record or code, so the request's STOP condition does not apply. They are listed for the same ruling as the known methods-facts note.

## PI decision (P4)

**Decided:** PI FINAL 20261117-2039 item 3, "Approve; cloud.yaml line kept (Recommended)". Not chosen: "Approve all, including row 4"; "Hold for a revised table". The options as drafted are kept below as history.

- (A, then Recommended) Approve rows 1-5 as the final texts and rows 6-10 as kept.
  - One reviewed commit applies exactly the 60 class-R edits before the tag manifest. Its review is a Codex check of the token-only diff. The full suite on the freeze commit covers it anyway.
  - **Why:** the registered SPEC should not say "final HG-8 pending" about decisions the PI approved on 28 Oct. SOP-06 line 105 asks for the final form.
- (B) Keep every byte. This table plus row 119 is the resolution: check 11's "a text grep is an inventory aid, not a requirement to erase".
  - No frozen file changes, and nothing needs review.
  - The registered SPEC then carries 58 stale "HG-8 pending" labels, which the OSF text has to explain.
- (C) Approve rows 1-4 and 6-10, but keep the SPEC status line (row 5) as is.

## Not in this table

- **The amendment register** (`protocol/amendments.md`) is outside the manifest. Its draft and pending words are row history (row 119). See `FREEZE1_REMAINING_ROWS_DRAFT_20261117.md` section 3 (Stream 3 branch `stream3/f1-pi1854-packet-rows-20261117`).
- **The Tag column:** `protocol-v4.0.0 (pending at Freeze 1)` becomes `protocol-v4.0.0` only at the actual freeze (check 4: "Tag column becomes protocol-v4.0.0 only at the actual freeze"). That is the integrator's freeze-commit step, not an interim label. (Superseded by PI FINAL 20261117-2105, Q-G = A: no earlier row's Tag cell is edited; one dated row after the tag, A7-REC-20261118-FREEZE1-TAG-RECORD, resolves them.)
- **The OSF draft's `[OPEN]/[PI]` markers** are listed in the handoff (e) item 11, for P6.

## Added for the second Freeze 1 candidate (rows 11-20)

Rows 11-20 above were added by the stand-in integrator after the Codex freeze-commit review of 752ce8a4 and the final FROZEN_SCOPE sweep (evidence `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/evidence/standin_integrator_20261117T191000Z_PI2101_FROZEN_SCOPE_FINAL_SWEEP/`). Their locations are line numbers at 752ce8a4. Decisions:
- rows 11-13: PI FINAL `requests/20261117-2101_PI_QF_B_fix_SPEC_D53_sentence_keep_registry_lines_history_new_candidate_FINAL.md` (4578 B, SHA-256 `9d536e2c0eea761e67375f393679524c99a91defd7da9b000078488f05704c6c`);
- rows 14-20: PI FINAL `requests/20261117-2108_PI_QS_A_fix_SPEC_19_2_status_lines_rest_history_or_vocabulary_FINAL.md` (3139 B, SHA-256 `f4550e8b49f0bc5801d55b4cf00bcb1cf03382ca494c6c2ce0f525cb87d61a2c`).

**Totals added:** 3 class-R edits, all in SPECIFICATION.md (lines 169, 2081, 2083; no other byte of SPECIFICATION.md changes); 6 class-H rows (12, 13, 16, 17, 18, 20); 1 class-P row (19). No file other than SPECIFICATION.md in FROZEN_SCOPE changes. The totals of the P4 approval above are unchanged.
