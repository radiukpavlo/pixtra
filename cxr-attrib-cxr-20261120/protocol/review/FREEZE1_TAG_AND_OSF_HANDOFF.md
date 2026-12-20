# Freeze 1: protocol-v4.0.0 tag-manifest and signing/OSF-submission handoff (DRAFT)

**DRAFT, 25 October 2026, Stream 3 authoring subagent, for the Stream 3 lead and the root integrator.** Not approved. Nothing here is signed, tagged, committed, uploaded or submitted, and no command below is final. Root writes the final numbered commands once the final hashes exist (M-29; integrator record 20261025-1908, section "Stream 3 lead"). Values that belong to the PI are `[PI]`; unresolved items are `[OPEN: reason]`.

**Line references.** SOP-04 line and section references are to the edited SOP-04 in this package commit (`docs/protocols/SOP-04_FREEZE_AND_PREREGISTRATION.md` as changed alongside this handoff). Code and `docs/knowledge_base/00_SESSION_START.md` line references are anchored on main `19a094e8`, the package's main base (neither is edited by this package): `freeze_evidence.py` is cited "on `19a094e8`" at each use, and `gating.py`, `status.py` and `00_SESSION_START.md` have identical blobs at `fd29715`, `19a094e8` and `8197ab0`, so their line numbers hold on `19a094e8`. Statements "at `fd29715`" below are dated observations from the first read, not line anchors. `protocol/amendments.md` rows are cited by row ID only. The integrator re-pins every reference to the final package commit.

Sources read (read-only): Stream 3 clone `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\cxr-stream3` at HEAD `fd29715744f6d8c9c360b05c42344650f070e9e7` (clean); `docs/protocols/SOP-04_FREEZE_AND_PREREGISTRATION.md` (read at blob `bc54962a`; cited as edited in this commit); `src/cxr_audit/provenance/freeze_evidence.py` (last change `4bab589` when read; its line numbers below are given on `19a094e8`); `src/cxr_audit/provenance/gating.py`; `protocol/amendments.md` row A7-BG-20261022-K31; `docs/knowledge_base/00_SESSION_START.md` lines 108–124; coordination `requests/20261022_FREEZE1_A7_PI_DECISION_PACKAGE.md` steps 9–23; `requests/20261022_PI_A7_interview_answers.md` (SHA-256 `0875186…2dca`) Topic 3; `requests/20261025-1857_PI_Modal_acceleration_interview_FINAL.md` (SHA-256 `f240980…7992`) M-17, M-19–M-21, M-26, M-28, M-29; F-1 addendum 2 (`requests/20261023-0432_…ADDENDUM2.md`) and its integrator disposition (`reviews/20261023_F1_step10_ADDENDUM2_integrator_contract_disposition.md`).

## (a) Freeze 1 prerequisite checklist, status from records only

SOP-04 §1.1 (lines 65–92 of the edited SOP-04):

| # | Check (short) | Status | Source |
|---|---|---|---|
| 1 | PI approved SPEC 4.0.0 and ADR-0004 (HG-8) | open | `00_SESSION_START.md:116`; decision package step 6; A7 sitting set for 28 Oct (M-20) |
| 2 | S00–S04 accepted (cohort/B, sentinels, canvases, HG-9 transfers, determinism, microbatch, tolerance) | open | S01: measured master header, structural and literal census and the Normal1 diagnostic are OBSERVED_NOT_ADMITTED only (A7 package §7 item 2); scientific S01 and S02 acceptance, the physical decoder, split membership and Normal/negative encoding stay open. FINAL 1857 line 10 records the 25 Oct state (header read blocked), since superseded by M-11/M-12 (rows applied in main `cb4f030`) and the measured header; decision package lines 14, 16 (S04 `measured_pending_review`) |
| 3 | Frozen configs complete, no execution placeholder | open | decision package step 2 (S04 timeout 6,844 s only via a reviewed operational amendment); no final reviewed config hashes exist |
| 4 | Every pre-freeze amendment row included and dated; CPE-CXR-1 Modal-only | open | rows K01…K50 and later are "draft, stream 3". Root-owned rows applied byte-exact in main: A7-DOC-20261025-M11-HEADER-AUTHORITY and A7-REC-20261025-M13-WHOLE-TABLE-CENSUS (`cb4f030`), A7-REC-20261026-M18-Q01-NORMAL-SYNTAX (`7c4fc375`), A7-REC-20261026-M17-HG9-TIMING (`19a094e8`, row `c51822d3`). Drafts, not applied: A7-DOC-20261025-M15-TABLE-A1-AUTHORITY, A7-DOC-20261025-M13-M16-S01-S02-RECORDS; conditional M14 not in the set. The M-6 synthetic rehearsal ceiling is not a protocol row (A7 package, isolated rehearsal contract record). D-2 binding row absent (see e) |
| 5 | Environment re-confirmed (digests, rebuilt image, `verify.json`, archive) | open; rebuild held | SOP-04 line 92 and the PI S05b hold (CLAUDE.md; decision package line 11 "Keep the PI's present S05b/protected-file hold unchanged") |
| 6 | Tests pass in the container | open (must run on the final commit) | no record for a final commit |
| 7 | Clean tree, LF endings | open for the final commit | at `fd29715` all 38 scope files are `i/lf w/lf` (probe, `git ls-files --eol`); informational only |
| 8 | HG-1, 2, 5, 6, 7, 8, concrete initial HG-9 closed; HG-8a | HG-1, HG-2, HG-5, HG-6, HG-8a closed; **HG-7, HG-8, HG-9 open**; HG-3/4/11 lapsed | `00_SESSION_START.md:108–119` |
| 9 | Nothing sealed used | open (evidence not yet assembled; S03 not run). Not "no label field read": S01 whole-table reads under M-13 (A7-REC-20261025-M13-WHOLE-TABLE-CENSUS) and M-18 (A7-REC-20261026-M18-Q01-NORMAL-SYNTAX) processed fields, including label fields, of rows in outcome-sealed partitions and reported fixed aggregates only (no per-row, per-split or identifier output); no partition was opened for modeling or analysis. The evidence must disclose this limited authorized processing (FZ-1) | rows M-13, M-18; ruling `reviews/20261026_S1_NORMAL1_and_FREEZE1_V1_V5_Codex_integrator_RULINGS.md` (SHA-256 `4f7f44b0…3090f`) FZ-1 and "S1 Normal1"; no S03 real records |
| 10 | S05 lock, its row, hashes still match, disclosure drafted | lock and rows exist (`protocol/S05_RECIPE_LOCK.json`; the two dated 2026-10-17 rows on `protocol/S05_RECIPE_LOCK.json`, which carry no row ID, the later replacing the superseded pre-start lock); hash re-check at freeze open; disclosure values in the OSF draft open | repository; `protocol/osf/OSF_REGISTRATION_DRAFT.md` |
| 11 | Interim-label disposition table after HG-8 | open | follows HG-8 |
| 12 | Tag manifest committed (after 10, 11, the trust-root line and the D-2 row) | open | no `protocol/tag_manifest_v4.0.0.sha256`, no `configs/signing/allowed_signers` at `fd29715` |

M-29 conditions ("same day that S00–S04 pass and A7 is approved"): S00–S04 pass, **open** (check 2); A7/HG-8 approved, **open** (check 1; sitting 28 Oct). M-29 is not pre-approval of the tag or the OSF submission (1908, line 68).

M-26 conditions (the conditional W1 (+W4) go-ahead; downstream of the tag, listed for completeness): Freeze 1 done, open; HG-9 approved, open; synthetic rehearsal passed, open; launch code accepted and other-vendor APPROVE, open; PI credit read passes the guard (HG-16, M-23), open (recurring); S04 values hold, open (`measured_pending_review`).

Prerequisites that the F-1 verifier adds and SOP-04 §1.1 did not list (now in the SOP draft): the trust-root line and D-2 row before the manifest; `PRODUCTION_SIGNER` pinned by a reviewed commit before any production F-1 call (`freeze_evidence.py:127–128, 371–376, 817–825` on `19a094e8`); the exact `tag_record.txt`; the PI-signed OSF attestation; every `validation_read`/`validation_upload` HG-9 record issued at or after the OSF submission. Under the accepted M-17 timing (integrator ruling V-4, 26 Oct; SOP-04 §1.6 step 7, line 251) the genuine signed `initial_upload` record may predate the OSF submission; the verifier implements this chronology since main `19a094e8`, through Stream 2's F1 correction (`PRE_OSF_SCOPES`, `freeze_evidence.py:864, 1162–1167` on `19a094e8`).

## (b) Frozen-scope file list (paths only)

`FROZEN_SCOPE` (`freeze_evidence.py:385–386` on `19a094e8`) = `SPECIFICATION.md`, `registry`, `configs`, `uv.lock`, `pyproject.toml`, `.python-version`, `Dockerfile`, `compose.yaml`, `docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md`. Applied at `fd29715` (`git ls-files` and `git ls-tree -r fd29715` agree; 38 files, all mode 100644, byte-sorted, no spaces or backslashes):

```text
.python-version
Dockerfile
SPECIFICATION.md
compose.yaml
configs/base_model/classifier.yaml
configs/base_model/detector.yaml
configs/bootstrap.yaml
configs/cohorts.yaml
configs/etm.yaml
configs/rule_policy.yaml
configs/runtime.env
configs/source_bindings/chexmask.json
configs/source_bindings/mimic.json
configs/source_bindings/padchest_gr.json
configs/source_bindings/rsna.json
configs/splits.yaml
configs/study_v3.yaml
configs/transition.yaml
configs/v4/audits.yaml
configs/v4/cloud.yaml
configs/v4/finetune.yaml
configs/v4/gates.yaml
configs/v4/mimic_crosswalk.yaml
configs/v4/models.yaml
configs/v4/mscxr_localization.yaml
configs/v4/nonlinear_comparator.yaml
configs/v4/pretraining.yaml
configs/v4/rules.yaml
configs/v4/shift_audit.yaml
configs/v4/study_v4.yaml
configs/wedd.yaml
docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md
pyproject.toml
registry/estimator_partition_registry.csv
registry/pattern_templates.yaml
registry/reason_codes.yaml
registry/semantic_registry.yaml
uv.lock
```

This package commit adds no file inside the scope (it edits `SPECIFICATION.md` in place; its other files lie outside the scope: `docs/protocols/`, `protocol/amendments.md`, `protocol/osf/`), so the count stays 38 at the package commit. Expected on the final freeze commit: these paths as they then stand, **plus `configs/signing/allowed_signers`**, which a later D-2 commit adds (39 files if nothing else changes). Root recomputes the list and the hashes on the final reviewed commit; this list is not a manifest.

Code versus SOP-04 §1.3:

- **Path list: no mismatch.** The nine pathspecs of the §1.3 command equal `FROZEN_SCOPE`, in the same order.
- **Line format: settled as documentation (integrator ruling V-1, 26 Oct).** In Git Bash on this workstation, `sha256sum` prints `<hash> *<path>` (binary-mode marker; probe on `.python-version`), which the verifier refuses (`freeze_evidence.py` on `19a094e8`: `_MANIFEST_LINE`, line 394; `parse_tag_manifest`, 602–619). That output is not used unchanged, the former §1.3 `xargs -0 sha256sum` command is withdrawn, and the parser is not broadened. SOP-04 §1.3 (lines 174–197 of the edited SOP-04) now fixes the canonical algorithm: the exact committed blob bytes at the reviewed freeze commit, lower-case SHA-256, TWO spaces, the canonical repository path, LF, strictly increasing raw-byte path order, exactly the `FROZEN_SCOPE` file set including `configs/signing/allowed_signers` (`_check_manifest`, 621–643 on `19a094e8`). Root supplies the exact numbered metadata-only commands for the eventual reviewed commit; this handoff carries no candidate command, and no manifest is produced now.
- **Hash basis: committed blob, not working tree.** The verifier hashes the tagged blobs (`freeze_evidence.py` 637–642 on `19a094e8`); the manifest is derived from the same blobs, so no working-tree CRLF/LF conversion is made or relied on. At `fd29715` all scope files were `i/lf w/lf` (informational only); check 7 still applies to the final commit.
- **Scope boundary.** `protocol/` is outside the manifest: `protocol/amendments.md` (the D-2 row) and `protocol/S05_RECIPE_LOCK.json` are bound by the signed commit (Git SHA-1, D-3) only; the OSF check reads the lock from the tagged tree (`freeze_evidence.py` line 1107 on `19a094e8`). Observation, not a defect.

## (c) Who supplies what, and when

**PI supplies:**

1. **Public key for the trust root (D-2)**, still OPEN (M18-ACT01 recorded UNAVAILABLE in PI FINAL 20261026-1435; a later line is fingerprint-matched independently and its record reviewed before use), before the D-2 row and before the manifest (ideally at or before the 28 Oct sitting): the public half of the HG-6 key (`id_ed25519_signing`, fingerprint `SHA256:f3QHsayUjBFjZu8hsPZSSi3OchYFvGRjdJHrKeDWAyY`, `00_SESSION_START.md:113`), i.e. the `ssh-ed25519 <base64>` part of its `.pub` file, and confirmation that its fingerprint is that value. Root then writes exactly one line, LF-terminated, no comment, no CR, no BOM:
   `__PIXTRA_CONTACT_E9188B746A90__ namespaces="git,cxr-audit-osf,cxr-audit-hg9" ssh-ed25519 <BASE64_PUBLIC_KEY>`
   (principal from Topic 3 item 4; option bytes `freeze_evidence.py:382` on `19a094e8`; format 569–591). The private key is never shared.
2. **Approval of the dated D-2 amendment row** binding that exact line and its SHA-256 (A7-BG-20261022-K31 records the choice only; Topic 3 item 4 requires "a dated pre-Freeze-1 amendment row"). The lead places the row; this handoff does not draft it.
3. HG-7 (may be separate, M-17), HG-8 (28 Oct, M-20), concrete initial HG-9 (M-28).
4. On the day: the tag signature (passphrase), the OSF browser actions, the **embargo end date** `[OPEN: set by the PI at submission (M-21); the 22 Oct "2 years after submission" is history only, and no question is open now (PI FINAL 20261026-1435, limits; disposition 1437)]`, and the paste-back values: project ID, registration ID, DOI or none, state, submission time (UTC, seconds), embargo end, the archived registration export or page.
5. **The signed OSF attestation** (`cxr_audit.osf_submission_attestation/1`): the PI checks root's canonical bytes and signs them with the trust-root key in namespace `cxr-audit-osf`. Fields fixed by code (`freeze_evidence.py` on `19a094e8`: `OSF_KEYS`, 840–841; checks 1079–1118): `schema`, `registration_id` [PI], `project_id` [PI], `doi` [PI or null], `state` [PI], `submitted_utc` [PI], `embargo_end` [PI], `tag_object_id` (root), `tag_manifest_sha256` (root), `files` (root: the five names in byte order with SHA-256), `archived_evidence` (SHA-256 of the PI's archived file), `authority` = `pi_attested_with_archived_evidence`.
6. Separately: the HG-9 records (`cxr_audit.hg9_approval/1`, namespace `cxr-audit-hg9`). Every `validation_read` and `validation_upload` record is issued at or after `submitted_utc` and needs the genuine tag+OSF chain. The genuine signed `initial_upload` record of the limited initial package may predate the OSF submission under the accepted M-17 timing (ruling V-4; dated record A7-REC-20261026-M17-HG9-TIMING, applied on main `19a094e8` as row `c51822d3`); it is not validation access, and no duplicate initial signature is made for the verifier. Since `19a094e8` the verifier implements this chronology (`freeze_evidence.py:864, 1162–1167` on `19a094e8`): only `initial_upload` records may be issued before `submitted_utc`, every `validation_read` and `validation_upload` record must be issued at or after it, and the in-force `initial_upload` must not be issued after the in-force `validation_read`.

**Root supplies:** `<REVIEWED_FREEZE_COMMIT>`; the trust-root file and the D-2 row placement; the reviewed `PRODUCTION_SIGNER` pin commit; the manifest and `<MANIFEST_SHA256>`; the SPEC PDF, its SHA-256 and renderer (§1.5, renderer [TO VERIFY]); `tag_record.txt`; the five-file bundle in `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\osf\protocol-v4.0.0\`; the final OSF form text, whose single source is the complete reviewed responses of `protocol/osf/OSF_REGISTRATION_DRAFT.md` at the reviewed commit (§1–§2, including the exact M18-Q03 foreknowledge disclosure and the M18-Q04 study-type description; the short description is no substitute), with template, schema and live form-label confirmation pending for the actual submission and, if the available form differs, the full content placed through the reviewed submission plan (SOP-04 §1.6 step 4); the exact numbered commands (tag, verify, attestation signing); the canonical attestation bytes; `PROTOCOL_TAG.json` afterwards.

## (d) Order of operations on the day (M-29), placeholders only

Not final commands. Root replaces every placeholder and writes the numbered commands.

Before the day: trust-root line + D-2 row committed → `PRODUCTION_SIGNER` pin reviewed (in the freeze commit or a descendant; the executing commit must descend from the tag commit, `freeze_evidence.py` 646–677 on `19a094e8`) → manifest derived from the committed scope blobs by the SOP-04 §1.3 algorithm (root's numbered commands), committed, then re-derived from the freeze commit itself with byte equality required → `<REVIEWED_FREEZE_COMMIT>` reviewed (container suite, Ruff, CRLF guard, other-vendor review) and merged on `v4/restructure` in `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray`.

1. Root: publishes `<REVIEWED_FREEZE_COMMIT>`, `<MANIFEST_SHA256>`, the closed §1.1 checklist and the PI's HG-7/HG-8/HG-9 records.
2. PI (PowerShell, main repo): `git rev-parse HEAD` = `<REVIEWED_FREEZE_COMMIT>`; `git status --porcelain` empty; `git tag --list protocol-v4.0.0` empty (package steps 10–12).
3. PI: `git tag -s protocol-v4.0.0 <REVIEWED_FREEZE_COMMIT> -m '<TAG_MESSAGE>'` (package step 13). No push.
4. PI: `git tag -v protocol-v4.0.0` (good signature, fingerprint `SHA256:f3QH…AyY`); `git rev-list -n 1 protocol-v4.0.0` = `<REVIEWED_FREEZE_COMMIT>` (steps 14–15).
5. Root: retains the raw tag object and `<TAG_OBJECT_ID>`; writes `tag_record.txt` (four LF lines: `tag protocol-v4.0.0`, `commit <REVIEWED_FREEZE_COMMIT>`, `tag_object <TAG_OBJECT_ID>`, `tag_manifest_sha256 <MANIFEST_SHA256>`; `freeze_evidence.py` 1112–1113 on `19a094e8`); renders the PDF at the tag commit; places the five files and their SHA-256 values.
6. PI (browser): private project → upload the five files → registration with the complete reviewed responses of the final OSF draft entered word for word (SOP-04 §1.6 step 4; not a summary) → embargo with `<EMBARGO_END>` [PI] → submit → approve the administrator e-mail (package steps 16–22).
7. PI: archives the registration export or page; pastes back the SOP-04 §1.6 block (`<SUBMITTED_UTC>` must not precede the tagger time, `freeze_evidence.py` 1117 on `19a094e8`).
8. Root: prepares canonical attestation bytes; PI checks and signs in namespace `cxr-audit-osf`; root archives record + signature.
9. Root: `PROTOCOL_TAG.json` with exactly the six serialized keys of SOP-04 §1.7 (`marker`, `created_utc`, `osf_registration_id`, `parent_sha256` = null, `tag`, `tag_commit`); the tag-object, signer-fingerprint, manifest, PDF/renderer, embargo and tolerance facts go in their separately named signed evidence/attestation/handoff records, never in the marker. The marker alone proves nothing and opens nothing. The validation HG-9 signed records follow separately; no validation_select I/O is authorized by any of the above.

## (e) Open items blocking the tag (or its use), with locations

1. `PRODUCTION_SIGNER = None`: `src/cxr_audit/provenance/freeze_evidence.py:127–128` on `19a094e8`; every production route refuses (371–376, 817–825). Does not stop the PI signing, but blocks every F-1 use; pinned only by a reviewed commit after the D-2 row.
2. No trust-root file: `configs/signing/allowed_signers` absent at `fd29715` (`ALLOWED_SIGNERS_PATH`, `freeze_evidence.py` line 381 on `19a094e8`); base64 key not yet supplied (row A7-BG-20261022-K31).
3. No D-2 binding row (exact line + SHA-256): A7-BG-20261022-K31 records the choice only.
4. No manifest: `protocol/tag_manifest_v4.0.0.sha256` (`TAG_MANIFEST_PATH`, `freeze_evidence.py` line 383 on `19a094e8`).
5. Manifest generation: the algorithm is settled in SOP-04 §1.3 (ruling V-1); the exact numbered commands for the reviewed freeze commit remain root's [OPEN until that commit exists]. The Git Bash ` *` output is not used.
6. HG-7, HG-8, HG-9 open: `docs/knowledge_base/00_SESSION_START.md:114, 116, 117` (row 114's text is stale: still names Colab/Drive).
7. S00–S04 not accepted (check 2); final reviewed commit does not exist.
8. SPEC PDF renderer [TO VERIFY]: SOP-04 §1.5 (line 239 of the edited SOP-04); recorded in the separate Freeze 1 evidence record, not in the marker.
9. `PROTOCOL_TAG.json` schema: reconciled in SOP-04 §1.7 (lines 268–283 of the edited SOP-04; ruling V-2) to the real serialization: `marker` = `PROTOCOL_TAG.json`, `tag`, `tag_commit`, `osf_registration_id`, and the inherited `created_utc` and `parent_sha256` (null at the root) (`gating.py:89–115`, `to_dict` 100–101; `status.py:30–44`); unknown keys refused (`gating.py:199–203`); no `gating.py` relaxation. Still [OPEN]: root names the separate signed Freeze 1 evidence record (signer fingerprint, PDF SHA-256 and renderer, tolerance-section hash) and its schema.
13. Version limitation (ruling V-3; SOP-04 §5.1, line 338 of the edited SOP-04): the first Freeze 1 is exactly `protocol-v4.0.0`; the verifier has no `protocol-v4.0.x` or key-rotation path (`freeze_evidence.py` on `19a094e8`: `TAG_NAME`, line 42; `TAG_MANIFEST_PATH`, 383; `PRODUCTION_SIGNER`, 128; `PROTOCOL_TAG_NAME`, `gating.py:50`). It does not block the first tag; a later amendment tag or key change waits for a separately reviewed version-aware verifier.
10. Embargo end date [OPEN until the PI sets it at submission (M-21)]; the Topic 3 item 3 two-year statement is history only, and no question is open now (PI FINAL 20261026-1435, limits; disposition 1437).
11. Final OSF form text: `[OPEN]`/`[PI]` markers remain in `protocol/osf/OSF_REGISTRATION_DRAFT.md`, the single source of the form text (its complete reviewed responses, not a summary; SOP-04 §1.6 step 4); template, schema and live form labels are confirmed only at the actual submission.
12. Interim-label disposition table (check 11) and amendment rows (check 4).
