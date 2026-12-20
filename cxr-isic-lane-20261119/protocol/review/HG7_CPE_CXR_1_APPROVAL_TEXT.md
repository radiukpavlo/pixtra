# DRAFT: HG-7, the PI's approval of the final CPE-CXR-1 data-governance text

**DRAFT. Not approved. Not an approval request yet.** Prepared 25 October 2026 by a Stream 3 authoring subagent for the integrator's review. Research use only.

**Citations.** All file:line references are to the **Freeze 1 package commit**: the commit that adds this document together with the edited `docs/protocols/SOP-02_DATA_GOVERNANCE.md`, the OSF/SPEC edits and the new `protocol/amendments.md` rows, on top of Stream 3 HEAD `fd29715744f6d8c9c360b05c42344650f070e9e7`. The integrator re-pins the final commit and the SHA-256 of every approved file before this goes to the PI. SOP-02 is quoted in its package (edited) wording. `protocol/amendments.md` rows are cited by row ID or by date and title, never by line number. Files the package does not change (`configs/v4/cloud.yaml`, SOP-01, the knowledge-base files, CLAUDE.md, source code, coordination records) are cited at their unchanged lines.

Hashes for orientation (the approval binds the re-pinned values):

- SOP-02, package wording: no digest is pinned here. Root re-pins the SHA-256 of SOP-02 at the exact final reviewed commit when it presents this document; that pinned value, not any digest in this list, is what the approval binds. History: `6675e2610dbe1ce72471f08f7bb622980390dd08b24279e6a75abb5b39232206` was the digest at the first package commit `232cf92` and is not the digest of the later candidates; at Stream 3 commit `8197ab0` SOP-02 is `ce86b9b0ceaf41504d0922736ca7682e0d7ebde8584d084615aadb173a1c7dac` (integrator review `reviews/20261027-0241_Codex_integrator_Stream3_8197AB0_FREEZE1_EXACT_SOURCE_RECORD_REVIEW.md`, N-1); the wording before the package, at `fd29715`: `8ef2183105db490c6298b769ea1c710e55065a3a1a34ebda7c26e876f1a14052`.
- `configs/v4/cloud.yaml` (main `a28168d`'s bytes, unchanged by the package): SHA-256 `7d61969240759920d692e986ba21faffa7d95571732ca2507312dee0c896c77f`.

---

## 1. What you are asked to decide

CPE-CXR-1 is the project's single, narrow exception to the rule that restricted data never leave the workstation. HG-7 is your approval of its final, dated wording. On 25 October you chose to approve it on its own, before the full A7/HG-8 sitting:

> M-17. "Yes, approve HG-7 separately (Recommended)": "The upload no longer waits for the whole A7 text. HG-9 (the actual upload dry-run) still needs my separate approval of the real output." (`requests/20261025-1857_PI_Modal_acceleration_interview_FINAL.md`, lines 98-99)

On 22 October you already approved the content as drafted, with the final approval reserved for the exact commit:

> Topic 3, item 1: "HG-7 content: the CPE-CXR-1 text is approved as drafted (decision package step 1). Final HG-7 approval is still given on the exact final commit." Item 2: "Retention, deletion and incident obligations: accepted as drafted in A7 item 2 and SOP-02." (`requests/20261022_PI_A7_interview_answers.md`, lines 40-44; recorded as draft row A7-BG-20261022-K01)

So HG-7 now asks one thing: **is this exact text, at this exact commit, the CPE-CXR-1 you approve?**

## 2. What HG-7 approves, and what it does not

| HG-7 approves | HG-7 does NOT approve |
|---|---|
| The CPE-CXR-1 wording in `docs/protocols/SOP-02_DATA_GOVERNANCE.md` (§1 permission, §2 agreement readings, §3 location matrix, §4.1 preconditions, §5 ledgers, §6 retention, §7 LLM rule, §9 incidents and the Stanford contingency) at the re-pinned commit | Any upload. Nothing moves to Modal because of HG-7 |
| The `cpe_cxr_1` block of `configs/v4/cloud.yaml` (lines 96-107) and its retention keys `modal.volume_deletion`, `modal.deletion_verification`, `modal.retention`, `modal.forbidden_resources` (lines 55-58), as the machine-readable form of the same rule | HG-9, the approval of the real upload manifest (initial or validation delta); each is separate and hash-specific (M-28) |
| The M-17 timing for the limited initial package as SOP-02 §4.1 states it: the initial upload needs HG-7 and its own HG-9 but no longer waits for HG-8 (M-17; integrator ruling V-4; dated record A7-REC-20261026-M17-HG9-TIMING, §7) | HG-8: SPEC 4.0.0, ADR-0004, every A7 row, the final $200 cap (planned for 28 Oct, M-20) |
| | Freeze 1: the signed `protocol-v4.0.0` tag and the OSF registration (M-29) |
| | Opening any sealed partition. `validation_select` labels stay sealed until Freeze 1; `validation_gate`, `test`, RSNA, MIMIC stay sealed as before |
| | SPEC §12.5 and decision row D30, which restate CPE-CXR-1; they are approved with the rest of SPEC at HG-8 (see §8, items 24-25) |
| | Any spending, credit read (HG-16 stays yours, M-23) or billing-limit change |

The 25 October FINAL itself says its answers do not "approve HG-7, HG-8 or HG-9" (1857 FINAL, lines 16-23). Your HG-7 statement, given in a separate reply that follows the §10 template, is what approves HG-7.

## 3. The binding text, quoted from SOP-02 (package wording)

Sentences marked **[changed]** were reworded in this package (§8, items 1-12): stale Colab/Drive and gate wording was corrected; the content you approved on 22 October is unchanged except where §7 says otherwise.

**Default rule** (line 5): "Restricted data stay on the workstation: the Docker volumes on `F:` and the BitLocker-protected `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`. CPE-CXR-1 is the only exception, and it is narrow."

**Effective only after HG-7** (line 3) **[changed]**: "CPE-CXR-1 takes effect only when the PI has approved its final dated text at HG-7 against an exact commit and that approval is recorded in a dated row of `protocol/amendments.md` (§4.1)."

**What may go to Modal** (line 13) **[changed]**: "Only PadChest-GR `train` and `validation_select` derived canvases, pseudonymous row keys and allowed labels may go to the single-member Modal workspace `radiukp`, environment `cxr`, volumes `cxr-canvases` and `cxr-runs`. No original release files, reports or other free text, B tables, source identifiers or key maps may leave. The initial HG-9 package contains no `validation_select` content (§4.2, step 4). `validation_select` canvases and keys may go to Modal only after the signed protocol tag and the submitted OSF registration, in a separately approved HG-9 manifest; `validation_select` labels remain sealed until Freeze 1 and move only through the separate S06 label gate (§4.2, step 6). The exact pinned public ResNet-50 ImageNet V2 initializer of the v3ref cell may also go to Modal; it is public and holds no study data."

**What stays local; trunks private** (line 15): "`validation_gate`, `test`, RSNA and MIMIC stay on the workstation. CheXpert images, labels and all derived canvases also stay local. Only verified S05 trunk weights may go to Modal; they and all descendant models are never published or shared. Initial S03 stages the two S05a seed-17 trunks last; later S05b trunks need their verified completion receipts and a separately identified upload package."

**No Colab or Drive** (line 17): "Colab and Drive study use is prohibited. HG-11 lapses; HG-9 covers Modal only. No Drive folder is created. A confirmed-empty existing study folder may be deleted and ledgered; an unexpected nonempty folder is an incident requiring aggregate inventory and PI direction."

**The agreement reading** (line 29) **[changed]**: "Processing derived training canvases in the PI's own Modal workspace is personal research use, not distribution to others. This holds only while the workspace has no other member (SOP-01 §7, step 4) and nothing is shared or published from it. The extension of this reading to the PI's Google account (Colab runtimes and a private Drive folder; decision 35) and the use rule for Colab's AI features (decision 36) are withdrawn and historical; they authorize nothing. This is a governance decision, not a legal determination."

**Preconditions for any transfer** (lines 85 and 87) **[changed]**: line 85 reads "The final dated CPE-CXR-1 text must have PI HG-7 approval on an exact commit, and HG-9 must approve the exact Modal-only package by the SHA-256 of its full manifest (M-28). HG-7 is approved on its own, ahead of HG-8; the initial upload does not wait for the whole A7 text (M-17). Any `validation_select` package also needs the signed protocol tag and the submitted OSF registration, and its own HG-9 approval." Line 87 is the separate HG-9 timing paragraph (summarized in §7, not quoted here); it ends: "[…] Accepted S01 splits and S02 cache/source-partition proof are mandatory. They come from the real S01 and S02 runs, which read only the PI's hash-verified original BIMCV release (the release authority; D-A1) in the pinned container on the workstation, report only aggregates to agents and upload nothing (M-12, M-27). The workspace is private with only the PI as member, credit/retention checks pass, and the launch tree is clean. An amendment draft never authorizes transfer."

**Initial package content and order** (line 94, step 4) **[changed]**: "The initial pre-tag package and dry run contain accepted PadChest `train` inputs first, the exact pinned public ResNet-50 ImageNet V2 initializer for v3ref next, and both verified S05a seed-17 trunks last. Do not read or include `validation_select` content in this initial package or dry run. Only after the signed protocol tag and submitted OSF marker may permitted `validation_select` inputs enter a separately gated, approved manifest; labels retain the separate S06 gate in step 6. The PI approves the actual report hash at HG-9, from a one-page summary: aggregate counts per split and type, total bytes, Modal destinations, the exclusions (no `validation_select` content or labels, no CheXpert images, no sealed partitions), trunks last, and the SHA-256 of the full manifest (M-28); a synthetic fixture is not an approval package."

**Labels** (line 96, step 6): "S06 transfers `validation_select` labels only after Freeze 1 via its separate gated path and an approved manifest. No other sealed outcome is opened." (Code: `src/cxr_audit/cloud/staging.py` line 293 calls `require_partition_access(..., purpose="outcomes")` before any `validation_select` label table is staged.)

**Ledgers** (line 100): "Append every Modal upload, pull, verification, deletion, storage accrual and incident to `cloud/modal_ledger.csv` using its versioned schema. [...] No row keys or source identifiers enter repository evidence. Preserve `cloud/colab_ledger.csv` as historical evidence; no new study transfers or runs there."

**Retention and deletion** (line 104): quoted in §5.

**LLM services** (line 108) **[changed]**: "Never send restricted data, images, per-image tables, row keys or any patient, study or image identifier to any LLM service, Claude included (Claude Code, the Claude app, Claude Science, the API), nor to Colab's built-in AI assistant or any other Gemini or generative AI feature in Colab or Drive (Colab and Drive have no study use under §1; the use rule of decision 36 is historical), translation tools or writing assistants. For MIMIC this is a condition of the PhysioNet DUA (§2.2); for the other cohorts it is this project's rule."

**Incidents** (lines 127-139; steps 1-2 **[changed]**): quoted in §5.

**The same rule in the config** (`configs/v4/cloud.yaml` lines 96-107, unchanged by the package; enforced in code by `src/cxr_audit/cloud/allowlist.py`, `DESTINATIONS = ("modal",)` at line 38):

```yaml
cpe_cxr_1:
  allowed:
    - {dataset: padchest_gr, partitions: [train, validation_select], destinations: [modal], kinds: [canvas, labels, manifest]}
    - {dataset: imagenet, partitions: [resnet50], destinations: [modal], kinds: [weights], constraint: exact_models_yaml_pin}
    - {dataset: pretrained_trunk, partitions: [chexpert_s05], destinations: [modal], kinds: [weights], publication: never}
  never_leave_workstation: [validation_gate, test, rsna, mimic, chexpert]
  mimic: workstation_only_physionet_dua
  chexpert_data_local_only: true
  chexpert_trunk_weights_in_private_modal: true
  chexpert_trunk_weights_in_private_drive: false
  amendment_row: A7-BG-20261018                # draft; HG-7/HG-8/HG-9 remain unapproved
  ledgered: [upload, deletion]
```

(End-of-line comments other than `amendment_row` are omitted here; they are unchanged. The allowlist admits `validation_select` labels as a kind; the time condition "only after Freeze 1" is enforced by the gating call above, not by the allowlist.)

## 4. In plain words: what moves, and what never leaves

**May move to the private Modal workspace `radiukp`, environment `cxr`, volumes `cxr-canvases` / `cxr-runs`, after HG-7 and a manifest-specific HG-9:**

1. PadChest-GR `train`: derived 512² canvases (float32 NPY), pseudonymous HMAC row keys, fold, binary labels/masks and numeric boxes (SOP-02 line 92). This is the first item of the initial package.
2. The exact pinned public ResNet-50 ImageNet V2 initializer for the v3ref cell (public; no study data). Second.
3. The two verified S05a seed-17 CheXpert-pretrained trunks (weights only). Last. Later S05b trunks need their own verified receipts and a separately identified package.
4. Only after the signed tag and submitted OSF registration, in a new HG-9 manifest: `validation_select` canvases and keys. The F-1 two-record design you accepted (draft row A7-BG-20261022-K30) applies: a `validation_read` record before any pixel I/O, then a `validation_upload` record over the actual report.
5. Only after Freeze 1, through the separate S06 gate: `validation_select` labels.
6. Fine-tuned checkpoints, fit records and metrics produced on Modal, held in `cxr-runs` until deletion.

**Never leaves the workstation** (SOP-02 lines 13, 15, 63-76; `cloud.yaml` line 102):

- PadChest-GR original release files (PNGs, master table, grounded-report JSON), report text and any other free text, source identifiers, the HMAC salt and the key-to-row map, all B, A, B̂, S and trace tables.
- PadChest-GR `validation_gate` and `test`, in any form.
- RSNA, in any form. MIMIC and every derivative (PhysioNet DUA; never in any cloud, never to an LLM).
- CheXpert images, labels and 384² canvases.
- Credentials.

**Never anywhere but the workstation and Modal, and never published:** CheXpert-pretrained trunks and every model fine-tuned from them (the paper reports SHA-256 hashes only; SOP-02 line 123).

**No study use at all:** Colab and Google Drive (row A7-BG-20261018; SOP-02 line 17).

**Never to any LLM service** (Claude included): restricted data, images, per-image tables, row keys or identifiers (SOP-02 line 108). Under your standing S01/S02 authorization, agents see aggregates only (M-27).

**Where the uploaded data come from:** your hash-verified original BIMCV PadChest-GR download is the release authority (D-A1, `requests/20261024-1325_PI_acceleration_decisions_FINAL.md` lines 5-13). The real S01 and S02 runs read it only in the pinned container on the workstation (M-12) and upload nothing; "S03 still needs HG-7 and HG-9" (M-27, 1857 FINAL lines 136-137). SOP-02 line 87 now states this.

## 5. Retention, deletion and incidents

**Retention and deletion** (SOP-02 line 104, verbatim): "Apply SOP-01 §3.10 exactly: latest verified resume only while fitting; selected weights, fit record and metrics on completion; per-wave S10 SHA verification and verified F: backup before deleting wave files; after Freeze 2 delete both project volumes and record zero-volume listings in `main` and `cxr`. No cache volumes, deployed apps, schedules, keep-warm/minimum containers, Dicts or Queues. Detached jobs have finite timeouts. Never remove an unrelated volume without its own authorized verified backup. The default $0 spend limit does not stop storage accrual."

SOP-01 §3.10 (lines 202-209) adds: C: and E: share one physical disk and are not a second copy; deletion receipts carry timestamp, bytes, hashes and backup reference; daily ledger reconciliation and the $10 reserve control storage accrual. The config states the same (`cloud.yaml` lines 55-58).

**Incidents** (SOP-02 lines 129-135). An incident is "any of: a forbidden item uploaded; a cloud location shared, link-shared or joined by another member; restricted content sent to an LLM service; a credential exposed; or a ledger gap." The response, in order:

1. "**Stop:** halt running waves (`uvx --from modal==1.6.1 modal app stop --env cxr cxr-train`) and any Colab session found (Colab has no study use)." (line 131)
2. "**Contain:** delete the offending object (`uvx --from modal==1.6.1 modal volume rm --env cxr <volume> <path>`, or, for any historical Drive copy, the Drive file plus the trash). Remove the share or member. For a credential: revoke the Modal token in the dashboard and run `uvx --from modal==1.6.1 modal setup` again; change the PhysioNet password." (line 132)
3. "**Record:** write an `incident` ledger row (what, when, bytes, hash, location) and a dated row in `protocol/amendments.md`. **CPE-CXR-1 is suspended** until that row records the resolution." (line 133)
4. "**Notify:** check the breach-notification terms of the affected agreement and follow them ([TO VERIFY] per agreement; the PI decides whether to contact the data provider)." (line 134)
5. "**Assess exposure:** if a sealed partition was involved, the amendment row states which outcomes may have been exposed, and any affected analysis is labelled post hoc (SOP-04 §5)." (line 135)

**Stanford contingency** (SOP-02 line 139): "If Stanford objects after trunks have been uploaded, stop all cloud waves and within 24 hours delete those trunks and every descendant from Modal and from Drive if any historical copy exists. Record deletion evidence in the ledgers and bring the PI the remaining options. No objection or permission is inferred from silence."

## 6. The HG-9 form you chose (M-28), for reference only

HG-9 is not part of HG-7. You chose its form on 25 October:

> M-28. "One-page summary + manifest hash (Recommended)": "Aggregate counts per split and type, total bytes, Modal destinations, exclusions (no validation_select labels, no CheXpert images, no sealed partitions), trunks last, and the SHA-256 of the full manifest. I approve that exact hash." (1857 FINAL lines 139-140)

SOP-02 line 94 now carries this form. The integrator prepares that page after S01/S02 acceptance and HG-7 (1857 FINAL line 198). The initial package excludes all `validation_select` content, not only its labels (SOP-02 lines 13 and 94); the validation delta needs its own new HG-9 page and hash (decision package `requests/20261022_FREEZE1_A7_PI_DECISION_PACKAGE.md`, step 8).

## 7. Items HG-7 relies on but does not settle

- **M-17 timing: accepted by the integrator, no new question (V-4).** SOP-02 line 85 no longer lists "HG-8 must approve the protocol" among the upload preconditions for the limited initial package. The integrator ruling `reviews/20261026_S1_NORMAL1_and_FREEZE1_V1_V5_Codex_integrator_RULINGS.md` (SHA-256 `4f7f44b0…3090f`), V-4, accepts this reading of M-17 ("The upload no longer waits for the whole A7 text"; M-27 also says "S03 still needs HG-7 and HG-9") and states that "No new PI question is needed to repeat the already explicit M17 choice". The dated record A7-REC-20261026-M17-HG9-TIMING is applied on main `19a094e8` (row SHA-256 `c51822d3…77e22`). It approves no upload, HG-7 or HG-9 output, spending or `validation_select` content; every `validation_select` package still needs the signed tag, the submitted OSF registration and its own HG-9. The verifier's chronology changed only through Stream 2's separately reviewed narrow F-1 correction, merged with that row in `19a094e8`. The earlier CONFIRM slot in §10 is withdrawn for that reason. Note: the $200 cap becomes final only with HG-8, while an upload starts storage accrual under the $0 spend limit and your credits.
- **[OPEN: breach-notification terms]** SOP-02 line 134 leaves each agreement's notification terms "[TO VERIFY]". HG-7 can be approved with that marker kept; you decide any contact with a provider if an incident occurs. No terms are invented here.
- **[OPEN: Stanford reply]** The request to Stanford AIMI (sent 14 October) has no recorded reply; the trunk upload does not wait for it (SOP-02 line 47), and the contingency above applies.
- **[OPEN: dated row for the 25 October wording]** SOP-02 lines 3, 85, 87 and 94 cite M-17, M-27 and M-28. Whether these wording changes have their own dated row or go with the final HG-7 row is the integrator's call. The line-85 timing, with the line-87 HG-9 timing paragraph, is now carried by the row A7-REC-20261026-M17-HG9-TIMING, applied on main `19a094e8`; lines 3 and 94 stay open on this point.
- The `cloud.yaml` `amendment_row` comment changes only after the final HG-7 (row A7-BG-20261022-K01). Proposed text: §8, item 15.

## 8. Stale or inconsistent text, and the replacements

Items 1-12 are **made in this package** in SOP-02 (wording only; diff `SOP-02_DATA_GOVERNANCE.md.diff`). Each shows the wording before the package (at `fd29715`) and cites the package line. Items 13-25 are in files the package does not change for HG-7; items 13-24 are proposals only, and item 25 (SPEC, HG-8 text) is now made as stated there.

**SOP-02 (made in this package)**

1. Line 3, Authority. Before: "as amended by decisions 31 (CheXpert stays local), 32 (volume retention), 35 (Colab L4 runtimes and the private Drive folder) and 36 (the use rule for Colab's AI features), and the agreements quoted in §2. CPE-CXR-1 takes effect only when its dated row is in `protocol/amendments.md` (§4.1)." Now: decisions 35/36 marked withdrawn by A7-BG-20261018; adds A7-BG-20261022-K01 and M-17/M-27/M-28; effect requires final HG-7 on an exact commit plus its dated row (quoted in §3). Authority: rows A7-BG-20261018 and A7-BG-20261022-K01 ("Final HG-7 approval is still given on the exact final commit"); M-17.
2. Line 7. Before: "The proposed $200 cumulative cap awaits explicit PI confirmation at HG-8. [...] stream 3 is supplying the matching hardware amendment." Now: "The PI chose the $200 cumulative cap on 22 October (A7-BG-20261022-K21); it becomes final with HG-8. [...] the matching hardware amendment is the 18 October S08-on-Modal row with A7-SCI-20261022-K02." Authority: row A7-BG-20261022-K21; the 2026-10-18 row "S08 on the Modal L40S; hardware bridge struck"; row A7-SCI-20261022-K02.
3. Line 11, heading. Before: "[A7-BG-20261018, pending HG-7/HG-8]". Now: "[A7-BG-20261018; A7-BG-20261022-K01; final HG-7 pending]". Authority: M-17; row A7-BG-20261022-K01.
4. Line 13. Before: "No original release files, reports, B tables, source identifiers or key maps may leave. `validation_select` labels remain sealed until Freeze 1 and are excluded from the initial HG-9 upload." This excluded only labels, while line 94 excludes all `validation_select` content; it also omitted free text and the ImageNet initializer allowed by `cloud.yaml` line 99. Now: quoted in §3. Authority: SOP-02 line 94; rows A7-BG-20261022-K01 ("the separately post-Freeze-1 validation_select package") and A7-BG-20261022-K30; decision package step 8; CLAUDE.md "Sealing" (line 82).
5. Line 29, §2.1 PI reading. Before: "(ADR-0004 decisions 10 and 35) [...] or in the PI's own Google account (Colab runtimes and the private Drive folder) [...] the Drive folder is shared with nobody (SOP-01 §7, step 6), no generative AI feature of Colab or Drive is invoked [...] (the use rule of §1; decision 36)". §1 no longer contains a use rule. Now: Modal-only reading (quoted in §3). Authority: row A7-BG-20261018; SPEC §12.5 "Basis" bullet (`SPECIFICATION.md` line 1542); the 2026-10-14 row "Cloud processing exception CPE-CXR-1 (ADR-0004 decision 10; D30)" ("not a legal determination"); SOP-01 §7 "Steps 5–6. Lapsed."
6. Line 47, §2.3. Before: "in the private, single-member Modal workspace, and since decision 35 in the private Drive folder, for fine-tuning". Now: "in the private, single-member Modal workspace only (late-18-October PI; A7-BG-20261018) for fine-tuning". Authority: SPEC §12.5 CheXpert bullet (`SPECIFICATION.md` line 1541); `cloud.yaml` line 105.
7. Line 55, §2.4 table. Before: "trunk weights to Modal and the Drive folder, never published". Now: "trunk weights to the private Modal workspace only, never published". Authority: as 6.
8. Lines 65-66, §3 matrix. Before: an unconditional "✅" in the Modal cell for `validation_select` canvases and keys, and "✅ only after Freeze 1" for its labels. Now: "✅ only after the protocol tag and OSF registration, in a separately approved HG-9 manifest" and "✅ only after Freeze 1, through the S06 label gate". Authority: as 4.
9. Line 85, §4.1. Before: "The final dated CPE-CXR-1 text must have PI HG-7 approval, HG-8 must approve the protocol, and HG-9 must name the exact Modal-only package. Accepted S01 splits and S02 cache/source-partition proof are mandatory." Now: quoted in §3. Authority: M-12, M-17, M-27, M-28 (1857 FINAL lines 79-80, 98-99, 136-140); D-A1 (1325 FINAL lines 5-13). The M-17 timing is accepted under integrator ruling V-4 and recorded in the row A7-REC-20261026-M17-HG9-TIMING, applied on main `19a094e8` (see §7); no §10 confirmation is asked.
10. Line 94, step 4. Before: "The PI approves the actual report hash at HG-9; a synthetic fixture is not an approval package." Now: adds the one-page M-28 form (quoted in §3). Authority: M-28.
11. Line 108, §7. Before: "(never invoked on the Drive folder, its files or the study notebooks, under the use rule of §1; decisions 35 and 36)". Now: "(Colab and Drive have no study use under §1; the use rule of decision 36 is historical)". Authority: row A7-BG-20261018; SOP-01 §4.
12. Lines 131-132, §9. Before: "and Colab sessions." and "or the Drive file plus the trash)". Now: "and any Colab session found (Colab has no study use)." and "or, for any historical Drive copy, the Drive file plus the trash)". Authority: row A7-BG-20261018; SOP-02 line 17.

**`configs/v4/cloud.yaml` (comments only; proposals, not edited)**

13. Lines 1-2. "decisions 10-12, 31, 32 and 35" and "and colab.py" describe the withdrawn Colab route. Proposed line 1: "(ADR-0004 decisions 10-12, 31 and 32; decision 35 withdrawn by A7-BG-20261018; annex \"Cloud names\")". Keep "colab.py" on line 2 only if that module still reads this file (integrator to check).
14. Line 96 comment "decisions 10, 31 and 35 (D30, D49, D53)" → "decisions 10 and 31 (D30, D49); D53 Colab/Drive withdrawn by A7-BG-20261018; the policy itself is code: src/cxr_audit/cloud/allowlist.py".
15. Line 106 comment, to change only after the final HG-7 (row A7-BG-20261022-K01): "A7-BG-20261018; A7-BG-20261022-K01; HG-7 approved [PI date] on [commit]; HG-8/HG-9 separate". The bracketed values come from your approval record, never before.
16. Line 107 `ledgered: [upload, deletion]` is narrower than SOP-02 line 100 (upload, pull, verification, deletion, storage accrual, incident). No code reads this key. It is a value, not a comment: flagged for the integrator, not changed.

**`docs/knowledge_base/00_SESSION_START.md`**

17. Line 114, HG-7 row. "CPE-CXR-1 amendment rows, including Colab/Drive (2026-10-14 and 2026-10-16) and the Colab use rule (2026-10-17, decision 36)" → "Final dated CPE-CXR-1 text (SOP-02 and `cloud.yaml` `cpe_cxr_1`; Modal only; A7-BG-20261018, A7-BG-20261022-K01); approved separately from HG-8 (PI 25 Oct, M-17)". The status cell stays "open" until your record exists.
18. Line 110, HG-3 (Colab compute units), and line 111, HG-4 (Drive folder, Colab AI use rule): add "LAPSED under late-18-Oct PI decision (A7-BG-20261018): no Colab/Drive study use; historical only", matching the HG-11 row (line 119).
19. Line 116, HG-8. "(now through decision 36, including the PI-proposed hardware bridge)" and "four bridge fits retained" are stale (bridge struck: the 2026-10-18 row "S08 on the Modal L40S; hardware bridge struck" and A7-SCI-20261022-K02). Proposed: "PI review of SPEC 4.0.0, ADR-0004 and every A7 row, including the final $200 cap (A7-BG-20261022-K21); bridge struck (S08 on Modal L40S)"; status "open; sitting planned 28 Oct (M-20)".
20. Line 117, HG-9: add "Initial package and validation delta are separate approvals; each by a one-page aggregate summary and the SHA-256 of the full manifest (M-28)."

**`docs/knowledge_base/01_PI_ACTION_PLAN.md` §A7**

21. Line 149, heading "One final protocol/governance decision (HG-7, HG-8)" → "Protocol decision (HG-8), with HG-7 approved separately and earlier (M-17) and HG-9 when ready".
22. Line 151, "the draft $200 cap still needs the PI's A7 confirmation" → "the PI chose the $200 cap on 22 October (A7-BG-20261022-K21); it is final with HG-8".
23. Lines 159-173, the combined record with an "HG-7:" line: add "HG-7 is recorded separately (HG-7 approval record); enter its date and commit here for reference."

**CLAUDE.md and SPEC (not HG-7 text; for the integrator and the HG-8 reconciliation)**

24. CLAUDE.md line 77, "Initial HG-9 staging excludes validation_select labels" → "Initial HG-9 staging excludes all validation_select content; validation_select canvases and keys go only in a separately approved post-tag/OSF HG-9 manifest, and its labels remain sealed until Freeze 1."
25. `SPECIFICATION.md` line 146, D30, said "volumes deleted after publication or on PI request" and "since D53 the locations also include Colab L4 runtimes and the private Drive folder `MyDrive/cxr-audit/`" without the current qualification. **Made in the package successor of `8197ab0`** (integrator review 20261027-0241, R-5; editorial record A7-EC-20261025-FREEZE1): the old D30 text is kept as history and followed by a bracketed annotation (the D53 Colab L4/private Drive extension withdrawn by the late-18-October allocation, A7-BG-20261018; Modal-only current governance; retention and deletion per the registered rule of §12.5 and §15.3, per-wave verified F: backup before deletion and both volumes deleted after Freeze 2; no new permission). Line 1529 (§12.5 table) now adds to its Modal cell that `validation_select` content goes only after the signed tag and the OSF registration, in its own approved HG-9 manifest, as "Seals and first transfer" of the same section already states. No value or policy changes. Both are HG-8 text.

## 9. How to give the decision

Read this document and, if you wish, SOP-02 and `cloud.yaml` at the exact commit the integrator gives you. Reply with the statement in §10 or with corrections. No command writes an approval; the integrator records your exact words afterwards (decision package line 24).

## 10. HG-7 approval record template (for a separate reply; this document stays unfilled)

The template below is used outside this document. Your filled record is a separate, detached reply and approval receipt: it names the exact commit and tree and the SHA-256 of this document **as read**, of SOP-02 and of `configs/v4/cloud.yaml` at that commit, and root files it in coordination as its own record. It is never written into this file: inserting it would change the bytes whose digest it names, and the earlier digest would then no longer identify the text you approved. The `[PI]` slots below therefore stay unfilled in the tracked file.

```text
Gate: HG-7, final dated CPE-CXR-1 text
PI name: [PI]
Decision date, time and time zone: [PI]
Exact commit approved (40-hex, supplied by the integrator): [PI]
SHA-256 of docs/protocols/SOP-02_DATA_GOVERNANCE.md at that commit: [PI]
SHA-256 of configs/v4/cloud.yaml at that commit: [PI]
SHA-256 of this HG-7 document as read: [PI]
Decision: APPROVE / CHANGES REQUIRED: [PI]
Conditions or corrections: [PI]
Statement or signature reference (verbatim): [PI]
This record does not approve HG-8, HG-9, any upload, the tag or the OSF registration.
```
