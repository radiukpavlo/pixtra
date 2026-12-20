# SOP-02: Data governance and the cloud-processing exception CPE-CXR-1

**Scope.** Which data may be stored or processed where, how the permitted uploads happen, how they are recorded and deleted, what to do when something goes wrong, and the rules for LLM services. **Authority:** [ADR-0004](../adr/0004-v4-semantic-ready-network-and-cloud-compute.md) decision 10 (CPE-CXR-1) as amended by decisions 31 (CheXpert stays local) and 32 (volume retention), by the late-18-October PI allocation (A7-BG-20261018), which withdrew the Colab/Drive extension of decisions 35 and 36 (now historical only), by the PI's answers of 22 October (A7-BG-20261022-K01) and by the PI's decisions of 25 October (M-17, M-27, M-28), and the agreements quoted in §2. CPE-CXR-1 takes effect only when the PI has approved its final dated text at HG-7 against an exact commit and that approval is recorded in a dated row of `protocol/amendments.md` (§4.1). Compute settings are in [SOP-01](SOP-01_COMPUTE.md).

**Default rule.** Restricted data stay on the workstation: the Docker volumes on `F:` and the BitLocker-protected `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`. CPE-CXR-1 is the only exception, and it is narrow.

**Late-18-October PI allocation, draft for the single A7 approval (A7-BG-20261018).** All study cloud work uses Modal L40S, including S08; the hardware bridge is removed. Colab and Drive hold no study data and run no study work; HG-11 lapses and HG-9 covers Modal only. The PI chose the $200 cumulative cap on 22 October (A7-BG-20261022-K21); it becomes final with HG-8. No upload, gate approval or billing-limit change is implied. Earlier platform statements below are superseded where they conflict; the matching hardware amendment is the 18 October S08-on-Modal row with A7-SCI-20261022-K02.

---

## 1. What CPE-CXR-1 permits [A7-BG-20261018; A7-BG-20261022-K01; final HG-7 pending]

Only PadChest-GR `train` and `validation_select` derived canvases, pseudonymous row keys and allowed labels may go to the single-member Modal workspace `radiukp`, environment `cxr`, volumes `cxr-canvases` and `cxr-runs`. No original release files, reports or other free text, B tables, source identifiers or key maps may leave. The initial HG-9 package contains no `validation_select` content (§4.2, step 4). `validation_select` canvases and keys may go to Modal only after the signed protocol tag and the submitted OSF registration, in a separately approved HG-9 manifest; `validation_select` labels remain sealed until Freeze 1 and move only through the separate S06 label gate (§4.2, step 6). The exact pinned public ResNet-50 ImageNet V2 initializer of the v3ref cell may also go to Modal; it is public and holds no study data.

`validation_gate`, `test`, RSNA and MIMIC stay on the workstation. CheXpert images, labels and all derived canvases also stay local. Only verified S05 trunk weights may go to Modal; they and all descendant models are never published or shared. Initial S03 stages the two S05a seed-17 trunks last; later S05b trunks need their verified completion receipts and a separately identified upload package.

Colab and Drive study use is prohibited. HG-11 lapses; HG-9 covers Modal only. No Drive folder is created. A confirmed-empty existing study folder may be deleted and ledgered; an unexpected nonempty folder is an incident requiring aggregate inventory and PI direction. Historical agreement excerpts in §2 are retained verbatim and do not authorize the superseded Drive route.

## 2. Agreement excerpts

### 2.1 PadChest Research Use Agreement [verified 2026-10-14]

- Clause 4: "You may make a verbatim copy of the PadChest Dataset for personal, research use".
- Clause 5: "YOU MAY NOT DISTRIBUTE, PUBLISH, OR REPRODUCE A COPY … to others without specific prior written permission".
- Clause 6: do not share the download link outside the organization.
- Clause 7: no derivative works except as clause 2 allows.
- There is no clause on storage location or cloud services.

**Reading adopted by the PI (ADR-0004 decision 10; Modal only since A7-BG-20261018).** Processing derived training canvases in the PI's own Modal workspace is personal research use, not distribution to others. This holds only while the workspace has no other member (SOP-01 §7, step 4) and nothing is shared or published from it. The extension of this reading to the PI's Google account (Colab runtimes and a private Drive folder; decision 35) and the use rule for Colab's AI features (decision 36) are withdrawn and historical; they authorize nothing. This is a governance decision, not a legal determination. Copies of the agreement are in `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\licenses_and_access\`.

### 2.2 PhysioNet (MIMIC family) [verified 2026-10-14]

- MIMIC-CXR-JPG 2.1.0 is available by `wget` to credentialed users who sign the DUA, under the PhysioNet Credentialed Health Data License 1.5.0. The same licence covers MIMIC-CXR 2.1.0, Chest ImaGenome 1.0.0 and MS-CXR 1.1.0.
- PhysioNet notice of 24 September 2025: the Credentialed DUA "explicitly prohibits sharing access to the data with third parties, including sending it through APIs or using it on online platforms"; "MIMIC data must not be stored or retained by third-party LLM services"; "If a service's data handling practices are unclear or cannot be fully verified, do not use the service."

Consequence: MIMIC data and every derivative stay on the workstation. No cloud tier and no LLM service ever receives them (SOP-03).

### 2.3 CheXpert Research Use Agreement [read 2026-10-14; ADR decision 31]

- The Stanford AIMI portal (https://aimi.stanford.edu/datasets/chexpert-chest-x-rays) offers only the full CheXpert-v1.0 release (listed as `CheXpert-v1.0.zip`, 471 GB; delivered as an Azure container of four batch zips plus label files, kept read-only in `__PIXTRA_DRIVE_ROOT_4EAC808749FA__\cxr-chexpert`; ADR decision 33); `CheXpert-v1.0-small` is no longer distributed. Dataset DOI 10.71718/y7pj-4v93.
- Downloaded on 14–15 October 2026 and verified on 15 October 2026: every byte hashed and every zip member's CRC-32 checked (`scripts/data/verify_chexpert_release.py`, which outputs aggregates only). The receipt and the SHA-256 list are in `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\acquisition\manifests\`, the hashes are pinned in `configs/v4/pretraining.yaml`, and the container sees the release read-only at `/chexpert`.
- The agreement allows "a verbatim copy … for personal, non-commercial research use".
- It forbids distributing, publishing or reproducing the data to others, and sharing the download link.
- "You must not modify … or create derivative works".
- It does not mention cloud services or model weights.

**Reading adopted by the PI (ADR-0004 decision 31).** CheXpert images and the canvases derived from them stay on the workstation. The trained trunk weights are not the Dataset, and keeping them in the private, single-member Modal workspace only (late-18-October PI; A7-BG-20261018) for fine-tuning is personal research use; they are uploaded without waiting for Stanford. An email to Stanford AIMI (__PIXTRA_CONTACT_C38CB8335607__) asks for written confirmation, for the record; its reply is archived in `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\licenses_and_access\chexpert\` when it arrives. The weights, and every model fine-tuned from them, are never published or shared; the paper reports only their SHA-256 hashes.

### 2.4 Other sources

| Source | Terms | Consequence |
|---|---|---|
| RSNA Pneumonia Detection Challenge (2018) | Research and commercial use with attribution | Permissive, but RSNA is a sealed external cohort, so it stays on the workstation by ADR-0004 |
| CheXmask 1.0.0 | CC BY 4.0 | Open with attribution; not uploaded (not needed in the cloud). Per-image tables joined to a cohort inherit that cohort's rule |
| CheXpert-v1.0 (Stanford AIMI) | Stanford AIMI Research Use Agreement, read 2026-10-14 | §2.3: images and canvases workstation-only; trunk weights to the private Modal workspace only, never published |

## 3. Dataset × partition × location matrix

✅ allowed. ❌ forbidden. "WS" is the workstation (Docker volumes, `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`). "LLM" means any LLM service, Claude Code and Claude Science included (§7).

| Data | WS | Modal `cxr-canvases` / `cxr-runs` | Colab/Drive (lapsed; no study use) | LLM | Git repository | Publication |
|---|---|---|---|---|---|---|
| PadChest-GR original release files (PNGs, master table, grounded-report JSON) | ✅ | ❌ | ❌ no study use | ❌ | ❌ | ❌ |
| PadChest-GR `train`: derived 512² canvases, pseudonymous keys, labels | ✅ | ✅ (CPE-CXR-1) | ❌ no study use | ❌ | ❌ | ❌ |
| PadChest-GR `validation_select`: derived canvases and keys | ✅ | ✅ only after the protocol tag and OSF registration, in a separately approved HG-9 manifest | ❌ no study use | ❌ | ❌ | ❌ |
| PadChest-GR `validation_select`: labels | ✅ after Freeze 1 | ✅ only after Freeze 1, through the S06 label gate | ❌ no study use | ❌ | ❌ | ❌ |
| PadChest-GR `validation_gate`, `test`: anything | ✅ | ❌ | ❌ no study use | ❌ | ❌ | aggregates only |
| PadChest-GR per-image tables (B, A, B̂, S, traces), any partition | ✅ | ❌ | ❌ no study use | ❌ | ❌ | per agreement (§8) |
| RSNA: release files and every derivative | ✅ | ❌ | ❌ no study use | ❌ | ❌ | aggregates only |
| MIMIC family (JPG, reports, ImaGenome, MS-CXR, MIMIC-IV) and every derivative | ✅ | ❌ | ❌ no study use | ❌ | ❌ | aggregates only |
| CheXpert release files, labels and 384² canvases | ✅ | ❌ | ❌ no study use | ❌ | ❌ | ❌ |
| CheXpert-pretrained trunk weights | ✅ | ✅ `cxr-canvases` (decision 31) | ❌ no study use | ❌ | ❌ | ❌ (SHA-256 hashes only) |
| CheXmask original CSVs | ✅ | ❌ | ❌ no study use | ❌ | ❌ | attribution (CC BY 4.0) |
| Fine-tuned checkpoints and fit records | ✅ | ✅ `cxr-runs` until deletion | ❌ no study use | aggregate fields only | ❌ | ❌ for models fine-tuned from CheXpert-pretrained weights (hashes only); otherwise PI decision under §8 |
| Pseudonymous-key salt and key-to-row map | ✅ | ❌ | ❌ no study use | ❌ | ❌ | ❌ |
| Credentials (Modal token, PhysioNet netrc, B2DROP link) | ✅ (`__PIXTRA_USER_PROFILE_VARIABLE_649FF648DD2E__\.modal.toml`, `/cache/secrets`) | ❌ | ❌ no study use | ❌ | ❌ | ❌ |
| Synthetic tensors and fixtures | ✅ | ✅ | ❌ no study use | ✅ | ✅ | ✅ |
| Code, configs, registry, SOPs, ledgers, aggregate metrics, figures | ✅ | ✅ | ❌ no study use | ✅ | ✅ | ✅ |


## 4. Upload procedure (S03 `cloud-stage`)

### 4.1 Preconditions

The final dated CPE-CXR-1 text must have PI HG-7 approval on an exact commit, and HG-9 must approve the exact Modal-only package by the SHA-256 of its full manifest (M-28). HG-7 is approved on its own, ahead of HG-8; the initial upload does not wait for the whole A7 text (M-17). Any `validation_select` package also needs the signed protocol tag and the submitted OSF registration, and its own HG-9 approval.

**HG-9 timing (accepted M-17 reading; integrator ruling V-4, 26 October 2026; dated record A7-REC-20261026-M17-HG9-TIMING, applied on main `19a094e8` as row `c51822d3`).** The genuine signed `initial_upload` HG-9 approval of the limited initial package (§4.2, step 4: no `validation_select` content) may be issued before the OSF submission. Every `validation_read` and `validation_upload` approval, and every validation endpoint, still requires the genuine signed tag and OSF chain (SOP-04 §1.6, step 7). No initial approval is validation access or a route to `validation_select`, and no duplicate PI `initial_upload` signature is made to work around the verifier's chronology. This timing approves no upload, HG-7 or HG-9 output, spending or `validation_select` content, and waives no policy. The verifier implements this chronology since main `19a094e8` (Stream 2's F1 correction; `src/cxr_audit/provenance/freeze_evidence.py` on `19a094e8`, line 864, `PRE_OSF_SCOPES`, and lines 1162–1167): only `initial_upload` approvals may be issued before the OSF submission, every `validation_read` and `validation_upload` approval must be issued at or after it, and the in-force `initial_upload` must not be issued after the in-force `validation_read`. Accepted S01 splits and S02 cache/source-partition proof are mandatory. They come from the real S01 and S02 runs, which read only the PI's hash-verified original BIMCV release (the release authority; D-A1) in the pinned container on the workstation, report only aggregates to agents and upload nothing (M-12, M-27). The workspace is private with only the PI as member, credit/retention checks pass, and the launch tree is clean. An amendment draft never authorizes transfer.

### 4.2 Steps

1. Derive inputs locally through the stage CLI. Preserve source identifiers and the HMAC-SHA256 secret/key map only on the workstation. Never expose these to an LLM.
2. Prepare typed NPY float32 `N x 512 x 512` canvases in [0, 1], and CSV/Parquet transfer tables with pseudonymous upload keys, partition, shard index, offset and declared shape/dtype. Training tables may additionally carry fold, binary labels/masks and numeric boxes; initial `validation_select` tables contain no labels. Cross-check every shard offset and partition against accepted local S01/S02 evidence. JSON transport descriptors are generated from validated fields, not accepted as unchecked payloads.
3. The code allowlist permits Modal only and rejects sealed datasets, original images, CheXpert data, free text, undeclared fields, object arrays, nonfinite/out-of-range values and trailing array payload. Trunk bytes and hashes must match verified S05a receipts.
4. Run `cloud-stage --dry-run` through the CLI. Save aggregate file counts, bytes, SHA-256, exact Modal destinations and dated storage projection. The initial pre-tag package and dry run contain accepted PadChest `train` inputs first, the exact pinned public ResNet-50 ImageNet V2 initializer for v3ref next, and both verified S05a seed-17 trunks last. Do not read or include `validation_select` content in this initial package or dry run. Only after the signed protocol tag and submitted OSF marker may permitted `validation_select` inputs enter a separately gated, approved manifest; labels retain the separate S06 gate in step 6. The PI approves the actual report hash at HG-9, from a one-page summary: aggregate counts per split and type, total bytes, Modal destinations, the exclusions (no `validation_select` content or labels, no CheXpert images, no sealed partitions), trunks last, and the SHA-256 of the full manifest (M-28); a synthetic fixture is not an approval package.
5. Only after approval, the reviewed transport implementation records each upload and verifies remote size/hash and read-back before any cloud stage consumes it. The current dry-run implementation performs no transfers; a report marked `DRAFT_HG9_BLOCKED` is not launch authority.
6. S06 transfers `validation_select` labels only after Freeze 1 via its separate gated path and an approved manifest. No other sealed outcome is opened.

## 5. Ledgers

Append every Modal upload, pull, verification, deletion, storage accrual and incident to `cloud/modal_ledger.csv` using its versioned schema. Link aggregate sidecars for fields absent from the CSV: time, run/wave, environment/volume, relative destination, bytes, SHA-256, data class, code commit and operator. No row keys or source identifiers enter repository evidence. Preserve `cloud/colab_ledger.csv` as historical evidence; no new study transfers or runs there.

## 6. Retention and deletion [A7-BG-20261018]

Apply SOP-01 §3.10 exactly: latest verified resume only while fitting; selected weights, fit record and metrics on completion; per-wave S10 SHA verification and verified F: backup before deleting wave files; after Freeze 2 delete both project volumes and record zero-volume listings in `main` and `cxr`. No cache volumes, deployed apps, schedules, keep-warm/minimum containers, Dicts or Queues. Detached jobs have finite timeouts. Never remove an unrelated volume without its own authorized verified backup. The default $0 spend limit does not stop storage accrual.

## 7. LLM services and Claude

**Rule.** Never send restricted data, images, per-image tables, row keys or any patient, study or image identifier to any LLM service, Claude included (Claude Code, the Claude app, Claude Science, the API), nor to Colab's built-in AI assistant or any other Gemini or generative AI feature in Colab or Drive (Colab and Drive have no study use under §1; the use rule of decision 36 is historical), translation tools or writing assistants. For MIMIC this is a condition of the PhysioNet DUA (§2.2); for the other cohorts it is this project's rule.

**What agents do.** Agents work on code, configurations, registry files, synthetic fixtures, ledgers and aggregate outputs only. In practice:

- They never open, print, `cat`, `head`, or read with an editor tool any file under `data/`, the Docker volumes, `/cache`, the per-image tables in `artifacts/`, or the data folders of `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`.
- They run only commands whose output is aggregate: counts, hashes, schemas, summary metrics, exit codes. Stage code logs aggregates, never row values or keys.
- They never view or render radiograph pixels.
- They never run the credential commands (`scripts/data/set_secret.sh` store kinds) or read secret files.

**Claude Science.** It may be granted only read-only folders that hold aggregate or exported results. It never gets the repository's `data/`, the Docker volumes, `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive` or any per-image table. Its file contents are sent to Anthropic without zero-data-retention, so the same rule applies to it as to any LLM service.

## 8. Publication and sharing

- **Public:** code, configs, registry, synthetic fixtures, transition operators, thresholds, rulebooks, aggregate metrics and figures. These hold no per-patient content.
- **Per-image tables and derived data:** governed by each agreement. PadChest RUA: no sharing (clause 5). RSNA: attribution, no re-identification. PhysioNet: no redistribution. CheXmask: CC BY 4.0 with attribution. CheXpert: nothing is shared; images and canvases stay on the workstation (§2.3).
- **Trained weights:** CheXpert-pretrained weights, and every model fine-tuned from them, are never published or shared; the paper reports only their SHA-256 hashes [ADR decision 31]. Other trained weights (the reference cell `rn50_gap_v3ref`, the detector) are published only where every agreement involved permits it; a PI decision at S20.
- **Images:** no radiograph pixels in any public artifact. The PI's decision of 30 September 2026 allows at most six ID-free per-case audit traces without pixels in a publication figure.
- **Rulebook example traces:** ADR-0004 decision 21 publishes one example case trace per rule, without identifiers. These traces are text (predicate values, the fired rule and the route), never pixels or row keys. Whether the six-trace limit above also applies to the rulebook files is a PI decision [TO VERIFY before S20].

## 9. Incidents

An incident is any of: a forbidden item uploaded; a cloud location shared, link-shared or joined by another member; restricted content sent to an LLM service; a credential exposed; or a ledger gap.

1. **Stop:** halt running waves (`uvx --from modal==1.6.1 modal app stop --env cxr cxr-train`) and any Colab session found (Colab has no study use).
2. **Contain:** delete the offending object (`uvx --from modal==1.6.1 modal volume rm --env cxr <volume> <path>`, or, for any historical Drive copy, the Drive file plus the trash). Remove the share or member. For a credential: revoke the Modal token in the dashboard and run `uvx --from modal==1.6.1 modal setup` again; change the PhysioNet password.
3. **Record:** write an `incident` ledger row (what, when, bytes, hash, location) and a dated row in `protocol/amendments.md`. **CPE-CXR-1 is suspended** until that row records the resolution.
4. **Notify:** check the breach-notification terms of the affected agreement and follow them ([TO VERIFY] per agreement; the PI decides whether to contact the data provider).
5. **Assess exposure:** if a sealed partition was involved, the amendment row states which outcomes may have been exposed, and any affected analysis is labelled post hoc (SOP-04 §5).

### Stanford follow-up contingency (PI, 18 October)

Record any reply the PI reports without inventing permission. If Stanford objects after trunks have been uploaded, stop all cloud waves and within 24 hours delete those trunks and every descendant from Modal and from Drive if any historical copy exists. Record deletion evidence in the ledgers and bring the PI the remaining options. No objection or permission is inferred from silence.
