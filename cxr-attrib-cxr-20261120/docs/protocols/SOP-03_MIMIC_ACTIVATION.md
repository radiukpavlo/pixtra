# SOP-03: MIMIC activation, from credential approval to frozen inference

**Scope.** Reactivating the deferred external cohort B (MIMIC-CXR-JPG 2.1.0 images, MIMIC-CXR 2.1.0 reports, Chest ImaGenome 1.0.0, MS-CXR 1.1.0, and MIMIC-IV only if the age decision needs it) and running stage S18. **Authority:** [ADR-0004](../adr/0004-v4-semantic-ready-network-and-cloud-compute.md) decision 13, and the SPEC 4.0.0 section on the deferred external cohort B (MIMIC family), which keeps every pre-registered MIMIC provision. Acquisition details are in `docs/DATA_ACQUISITION_AGENTS_PROMPT.md`; this SOP orders the steps and adds the v4 conditions.

## 0. Rules that never bend

- **Workstation only.** MIMIC data and every derivative (labels, reports, scene graphs, boxes, canvases, latents, per-image tables, identifiers) are stored and processed only on the workstation: the Docker volumes and `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`. Never Modal, Colab, Drive, any other cloud, or any LLM service. **Why:** the PhysioNet Credentialed DUA "explicitly prohibits sharing access to the data with third parties, including sending it through APIs or using it on online platforms", and PhysioNet's notice of 24 September 2025 adds that "MIMIC data must not be stored or retained by third-party LLM services" and "If a service's data handling practices are unclear or cannot be fully verified, do not use the service" [verified 2026-10-14]. See SOP-02 §2.2 and §7.
- **Frozen bundles only.** S18 uses the 20 full-train encoders and the audit bundle of Freeze 3. Nothing is refitted, recalibrated, re-thresholded, re-selected or re-ruled on MIMIC.
- **Label-blind sample.** The 2,000-patient manifest is drawn, hashed and committed before any label, report text or derivative is downloaded. The scripts enforce this order; never bypass them.
- **Cut-off (ADR-0004 decision 28).** PhysioNet credentialing and the signed agreements for all four projects must arrive by **6 November 2026**, and S18 must finish before the results freeze (S19) of the submission (target 30 November 2026). Otherwise MIMIC is reported as `BLOCKED_DATA_ACCESS` with every MIMIC estimand `NE` in this paper, and it moves to a follow-up paper as a dated, unpooled extension under the same rules (§6). The choice depends on dates only, never on results.
- **Status 18 October 2026 (D55; SPEC §4.6).** MIMIC has moved to the follow-up paper now (`BLOCKED_DATA_ACCESS`; the PI's PhysioNet application is under review). No S18 code is written meanwhile. If access is archived by 6 November 2026, the PI may return MIMIC to this paper by a dated amendment, provided S18 can finish before S19; this procedure then applies unchanged.

**20 October reactivation (supersedes the deferred-access status below).** The PI returned MIMIC to this paper with adult eligibility `MIMIC-IV 3.1 anchor_age > 18` before hashing. Credentialing approval (19 October), CITI approval (20 October) and all five signed DUAs are PI-attested; five local PDF files were inventoried and hashed. The saved access matrix verifies HTTP 206 / OK for all five PhysioNet resources. First all-OK probe: 20 October 20:35:33 Kyiv (+03), using file write time and the PI's report that the probe ran immediately before saving. This meets the 6 November access cut-off. Receipt: `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/evidence/20261020_mimic_access_reactivation.json`. Cohort configuration records `mimic:{subject_id}` and adult linkage; `/archive/acquisition/decisions.env` sets `MIMIC_AGE=yes` and `MIMICIV_VERSION=3.1`. The earlier index started without that file and exited 1 with HTTP 403/429; its evidence is preserved and it is not completed acquisition. The PI will rerun index. Sampling has not been run or frozen by this work. All workstation-only, label-blind sample-before-labels, complete frozen encoders/crosswalk/Freeze 3 and S18-before-S19 requirements remain. No analysis result, overall protocol approval or upload permission is granted.

## 1. Ready before access (no MIMIC data needed)

| Item | State to reach | Where |
|---|---|---|
| MIMIC pipeline (B-table adapter, sample reader, S18 stage) | built and tested on synthetic fixtures | `src/cxr_audit/`, `tests/` |
| MIMIC semantic crosswalk | completed from the public documentation (`configs/source_bindings/mimic.json`) and **frozen before RSNA is unblinded**, i.e. inside Freeze 3 | `configs/`, `FROZEN.json` |
| CheXmask `OriginalResolution/MIMIC-CXR-JPG.csv` | already acquired and checksum-verified | `cxr_data` volume |
| Acquisition tooling | `scripts/data/acquire.sh` (`index`, `sample`, `mimic`), `scripts/data/mimic_sample.py`, `scripts/data/probe_access.sh` | `scripts/data/` |

A verify-on-mount finding may only **block** a crosswalk feature, never add or remap one.

## 2. PI steps: credential, agreements, records

Do these in order. Browser steps first, then PowerShell commands at `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray`.

**Step 1. Credentialing.** Wait for PhysioNet's e-mail that your credentialing is approved. The CITI certificates are in `docs/certificates/`. ⛔ If PhysioNet asks for anything else, stop and paste the request.

**Step 2. Sign the four data use agreements (browser).** For each project page:

- https://physionet.org/content/mimic-cxr-jpg/2.1.0/
- https://physionet.org/content/mimic-cxr/2.1.0/
- https://physionet.org/content/chest-imagenome/1.0.0/
- https://physionet.org/content/ms-cxr/1.1.0/

1. Sign in, open the page and scroll to **Files**.
2. Click the link that asks you to sign the data use agreement for the project (wording [TO VERIFY]), read it, and sign.
3. ✅ The **Files** section now lists the files. ⛔ It still says you lack access: stop and paste what it says.
4. Save the signed agreement page with **Print → Save as PDF** into `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\licenses_and_access\physionet\` as `<project>_<version>_DUA.pdf`.

MIMIC-IV (https://physionet.org/content/mimiciv/) is needed **only** if Step 5 decides to link age. Sign its agreement only then.

**Step 3. Store your PhysioNet credentials for the scripts.** This prompts for your PhysioNet username and password. Nothing is echoed or logged, and agents never run this command.

```powershell
docker compose run --rm cxr bash scripts/data/set_secret.sh physionet
```

✅ It ends without an error. ⛔ Any error: stop and paste it.

**Step 4. Probe access (no data are downloaded).**

```powershell
docker compose run --rm cxr bash scripts/data/probe_access.sh
```

✅ The four rows `physionet:mimic-cxr-jpg/2.1.0`, `physionet:mimic-cxr/2.1.0`, `physionet:chest-imagenome/1.0.0` and `physionet:ms-cxr/1.1.0` end with `OK` (HTTP 200 or 206). ⛔ `NO_ACCESS` (agreement not signed or credentialing pending), `BAD_CREDENTIALS` (redo Step 3) or `NO_SECRET`: stop and paste the whole table.

**Step 5. Decide the age linkage.** Answer one question: should the MIMIC sample be restricted to adults through MIMIC-IV `anchor_age`? "Yes" needs the MIMIC-IV agreement (Step 2) and its version number; "no" does not.

**Paste back exactly this, filled in:**

```text
Credentialing approved: <yes/no>
DUAs signed: mimic-cxr-jpg <y/n>, mimic-cxr <y/n>, chest-imagenome <y/n>, ms-cxr <y/n>, mimiciv <y/n/not needed>
PDFs saved in __PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\licenses_and_access\physionet\: <yes/no>
Probe table: <paste>
Age linkage: <yes, MIMIC-IV version x.y / no>
```

The access date is the date of the first all-`OK` probe. It decides the cut-off test.

## 3. Agent steps: records before sampling

1. **Amendment row.** Add a dated row to `protocol/amendments.md`: MIMIC reactivation, the four agreements, the access date, and the partitions already unblinded at that moment (at least the stage reached; after Freeze 3 also `test` and RSNA if S17 has run).
2. **Namespace and age decision.** Record in `configs/cohorts.yaml`, before any sample is drawn:
   - the namespaced patient-identifier format (`mimic.patient_sample.namespaced_id_format`; the acquisition runbook's proposal is `mimic:{subject_id}`, the decimal `subject_id` as released);
   - the age decision and, if yes, the MIMIC-IV version.

   Also write `MIMIC_AGE` and `MIMICIV_VERSION` to `/archive/acquisition/decisions.env`, which `acquire.sh` reads.
3. **Tag.** After Freeze 1 any change to `configs/` needs a new `protocol-v4.0.x` tag (SOP-04 §5). The tag is signed by the PI.

## 4. Agent steps: label-blind sample, then download

All tracks run detached in the container on the workstation. They are idempotent and resumable. PhysioNet served about 65 KB/s per connection from this host [MEASURED 2026-09-26], so transfers can take days.

**Power-cut recovery for HTTP index, sample or mimic.** A stopped or power-cut writer can leave the shared empty `.mimic-aws.lock` directory. Before repeating the interrupted track, from the integrated checkout run this one PowerShell command:

```powershell
.\scripts\host\mimic_aws.ps1 -Action RecoverLock
```

Expected: `MIMIC_AWS stale empty lock removed; no transfer started.` The wrapper first refuses any running container using the study volume, then removes only the known empty lock. Leave the running PI index alone; do not bypass this check or remove a nonempty lock manually. A refusal remains a hold for investigation. If no stale lock exists, recovery is unnecessary. After successful recovery, repeat only the interrupted track's original command below, preserving its container/evidence, existing files and ledgers. Sampling still requires index completion and the label-blind acceptance check; labels still require the committed freeze. See [SOP-03A step 10](SOP-03A_MIMIC_AWS.md) for the same recovery used by AWS adoption. Recovery is offline and authorizes no cloud transfer.

1. **Identifier files only:**

   ```bash
   MSYS_NO_PATHCONV=1 docker compose run -d --name cxr-dl-index cxr bash scripts/data/acquire.sh index
   ```

   This fetches checksum lists, licences, JPG metadata, the official split, `IMAGE_FILENAMES`, the official `cxr-study-list.csv.gz` identifier catalog and the MIMIC-IV 3.1 patient table. Credentialed files use native GNU Wget with private netrc lookup and bounded concurrency. No report archive, report text, label or derivative is downloaded by index; report archives belong after the committed sample freeze.
2. **Draw the sample:**

   ```bash
   MSYS_NO_PATHCONV=1 docker compose run -d --name cxr-dl-sample cxr bash scripts/data/acquire.sh sample
   ```

   This runs `scripts/data/mimic_sample.py sample --require-labels-absent`. It checks filenames and directory membership across the whole MIMIC root, including other release layouts and AWS staging, before config/inputs. Only index metadata, known recovery artifacts and the direct hash-named `.ok`/`.size`/`.result` worker/adoption metadata sidecars are permitted; unexpected payloads and unverifiable locations refuse without reading report content. It also requires the study catalog. Before any real sample, separately verify and record that no report archive or individual report text is present; preserve anomalies rather than deleting them. This additional acceptance check remains pending and is not granted by index readiness. It selects the first 2,000 eligible patients by SHA-256 of salt + namespaced id (ties by id) and keeps one image per eligible study.
3. **Hash and commit before any label.** Commit `protocol/mimic_sample_freeze.json` (hashes and counts only, no identifiers), the `configs/cohorts.yaml` key and the amendment row together, locally. Check `git diff --stat` first: only those files change. No push without the PI's instruction.
4. **Download only what the sample needs:**

   ```bash
   MSYS_NO_PATHCONV=1 docker compose run -d --name cxr-dl-mimic cxr bash scripts/data/acquire.sh mimic
   ```

   It refuses to run before the freeze record is committed. Only then is the report archive downloaded. Before downstream acceptance, compare catalog study identifiers with archive report-member identifiers using counts and symmetric-difference size only, without report text reads. Any difference blocks acceptance and never redraws the frozen sample. That release comparison remains pending actual acquisition. JPGs are fetched for the sampled studies only. Label and derivative files (CheXpert/NegBio labels, the test-set labels, Chest ImaGenome, MS-CXR) are release-level files; only sample rows are read from them. Every file is checked against the release `SHA256SUMS.txt`.
5. **Label-blind evidence.** The freeze commit time (`git log -1 --format=%cI -- protocol/mimic_sample_freeze.json`) must precede the earliest label-download timestamp in the acquisition ledger. Record both in the S18 stage record.

Expected size: about 11–14 GB for the sample JPGs, MS-CXR extras, label and metadata CSVs and reports (environment specification §4.5), in the `cxr_data` volume.

## 5. Stage S18 `mimic`

| Item | Content |
|---|---|
| Gate | Freeze 3 (`FROZEN.json`) exists, and MIMIC access arrived by 6 November 2026 |
| Where | Workstation only: GTX 1080 for A extraction (any hour with power since ADR-0004 decision 36, isolation check exits 0); CPU for the rest |
| Inputs | `FROZEN_ENCODERS.json` (the **20 full-train encoders**: 4 cells × 5 seeds); `FROZEN.json` (transitions, thresholds, rulebooks, frozen MIMIC crosswalk); the committed sample manifest; the downloaded files |
| Steps | Build the MIMIC reference tables with the frozen crosswalk (verify-on-mount may only block features) → extract A for each of the 20 encoders → apply the frozen T, thresholds and rulebooks → compute the pre-registered MIMIC estimands with patient-cluster bootstraps |
| Never | Refit, recalibrate, change a threshold, feature or rule, pool with any other cohort, or move any MIMIC byte off the workstation |
| Outputs | MIMIC estimands, route statistics and shift diagnostics in `artifacts/<run_id>/` (aggregates); per-image tables stay in the volume |
| Accept when | Every encoder's A is extracted with verified checkpoint hashes; row alignment holds; the stage record lists the freeze hashes and the label-blind evidence; no `BLOCKED` marker remains |
| Compute | A share of the 15–25 GTX-1080-hour workstation budget (about 6,000–7,000 images × 20 encoders) [PROJECTED] |

## 6. Reporting

- MIMIC is reported as a **separately dated, unpooled extension** of the frozen study. The report states which partitions had already been unblinded at reactivation. Its results never revise conclusions drawn from the internal test or RSNA.
- **Access by the cut-off:** S19 waits for S18 and includes it.
- **No access by 6 November 2026, or S18 not finished before S19:** S19 records MIMIC as `BLOCKED_DATA_ACCESS`, every MIMIC estimand is `NE` with that reason, and the manuscript says so. The claim boundary of the SPEC's deferral section applies (one independent external cohort with radiologist boxes; no claim about report-derived or scene-graph references, phrase grounding, or emergency-department, AP-heavy or JPEG-rendered data). If access comes later, the same SOP runs for the follow-up paper.
