# SOP-04: Freezes, preregistration and amendments

**Scope.** The freezes of the v4 study (Freeze 1, Freeze 2, the rules freeze and Freeze 3), the signed protocol tag, the embargoed OSF registration, and how a frozen value may change afterwards. **Authority:** [ADR-0004](../adr/0004-v4-semantic-ready-network-and-cloud-compute.md) decisions 14, 18–21, 35 (the earlier compute split), superseded for S08 by the late-18-October PI decision and 36 (the S05 recipe lock; D54), and the Annex (freeze markers). The Freeze 1 evidence that code checks (the trust-root line, the tag manifest, the signed tag, `tag_record.txt` and the signed OSF attestation) is defined by the F-1 verifier `src/cxr_audit/provenance/freeze_evidence.py`; where this SOP and that module differ, the module's checks are what a later stage enforces. Run ids and marker locations follow [SOP-05](SOP-05_RUN_PROVENANCE.md); the stage order follows [SOP-06](SOP-06_EXECUTION_SEQUENCE.md).

## 0. Overview

| Freeze | Marker (in `artifacts/<run_id>/`) | Made by | Covers | Unlocks |
|---|---|---|---|---|
| **S05 recipe lock** (not a freeze; decision 36) | `protocol/S05_RECIPE_LOCK.json` (committed, not in `artifacts/`) | the agent, after the PI's approval of the S05 recipe (HG-8a); a signed tag `s05-recipe-lock-v4` is optional | `configs/v4/pretraining.yaml`, the S05 code files and the pinned CheXpert release list, by SHA-256 | S05 only, which may then start before Freeze 1 (§1.0) |
| **Freeze 1** | `PROTOCOL_TAG.json` | the PI: signed annotated tag `protocol-v4.0.0` at the reviewed freeze commit + embargoed OSF registration + the PI-signed OSF attestation | `SPECIFICATION.md`, `registry/`, `configs/` (including `configs/v4/` and the trust-root line `configs/signing/allowed_signers`), the environment files and ADR-0004, with a SHA-256 manifest (§1.3) | any use of `validation_select` (labels included); S06–S09 (S05 needs only the recipe lock) |
| **Freeze 2** | `FROZEN_ENCODERS.json` | automatic, when S10 passes | the checkpoint hashes of every fine-tuned encoder and the detector | latent extraction for `validation_gate`, `test`, RSNA and MIMIC rows (S11); their outcomes stay sealed |
| **Rules freeze** | `FROZEN_RULES.json` | automatic, at the end of S14 | encoders, transitions, snapped cut-points, the ordered production rulebooks and the tier criteria | opening `validation_gate` for rule certification (S16) |
| **Freeze 3** | `FROZEN.json` | automatic, when S12–S16 pass | the audit bundle: encoders, transitions, cut-points, tier-labeled rulebooks, certification outcomes, ETM, crosswalks | unblinding `test` and RSNA (S17); MIMIC (S18) |

Code refuses every step whose freeze marker is missing or whose hashes do not match (the sealing preconditions in `configs/v4/gates.yaml`).

---

## 1. Freeze 1: tag and OSF registration, and the S05 recipe lock before it

### 1.0 S05 recipe lock (before Freeze 1) [ADR decision 36; D54]

S05 reads only CheXpert and never a PadChest-GR, RSNA or MIMIC row, so it can unseal nothing. It may therefore start before Freeze 1, under a recipe lock. Every other gate stands: `validation_select` and every fine-tune still wait for Freeze 1.

**Preconditions, all before the first optimizer step of S05.**

1. The S04 workstation probe has entered the microbatch and the accumulation steps in `configs/v4/pretraining.yaml`. Its report records the model-input and config-loader hashes and a clean Git snapshot at launch; marker creation refuses a mismatch or dirty start. Stage live outputs in an ignored directory such as `dist/s04/`, then copy completed evidence to `cloud/qualification/` before committing it.
2. The PI has approved the S05 recipe (HG-8a): ADR-0004 decisions 5, 25, 31, 33, 34 and 36, SPEC §8.1.3 and `configs/v4/pretraining.yaml`. HG-8a covers the S05 recipe only; the approval of the whole SPEC and ADR-0004 remains HG-8, before Freeze 1.
3. The agent has written the marker and the amendment row below, and committed them.

**Marker `protocol/S05_RECIPE_LOCK.json` (agent; committed).** Fields:

- the commit at which the recipe is locked;
- the SHA-256 of `configs/v4/pretraining.yaml`;
- the path and SHA-256 of each S05 code file;
- the SHA-256 of the pinned release list (the CheXpert release files and their pinned hashes);
- the measured S04 report path and SHA-256, model-input and environment hashes;
- the final S02 cache-manifest and exclusion-ledger hashes and the raw and eligible counts (PI QC clarification, 17 October 2026);
- the PI's approval text, verbatim, and its date;
- the creation time (UTC).

**Amendment row.** A dated row in `protocol/amendments.md` records the lock: the marker's path and SHA-256, the files it covers, the reason (decision 36), "none" in the unblinded-partitions column, not post hoc, and the tag column `protocol-v4.0.0 (pending)` (§5).

**Optional signed tag (PI).** A signed tag `s05-recipe-lock-v4` at the lock commit is recommended, not required. It uses the Freeze 1 signing key (§1.2). The agent gives the PI the command with the lock commit filled in:

```powershell
git tag -s s05-recipe-lock-v4 <lock commit> -m "CXR-TRANS-AUDIT S05 recipe lock (ADR-0004 decision 36): protocol/S05_RECIPE_LOCK.json"
```

```powershell
git tag -v s05-recipe-lock-v4
```

✅ `Good "git" signature …`. The tag is not pushed until the PI says so.

**Refusal rules (code).**

- S05 refuses to start without the marker, or when a hash in it no longer matches the file on disk. Every start, a resume after a power cut included, checks it.
- The marker opens nothing else: S06–S09 and every use of `validation_select` still need `PROTOCOL_TAG.json`.

**After the lock.** The recipe changes only through a dated amendment row and a new marker. A change after any S05 step restarts the affected runs from their ImageNet start, never from a checkpoint made under the old recipe.

**Disclosure.** The OSF registration at Freeze 1 states that S05 began before the registration, under the locked hashes, and that its only outputs were the trunk weights and the CheXpert-validation monitoring values (§1.6, step 4).

### 1.1 Pre-freeze checklist

All items must be true. The agent assembles the evidence; the PI confirms.

| # | Check | Evidence |
|---|---|---|
| 1 | The PI has approved `SPECIFICATION.md` 4.0.0 and ADR-0004 | progress log of the knowledge base |
| 2 | S00–S04 accepted on workstation and Modal L40S: cohort/B tables, sealed sentinels, canvases, permitted HG-9 transfers, ConvNeXt determinism, a common fine-tuning microbatch per backbone and synthetic cross-hardware tolerance. No Colab qualification. Any validation_select access waits for the tag and OSF marker; pre-Freeze-1 staging is restricted to accepted train inputs first, the exact pinned public ResNet-50 ImageNet V2 initializer for v3ref next, and both verified S05a seed-17 trunks last | completed stage records, sealed-input refusals and upload ledger |
| 3 | Frozen configs complete: cells, seeds, learning rates, S05 settings, bounded Modal jobs, confirmed cap/current-credit guard/$10 reserve/1.5 factor, no Colab/Drive, L40S-to-GTX tolerance, audits, gates and rules including R27; every eligible feature has display fields. No unresolved execution placeholder | exact reviewed config hashes |
| 4 | Every initial and pre-freeze amendment row is included and dated; CPE-CXR-1 permits Modal only. Historical rows are retained; later rows explicitly supersede earlier allocation. Tag column becomes protocol-v4.0.0 only at the actual freeze | final A7 package and rows |
| 5 | Environment re-confirmed: Dockerfile digests (`docker buildx imagetools inspect`), the `.python-version` patch, a rebuilt image, `docker compose run --rm cxr` reports `"passed": true`, and the image is archived to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\images` | `verify.json`, host facts, tarball |
| 6 | Tests pass: `docker compose run --rm cxr python -m pytest -q` | output in the S00 record |
| 7 | Clean tree with LF endings: `git status --porcelain` is empty; `git ls-files --eol` shows no `w/crlf` or `w/mixed` except exactly the five byte-exact S04 files listed below | command output and `tests/test_line_endings.py` (run before every merge) |
| 8 | HG-1, HG-2, HG-5, HG-6, HG-7, HG-8 and the concrete initial HG-9 are closed; HG-8a if S05 started. HG-3/HG-4/HG-11 no longer authorize or require Colab/Drive work. The genuine signed `initial_upload` HG-9 approval of the limited initial package may predate the OSF submission (M-17 timing, §1.6 step 7); it is not validation access, and no duplicate PI signature is made to suit the verifier. The verifier implements this chronology since main `19a094e8` (`PRE_OSF_SCOPES`, `freeze_evidence.py` on `19a094e8`, lines 864 and 1162–1167) | recorded PI decisions and evidence; the dated record A7-REC-20261026-M17-HG9-TIMING (applied on main `19a094e8`, row `c51822d3`) |
| 9 | Nothing sealed was used: no `validation_select` label left the workstation or entered a fit; S01 sentinels in place | S01 and S03 records; ledgers |
| 10 | If S05 began before the freeze: `protocol/S05_RECIPE_LOCK.json` and its amendment row exist, every hash in the marker still matches, every S05 run cites the marker, and S05 read only CheXpert and wrote only trunk weights and CheXpert-validation monitoring values (§1.0). The disclosure text for the OSF registration is drafted (§1.6, step 4) | the marker, the amendment row, the S05 stage and fit records |
| 11 | After HG-8, enumerate and resolve each substantive interim decision in frozen documents from the PI decision record. Preserve historical quotations and the permanent label definitions; a text grep is an inventory aid, not a requirement to erase every occurrence of PROPOSED. No silent resolution before approval | explicit disposition table: location, old text, PI decision, final text |
| 12 | Tag manifest committed (§1.3), after items 10 and 11 and after the trust-root line `configs/signing/allowed_signers` and its dated D-2 amendment row are committed (§1.2), so that the manifest lists the line's SHA-256 | the manifest file, the trust-root line and the D-2 row |

Check 7 exempts exactly these hash-cited files, all marked `-text` in `.gitattributes`; preserve their bytes:

- `cloud/qualification/s04_pretraining_gtx1080_20261017.json`
- `cloud/qualification/s04_pretraining_gtx1080_20261017_isolation.txt`
- `cloud/qualification/s04_pretraining_gtx1080_20261017_attempt2_isolation.txt`
- `cloud/qualification/s04_pretraining_gtx1080_20261017_scheduler_fix.json`
- `cloud/qualification/s04_pretraining_gtx1080_20261017_scheduler_fix_isolation.txt`

During the PI's S05b freeze, check 5's image rebuild is blocked; defer it until both fits pass. Never rebuild or pull `cxr-audit-env:local` during this freeze.

### 1.2 Signing key on Windows Git (PI, once)

**Current route for the first Freeze 1 (integrator review 20261027-0241, R-3; key per A7-REC-20261029-ACT01-2026-D2-TRUST-ROOT).** The tag `protocol-v4.0.0` is signed with the ACT01 2026 Ed25519 key (`id_ed25519_signing_2026`, fingerprint `SHA256:c9dOTnKGvYWK6Sm1EazEB+5zVb9UfPXRHqVVWvwn+q8`, principal `__PIXTRA_CONTACT_E9188B746A90__`), as an SSH signature in Git's `git` namespace. Amendment row A7-REC-20261029-ACT01-2026-D2-TRUST-ROOT (PI FINAL 20261029-1332) selected this key, replacing the historical HG-6 key (`id_ed25519_signing`, fingerprint `SHA256:f3QHsayUjBFjZu8hsPZSSi3OchYFvGRjdJHrKeDWAyY`; retired from CXR selection, not compromised), and bound its exact one-line record `configs/signing/allowed_signers` (SHA-256 `ddeec7b58b2f9d9b0288b597a90a767e22a4aafdb4abc974a59fffdaffcc3de9`), which `PRODUCTION_SIGNER` in `freeze_evidence.py` pins. The PI signed the tag with this key on 18 November 2026 (PI FINAL 20261118-0932; tag object `e8138d968478fde38b773e06ac4b1cb129217451` on commit `9be43b01b0c53da2460eb06359ef1b27d15c532f`; register row A7-REC-20261118-FREEZE1-TAG-RECORD). The F-1 verifier accepts exactly one SSH signature and refuses any PGP block, requires the tag's key to equal the independently pinned signer and verifies it as Ed25519 (`parse_tag_object`, `_verify_tag`), and accepts only the exact one-line `ssh-ed25519` trust-root format; none of these is changed to fit this SOP.

*Historical (one-time setup, done at HG-6 on 14 October 2026; not repeated now).* Steps 1–8 below record how the HG-6 key and Git's SSH signing were set up. They are kept for reference only: Step 3 must not create a replacement key, and the Step 8 throw-away tag is not made again for this freeze. The September environment qualification included tag-signing check C18, so signing may already be set up. Step 1 tells.

**Step 1. Is signing configured?**

```powershell
git config --global --get gpg.format
```

✅ `ssh`: go to Step 8. Empty output: continue with Step 2.

**Step 2. Check your Git e-mail.**

```powershell
git config --global user.email
```

✅ It prints the e-mail you sign with. ⛔ Empty: stop and tell the agent which e-mail to use.

**Step 3. Create a signing key.** It asks for a passphrase; type one and remember it. If it says the file exists, answer `n` and go to Step 4.

```powershell
ssh-keygen -t ed25519 -C "git-signing" -f "$HOME\.ssh\id_ed25519_signing"
```

✅ "Your public key has been saved in …id_ed25519_signing.pub".

**Step 4. Use SSH signatures.**

```powershell
git config --global gpg.format ssh
```

**Step 5. Point Git at the key.**

```powershell
git config --global user.signingkey "$HOME\.ssh\id_ed25519_signing.pub"
```

**Step 6. Sign every tag.**

```powershell
git config --global tag.gpgSign true
```

**Step 7. Create the allowed-signers file, so `git tag -v` can verify.** This file in `$HOME\.ssh` serves only the PI's local `git tag -v`; it is not the study's trust root (see "Trust root in the repository" below). `-Encoding ascii` avoids the byte-order mark that PowerShell 5.1 adds with UTF-8.

```powershell
((git config --global user.email) + " " + (Get-Content "$HOME\.ssh\id_ed25519_signing.pub")) | Set-Content -Encoding ascii "$HOME\.ssh\allowed_signers"
```

```powershell
git config --global gpg.ssh.allowedSignersFile "$HOME\.ssh\allowed_signers"
```

**Step 8. Test on a throw-away tag.**

```powershell
git tag -s sign-check -m check
```

```powershell
git tag -v sign-check
```

✅ A line `Good "git" signature for <your e-mail> with ED25519 key SHA256:…`. PowerShell may print it in red, because Git writes it to the error stream; that is fine. ⛔ "No principal matched" or "error": stop and paste the output.

```powershell
git tag -d sign-check
```

**Trust root in the repository (D-2).** The key that later stages accept is fixed in the repository, not in `$HOME\.ssh`. The file `configs/signing/allowed_signers` holds exactly one LF-terminated line, with no comment and no carriage return: the principal, the option `namespaces="git,cxr-audit-osf,cxr-audit-hg9"`, `ssh-ed25519` and the canonical base64 public key, separated by single spaces (`freeze_evidence.py` on `19a094e8`, lines 381–382 and 569–591). It lies under `configs/`, so it is inside the manifest scope, and the manifest must list its SHA-256 (lines 621–626). The PI supplies the principal and the public key of the signing key verified at HG-6; the private key is never shared. The line is committed with its dated pre-Freeze-1 D-2 amendment row before the manifest is generated (§1.1, check 12). The verifier's expected signer (`PRODUCTION_SIGNER`, line 128) is set only by a reviewed commit after that row; until then every production verification refuses (lines 371–376 and 817–825). The tag is signed in Git's `git` namespace; the OSF attestation (§1.6) and the HG-9 approval records are signed with the same key in the `cxr-audit-osf` and `cxr-audit-hg9` namespaces (lines 43–44 and 837–839). A key change needs a dated amendment and a new tag, and before any use a separately reviewed version-aware verifier; the current verifier has no key-rotation path (§5.1).

**Optional: commit signing.** `git config --global commit.gpgSign true` signs every commit too. The protocol requires only the signed tag. With a passphrase-protected key, agents' commits will then fail unless the key is loaded in `ssh-agent`, so leave this off unless you want it.

**Historical: GPG/OpenPGP (withdrawn; not an alternative for this first freeze).** Earlier versions of this SOP offered GPG signing with a newly generated OpenPGP key. That route is withdrawn: the F-1 verifier refuses a PGP block and accepts only the pinned SSH Ed25519 signer (see the current route above). The former instructions remain in this file's Git history only.

### 1.3 Tag manifest (algorithm; root supplies the commands)

The manifest `protocol/tag_manifest_v4.0.0.sha256` (`TAG_MANIFEST_PATH`, `freeze_evidence.py` on `19a094e8`, line 383) binds the frozen scope for the verifier's step 8 (`_check_manifest`, lines 621–643). This section fixes the canonical algorithm (integrator ruling V-1, 26 October 2026). It is not a command: root supplies the exact numbered metadata-only commands for the eventual reviewed freeze commit, and no manifest exists before then.

1. **Bytes hashed.** The exact committed Git blob bytes (the object content, without Git's `blob <size>` header) of each scope file in the tree of the reviewed freeze commit, never the working-tree file. The verifier hashes exactly these blobs (`freeze_evidence.py` on `19a094e8`, lines 637–642). Working-tree bytes can differ through checkout conversion (`core.autocrlf`, `.gitattributes`, filters); do not convert or normalize a working tree (CRLF to LF or back) to make them agree.
2. **Exact scope.** The verifier's `FROZEN_SCOPE` (`freeze_evidence.py` on `19a094e8`, lines 385–386), nine roots: `SPECIFICATION.md`, `registry`, `configs`, `uv.lock`, `pyproject.toml`, `.python-version`, `Dockerfile`, `compose.yaml` and `docs/adr/0004-v4-semantic-ready-network-and-cloud-compute.md`. The environment files are included because they are part of the execution contract. A root that is a directory contributes every non-directory entry below it at any depth (`_blobs_below`, lines 553–566); a root that is a file contributes itself (lines 628–635). The manifest lists exactly that set of paths, nothing more and nothing less (line 636). The set includes `configs/signing/allowed_signers`, whose listed digest must equal the SHA-256 of its tagged bytes (lines 625–626), so the trust-root line is committed first (§1.2). The manifest file itself lies outside the scope and does not list itself.
3. **Canonical paths.** Each path exactly as Git records it in the tree: relative to the repository root, `/`-separated, no `./` prefix, no empty, `.` or `..` component, UTF-8, no NUL or LF, and not starting with a backslash (`freeze_evidence.py` on `19a094e8`, lines 394 and 608–615).
4. **Line format.** One line per path: the lower-case hexadecimal SHA-256 (64 characters), exactly TWO spaces, the path, one LF (`_MANIFEST_LINE`, `freeze_evidence.py` on `19a094e8`, line 394). No binary marker `*`, no escape prefix `\`, no CR anywhere, no byte-order mark, no blank or comment line; the file ends with the LF of its last line and is at most 1 MiB (lines 89 and 604–605).
5. **Order.** Lines in strictly increasing order of the raw UTF-8 bytes of the path (bytewise, as the C locale sorts); a duplicate refuses (`freeze_evidence.py` on `19a094e8`, line 616). This is not the `FROZEN_SCOPE` order: `.python-version` sorts before `Dockerfile`, `SPECIFICATION.md`, `compose.yaml`, `configs/…`, `docs/adr/…`, `pyproject.toml`, `registry/…` and `uv.lock`.
6. **Pseudocode** (illustration, not a command):

   ```text
   T := the tree of the reviewed freeze commit
   entries := {}
   for R in FROZEN_SCOPE:
       if R is a directory in T: add (R + "/" + p, blob) for every non-directory entry p below R, recursively
       else: add (R, blob of R)
   lines := [ lowercase_hex(SHA-256(raw bytes of blob)) + "  " + path + LF  for (path, blob) in entries ]
   manifest := concatenation of lines, sorted by the raw UTF-8 bytes of path
   ```

   The commit that adds the manifest changes no scope file, so the scope tree it carries is already fixed when the manifest is derived. Root's numbered commands re-derive the manifest from the freeze commit itself after it is committed and require byte equality before the commit goes to review.
7. **Not allowed.** Git Bash `sha256sum` on this workstation prints `<hash> *<path>` (one space and a binary marker); that output must not be used unchanged, and the former `git ls-files … | xargs -0 sha256sum` command of this section is withdrawn. The verifier's parser is not broadened to accept other formats, and no working tree is converted to make working-tree hashes equal blob hashes. A hash of working-tree files, in any mode, is not the basis.
8. **Commit.** The manifest is committed with the last pre-freeze changes. After this commit, nothing in the frozen scope changes before the tag. The commit that carries the manifest is the reviewed freeze commit that the tag names (§1.4).

### 1.4 Create the tag (PI)

**Step 1.** From `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray`:

```powershell
git status --porcelain
```

✅ No output. ⛔ Any line: stop; the tree must be clean.

The tag names the exact reviewed freeze commit that the agent supplies (`<REVIEWED_FREEZE_COMMIT>`), never whatever happens to be checked out. Before signing, the PI checks that `git rev-parse HEAD` prints exactly that commit and that `git tag --list protocol-v4.0.0` prints nothing; if the tag already exists, stop and do not overwrite, delete or re-sign it.

**Step 2.**

```powershell
git tag -s protocol-v4.0.0 <REVIEWED_FREEZE_COMMIT> -m "CXR-TRANS-AUDIT protocol 4.0.0: SPECIFICATION.md 4.0.0, registry/, configs/ (ADR-0004); manifest protocol/tag_manifest_v4.0.0.sha256"
```

✅ No error (it may ask for the key passphrase). The agent supplies this command with the commit filled in; the placeholder is never run as written. The verifier accepts only an annotated tag named `protocol-v4.0.0` with exactly the `object`, `type commit`, `tag` and `tagger` headers and one SSH signature in the `git` namespace by the trust-root key (`freeze_evidence.py` on `19a094e8`, lines 317–350 and 355–368).

**Step 3.**

```powershell
git tag -v protocol-v4.0.0
```

✅ `Good "git" signature …`.

**Step 4.**

```powershell
git rev-list -n 1 protocol-v4.0.0
```

✅ A 40-character commit hash, equal to `<REVIEWED_FREEZE_COMMIT>`. The tag is not pushed until the PI says so.

**`tag_record.txt` (agent).** After Step 4 the agent writes `tag_record.txt` for the OSF bundle. Its bytes are exactly four ASCII lines, each ending with an LF: `tag protocol-v4.0.0`, `commit <tag commit>`, `tag_object <tag object id>` and `tag_manifest_sha256 <SHA-256 of the tagged manifest>` (`freeze_evidence.py` on `19a094e8`, lines 1112–1115).

### 1.5 SPEC PDF (agent)

Render `SPECIFICATION.md` at the tag commit to `SPECIFICATION_v4.0.0.pdf`. The renderer and its version are chosen at S04 and recorded in the separately named Freeze 1 evidence record (§1.7), not in `PROTOCOL_TAG.json` [TO VERIFY: which renderer is installed]. Record the PDF's SHA-256. The PDF is a reading copy; the Markdown file and the manifest are what the hashes bind.

### 1.6 Embargoed OSF registration (PI, browser)

1. Open https://osf.io and sign in (HG-5).
2. Create a new project titled `CXR-TRANS-AUDIT protocol 4.0.0`. ✅ It shows as **Private** (OSF's default). ⛔ Public: make it private before uploading.
3. **Files** → **OSF Storage** → upload four files that the agent places in `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive\osf\protocol-v4.0.0\`: `SPECIFICATION_v4.0.0.pdf`, `SPECIFICATION.md`, `tag_manifest_v4.0.0.sha256`, and `tag_record.txt` (the exact four-line record of §1.4). If S05 began before the registration, the agent also places a fifth file there: `S05_RECIPE_LOCK.json` (§1.0). S05 did begin before the registration, so the bundle has all five files, and the verifier requires exactly these five, each equal to its tagged or recorded bytes (`freeze_evidence.py` on `19a094e8`, lines 846–848 and 1101–1115).
4. Open the project's **Registrations** tab → **New registration**. **Form text: one source.** Enter the complete reviewed responses of the final OSF draft (`protocol/osf/OSF_REGISTRATION_DRAFT.md` at the reviewed commit, §1 and §2), field by field and word for word, including the complete foreknowledge disclosure (M18-Q03: the field sentence together with its full explanation, never the sentence alone) and the study-type description (M18-Q04). A short summary or project description is not a substitute for those responses. The draft recommends the "OSF Preregistration" template (its §0, checked 18 October 2026); the template, its schema version and the live form labels are confirmed only in the actual submission workflow [TO VERIFY at submission], and this SOP does not choose the template on the PI's behalf. If the form actually available differs from the draft's fields, do not shorten anything: the full reviewed content is kept, and its placement in the available form is set out in the reviewed submission plan before submission. The description is the draft's §1 description; because S05 began before the registration, it also carries the S05 disclosure that decision 36 requires, exactly as the draft's §2 "Other" gives it with its values filled from the S05 records. Attach the four files (five with the lock marker).
5. At the timing choice, select **embargo** and enter the end date. **Embargo end date: [OPEN: set by the PI at submission (M-21, 25 October 2026: "Leave it open until I submit")].** On 22 October 2026 the PI had answered "2 years after submission" (A7 interview, Topic 3, item 3; about November 2028, no absolute date selected); that statement is history only. No question about the date or duration is open now (PI FINAL 20261026-1435, limits; integrator disposition 20261026-1437): the PI decides the concrete end date at submission, and this SOP chooses no date or duration. OSF's form and the verifier both need a concrete date at the OSF submission, later than the submission date (`freeze_evidence.py` on `19a094e8`, lines 1094–1096). OSF allows embargoes of up to four years (OSF registration guide, as rechecked in the integrator's 22 October 2026 decision package). Plan to end the embargo early at submission (S20), so that reviewers can open it.
6. Submit. OSF e-mails the project administrators to approve; approve it. (OSF finalizes an embargoed registration automatically after 48 hours, per the same guide; do not promise same-day finalization.)
7. **Archive and attest (PI, then agent).** The PI saves the registration's export or page to the archive; its SHA-256 is the attestation's `archived_evidence`. The agent prepares the attestation record `cxr_audit.osf_submission_attestation/1` from the PI's pasted values: exactly the keys `schema`, `registration_id`, `project_id`, `doi` (or `null`), `state` (`pending_approval`, `embargoed` or `public`), `submitted_utc` (`YYYY-MM-DDTHH:MM:SSZ`, not before the tagger time), `embargo_end` (`YYYY-MM-DD`), `tag_object_id`, `tag_manifest_sha256`, `files` (the five names in byte order, each with its SHA-256), `archived_evidence` and `authority` = `pi_attested_with_archived_evidence`, serialized as canonical JSON (sorted keys, compact, UTF-8, one trailing LF) (`freeze_evidence.py` on `19a094e8`, lines 837–848, 967–990 and 1079–1118). The PI checks it and signs it with the trust-root key in the `cxr-audit-osf` namespace; the agent gives that command.

   **HG-9 timing (accepted M-17 reading; integrator ruling V-4, 26 October 2026).** The PI's M-17 answer (25 October 2026) says verbatim: "The upload no longer waits for the whole A7 text." The genuine signed `initial_upload` HG-9 approval of the limited initial package (no `validation_select` content; SOP-02 §4.2, step 4) may therefore be issued before the OSF submission. Every `validation_read` and `validation_upload` approval, and every validation endpoint (`local_read`, `remote_upload`), still requires the genuine tag and OSF chain: the signed tag, the tagged trust-root line and manifest, the signed OSF attestation, issue times at or after `submitted_utc`, and the exact manifest, signature, supersession and predecessor links. No initial approval is validation access or opens `validation_select`, and the PI does not sign a duplicate `initial_upload` approval to work around the verifier's chronology. This reading approves no upload, HG-7 or HG-9 output, spending or `validation_select` content, and waives no policy. The dated record is A7-REC-20261026-M17-HG9-TIMING, applied once on main `19a094e8` (row SHA-256 `c51822d3`). The verifier implements this chronology since `19a094e8`, through Stream 2's narrow F1 correction in the same merge commit, which changes only that chronology and keeps every other check: in `_in_force`, only `initial_upload` approvals may be issued before the OSF submission, every `validation_read` and `validation_upload` approval must be issued at or after it, and the in-force `initial_upload` must not be issued after the in-force `validation_read` (`freeze_evidence.py` on `19a094e8`, line 864, `PRE_OSF_SCOPES`, and lines 1162–1167).

**Paste back exactly this, filled in:**

```text
Tag commit: <hash>
Tag object ID: <hash>
git tag -v: <Good signature line>
OSF project URL: https://osf.io/<id>/
OSF registration URL: https://osf.io/<id>/
Submitted (UTC): <YYYY-MM-DDTHH:MM:SSZ>
State: <pending_approval | embargoed | public>
DOI shown: <DOI or "none shown yet">
Embargo end date: <YYYY-MM-DD>
Archived registration export or page: <archive path>
```

### 1.7 `PROTOCOL_TAG.json` (agent)

Written once, after the tag and the OSF submission, to `artifacts/<run_id>/` of the Freeze 1 run (SOP-05) by `write_marker` (`src/cxr_audit/provenance/gating.py` lines 171–185, which refuses to overwrite), and backed up to `__PIXTRA_DRIVE_ROOT_82179DA17054__\cxr-archive`. It is a thin marker. Its serialized object is exactly the class `ProtocolTagMarker` (lines 104–115) with the fields inherited from its base class `Marker` (lines 89–101), plus the marker name that `to_dict` adds (lines 100–101). `write_json_atomic` writes it as UTF-8 JSON with sorted keys, two-space indentation and one trailing LF (`src/cxr_audit/provenance/status.py` lines 30–44). Exactly six keys (integrator ruling V-2, 26 October 2026):

| Key | From | Value |
|---|---|---|
| `marker` | `to_dict` | exactly `"PROTOCOL_TAG.json"` (`PROTOCOL_TAG`, line 42); `read_marker` refuses a missing or different value (line 199) |
| `created_utc` | inherited from `Marker` (line 94) | non-empty (line 98); `utc_now` writes `YYYY-MM-DDTHH:MM:SSZ` (`status.py` lines 25–26) |
| `parent_sha256` | inherited from `Marker` (line 95) | `null`: `PROTOCOL_TAG.json` is the root of the marker chain (`MARKER_CHAIN`, line 46), so `write_marker` fills no predecessor hash (lines 178–183) |
| `osf_registration_id` | `ProtocolTagMarker` (line 109) | the OSF registration id; non-blank (line 115) |
| `tag` | `ProtocolTagMarker` (line 107) | exactly `protocol-v4.0.0` (`PROTOCOL_TAG_NAME`, line 50; check at line 113) |
| `tag_commit` | `ProtocolTagMarker` (line 108) | the tag's commit, 40 lower-case hex characters (`_COMMIT`, line 75; check at line 114) |

`read_marker` refuses any other key: it passes the object to the class and refuses a field mismatch (lines 199–203). No relaxation of `gating.py` is made to carry more fields. The other Freeze 1 facts are not marker fields; each lives in its own separately named record: the tag object id and the signature in the signed tag itself and in `tag_record.txt` (§1.4); the manifest path and SHA-256 in the manifest and `tag_record.txt` (§1.3, §1.4); the OSF project id, DOI, state, submission time and embargo end in the PI-signed OSF attestation (§1.6, step 7); and the signer key fingerprint, the SPEC PDF SHA-256 and renderer (§1.5) and the hash of the cross-hardware tolerance section in a signed Freeze 1 evidence/attestation or handoff record [OPEN: root names that record and fixes its schema; no such record exists in code yet]. Freeze 2 records the tolerance-section hash again (§2).

Every later stage reads the marker, except S05, which needs only the recipe lock (§1.0); `validation_select` labels stay sealed until it exists. The marker alone never proves Freeze 1 and never opens validation data. A real `validation_select` read or upload still passes the F-1 cryptographic checks of `freeze_evidence.py` (the signed tag, the tagged trust-root line and manifest, the signed OSF attestation and the HG-9 records).

---

## 2. Freeze 2: `FROZEN_ENCODERS.json`

- **Trigger:** written by S10 `checkpoint-pull` once every checkpoint is downloaded, its SHA-256 matches the fit record, and the cross-hardware check passes (SOP-01 §6).
- **Content:**
  - per fit: fit id, cell, seed, fold, learning rate, purpose (`lr-select`, `full`, `crossfit`, `detector`), checkpoint SHA-256 (selected epoch), fit-record SHA-256, platform (Modal L40S), Modal image id and `uv pip freeze` hash, and the cross-hardware result;
  - the 20 main full-train encoders, 100 main cross-fit encoders, four W2b sensitivity encoders, six v3-reference encoders and the detector; a W2b deferral (automatic on the date alone under SPEC §15, row A7-SCI-20261023-R04W2B) still needs its explicitly approved supplementary-marker procedure; the 8 non-selected learning-rate runs listed as `not_used`;
  - the four CheXpert-pretrained weights (inputs) with their SHA-256;
  - the hashes of `PROTOCOL_TAG.json`, the Modal ledger (the Colab ledger is retained as history only) at freeze time and the tolerance section.
- **Unlocks:** S11 may extract latents for `validation_gate`, `test`, RSNA and MIMIC rows. Their outcome columns stay sealed.

## 3. Rules freeze: `FROZEN_RULES.json` [ADR decisions 14, 18–21; Annex]

`validation_gate` is opened only for rule certification, after the transitions and the ordered rulebooks are frozen.

- **Trigger:** written automatically at the end of S14 `rule-discovery`, once every in-scope head has its ordered rulebook and the byte-identical rerun check has passed.
- **Content:**
  - the hash of `FROZEN_ENCODERS.json`;
  - per cell and seed: latent preprocessing, the full-train T and the cross-fitted T_k with their selection records; the S13 semantic-gate outcomes on the out-of-fold rows;
  - the WEDD cut-points and their snapped values;
  - per in-scope head (the core head in all four cells and each auxiliary head in `cnxt_grid`, seed 17; plus the companion label and oracle rulebooks): the ordered rule list with its default rule, each rule's ladder level and discovery statistics, the cross-validated certification results, and the SHA-256 of `rulebook.json`;
  - the tier criteria (the hash of the certification section of `configs/v4/rules.yaml`);
  - the stability rulebooks of seeds 23, 42, 101 and 202.
- **Unlocks:** S16 `rule-certify` opens `validation_gate` and assigns tiers on the pooled validation split. S16 refuses if any hash in the marker no longer matches. It may not change, reorder, re-snap or drop a rule, or change a tier criterion.

## 4. Freeze 3: `FROZEN.json` (audit bundle)

- **Trigger:** written automatically when S12–S16 have passed.
- **Content:** the hashes of `FROZEN_ENCODERS.json` and `FROZEN_RULES.json`; the tier-labeled final rulebooks (all four files per head) and the S16 certification outcomes; the cross-fit sensitivity outputs; the S15 ETM operators and diagnostics; the frozen RSNA and MIMIC crosswalks; bootstrap seeds; code commit and image id.
- **Unlocks:** S17 unblinds `test` and RSNA, tests H1 and then H2 (fixed sequence), and reports rulebook adequacy and route metrics; S18 runs MIMIC if access arrived by the cut-off.

---

## 5. Amendments after each freeze

Every change to a frozen value is a dated row in `protocol/amendments.md`:

| Date | Tag | Section or file | Change | Reason | Unblinded partitions at the time | Post hoc |
|---|---|---|---|---|---|---|

| When | What else is required | Labeling |
|---|---|---|
| Before Freeze 1 | The row only; the tag column reads `protocol-v4.0.0 (pending)` | not post hoc |
| After Freeze 1 | A new signed tag `protocol-v4.0.x` covering the change; the updated manifest and the row uploaded to the OSF project (and a registration update if OSF offers one [TO VERIFY]); usable by a later stage only after the version-aware verifier of §5.1 | post hoc only if an outcome that could inform the change was already visible (`validation_select` counts from S06 onward) |
| After Freeze 2 | As above. A changed encoder means retraining: the superseded `FROZEN_ENCODERS.json` is kept, a new one references the amendment row, and every downstream stage reruns | post hoc if `validation_select` results informed the change |
| After the rules freeze | As above. A changed rule, cut-point, snapping or tier criterion means a new `FROZEN_RULES.json`; the superseded one is kept | post hoc once S16 has shown any `validation_gate` or pooled-validation outcome; the certification of the frozen rulebooks stays primary |
| After Freeze 3 | As above. The frozen bundle's results stay the primary results and are reported unchanged | always post hoc once `test` or RSNA is unblinded |

**S05 recipe.** After the recipe lock (§1.0), a change to the S05 recipe, before or after Freeze 1, also needs a new lock marker, and a change after any S05 step restarts the affected runs from their ImageNet start (decision 36).

**Post-hoc labeling.** An analysis that depends on a post-hoc change is labelled "post hoc" (or "registered after unblinding") in every table, figure and sentence that reports it. It never replaces the pre-registered result. The "Unblinded partitions at the time" column names every partition whose outcomes had been seen.

### 5.1 Limitation: one protocol version and one key in the current verifier [integrator ruling V-3, 26 October 2026]

The first Freeze 1 is exactly `protocol-v4.0.0`. The current code accepts only that version and one key: the tag name `TAG_NAME` (`freeze_evidence.py` on `19a094e8`, line 42), the manifest path `protocol/tag_manifest_v4.0.0.sha256` (line 383), the single pinned `PRODUCTION_SIGNER` (line 128) with its one-line trust root `configs/signing/allowed_signers` (line 381), and `PROTOCOL_TAG_NAME` in the marker (`gating.py` line 50). It has no general `protocol-v4.0.x` path and no key-rotation path. A later amendment tag or a key transition therefore needs a separately reviewed, version-aware verifier and provenance chain, merged through normal review, before any stage uses it. Until then:

- `TAG_NAME` and `PROTOCOL_TAG_NAME` are not generalized, silently or otherwise;
- a signed tag is never rewritten, moved, deleted or re-signed;
- approval, attestation or signature bytes made for one version are never reused for another.

This limitation does not block preparing or executing the first `protocol-v4.0.0` package, and it is not a reason for an unrelated implementation now. HG-15 (signing later tags) stays open.
