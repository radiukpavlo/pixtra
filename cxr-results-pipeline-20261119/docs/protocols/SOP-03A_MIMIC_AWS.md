# SOP-03A: selected-file MIMIC downloads from PhysioNet AWS

This is acquisition tooling under SOP-03, not a scientific amendment. The PI approved implementation and local testing on 20 October 2026, then retained the original integrator as the sole writer to main and moved this candidate to the dedicated full clone `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\cxr-mimic-aws` (`codex/mimic-aws-route`). Integration requires the normal independent review and exact-source checks. **No cloud transfer is authorized by implementation approval, a passing test, or integration. A separate PI go is required. Leave `cxr-dl-index` running until the PI authorizes stopping it.**

## Source and cost

The signed-in Files sections of all five exact releases showed enabled AWS download instructions during the 20 October investigation. No AWS access control was clicked and no credentials or dataset objects were fetched during that investigation. The fixed source mappings are:

| Official release | Access-point name in us-east-1 |
|---|---|
| [mimic-cxr-jpg 2.1.0](https://physionet.org/content/mimic-cxr-jpg/2.1.0/) | mimic-cxr-jpg-v2-1-0-01 |
| [mimic-cxr 2.1.0](https://physionet.org/content/mimic-cxr/2.1.0/) | mimic-cxr-v2-1-0-01 |
| [chest-imagenome 1.0.0](https://physionet.org/content/chest-imagenome/1.0.0/) | chest-imagenome-v1-0-0-01 |
| [ms-cxr 1.1.0](https://physionet.org/content/ms-cxr/1.1.0/) | ms-cxr-v1-1-0-01 |
| [mimiciv 3.1](https://physionet.org/content/mimiciv/3.1/) | mimiciv-v3-1-02 |

PhysioNet says its AWS Open Data downloads are free, while GCP downloads are charged to users: [official FAQ](https://physionet.org/about/faqs/). Expected requester charge for approximately 15 GB through these sponsored access points is **$0**, without EC2, own buckets or other chargeable services. This is a documented expectation, not a billing test. No requester-pays consent is sent, and access errors never cause a retry with payer consent. See [AWS requester-pays documentation](https://docs.aws.amazon.com/AmazonS3/latest/userguide/ObjectsinRequesterPaysBuckets.html).

No browser linking is currently needed. If access must be restored later, check the existing identity at [Settings / Cloud](https://physionet.org/settings/cloud/), then enable AWS separately under Files on each exact release page. Use the access-point prefixes only; do not run the page's whole-project example. Reconfirm access-point changes through official pages and review any code change before running it.

## What runs and what is selected

The PowerShell wrapper launches `cxr-audit-env:local` only for **offline**, CPU-only planning/adoption through `python -m cxr_audit.cli mimic-cloud`. It never builds or pulls that image. Transfers use the already inspected official Amazon AWS CLI image pinned by local image ID (`aws-cli/2.37.4`), with `--pull never`. Nothing is installed on Windows. Only AWS CLI reads the existing read-only `__PIXTRA_USER_PROFILE_VARIABLE_649FF648DD2E__\.aws` mount; agents never inspect the credential files. Temporary AWS configuration fixes the region and classic transfer client, disables acceleration and sets one transfer request per worker. Four workers therefore permit at most four simultaneous S3 transfer requests, independently of PhysioNet's four-connection HTTP limit. [AWS CLI S3 configuration](https://docs.aws.amazon.com/cli/latest/topic/s3-config.html)

Payloads land in `cxr-audit_cxr_data:/restricted/mimic/_aws_staging`, then are promoted within that same volume. Plans, selected lists, ledgers and receipts stay in its `manifests/acquisition` directory. The repository and the single existing age/version decision file are mounted read-only; the archive directory is not exposed. The full study-volume mount is retained for shared writer detection, fixed-path plan/ledger verification and atomic promotion; narrower volume subpaths are deferred as a nonblocking least-privilege follow-up because this runtime contract spans those directories. No cache/checkpoint mount or GPU device is needed by the wrapper. No copy goes to EC2, an own bucket, Modal, Colab, Drive or an LLM service.

The sequence is unchanged:

1. `Index`: the exact existing `jpg_index.tsv` selection: JPG licence, `IMAGE_FILENAMES`, metadata and official split; CXR licence and record/study identifier catalogs; MIMIC-IV 3.1 licence and `hosp/patients.csv.gz`. No report archive, label or derivative is selected.
2. Run the existing label-blind `sample` track locally; it refuses before inputs if a report archive, extracted report, partial report artifact, label or derivative is already present. It checks directory membership and filenames across the whole MIMIC root (including other versions, project-level extracts, JPG layouts and AWS staging) without opening report content. Only fixed per-release index metadata and generated recovery artifacts, direct hash-named staging metadata (`.ok`, `.size`, `.result`), and DICOM filenames under the official CXR `files` tree are permitted; unexpected payloads and unverifiable locations refuse and stay preserved. Review and commit only its aggregate freeze record; do not commit its patient manifest.
3. `Labels`: the exact existing `mimic_labels.tsv` selection. Verify the committed freeze, unchanged manifest, age policy and the five checksum-bound sampling inputs before even staging label-project checksum lists.
4. `Jpg`: require verified labels/derivatives, then generate the same `mimic_jpg.tsv` selection from the frozen manifest plus the MS-CXR identifier stratum. There is no remote listing or recursive operation.

After completed index adoption, the worker retains direct `_aws_staging/<64 lowercase hex>.ok`, `.size` and `.result` metadata; the sampler permits exactly those forms and preserves them. An opaque staged payload, `.partial`, `.ok.tmp` or other unexpected file still blocks sampling with the fixed aggregate category `unexpected file under the MIMIC root`. Before any recovery/Stage, every anomalous object must bind to the existing INDEX plan/ledger; otherwise preserve it and hold. The refusal category alone does not establish interrupted-index provenance. For a confirmed interrupted index, resume its already approved Stage (only with the separate transfer go), then Adopt, before sampling; never remove unknown evidence or redraw the sample to clear the hold. Report/label matches retain their separate fixed refusal. The metadata allowlist pins MIMIC-IV 3.1, matching the PI decision; a future version change requires reviewed code and the applicable dated amendment. Python control refusal categories intentionally remain lowercase letters/underscores only; an unknown future category containing digits is withheld as generic by the host, while worker status categories permit digits.

The generator writes the existing list names and formats; object sources are derived from those selected records through the five fixed mappings. Unknown projects/versions, unsafe paths, symlinks and selection/input drift are refused. The default 60-GB selected-object guard is checked from HEAD sizes before payload GETs. No scientific parameter or evaluation threshold changes.

## Checksums, ledgers and power-cut recovery

Every release has `SHA256SUMS.txt` at `https://physionet.org/files/<project>/<version>/SHA256SUMS.txt` and the corresponding official cloud prefix. A complete local root checksum list is reusable only when its actual bytes/hash match its existing `sums_*` ledger. Missing roots are the only bootstrap objects outside the three payload lists. Their successful GET size, SHA-256, time and source binding are recorded explicitly; root manifests cannot authenticate themselves. The trust root is PhysioNet's published access point. Equality with a completed HTTPS copy is claimed only when actually compared; disagreement blocks adoption.

Every payload is hashed against its exact release checksum before promotion. Staging receipts bind size, digest, UTC and the selected plan; label/JPG receipts must postdate the recorded freeze commit. Adoption rechecks the current selection and freeze, atomically promotes files, fsyncs the destination directory and atomically updates the original ledgers:

- `physionet_index.done.tsv`;
- `mimic_labels_and_derivatives.done.tsv`;
- `mimic_jpg.done.tsv`;
- each original `sums_<project>_<version>.done.tsv`.

Thus `acquire.sh status` continues to work. Explicit root-ledger registration is necessary: `fetch.sh` otherwise moves aside an unrecorded checksum-list file whose expected hash and bytes are both `-`. Already correct files copied before a ledger write are registered rather than downloaded again. A cut between promotion and ledger update can recover from the retained staging receipt. HTTP payloads, `.part` files and aria2 control files are moved aside with unique suffixes, not concatenated with cloud copies or silently erased. A valid staged object is reused only after checking its size/hash and plan binding; incomplete objects restart individually.

HTTP acquisition, offline control and AWS staging share a volume writer lock. The host wrapper also refuses **any running container mounting the study volume**, including the unchanged pre-lock `cxr-dl-index`. It never stops a container automatically. A stale empty lock after an abrupt power cut needs explicit `RecoverLock`, which checks that no study-volume container is running before removing only that empty lock directory.

Console output is counts/bytes, hashes and fixed refusal categories. Exactly one matching fixed refusal/status line is retained on failure, including source-access/requester-pays, size, freeze and writer-lock categories. Raw AWS/tool diagnostics and identifier-bearing helper exceptions are withheld. Native stdout/stderr are captured separately without PowerShell 5.1 stderr promotion; unrecognized or ambiguous failure output becomes a generic fixed refusal. Do not inspect the private plans, selected path lists, ledgers, raw HTTP logs or per-file data in an agent transcript. The older `aws_copy.sh` refuses MIMIC-family sources/destinations; use this route.

## Numbered PowerShell procedure after review/integration

Commands below are instructions for a later PI-authorized run, not authorization to execute them now. Start from the integrated main checkout. The wrapper defaults to offline `Plan`. `Stage` and `StageAndAdopt` refuse without `-TransferGo`; supply that switch only after the separate PI transfer go.

1. Enter the integrated checkout:

   ```powershell
   Set-Location __PIXTRA_DRIVE_ROOT_EA2A06B54E7E__\GitHub\transition-matrix-x-ray
   ```

   Expected: working directory changes.

2. Check the existing HTTP index without reading its logs:

   ```powershell
   docker inspect --format '{{.State.Status}} started={{.State.StartedAt}} exit={{.State.ExitCode}}' cxr-dl-index
   ```

   Expected: state/timestamps/exit code only. Leave it running. If it finishes first, reuse its verified index and ledgers.

3. Only if the PI separately authorizes stopping the still-running HTTP index:

   ```powershell
   docker stop cxr-dl-index
   ```

   Expected: `cxr-dl-index`. Keep its container/evidence. The AWS wrapper refuses while it is running.

4. Prepare the offline index plan:

   ```powershell
   .\scripts\host\mimic_aws.ps1 -Phase Index -Action Plan
   ```

   Expected: aggregate listed/pending counts and hashes. A missing checksum root is reported as bootstrap work; this command transfers nothing.

5. Only after the separate cloud-transfer go, stage the index:

   ```powershell
   .\scripts\host\mimic_aws.ps1 -Phase Index -Action Stage -TransferGo
   ```

   Expected: missing checksum roots are staged/adopted, then selected index payloads are staged; counts, bytes and zero failures only.

6. Verify and adopt the index payloads:

   ```powershell
   .\scripts\host\mimic_aws.ps1 -Phase Index -Action Adopt
   ```

   Expected: adopted/already-complete counts, bytes, hashes and original ledgers updated. No network.

7. Run the existing local sample track:

   ```powershell
   docker compose run --rm --no-deps --no-build --pull never -T -e CUDA_VISIBLE_DEVICES= cxr bash scripts/data/acquire.sh sample
   ```

   Expected: aggregate sample counts and manifest hash. The sole integrator then reviews and commits `protocol/mimic_sample_freeze.json` before the next step. The private patient manifest stays in the volume.

8. After the committed sample freeze and transfer go, acquire the selected labels/reports/derivatives:

   ```powershell
   .\scripts\host\mimic_aws.ps1 -Phase Labels -Action StageAndAdopt -TransferGo
   ```

   Expected: freeze/input checks, then aggregate copy/adoption totals with zero checksum failures.

9. Acquire only the selected JPGs:

   ```powershell
   .\scripts\host\mimic_aws.ps1 -Phase Jpg -Action StageAndAdopt -TransferGo
   ```

   Expected: frozen-sample/MS-CXR selection and aggregate verified totals; original JPG ledger updated.

10. If and only if an abrupt cut left the empty writer lock, after all study-volume containers are stopped:

    ```powershell
    .\scripts\host\mimic_aws.ps1 -Action RecoverLock
    ```

    Expected: stale empty lock removed, no transfer. Then repeat the interrupted phase. A nonempty lock or active study-volume container is refused.

The existing `acquire.sh adopt_mimic_index`, `adopt_mimic_labels` and `adopt_mimic_jpg` entry points delegate payload adoption to the same offline CLI. While the pre-lock HTTP index exists or any study-volume writer may be active, the PowerShell wrapper is mandatory for AWS planning/adoption because it checks live Docker volume users. Never bypass its refusal through the container-only adoption aliases; wait for the PI-approved index disposition. SOP-03's later counts-only catalog/archive comparison and every S18/Freeze-3 acceptance gate remain required; successful acquisition does not grant downstream analysis acceptance.
