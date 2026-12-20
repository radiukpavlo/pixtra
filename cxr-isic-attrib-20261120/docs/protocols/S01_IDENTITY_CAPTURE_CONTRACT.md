# S01 four-field identity capture contract

Authoring status: implementation description for exact0553; generated author
validation, exact source/contract review and integration are **PENDING**. No
original read or successful execution is claimed here. Authority is
`20261026-0553_Codex_integrator_to_S1_ACTUAL_IDENTITY_CAPTURE_CONSUMER_PLAN_APPROVE_WITH_CHANGES.md`,
SHA-256 `ae87d84f20d842f8d1dbdf7cc728ea58eebea6fddc3f9b6e4f60632edd4a464e`.

**New local original invocation is HELD until the exact code and this contract
receive APPROVE and are MERGED under M27/M12.** This operator/governance
prerequisite is external to `CodeExecution`: its clean-commit checks establish
code identity, not cryptographic code approval, image/platform attestation or
permission. Capture never grants scientific admission.

## API and single S01 interface

`data.identity_projection.inspect_identity_projection(*, mode, private_out, out,
code_execution, case=None, source_receipt=None, source_receipt_sha256=None,
data_root=None)` implements capture, private publication and same-call readback.
Required keyword-only `mode` is `synthetic_fixture` or `local_metadata`.
`_make_consumer` creates a private single-use closure; there is no exported
disk-manifest admission API or `VerifiedIdentityCandidate` authority type.

The CLI uses only the existing S01 command:

```text
python -m cxr_audit.cli cohort-build --run-id GENERATED_RUN --inspect-identity-projection synthetic_fixture --projection-case CASE --private-out NEWPRIVATE --out NEWPUBLIC
python -m cxr_audit.cli cohort-build --run-id LOCAL_RUN --inspect-identity-projection local_metadata --source-receipt RECEIPT --source-receipt-sha256 RECEIPT_SHA256 --data-root READONLY_ROOT --private-out NEWPRIVATE --out NEWPUBLIC
```

The stage option registry and `cohort_build` dispatch expose this isolated route.
Mixed/orphan options refuse before code or source access; existing
N4/header/census/identity typed-refusal precedence is retained. Generated author
validation remains pending at document preparation. The local example is a
contract description, not invocation permission.

The API requires an S01 `CodeExecution`, safe run identifier and 40-character
lowercase hexadecimal commit. Generated mode requires one fixed case and refuses
receipt/root inputs; local mode requires the fixed receipt pin and root and
forbids a case. Cases are `unbound_repeat`, `unbound_many`, `opaque_text`,
`bound_train`, `bound_multi`, `bound_patient_conflict`, `bound_unknown_split`.
Only generated `bound_` cases simulate semantic bindings. Existing
`source_identity.project_identity` now requires explicit keyword-only
`mode="synthetic_fixture"`; its generated provenance remains buffer consistency,
and its production refusal remains before input inspection.

## Fixed physical profile, unbound semantics

These are already recorded metadata, copied from the implemented constants;
preparing this contract did not reopen the source:

| Pin | Value |
|---|---|
| Archive | `master_table.csv.zip`, 590517 bytes |
| Archive SHA-256 | `3e1d27c603f7b89d36dec0b69d03b45714deb5e6aa866ba0e008987c2f40d9ba` |
| Inventory SHA-256 | `4fff05ce193c04393d42f75e7fc852e72893410a0f2f8883e0abd16efda542be` |
| Receipt SHA-256 | `2c62fd2bc583ab790a6d0d9c2d638221a6f4bc6ebccfaf3f93c08ff9094a6451` |
| Header SHA-256 | `5b33e06c30860721619f402b4579344a573a4bb707fa456210ad786f125aa8fc` |
| Member-name SHA-256 | `3661c29b576182c26b9ed47fbd8dd11ea52eb2fc595343c6c05f1ba5afdb0f52` |

Receipt schema is `cxr_audit.release_structure_source/1`, with exactly `schema`,
`relative_path`, `bytes`, `sha256`, `inventory_sha256`, `zip_member`. The member's
literal name is **UNKNOWN**; receipt `zip_member=null`. Selection requires the
sole regular CSV, the recorded name hash and declared 2888674 uncompressed bytes.
The 291-byte header is strict UTF-8, no BOM, LF, `excel_comma_doublequote`, with
these 23 ordered names:

```text
StudyID,ImageID,label,boxes_count,extra_boxes_count,locations,prior_study,progression_status,prior_imageID,sentence_en,sentence_es,study_is_benchmark,study_is_validation,split,PatientID,patient_is_benchmark,PatientBirth,PatientSex_DICOM,StudyDate_DICOM,StudyDate,PatientAge,label_group,Year
```

Selected positions are ordered `StudyID, ImageID, PatientID, split`. All actual
field meanings, key domains, logical types, cardinalities and split vocabulary
remain **UNBOUND**. Header names authenticate selectors only. Expected 8787
source logical records is a profile check, never population, studies, images, W
count or `authorizing.object_count`. A caller hash, fixture provenance or
`APPROVED`/`verified` flag cannot authenticate another source: local receipt
content and all fixed profile pins must match.

## Finite transport and retention limits

Defaults below are exact `ProjectionLimits` values. Limits refuse without
truncation, sampling or a partial successful candidate.

| Member | Maximum | Unit/scope |
|---|---:|---|
| `archive_bytes` | 67,108,864 | Compressed archive bytes |
| `member_bytes` | 536,870,912 | Uncompressed member bytes |
| `header_bytes` | 65,536 | Header bytes, including terminator |
| `field_characters` | 1,048,576 | Decoded CSV field characters |
| `field_utf8_bytes` | 4,194,304 | UTF-8 bytes per decoded field |
| `record_characters` | 4,194,304 | Logical CSV wire characters |
| `record_utf8_bytes` | 8,388,608 | Logical CSV wire UTF-8 bytes |
| `decoded_record_utf8_bytes` | 2,097,152 | Sum of decoded field bytes across the entire row |
| `records` | 100,000 | Logical data records, excluding header |
| `retained_field_utf8_bytes` | 16,777,216 | Four selected fields, summed with multiplicity |
| `relation_edges` | 100,000 | Distinct raw four-tuples |
| `ordinal_references` | 100,000 | Relation ordinal references; also bounds retained rows |
| `ledger_bytes` | 67,108,864 | `rows.jsonl` |
| `relation_bytes` | 67,108,864 | `relation.jsonl` |
| `descriptor_bytes` | 65,536 | Each input/result descriptor and result staging file |
| `journal_bytes` | 4,096 | `pending.json` |
| `private_failure_bytes` | 16,384 | Private `failure.json` |
| `public_report_bytes` | 8,192 | Each public report/staging/failure file |

Receipt metadata also has a 65,536-byte cap. Shared transport permits at most 16
ZIP entries, exactly one nondirectory CSV, stored/deflated and unencrypted;
unsafe/duplicate names refuse. Header permits at most 256 unique names, each at
most 256 characters. Character and wire-byte limits include CSV quoting and
physical newlines across multiline records; the decoded-row 2 MiB limit is
separate and applies to selected **and unselected** fields. The generated source
ZIP is retained separately; archive limits still apply at scanning.

`RS.table_rows` is the shared strict CSV engine, with strict UTF-8 decoding,
header/width checks and restored process CSV field limit. Optional projection
limits add wire/field-byte bounds; existing census retains its original field,
decoded-row and 2,000,000-record limits and unchanged schemas/results. ZIP/CSV
framing scans and transiently decodes the mixed table. Only four selected
transport strings persist in capture structures: no trimming, casts, case or
Unicode normalization, aliases, list/eval decoding, null interpretation or
outcome storage. This is an original mixed-table read, not label-blind I/O.

## Conservation and compatibility

Let R be zero-based logical data-record ordinals. `rows.jsonl` records each
ordinal exactly once as `{ordinal,fields,disposition}`, with four ordered strings.
`relation.jsonl` is a separate view of R: sorted distinct `{fields,ordinals}`
tuples preserve every duplicate occurrence and one-to-many association.
Relation references cover R exactly once. Resolved and unresolved sets are
disjoint and their union is R; never add unresolved rows to relation occurrences
as another population. Actual dispositions are all `UNBOUND`; a technically
complete capture can therefore have every ordinal unresolved. Raw token reuse
under unbound domains is an observation, never an invented conflict.

Bound fixtures retain contradiction participants as
`UNRESOLVED_BOUND_CONTRADICTION`; other ordinals are `RESOLVED_FIXTURE_ONLY`.
They check nonempty identifiers, canonical split tokens, study/patient,
image/(study,patient) and patient/partition consistency. Contradictions yield
`LEGACY_BOUND_CONTRADICTION_REFUSED`. A consistent multi-image study remains
preserved and yields `LEGACY_TRAINING_INDEX_CARDINALITY_UNSUPPORTED`.
Otherwise distinct tuples reach extracted `PG.validate_split_index` unchanged:
nonempty required fields; exact `train/validation/test`; consistent patient
partition; unique study and image identifiers; nonempty training membership.
It does not require all partitions. Results are compatible-not-admitted or
refused. `load_release` still performs those checks before master, annotation or
projection access. Capture neither calls that outcome reader nor manufactures
separated training files. Actual semantic/legacy evaluation remains UNBOUND.

## Live closure and private publication

Shared `RS.capture_source` holds the source descriptor, checks regular/single-link
identity against pathname and receipt, hashes captured bytes before parsing,
and independently rehashes/rechecks descriptor, path, size and code in `finally`
on success and parse failure. Local mode requires a Linux-container read-only
source mount. After-digests are measured, not copied expected pins.

The same call holds private payload readers. An ephemeral secret/nonce MAC and
exact context association bind their frame to the live source/profile/code and
file identities. The single-use consumer additionally rereads source FD/path,
rescans source bytes, rederives descriptor/ledger/relation/conservation and
compares exact held payload bytes/hashes. Cross-call contexts, serialized
sentinels and counterfeit flags provide no authority. Python private
constructors/types alone prove no security property. These checks do not defend
a compromised host, arbitrary same-process code or transient host writes between
checks; they are not physical power-loss guarantees.

`NEWPRIVATE` must be a new owned workstation-private derived directory outside
code, repositories, coordination/evidence and source. Roots must be absolute,
canonical, link-free and mutually disjoint; credential/sealed/archive/checkpoint
routes refuse. Existing safe parents are required. Fixed filenames contain no
identifiers: `pending.json`, `input_descriptor.json`, `rows.jsonl`,
`relation.jsonl`, `descriptor.json.pending`, `descriptor.json`, `failure.json`.
Generated mode additionally retains sibling `NEWPRIVATE.source/master_table.csv.zip`.
Input/result schemas are `cxr_audit.identity_physical_profile/1` and
`cxr_audit.identity_capture_result/1`.

Serialization is sorted-key compact JSON, `ensure_ascii=false`, strict UTF-8,
no NaN, trailing LF; JSONL uses one object per line. Creation uses exclusive
no-follow files, mode 0600/directories 0700, fsync and held readback against file
and directory identities. Final descriptors/reports use exclusive hard links
from staging, retaining both links. Preserve incomplete attempts/failures without
overwrite or cleanup. The journal intentionally remains
`INCOMPLETE_IDENTITY_CAPTURE_ATTEMPT` even on success. Final descriptor **and
successful call** establish technical completion only; leftover final files
alone cannot establish success after a later refusal.

## Public boundary and remaining holds

`NEWPUBLIC/report.json` has schema `cxr_audit.identity_capture_public/1`.
Fixed string keys are `schema`, `stage`, `mode`, `status`, `code_commit`,
`semantic_domains`, `legacy_compatibility`, `authorizing_object_count`,
`real_input_acceptance`, `source_attribution`. `technical_capture_verified=true`;
`accepted`, `scientific_admission`, `read_authorized`, `upload_authorized=false`.
Status is `IDENTITY_CAPTURE_VERIFIED_NOT_ADMITTED`, object count `UNAVAILABLE`,
real acceptance `HELD`. Attribution is `GENERATED_NOT_SOURCE_AUTHORITY` or
`SOURCE_BYTE_PIN_ONLY_SEMANTICS_UNBOUND`; semantic domains are `UNBOUND` or
`SIMULATED_FIXTURE_ONLY`. Compatibility uses only the five results described
above, including `UNBOUND`, `LEGACY_TRAINING_INDEX_REFUSED` and
`LEGACY_TRAINING_INDEX_COMPATIBLE_NOT_ADMITTED`.
`totals` contains only nonnegative exact integers: `logical_records`,
`raw_relation_tuples`, `relation_ordinal_references`, `resolved_record_ordinals`,
`unresolved_record_ordinals`, `retained_field_utf8_bytes`. `limits` contains the
positive integer table above. Only verified local mode adds `source`:
integer `bytes_before/bytes_after` and string `sha256_before/sha256_after/header_sha256`,
restricted to the known original pins. No private object repr/asdict is exported.
No row IDs/values/examples/ordinals, payload or whole-identity hashes, private
paths or per-split counts enter reports, logs, exceptions or LLM-visible output.
Failures expose fixed `PROJECTION_` reason codes; native text stays suppressed.
Private failures retain status/reason/exception-class name and, when a source
context was obtained, its actually observed before/after source hashes and sizes.
An uncompleted observation remains null; no expected pin fills that gap.
Allowed suffixes are `MODE_REFUSED`, `OPTIONS_REFUSED`, `CODE_REFUSED`,
`PATH_REFUSED`, `OUTPUT_EXISTS`, `DIRECTORY_DRIFT`, `PROFILE_REFUSED`,
`SOURCE_REFUSED`, `LIMIT_REFUSED`, `PAYLOAD_DRIFT`, `CONTEXT_REFUSED`,
`CONTEXT_REUSED`, `CONSERVATION_REFUSED`, `PRIVATE_OPERATION_REFUSED`.

N1 required mode, N2 actual cardinality, N3 separately reviewed real identity
digests remaining private, and N4 journal semantics carry. Both
`acceptance_components` and `stageio` real-input holds remain unconditional.
Genuine development strata must later feed the registered
`load_split_policy/assign_validation_subroles`: per-stratum `validation-v3|`
SHA-256 ranking, identifier tie-break, even/select, odd/gate, singleton/select.
No owner membership file or all-indeterminate substitute is introduced.

Original joins/decoder, geometry/orientation/landmarks, registered M16 QC,
excluded-image identity, whole selected heads/`PRIMARY_E2L`, shared HMAC, real
caller, W/signing/publication and HG gates remain pending. Capture counts confer
no source authority or authenticated `authorizing.object_count`. D-A9/Table A.1
remain unchanged; M18 Normal predicates remain unapproved. Frozen values, S05
freeze/images, seals, cloud/credentials/billing/spend, uploads, tags/OSF and push
holds all carry. Preserve both historical sets of eight unresolved preservation
gaps, old NONPASS evidence and the untouched64893 administrative-reader history.
No restart, replay, new success evidence or approval follows this document.
