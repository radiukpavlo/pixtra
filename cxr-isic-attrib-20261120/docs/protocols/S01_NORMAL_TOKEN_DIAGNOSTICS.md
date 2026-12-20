# S01 Normal-token diagnostic contract

_Diagnostic contract, 26 October 2026; generated-first M18-Q01 A component._

## 📋 Status and authority

This describes the [release_structure.py](../../src/cxr_audit/data/release_structure.py) and [stages.py](../../src/cxr_audit/stages.py) diagnostic contract; it is not an execution report or review verdict. The S1 lead owns author validation and execution; the sole integrator owns the required dated record and integration. Actual validation, record application and integration are evidenced by their separate pinned receipts. Exact source/contract review, required record and merge must precede any original diagnostic read.

The public [0905 capture result](__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261026-0905_S1_Codex_to_integrator_16FB93A_ACTUAL_IDENTITY_CAPTURE_PUBLIC_RESULT.md), SHA-256 `98feeff53726e6bc1a46b57be9d0104eccfd3c7c75d4a3c939fc4b35cfb4a483`, records the separate four-field capture's closed input hold and native exits. Its six totals are not diagnostic observations. Original Normal counts, if produced, belong to a separate bound diagnostic report; this contract and the four-field capture do not supply them. External `PREPARATION_ONLY.md` is authoring input, not execution evidence or approval.

Authority files under `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/`:

| Record | Exact SHA-256 |
| --- | --- |
| [PI FINAL0823](__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261026-0823_PI_M18_Q01_Normal_token_diagnostic_probes_A_FINAL.md) | `e4cdf3db039fd7ca553875a2d4662f5df2f8b19e1a5d4eddf9aa44a7efd59e2a` |
| [Exact0814 packet](__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261026-0814_Codex_integrator_M18_S01_S03_FINAL_PI_BATCH_v5_SUBMITTED_Q01.md) | `f7cccd62680b3a5469f891f856288f8be1227d5e8cb5e36a8b99aa9af19b3620` |
| [Integrator0829 scope](__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261026-0829_Codex_integrator_to_S1_16FB93A_RECEIPT_M27_CAPTURE_AND_M18_A_SCOPE.md) | `4b67e726ac6e94957a36a5cc364583d3a1f6b9a86278d6765afee4c8000974a5` |

PI FINAL records the actively selected answer verbatim: **“A — Permit probes (Rec.)”**, no free text, at `2026-10-26T08:22:59+02:00`. Three-line pattern text, including trailing LF: `bd774faa91a1f277dea07eeb3251803a87540f2472dc185aa20d713dd486e4d9`. The complete between-marker block is `41d5ed27cd9315ca19c7e4c15381079b318ccdb2962d52c6093b3459acd25f75`, 5,681 bytes; the packet's disclosed partial-block digest is not its identity.

## 🔧 Opt-in interface and fixed profile

Invocation template inside the approved pinned Linux container, after the prerequisites above; placeholders disclose no private locations:

```text
python -m cxr_audit.cli cohort-build --run-id LOCAL_RUN --inspect-release-structure normal-token-census --source-receipt RECEIPT --source-receipt-sha256 2c62fd2bc583ab790a6d0d9c2d638221a6f4bc6ebccfaf3f93c08ff9094a6451 --structure-binding BINDING --structure-binding-sha256 b3c630c35d7e803ced30f295674bb5841a1838d2d1f256f5d65c0c59020ce299 --data-root READONLY_ROOT --out NEWPUBLIC
```

The existing S01 dispatcher requires a safe run identifier, clean checkout, required options and no mixed construction/inspection options or `--run-root`. `READONLY_ROOT` and `NEWPUBLIC` are absolute container paths. Omitted selector never activates this mode. Schema is `cxr_audit.release_normal_token_diagnostics/1`; profile is `m18_q01_a_normal_text_v1`.

Before source opening, `inspect_release_structure` requires the code-pinned receipt/binding hashes above, and `_normal_metadata_profile` checks exact receipt contents and structural roles:

```json
{"labels":"label","sentences":"sentence_en","groups":"label_group","boxes":null}
```

Receipt schema is `cxr_audit.release_structure_source/1`; binding schema is `cxr_audit.release_structure_binding/1`, with exact source/header hashes, all four role keys and distinct nonnull columns. Missing/swapped roles, Spanish substitution, box bindings and self-repinned alternate profiles refuse.

| Physical profile | Required value |
| --- | --- |
| Archive | `master_table.csv.zip`; 590517 bytes |
| Archive SHA-256 | `3e1d27c603f7b89d36dec0b69d03b45714deb5e6aa866ba0e008987c2f40d9ba` |
| Inventory SHA-256 reference | `4fff05ce193c04393d42f75e7fc852e72893410a0f2f8883e0abd16efda542be` |
| Physical header SHA-256 | `5b33e06c30860721619f402b4579344a573a4bb707fa456210ad786f125aa8fc` |
| Header form | 291 bytes; UTF-8/no BOM/LF; `excel_comma_doublequote` |
| Member-name SHA-256 | `3661c29b576182c26b9ed47fbd8dd11ea52eb2fc595343c6c05f1ba5afdb0f52` |
| Declared member bytes | 2888674; receipt `zip_member=null` |

The exact ordered header is:

```text
StudyID,ImageID,label,boxes_count,extra_boxes_count,locations,prior_study,progression_status,prior_imageID,sentence_en,sentence_es,study_is_benchmark,study_is_validation,split,PatientID,patient_is_benchmark,PatientBirth,PatientSex_DICOM,StudyDate_DICOM,StudyDate,PatientAge,label_group,Year
```

ZIP/member/header checks necessarily read transport metadata; `_normal_archive_profile` enforces these exact values before row classification. The referenced inventory is not independently loaded/authenticated.

## 📚 Predicates and complete finite domain

Apply only to the CSV-decoded `label_group` string, in this order:

```python
value == "Normal"
re.fullmatch(r'\[[ \t\r\n]*"Normal"[ \t\r\n]*\]', value) is not None
re.fullmatch(r"\[[ \t\r\n]*'Normal'[ \t\r\n]*\]", value) is not None
```

Their outcomes are respectively `EXACT_NORMAL_SCALAR_TEXT`, `EXACT_NORMAL_JSON_SINGLETON_TEXT`, `EXACT_NORMAL_PY_SINGLETON_TEXT`; every other string yields `OTHER_GROUP_TEXT_UNRESOLVED`. JSON/PY names identify surface syntax only. Only ASCII space/tab/CR/LF inside brackets, outside token quotes, is allowed. No outer padding, trim, casefold, Unicode normalization, escape decoding, eval, general list/JSON decoder, search, `$`-anchor substitute, sentence meaning, alias, whitelist extension or E2L decoding is added.

Labels reuse `literal_label_shape`: `EMPTY_TEXT`, `WHITESPACE_ONLY`, `EMPTY_BRACKETS_TEXT`, `BRACKETED_OTHER_TEXT_NOT_DECODED`, `OTHER_TEXT_NOT_DECODED`, `EXACT_NULL_SPELLING`, `EXACT_NONE_SPELLING`, `EXACT_NAN_LOWER_SPELLING`, `EXACT_NAN_MIXED_SPELLING`. The last four match exactly `null`, `None`, `nan`, `NaN`; they establish no actual nullness. Existing whitespace/bracket predicates remain unchanged.

English reuses `sentence_presence`: `EMPTY_TEXT`, `WHITESPACE_ONLY`, `NONEMPTY_TEXT`. Boxes contribute only `ROLE_NOT_BOUND`, without a source-cell predicate.

`_normal_counts(rows, positions)` is pure aggregation beneath actual-profile authorization, returning `(Counter,total)`. Every decoded record contributes once to a tuple in labels/sentences/groups/boxes order. Sorted sparse positive cells contain `labels_shape`, `sentences_shape`, `groups_shape`, `boxes_shape`, `count`; `dimension_outcomes` declares every outcome, including unobserved ones. Maximum `4×9×3×1=108`; counts sum to `total_rows`. Scope is `WHOLE_TABLE_NO_FILTER_NO_SPLIT_BREAKDOWN`: no filtering, deduplication, sampling or split interpretation.

The 8787 end-count check is a known source consistency fact, never a population estimate or substituted count. Constructing 108 generated cells would demonstrate constructed coverage only; it would establish neither actual occupancy nor original provenance. Unmatched/mixed/case/padding/escape/malformed group strings stay unresolved.

## 🔐 Transport, publication and preservation

`table_rows` remains the single strict CSV decoder: strict UTF-8-sig, `newline=""`, Excel comma/doublequote framing, quoted multiline fields and exact row width. CSV framing is removed once; no second value decoder follows. Complete EOF/CRC and count conservation are mandatory.

| Existing finite bound | Limit |
| --- | --- |
| Each metadata file | 65536 bytes; exact 64-lowercase-hex pin; duplicate/nonfinite JSON refused |
| Archive | 22–67108864 bytes; at most 16 safe, unique ZIP entries |
| Member | One regular unencrypted CSV, stored/deflated; 1–536870912 bytes |
| Header | 1–65536 bytes; 1–256 unique unpadded names, each at most 256 characters |
| Decoded field / row | 1048576 field characters; 2097152 total UTF-8 bytes per row |
| Records / serialized report | 2000000 records; 1048576 report bytes |
| Destination basename | 1–128 permitted ASCII characters |

Normal mode additionally requires the narrower fixed profile above. Bounds refuse overflow rather than truncate. Source must be singly linked, regular and read-only mounted. `capture_source` holds the same descriptor; its finally path rehashes actual bytes and compares descriptor/path signatures. `_read_normal_source` supplies `code_execution.require_unchanged`, including parser-failure unwind. Reported before/after hashes are measured. Code checks establish clean commit identity, not full platform attestation or immunity to transient host writes; parent retains image/runtime/hash closure.

Public metadata is limited to fixed schema/status/limitations, enums/counts, source/header/member/receipt/binding provenance, roles, limits, CRC and code-execution identity plus PI1857/D-A9/M18/packet/pattern pins. Status remains `OBSERVED_NOT_ADMITTED`, `accepted=false`, membership `NOT_ASSIGNED`, input acceptance `HELD`, sealed outputs `REFUSED`.

Absolute output must be new, outside overlapping source paths, with nonsymlink directory parents and no sealed/partition path components. Exclusive `report.json.pending` is flushed/fsynced, code rechecked, hard-linked without overwrite to `report.json`, then directory-fsynced. Pending evidence remains. Failures preserve owned attempts and, where possible, exclusive `failure.json` with `INCOMPLETE_REFUSED` and a fixed `STRUCTURE_*` reason from `NORMAL_REFUSAL_CODES`; all other text, including unknown code-shaped strings, becomes `STRUCTURE_PRIVATE_INPUT_REFUSED`. Legacy refusal handling is unchanged.

Never export private paths/maps, source values/sentences/labels/examples, identifiers, row ordinals/flags/hashes, relations, private descriptors or per-split counts. Source/header/code provenance hashes are distinct from prohibited row/identifier digests.

## 📌 Unchanged scientific boundaries

Legacy header/census/literal schemas and capture/privateconsumer contracts remain unchanged. Completed observations are not replayed.

[D-A9 FINAL](__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261024-1431_PI_D-A1_negative_row_policy_FINAL.md), SHA-256 `90086ebbcb1f0624bcf4ed18624d5b55e2cd74af359cc246ec1e458eb01e0cbd`, and [D8 clarification](__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261024-1520_PI_D-A9_scope_clarification_D8_unchanged_FINAL.md), SHA-256 `3d930e56f898d0a2d3bc7d0a3a01f1edadebbe0719b9130514b85cab36c5ec3b`, preserve primary `tiered_negatives_v3` (reviewed/all released E2L labels/Normal-study) and sensitivity `whitelist_only`. The PI states, “D-A9 adds no route and removes none.” Released E2L requires its original encoding to be established.

This new schema reports `negative_policy=UNCHANGED_D8_TIERED_NEGATIVES_V3_PRIMARY_AND_WHITELIST_ONLY_SENSITIVITY`, pins that clarification in `da9_scope_clarification_sha256` and keeps `primary_e2l_coverage=PRIMARY_E2L_COVERAGE_UNRESOLVED`. No whitelist-only implementation silently stands in for the registered primary. The inherited `UNCHANGED_NORMAL_STUDY_AND_EXACT_WHITELIST_ONLY` string stays unchanged in legacy schemas and is not an exhaustive policy definition. No registered route or frozen policy changes.

Syntax counts authenticate no Normal purity/membership, negatives, category absence, physical decoder, geometry or population. Scientific acceptance, domains/strata, source joins/QC/whole-head/PRIMARY_E2L/shared-signing/caller/W dependencies remain unresolved. Both old-gap histories, seals/HG and frozen23/lock/uv.lock/Dockerfile/image holds persist, as do fit, clinical-access, cloud/spend/upload/tag/OSF/push holds. No required head or analysis is dropped.
