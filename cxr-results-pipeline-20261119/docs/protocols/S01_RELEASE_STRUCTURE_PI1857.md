# S01 release structure under PI FINAL1857

Authoring record, 25 October 2026. This document describes software source, not
a performed read, measured header, census result, acceptance or review verdict.
No tests or fixtures were run for this authoring task. The lead owns runtime,
review, integration and all real-read decisions.

## Authority and the archived route

Binding records are in `__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/`:

| Record | Verified SHA-256 |
| --- | --- |
| `20261025-1857_PI_Modal_acceleration_interview_FINAL.md` | `f2409804f97220f9e30603454284ddb8411ba8852a2ad241df46a6ad7b687992` |
| `20261025-1908_Codex_integrator_to_S1_Stream2_Stream3_PI1857_APPLIED_ACTIONS_AND_STANDING_SYNTHETIC_RULES.md` | `d4d7659f2b54bf5297c7a5b474409fbc5354279333474196c8bc5b7fdc26d3d9` |

The following are the FINAL's chosen descriptions, quoted verbatim:

**M-11:**

> The release you downloaded from BIMCV, already hashed in the 40-file inventory, defines its own columns. The header is read from that exact hash-verified file, and a dated amendment records this declaration. No external column document is required.

**M-12:**

> Back to the protocol default (D18): the pinned Linux container, a read-only mount, and the file's SHA-256 checked before and after the read. This drops the Windows-native exception you chose on 24 Oct, along with the guard/owner/recorder chain S1 is building for it.

**M-13:**

> Code in the container counts the encoding patterns over the whole table (e.g., empty label list together with a negative sentence) and reports aggregate pattern counts only: no row IDs, per-row values or per-split breakdown. Your conservative D-A9 policy is unchanged.

**M-27:**

> Only workstation-local reads of the hashed release, in the pinned container. Code refuses sealed-partition outputs, only aggregate results are reported to agents, and nothing is uploaded. S03 still needs HG-7 and HG-9.

**M-31:**

> S1 stops that chain. Its files stay unchanged as history, nothing is deleted, and the v7 controls run as an ordinary synthetic test under standing rules. S1 moves to the container header read, the negative-row census and S01 real acceptance.

M-11 replaces `PROFILE_UNAVAILABLE`; M-12 replaces the native exception. Under
M-31 the old guard/owner/recorder/fake-preflight files remain unchanged history,
including known gaps and findings. Administrative reader session `64893` is left
alone: no polling, cancellation, retry or replacement, and its completion is not
a prerequisite for this path. No native-exception amendment is applied here.

The integrator explicitly requires **exact real-read code reviewed APPROVE and
merged before any real S01/S02 read**. M-27 then supplies standing local-run
authorization; it does not certify inputs or approve uploads. Stream 3/root own
the required dated amendment coverage, including M-11/M-15. This document edits
no amendment, frozen value, recipe-lock path, `uv.lock`, `Dockerfile` or image.

## Implemented interface and source pin

The implementation is [release_structure.py](../../src/cxr_audit/data/release_structure.py),
dispatched by [padchest_gr.py](../../src/cxr_audit/data/padchest_gr.py) through the
S01 options in [stages.py](../../src/cxr_audit/stages.py). Use the existing
`python -m cxr_audit.cli S01` entrypoint, a safe `--run-id`, explicit absolute
`--data-root` and a new `--out` directory. A clean checkout and unchanged executing
code are required. This inspection cannot be mixed with cohort construction,
head/QC/fold inspection, generated header/N4 modes or `--run-root`.

`--source-receipt` is a small JSON metadata receipt selected from the existing
40-file inventory; `--source-receipt-sha256` binds its exact bytes. The six fields
below are the complete source-receipt schema. All `PLACEHOLDER_*` strings are
deliberately non-operational: replace them from existing authorized metadata,
including replacing the `bytes` string with an integer. No digest, size, member
name or column is measured or invented by these examples.

```json
{
  "schema": "cxr_audit.release_structure_source/1",
  "relative_path": "master_table.csv.zip",
  "bytes": "PLACEHOLDER_INTEGER_FROM_EXISTING_INVENTORY",
  "sha256": "PLACEHOLDER_ORIGINAL_ARCHIVE_SHA256_FROM_INVENTORY",
  "inventory_sha256": "PLACEHOLDER_EXISTING_INVENTORY_SHA256",
  "zip_member": null
}
```

`relative_path` is fixed by the implementation. `zip_member: null` selects the
sole eligible CSV; an explicit member name is permitted only if already known
and bound. No actual inventory/source digest is transcribed here. Preserve the
existing inventory pin as a reference; do not re-inventory original files to
prepare documentation. The reader compares the archive with the receipt's size
and digest, but does not load/authenticate the inventory named by
`inventory_sha256`. The lead must preserve that provenance link. Neither receipt
nor its hash creates a new source-owner declaration, semantic contract,
membership authority, signature or gate approval.

## Two steps: measured header, then explicit roles

1. After the merged-code prerequisite, the lead obtains a **header** report from
   the exact pinned original. The following is an invocation template inside
   the approved container, not a launch command or a claimed run:

   ```text
   python -m cxr_audit.cli S01 --run-id PLACEHOLDER_header_run --inspect-release-structure header --source-receipt /metadata/PLACEHOLDER_source_receipt.json --source-receipt-sha256 PLACEHOLDER_RECEIPT_SHA256 --data-root /input/PLACEHOLDER_release_root --out /evidence/PLACEHOLDER_header_attempt
   ```

   Header mode accepts no structural binding. It reports column spellings,
   physical-header SHA-256, byte length, UTF-8/BOM/terminator and fixed dialect.
   Spelling alone establishes no semantic role, type, negative encoding, join,
   membership or QC result.

2. Using the measured header, the lead prepares a separate exact-byte-pinned
   **structural binding**. It contains exactly these keys:

   ```json
   {
     "schema": "cxr_audit.release_structure_binding/1",
     "source_sha256": "PLACEHOLDER_SAME_ORIGINAL_ARCHIVE_SHA256",
     "header_sha256": "PLACEHOLDER_MEASURED_PHYSICAL_HEADER_SHA256",
     "roles": {
       "labels": "PLACEHOLDER_EXACT_MEASURED_LABEL_COLUMN_NAME",
       "sentences": "PLACEHOLDER_EXACT_MEASURED_SENTENCE_COLUMN_NAME",
       "groups": null,
       "boxes": null
     }
   }
   ```

   These column strings are placeholders, not observed release names. Labels and
   sentences must name distinct actual header columns; groups and boxes may be
   null or distinct actual columns. All four role keys are required. A null role
   produces `ROLE_NOT_BOUND`, not a claim that the source lacks that information.
   The code verifies header membership and uniqueness, not semantic correctness
   of the caller's role choice. Unclear roles stay unresolved; do not guess them.

   ```text
   python -m cxr_audit.cli S01 --run-id PLACEHOLDER_census_run --inspect-release-structure census --source-receipt /metadata/PLACEHOLDER_source_receipt.json --source-receipt-sha256 PLACEHOLDER_RECEIPT_SHA256 --structure-binding /metadata/PLACEHOLDER_structure_binding.json --structure-binding-sha256 PLACEHOLDER_BINDING_SHA256 --data-root /input/PLACEHOLDER_release_root --out /evidence/PLACEHOLDER_census_attempt
   ```

Census reparses the complete table without filtering or splitting it. It counts
tuples of the four bound roles' lexical shapes and checks that pattern counts
sum to total rows. No row IDs, per-row values/hashes/examples, sentence text,
group values, boxes, split counts or membership lists are exported. This is the
narrow M-13 structural observation, not permission to unseal outcomes or produce
partition artifacts. HG-9's later per-split summary is a separate M-28 product.

## Supported physical formats and report meaning

The new reader uses standard-library ZIP/CSV handling; it does not inherit the
older generated-only reader's LF-only or one-byte-deflate contract. Supported
input has one non-directory `.csv` member, at most 16 ZIP entries, safe member
paths, stored/deflated compression, no encrypted CSV, and the permitted regular
member type. A caller-specified member must match. Other structures refuse.

The header is one physical line of strict UTF-8 with optional BOM, comma
separation and double-quote CSV syntax (`excel_comma_doublequote`). LF, CRLF and
EOF termination are supported; embedded CR/LF in the header payload refuses.
Columns must be nonempty, unique, equal to their stripped spelling and contain
no characters below U+0020, with at most 256 columns and 256 characters per name.
This is not delimiter detection;
an apparent single-column semicolon/tab header refuses. Census uses the same
strict CSV dialect, permits CSV-quoted multiline data fields and requires every
record to have exactly the header width.

| Lexical result | Exact observation |
| --- | --- |
| `EMPTY_TEXT` | Empty CSV field |
| `WHITESPACE_ONLY` | Nonempty text consisting only of whitespace |
| `EMPTY_BRACKETS_TEXT` | `[` and `]` containing only optional whitespace |
| `BRACKETED_OTHER_TEXT_NOT_DECODED` | Other text starting `[` and ending `]` |
| `OTHER_TEXT_NOT_DECODED` | All remaining text |
| `ROLE_NOT_BOUND` | Optional role explicitly null in the binding |

These are lexical buckets, **not a list parser or negative-sentence classifier**.
Bracketed text is not validated as JSON/Python, and no element alignment,
label-to-sentence relationship or clinical polarity is decoded. Empty labels,
empty boxes, sentence presence and bracket patterns never establish category
absence. D-A9 stays unchanged: the registered `tiered_negatives_v3` primary keeps
reviewed sentences, all released E2L labels and Normal studies; `whitelist_only`
stays the sensitivity. Released E2L still requires the original encoding. The
report binds D-A9 FINAL SHA-256
`90086ebbcb1f0624bcf4ed18624d5b55e2cd74af359cc246ec1e458eb01e0cbd`.
Its [D8 clarification FINAL](__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261024-1520_PI_D-A9_scope_clarification_D8_unchanged_FINAL.md),
SHA-256 `3d930e56f898d0a2d3bc7d0a3a01f1edadebbe0719b9130514b85cab36c5ec3b`,
states, “D-A9 adds no route and removes none.” The legacy report's abbreviated
policy string is not an exhaustive policy definition. Primary released-E2L
coverage remains an unresolved acceptance dependency; whitelist-only coverage
cannot silently replace it. No route, decoder, binding or frozen value changes.

Successful publication is `report.json` in a new directory, with schema
`cxr_audit.release_structure_inspection/1`, status `OBSERVED_NOT_ADMITTED`,
`accepted=false`, `real_input_acceptance=HELD`, `cohort_membership=NOT_ASSIGNED`
and sealed-partition outputs `REFUSED`. It binds source/receipt/binding/code and
PI-decision identities. A header-only read records `member_crc_checked=false`;
a completed census records true. A header report is no full-member integrity
check. Partial evidence is preserved; fixed-code refusal/failure records do not
become success merely because files exist.

## Runtime boundaries and limits

The lead binds the actual pinned Linux image ID and uses a read-only source
mount on the workstation. The module checks Linux, `/.dockerenv` and the source
filesystem's read-only flag; these checks do not authenticate the image, host,
PI approval, reviewed merge or platform. Preserve existing container isolation
and resource rules; do not rebuild/pull the protected image.

The source must be a regular single-link file of the receipt's exact size. The
reader hashes the complete raw archive before parsing, then rehashes the open
descriptor and rechecks descriptor/path identity after parsing, including parser
failure. Lasting source drift refuses without repair. A read-only container
mount does not stop host-side writers; before/after identity/hash observations
do not detect every transient write or supply an atomic snapshot. Header-mode
buffering is not a certified one-byte decoder/no-lookahead boundary.

Operational maxima are 67,108,864 archive bytes, 536,870,912 declared CSV bytes,
65,536 physical-header bytes, 1,048,576 characters per CSV field, 2,097,152 UTF-8
field-value bytes per record and 2,000,000 records. Metadata inputs are limited
to 65,536 bytes and the report to 1,048,576 bytes. These guards can refuse an
otherwise valid release; do not silently raise them or call refusal acceptance.

Output must be new, absolute, separate from the source root, with existing real
directory parents. Exact path components `train`, `validation`,
`validation_select`, `validation_gate`, `test`, `rsna`, `mimic` or `sealed`
(case-insensitive) refuse before receipt/source IO. This path guard supplements
the aggregate report schema; it is not proof of scientific partition separation.

## Remaining S01, S02 and HG-9 prerequisites

The following findings come from software source only. None is a measured
real-input result or an extra clinical/owner gate.

| Area | Required evidence and current implementation boundary |
| --- | --- |
| S01 admission and negatives | Header/census do not supply the real physical decoder, source joins, training separation, exact negative encoding, frozen binding, original-source acceptance or complete provenance. Existing `load_release` expects already separated train-only annotations/master/projection plus a label-free split index; it does not derive them from the mixed release. Retain unresolved tokens, quarantine and D-A9 limitations. |
| Membership/N4 | M-14 makes the actual official release split plus the registered SPEC validation sub-split recipe the authority; no separate owner membership file is required. Establish that the split exists and is unambiguous before applying it. If absent/ambiguous, return that factual blocker through the M-18 batch. Header/census assigns no membership; the old production witness mode still refuses and the real release-derived witness/consumer path needs implementation and acceptance. |
| Whole heads | M-15 supplies public Table A.1 authority with its paper/not-authenticated-against-release limitation; excerpt SHA-256 is `f78c1191c77a6cf4fb104459a9d772f2ddeb0a204fe458fd30aff43185119e58`. Preserve every selected category/order and uncovered or unresolved labels. Do not infer negatives, drop a head or publish a partial final head file. Candidate inventories are not complete frozen heads or final acceptance. |
| S02 and technical QC | M-16 states no owner QC records exist; registered automated decode/canvas/CheXmask QC is the record. Preserve failed/pending dispositions and group-level pending/unassessed limitations/counts; unavailable evidence is not a measured zero. Do not invent clinical adjudication or recruit clinicians. Existing `pending_review` panels and false manual-QC flags remain honest historical/component states, not a newly imposed clinical gate. |
| Actual S02 coverage | `padchest_canvas.build_padchest_cache` supports train only and refuses other partitions before payload reads, despite the broader stage summary. It emits `BUILT_NOT_YET_ANALYSIS_ELIGIBLE`/`PARTIAL`. `cache_verification` independently compares the first twenty retained rows and every exclusion; `RECOMPUTED_NUMERIC_MATCH` is not exhaustive retained-row equality or S01/S02 acceptance. Fewer than twenty cannot satisfy that numeric check. Bind source, units, geometry, execution, masks, exclusions and full stage provenance. |
| HMAC and shared acceptance | `copy_source` inventories components; `copy_io` compares distinct supplied copies, and `complete_copy` adds a synthetic placement component. These do not provide the missing real release-driven HMAC repacking/package producer or trusted final shared acceptance. Preserve complete head scope, typed null/unknown geometry, folds, masks, labels and bitwise canvas equality; no source IDs or secrets leave the workstation. A comparison status or descriptor cannot promote itself to admission. |
| HG-7 and HG-9 | M-17 allows HG-7 to be approved separately when its final text is ready; FINAL1857 approves neither gate. After S01/S02 acceptance and the required final HG-7 text/approval, root owns the actual HG-9 dry-run/request. M-28 requires a one-page summary of aggregate split/type counts, bytes, exact Modal destinations, exclusions, trunks last and the full manifest SHA-256. The PI approves that exact hash. Any changed manifest needs corresponding exact approval. |

Initial HG-9 staging excludes validation_select labels, all sealed partitions
and CheXpert images/canvases. Permitted pretrained trunks remain private and last
in upload order. The existing S03 dry run reads payloads and enforces seals; it
is not a metadata-only shortcut. Its `DRAFT_HG9_BLOCKED` report and zero uploads
are not S01/S02 acceptance, gate approval or a completed transport producer.
`cloud_stage` currently refuses transfers. The actual manifest-specific HG-9
approval, HG-7 and reviewed implementation remain required before S03 upload.
One packaging mismatch remains explicit: `build_dry_run.manifest_sha256` hashes
the derived `files` list with `sha256_json`; it is not the raw-byte hash of the
full supplied manifest/transport envelope. The dry run separately snapshots its
input and returns a report-file hash. Root must bind the PI's M-28 approval to
the exact complete final manifest and its defined hash domain; none of these
different hashes can silently substitute for another.
Freeze 1/tag/OSF and validation_select-label access remain separate prerequisites
for S06; no cloud, spending, fit or read authority follows from this document.

Source references for the audit are
[padchest_tables.py](../../src/cxr_audit/data/padchest_tables.py),
[qc_inspection.py](../../src/cxr_audit/data/qc_inspection.py),
[padchest_canvas.py](../../src/cxr_audit/data/padchest_canvas.py),
[cache_verification.py](../../src/cxr_audit/data/cache_verification.py),
[copy_source.py](../../src/cxr_audit/cloud/copy_source.py),
[copy_io.py](../../src/cxr_audit/cloud/copy_io.py),
[complete_copy.py](../../src/cxr_audit/cloud/complete_copy.py) and
[staging.py](../../src/cxr_audit/cloud/staging.py).

Routine synthetic verification follows M-7/M-8: the lead runs CPU-only focused,
full and control tests in the pinned isolated container under standing limits,
retains each exact tree, full log and actual exit (failed attempts included),
fixes and reruns without the superseded per-run approval cascade. This authoring
subagent ran none. Required independent review/merge checks still belong to the
lead; authoring is not a required-review APPROVE or new real-source permission.

## Opt-in literal-spelling census

`--inspect-release-structure literal-census` adds a separate, generated-first
diagnostic contract. Existing `header` and `census` modes keep their schemas,
vocabularies and behavior. This refinement uses the same bounded CSV reader,
source/header pins, CRC verification, read-only container/source guards,
before/after identity checks and exclusive aggregate publication. Real use of
the refinement requires its exact source APPROVE and merge under M-12/M-27;
this document and generated tests do not establish a new real observation.

The report schema is `cxr_audit.release_literal_diagnostics/1`, with
`diagnostic_profile: literal_spellings_v1`. Its explicit binding has the same
source/header-bound metadata schema as the coarse census, but requires exactly:

```json
{"labels":"label","sentences":"sentence_en","groups":"label_group","boxes":null}
```

These are the measured column spellings and intended lexical roles. Missing,
unbound or misbound required roles, a Spanish sentence substitution, or a box
count/location binding refuses with `STRUCTURE_LITERAL_ROLE_PROFILE_REFUSED`
before source access. Source/header hash equality, actual header membership and
the remaining binding structure still have their existing checks. This is an
operational text-column selection, not a scientific binding or new decoder.

Labels retain the five existing lexical outcomes, with only four exact
full-field string spellings refined out of `OTHER_TEXT_NOT_DECODED`:

| Exact parsed CSV field string | Fixed outcome |
| --- | --- |
| `null` | `EXACT_NULL_SPELLING` |
| `None` | `EXACT_NONE_SPELLING` |
| `nan` | `EXACT_NAN_LOWER_SPELLING` |
| `NaN` | `EXACT_NAN_MIXED_SPELLING` |

All other text retains `EMPTY_TEXT`, `WHITESPACE_ONLY`, `EMPTY_BRACKETS_TEXT`,
`BRACKETED_OTHER_TEXT_NOT_DECODED` or `OTHER_TEXT_NOT_DECODED`. There is no
trimming, case folding, Unicode normalization, eval, general list parser,
escaped-token decoder or `NA`/`N/A` conversion. CSV framing remains ordinary
strict CSV; quotes that are part of a field value are not removed by a new
interpretation. Spelling outcomes establish no actual nullness, absence,
uncertainty, label identity or finding polarity.

Groups keep all five coarse lexical outcomes unchanged. This increment adds no
Normal-token predicate, decoder, disabled option or Normal probe switch.
Generated controls may demonstrate that Normal text and arbitrary text have
the same coarse treatment; they establish no real Normal count. The separately
authorized M18-Q01 A option and its source/record/merge prerequisites are described
below; selecting `literal-census` never activates those predicates.

English sentences have only `EMPTY_TEXT`, `WHITESPACE_ONLY` and `NONEMPTY_TEXT`
presence. No sentence text classifier, whitelist extension or sentence-to-label
inference is added. Boxes are the constant `ROLE_NOT_BOUND`; this is not a
claim of missing boxes, zero extent or absent findings. Count and location
columns are not geometry aliases.

The report publishes fixed outcome tuples and counts, `dimension_outcomes`,
and `pattern_cell_limit: 135`: at most nine label outcomes times five coarse
group outcomes times three sentence-presence outcomes times one box outcome.
This is a schema bound, not observed counts or coverage. Every CSV record and
unmatched spelling is conserved; no real row total or prior pattern count is
hard-coded. No identifier, source value/example, row flag/hash, source-token
list, partition assignment or per-split result is exported. Reports remain
`OBSERVED_NOT_ADMITTED`, `accepted: false`, membership `NOT_ASSIGNED`, and real
input acceptance `HELD`. D-A9 and every scientific/caller/gate hold remain.

Invocation template inside the approved container, only after the refinement's
normal exact source review and merge:

```text
python -m cxr_audit.cli S01 --run-id PLACEHOLDER_literal_run --inspect-release-structure literal-census --source-receipt /metadata/PLACEHOLDER_source_receipt.json --source-receipt-sha256 PLACEHOLDER_RECEIPT_SHA256 --structure-binding /metadata/PLACEHOLDER_binding.json --structure-binding-sha256 PLACEHOLDER_BINDING_SHA256 --data-root /input/PLACEHOLDER_release_root --out /evidence/PLACEHOLDER_new_literal_attempt
```

The completed header/coarse census artifacts stay immutable. Do not replay them
to validate this new mode. Ordinary generated focused/full validation uses the
activation trio, private `/workspace/data` tmpfs, disk-backed private `/tmp`,
`-ra`, serial execution and current M-7/M-8 admission/isolation rules. Preserve
volatile evidence before releasing a failed test container. No new per-test
permission packet or original JSON/image/value read belongs to this increment.

## Separate M18-Q01 A opt-in diagnostic scope (26 October 2026)

The [PI FINAL0823](__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/requests/20261026-0823_PI_M18_Q01_Normal_token_diagnostic_probes_A_FINAL.md),
SHA-256 `e4cdf3db039fd7ca553875a2d4662f5df2f8b19e1a5d4eddf9aa44a7efd59e2a`,
records the active answer “A — Permit probes (Rec.).” The new opt-in
`normal-token-census` choice has its own
[S01 Normal-token diagnostic contract](S01_NORMAL_TOKEN_DIAGNOSTICS.md) and schema
`cxr_audit.release_normal_token_diagnostics/1`. It applies exactly the three
predeclared full-field `label_group` text predicates, with four group outcomes,
the existing nine label and three English-presence outcomes, and unbound boxes:
at most 108 count-conserving whole-table cells. Its fixed source/receipt/header/
member/role profile refuses alternate self-pinned sources and misbound columns.

This source increment is separate from the completed header/coarse/literal and
private four-field capture observations. It changes none of their results or
schemas. The new report states the complete unchanged D8 primary/sensitivity
distinction, pins its clarification and marks
`PRIMARY_E2L_COVERAGE_UNRESOLVED`; syntax matches establish no Normal membership,
negative row, purity, category absence, decoder or source admission.

The integrator owns the required dated record. Exact source/contract review,
that record and merge precede any diagnostic original read. Actual generated
validation and any original Normal-token diagnostic are evidenced separately
by their pinned reports and integration receipts. No old read is replayed and
no new per-run approval ladder is introduced. All scientific, caller, signing, seal/HG, frozen/image, old-gap,
cloud/spend/upload/tag/OSF/push holds remain.
