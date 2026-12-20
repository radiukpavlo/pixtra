# S03 transfer encoding and pending acceptance contract

This is the Stream 1 implementation contract following the Claude review of ca74676 on 19 October 2026. It records local interfaces; it grants no scientific acceptance or upload approval. HG-9 remains open. Real S01/S02 acceptance, the transport producer and the acceptance consumers remain prerequisites.

## Transfer tables

Only decoded, semantically validated transfer columns may enter S03. Parquet files must equal the complete output of cloud.staging.canonical_transfer_parquet for those validated values. S03 checks byte equality; it never approves the producer's unread bytes solely because Arrow can decode permitted rows.

The encoder uses the already pinned Arrow environment, Parquet 2.6, data page 1.0, no compression, no dictionary encoding, no statistics, the generated Arrow schema only, and row groups of 65,536. Top-level fields are nonnullable and ordered by the following list, including only columns present:

| Columns | Arrow type |
|---|---|
| upload_key, partition | string |
| shard, offset | int64 |
| shape | fixed-size list of two int32 |
| dtype | string |
| outer_fold | int64 |
| labels, label_mask | list of int8 |
| boxes | list of fixed-size lists of four float64 |

All prior semantic restrictions remain: keys are unique 64-character lowercase hex strings, partitions match, integer indices are bounded, shapes are exactly 512 by 512, dtype is float32, labels/masks are binary and aligned, masked labels are zero, and boxes use the permitted canvas coordinates. Unknown columns and custom metadata refuse. The Parquet equality check also rejects unused string-dictionary values, footer gaps and alternative byte encodings. An input requiring conversion is preserved; a producer must create a separate canonical file and hash those exact bytes.

CSV remains available only as the complete byte output of cloud.staging.canonical_transfer_csv after the same semantic checks: the listed column order, UTF-8 without BOM, comma delimiter, minimal CSV quoting, LF line endings and compact JSON array fields with no whitespace. Shapes, labels and masks require integer values. Boxes use their float64 values without a new quantization rule. Alternative numeric spellings, discarded digits, BOM, CRLF and reordered columns refuse; original input bytes are preserved. HMAC keys require the local secret; plain hashes of source identifiers are not accepted as a producer substitute. The secret and source-to-key mapping remain restricted local inputs and must never appear in the coordination transcript.

## Canonical row and transport order

Each transfer table contains exactly one partition and orders its rows by ascending upload_key, including a separate labels table. Ordering is per partition: train and validation_select are sorted independently. CSV/Parquet encoders preserve their input order; they do not silently sort a table whose shard payloads have not been repacked. The validator refuses unsorted keys even when the file equals the canonical byte encoding.

Transport canvases must be newly repacked in that same per-partition HMAC-key order. The keyed manifest's (shard, offset) positions increase in row order, with every offset covered exactly once. Separate labels tables, if they carry shard/offset columns, must match the keyed canvas positions. Descriptor entries follow global indices 0, 1, ... with train shards first and validation_select appended only in a superseding package. This is not a global cross-partition key sort. Private S01/S02 source ordering stays unchanged; original sorted-source ranks must not become transport shard/offset numbering.

cloud.staging.plan_transport_rows is pure restricted-local planning support. From supplied local source keys and the local HMAC secret, it derives sorted keys and assigns new shard/offset positions, preserving a private source_position only for the future copying step. Train starts at zero; validation_select requires an explicit nonzero starting index whose continuity is checked in the combined descriptor. No private source_position or source key enters an allowed transfer column. The planner reads no payload, accesses no sealed partition, emits no file or receipt and grants no acceptance. It cannot establish which original canvas/fold/label belongs to a key without the missing receipt-backed source adapter.

The final HMAC repacking producer still needs the accepted S01/S02/fold/head chain and the shared final acceptance receipt schema/path below. This increment provides an assignment plan and canonical-order validation only; no accepted package producer, real aggregate QC, concrete HG-9 dry run or upload readiness is claimed. Float64 box coordinates, including signed zero, are retained without a new quantization rule; the previously disclosed numeric value-channel limit remains.

## Fold binding is pending

A literal ACCEPTED_SAVED_V3_MATCH never proves that transport outer_fold values came from S01. The current structure-only path accepts the provisional status PROVISIONAL_UNTIL_SAVED_V3_COMPARISON and reports:

    transport_crosslinks.status = STRUCTURE_VERIFIED_FOLD_BINDING_PENDING
    transport_crosslinks.fold_binding_verified = false

Its generated draft descriptor retains the provisional status, so an acceptance-requiring training reader must refuse it. Reports explicitly retain saved-v3 comparison and upload-key fold-binding receipts among their prerequisites. This is containment of the earlier unsupported acceptance claim; it is not completion of the transport producer.

The real producer/consumer follow-up must bind all of these in one acceptance chain:

1. The exact S01 candidate manifest and allocation bytes.
2. The cxr_audit.saved_v3_fold_comparison/1 receipt, with VERIFIED_MATCH, candidate_manifest_sha256, candidate_allocation_sha256 and candidate_fold_sha256 equal to those exact S01 inputs. Its analysis_eligible=false is preserved: comparison alone does not promote S01.
3. Historical-reference provenance and every remaining S01 acceptance check, including the required local QC evidence.
4. The local source-to-HMAC-key mapping and the exact upload_key-to-outer_fold transfer-table hash, proving that every kept transport row inherits its S01 allocation.
5. The S02 cache identity, manifest and unit receipts, numeric/cache-equality acceptance, source S01 binding and exclusion accounting.
6. The accepted frozen-head file, complete category/exclusion definitions and head order.
7. A typed acceptance receipt with hashes of these artifacts and their acceptance evidence, verified by Streams 2 and 3 before any real consumer opens its payloads.

No code currently emits the final receipt described above. Until the producer and consumers implement and test it together, changing a status field cannot create an accepted package.

The separate [component-inspection contract](S03_COMPONENT_INSPECTION_CONTRACT.md) defines a local versioned DAG/hash inspection and an unconditional shared real-admission hold. Its aggregate report is never the final receipt above and cannot promote an input or close any gate.

## Unit receipts

Every newly built committed S02 unit has schema cxr_audit.padchest_cache_unit/1. Its identity is per unit:

    cache_identity_sha256, index, start, source_rows, source_records_sha256

cache_identity_sha256 hashes the full identity.json object; identity.json is not itself a unit identity. A separate cxr_audit.s02_execution/1 record binds the CLI execution and unit receipt hashes. None of these three records establishes S01/S02 analysis acceptance.

The version is mandatory on resume. Older unversioned output must be preserved and cannot be silently rewritten, relabeled or adopted. Use a new output directory for a new implementation identity. The S02 report counts abandoned .shard-*.pending-* directories and bytes without deleting them; linked attempts refuse inspection.

## Partition package composition

Keep one global shard-index sequence. The initial pre-Freeze-1 package includes train only, starting at index zero. A later package that can legally include validation_select must supersede the first descriptor: relist the unchanged train payloads by their original content hashes, append validation_select after the final train shard, and preserve all train content addresses. Repeated train payload hashes are references to existing content, not reupload instructions. A reader must use exactly one superseding descriptor and refuse two live descriptors. The future sealed-partition adapter must accept the explicit global starting index; it must not silently restart the combined sequence at zero. That adapter and its acceptance evidence do not exist yet.

## Local evidence

Fold comparison hashes the same captured JSON bytes that it parses, rechecks the JSON/allocation inputs before publication and refuses linked input/output ancestors. S01 attempt/cache and S03 snapshot paths must be explicit absolute paths with no linked ancestor or noncanonical path component. Relative inputs/outputs are refused instead of being joined to getcwd, which loses the lexical symlink route on Linux. Cache/attempt constructors enforce this before any absolute/resolve conversion or publication. S03 applies the same guard to payload paths at both hash checks.

QC panels remain restricted local evidence for the PI. Their visible row reference is a hash prefix; raw sample IDs, age and sex are omitted from the display. Restricted companion JSON and image pixels remain local and must not be opened by an agent or sent to an LLM.


S03 additionally records evidence_root_is_code_root and the observed evidence_root_git_state, separately from the verified clean executing code commit. A dirty or non-Git configuration directory is recorded honestly, never used to bless the executing code or establish stage acceptance. Changes to that root's observed Git state during inspection refuse publication. Local filesystem paths do not enter this report.

The saved-v3 comparison receipt additionally binds code_execution (the verified clean S01 executing commit, run identifier and UTC start/record times). Both the CLI and direct library entry refuse unverified, dirty or changed executing code before opening inputs, and recheck it before writing either a match or mismatch receipt. This additive record has scope code_identity_only; full_stage_provenance_verified remains false and full_stage_provenance remains a stated prerequisite. It neither authenticates the historical source nor grants S01/S03 acceptance.

## Frozen-head producer and reader schema (pending implementation)

The shared file is configs/base_model/heads.frozen.yaml, schema cxr_audit.heads_frozen/1. No accepted producer exists yet. The final file may be written only after receipt-backed S01 acceptance; a candidate/test file or a caller-typed FROZEN status never supplies that acceptance.

The required top-level fields are schema, heads_status (exactly FROZEN), source_s01_manifest_sha256 (SHA-256 of the exact source manifest file bytes), head_selection_policy, head_selection_policy_sha256, registry_sha256, registry_hash_encoding, head_order and head_definitions. The policy repeats the consumed S01 min_positive_train_studies value (currently 100 in configs/base_model/classifier.yaml); its canonical JSON hash and the registry identity/encoding must equal the accepted S01 source. This records the existing prespecified threshold and adds none.

head_order starts with Y_pcgr_core and is identical to the ids in head_definitions, in the same order, with no omissions, duplicates or extra definitions. Every definition has id, kind, source_category and positive_train_studies, counted from the bound training cohort. Counts are nonnegative integers, never booleans; auxiliary counts meet the frozen policy. The core has kind core, source_category null and reference_feature opacity_core. The core definition omits antecedent_exclusions: configs/v4/rules.yaml tautology_exclusions is the sole core-exclusion authority, bound by the acceptance/freeze configuration hashes, and both readers must refuse an inline core alternative. Each auxiliary has kind auxiliary, the exact defining source category and antecedent_exclusions with exactly assertions and location_features. Both lists contain registry feature names, never source location tokens. location_features is the shared spelling; the earlier Stream 3 location_tokens spelling must be renamed at its reader and fixtures.

The exclusion mapping must be complete and canonically bound to the defining category's source annotation semantics and the frozen registry's assertion/dependency/location relationships. Any unrelated nonempty block-A list is invalid. Preserve the exact source category, including case; normalization/aliases require a hash-bound source mapping, not guesses from co-occurring training findings. If that mapping or any acceptance component is absent, refuse the final file and retain the candidate status. This document fixes the technical schema; it does not invent a source mapping, freeze a head list or report real counts.

Streams 2 and 3 must verify the schema/status, source-manifest/acceptance binding, threshold/registry identity, full ordered definitions and canonical exclusions before real consumption. The receipt-backed source/fold/HMAC/cache chain above remains required. On the local producer side, recompute the saved-v3 comparison from the exact hashed allocation inputs in the acceptance run; hash-binding a separately handwritten comparison JSON alone cannot establish that the comparison occurred. No final acceptance receipt schema/path or accepted producer is claimed here.

## Comparison component recomputation (19 October, implementation candidate)

The single S01 CLI's --verify-folds mode also accepts --comparison-receipt, alongside the candidate manifest, saved-fold reference receipt, reference root and a new output path. data.fold_verification.reverify_saved_fold_receipt recomputes the candidate and historical allocation comparison from the exact hash-bound input files and reads only the five non-outcome allocation columns. A VERIFIED_MATCH status or updated receipt/input hashes alone cannot pass it: every comparison field, count, typed value, difference and remaining prerequisite must equal the recomputed component. Repeated JSON fields, malformed/promoted identity records and source/receipt/code drift refuse. A mismatch preserves a new aggregate FAILED record without changing the original receipt or allocations; pre-read schema failures emit no verification.

The new cxr_audit.saved_v3_fold_reverification/1 record binds the original comparison's exact bytes, the recomputed comparison and current clean executing identity. It explicitly preserves analysis_eligible=false, upload_authorized=false, full_stage_provenance_verified=false and original_code_identity_authenticated=false. Structural checks of an asserted old code record do not authenticate its historical source. Publication rechecks all captured source hashes and the original receipt; these are bounded observations, not an atomic snapshot against arbitrary concurrent writers. This is one local acceptance component, not the final receipt chain or a new consumer admission rule. The accepted frozen-head/HMAC producers, original reference-provenance acceptance, full S01/S02 acceptance and HG-9 remain pending.


## Independent S02 numeric reverification (component only)

The same S02 CLI supports `--dataset padchest_gr --verify-cache <existing-cache-root> --source-manifest <S01-manifest> --data-root <local-images> --out <new-json-receipt> --run-id <new-run>`. Verification does not resume or rebuild a cache. Its dispatcher delegates the existing construction modes unchanged, preserving the existing preprocessing and cache-producer module hashes.

The verifier requires an unpromoted complete training-only candidate, exact current preprocessing/producer hashes, a structurally bound original S02 execution and its complete canonical unit inventory. It independently checks unit hashes, finite float32 unit-range arrays, source coverage and geometry. It rerenders the first twenty retained rows in the existing deterministic source order with the unchanged preprocessing, compares pixels bit for bit and compares every recorded rendering geometry value. Fewer than twenty retained rows refuse. Every excluded source row is rerendered separately and must reproduce its recorded exclusion cause. Claimed build counters alone never supply this evidence.

A new `cxr_audit.s02_cache_reverification/1` aggregate receipt binds the exact original S01, cache manifest, identity and execution hashes, recomputed counts and current executing code identity. Selected image bytes, source metadata, all unit payloads and producer modules are hash/link checked before and after computation and again before no-overwrite publication. These are bounded observations, not a lock or atomic snapshot against arbitrary concurrent writers. Original files and interrupted evidence are preserved; output must be separate and new. No source identifier, private path or per-image row is printed. No sealed partition is enabled.

`RECOMPUTED_NUMERIC_MATCH` is a numeric component only. It does not authenticate original annotations, historical producer identity, manual QC, whole-stage provenance, frozen heads, HMAC/repacking or final acceptance. All real-admission, analysis and upload flags remain false. Existing component-graph readers have no new role for this receipt in this increment; they and all real consumers retain their existing unconditional holds. A future shared final acceptance chain must verify this evidence rather than trust its status word.


The numeric receipt explicitly records `comparison_scope=first_twenty_retained_in_source_order` and `whole_cache_pixel_equality_verified=false`. Retained rows after the twentieth receive structural/cache checks but no fresh pixel or source-QC comparison; a hash-relinked error there is outside this component's stated twenty-row comparison. Every recorded exclusion is still recomputed. This component must never be interpreted as exhaustive retained-row correctness. In verification mode `--workers` and `--shard-size` are construction-only options and do not alter the identity-supplied shard inventory or the sequential verification sample. Raw OS errors, including permission denials containing image paths, are redacted at the library boundary; only the project's fixed-message policy errors pass through.


## S01 candidate-head inspection (non-admitting component)

The existing single CLI accepts `cohort-build --inspect-heads --candidate-manifest <published B_padchest_gr.manifest.json> --out <new separate directory>/head_candidate_inventory.json --run-id <new run>`. This mode is exclusive of schema generation, construction/recovery, QC rendering and fold comparison. It does not build or freeze a cohort. All existing real-input readers retain their unconditional admission holds.

The implementation captures exact training-only S01 descriptor, normalized ledger, typed Y and consumed classifier/registry bytes. It recomputes pre-S02 per-study category support and verifies head order, original counts, labels and QC states. The aggregate `cxr_audit.head_candidate_inventory/1` preserves every selected head in the original order. Missing category relationships and every unmapped exact finding label get typed diagnostics; nothing is dropped, renamed, inferred negative or used to create a partial frozen-head set.

Optional `--category-relationship <JSON> --taxonomy-source <document>` must be paired. The declared `cxr_audit.s01_category_finding_relationship/1` document has exactly `schema`, `source_s01_manifest_sha256`, `taxonomy_source_sha256`, `taxonomy_release`, `taxonomy_version` and `category_finding_labels`. The table maps exact case-sensitive categories to nonempty, distinct, full finding-label lists. Repeated JSON fields, nonfinite constants, wrong raw S01/document hashes and absent release/version metadata refuse. Exact source finding labels feed the existing registry exclusion mapper; unrecognized labels are preserved in the inventory. Binding declared mapping/document bytes DOES NOT establish that the mapping faithfully interprets the document or authenticates the original annotation release. That interpretation and original provenance remain explicitly unauthenticated even when all declared labels map.

The inventory binds raw source/relationship/taxonomy/normalized/Y hashes, consumed configuration hashes, registry encoding, recomputed support, diagnostics and the current clean code-identity-only execution. Its `original_source_authenticated`, `relationship_authenticated`, `manual_qc_accepted`, `final_acceptance_verified`, `frozen_head_file_written`, `analysis_eligible` and `upload_authorized` fields are always false. It is not `heads_frozen/1`, a final acceptance receipt or authority for S06-S09. No final frozen file is written. Actual source authentication, QC dispositions, complete head publication, HMAC repacking and the shared final receipt remain pending.

Inputs must be published, local train-only, unlinked paths; sealed/external and credential/environment routes refuse. Output is new, named `head_candidate_inventory.json`, outside all input directories. Snapshot checks reject drift before exclusive no-overwrite publication; partial evidence and prior files survive failure. Third-party parser errors are redacted at the component boundary. The rechecks are bounded observations, not an atomic snapshot against arbitrary concurrent writers. This component has no new accepted role in the admission DAG and cannot unblock real consumers.


The candidate inventory additionally records `category_relationship_overlaps`: every exact finding label declared in more than one category, with its full sorted category list, including unselected categories. Each has a typed `FINDING_LABEL_IN_MULTIPLE_CATEGORIES` diagnostic. Labels and categories remain exact and case-sensitive; no label is removed, aliased or inferred negative. This exposes overlap without asserting that overlapping categories are scientifically invalid. Resolve its interpretation against authenticated original taxonomy evidence before any final frozen-head publication; a document hash or this diagnostic never authenticates that interpretation.


The next HMAC content-comparison kernel recomputes train-only HMAC keys and new shard/offset positions from supplied local source IDs and a supplied secret, and compares every supplied canvas row bitwise and every label, mask, float64 box and fold. It checks complete supplied shard/row coverage, including rows after twenty, with fixed private-error categories. It emits aggregate mathematical comparison results only: no source IDs, upload keys or secret fingerprint. This is not an IO-backed producer: immutable S01/S02/numeric/fold/whole-head bindings, actual distinct copied-file snapshots, single-CLI captured-input publication and a shared trusted acceptance receipt remain to be implemented and reviewed. All real admission/freeze/upload flags remain false. No inference of original-source or frozen-head authenticity is permitted from caller-supplied rows or hashes.


## Captured source inventory for HMAC copying (component only)

`S03 --inspect-copy-source <component-graph.json> --run-id <new-run> --out <new-directory>/hmac_source_inventory.json` requires every existing S01/source-binding/publication/saved-fold/comparison/reverification/S02 identity/unit/execution/manifest role. It reuses the actual component inspectors, checks all source/cache payload hashes and preserves the entire ordered candidate-head scope. The new `cxr_audit.hmac_source_inventory/1` report contains only aggregate counts, candidate head definitions hash and captured input hashes. It never reads the HMAC secret or a copied transport, and cannot issue final frozen heads or shared acceptance.

Optional `--numeric-receipt <S02-reverification.json>` binds the supplied numeric component to the exact inspected source, cache manifest, cache identity, execution and counts, including twenty retained comparisons and every exclusion. Missing numeric evidence is explicitly recorded as absent; supplying inconsistent, insufficient or promoted evidence refuses. A consistent numeric JSON is not authenticated or rerun by S03. The original S02 numerical producer and every original-source/QC/provenance requirement remain necessary.

Every native source box state is inventoried, including NOT_LOCALIZABLE, UNCERTAIN and QC_BLOCKED with null geometry. None becomes an empty negative or is dropped. The current pure copy kernel does not represent these typed null states: the final IO-backed copier/consumer contract must preserve them before whole-head HMAC acceptance can exist. Actual copied canvases, labels, masks, boxes and folds still require distinct-file capture and full comparison. Train-only inspection does not authorize a validation_select adapter.

Publication is exclusive and rechecks captured input bytes and executing code identity. These are bounded observations, not an atomic snapshot against concurrent writers. Source files, cache files, prior outputs and evidence are preserved. All real-admission, original-source/QC authentication, complete-final-head, actual-copy/HMAC, shared-acceptance and upload flags remain false. This is an inspection component, not the requested final acceptance chain.
