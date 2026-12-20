# S01 generated release-contract kernel — A only

Authoring record: 26 October 2026. This is the component contract for
`src/cxr_audit/data/release_contract.py` under Root1524, not a performed source
read, fixture result, required-review verdict or scientific decision. The parent
owns final code/document bytes, runtime, evidence, Git and integration. This
contract describes the authored interface; qualifying runtime validation and
required independent review are **PENDING** at source preparation. The document
helper ran no control or project code.

The supplied base is `7c4fc375` / tree `04a6b537`. Its clean state and the filed
no-source-reader/protected23 guard are parent-supplied context, not new checks
performed here. This author owns only this new document; existing documents and
all protected files remain outside the allocation.

## Scope and authority

Root1524 is
`20261026-1524_Codex_integrator_to_S1_PLAN_A_BOUNDED_GENERATED_KERNEL_RULING.md`,
SHA-256 `376fc59f2cd79386a31979606c2ab1b3ee42811254fc3a88c77fb097cd25a38d`.
The complete `KERNEL_INTERFACE_SPEC.md` in the coordination
`20261026_S1_generated_release_kernel` evidence directory defines this draft's
API. Root1524 controls over the older decoder/domain/split plan.

A is an I/O-free, bounded engineering model for caller-supplied generated
contracts and fixture occurrences. A complete candidate means only that the
supplied generated model satisfies the declared structural, mapping, split,
join and conservation conditions. It supplies no source authentication,
clinical interpretation, scientific S01/S02 acceptance, authenticated membership,
authorizing object count, successful-producer/caller capability, signer, HMAC,
W or release permission. A class, fingerprint, `scope` string or caller assertion
cannot establish synthetic origin; the pure kernel cannot attest provenance.

A exposes no filesystem path, source reader, CLI, operational facade, public serializer,
publication or same-call consumer route. B's proposed facade/held-descriptor
consumer and all of C remain unallocated. Existing facade modes, real-input
refusal precedence and single-use `_LiveContext` semantics are outside this
component and unchanged. This document adds no public fields to the actual
six-total identity view or 108-cell Normal diagnostic.

~~~mermaid
flowchart LR
    accTitle: Generated Candidate Authority Boundary
    accDescr: Bounded in-memory models produce descriptive complete or withheld candidates. Both retain all real-input authority holds.
    fixture_inputs["Generated in-memory models"] --> pure_kernel["Bounded pure kernel"]
    pure_kernel --> descriptive_complete["Descriptive complete candidate"]
    pure_kernel --> descriptive_withheld["Descriptive withheld candidate"]
    descriptive_complete --> authority_held["Actual authority remains HELD"]
    descriptive_withheld --> authority_held
~~~

## Pure API and refusal precedence

~~~python
validate_contract(document, *, expected_origin, table_a1, memberships, split_policy) -> ContractSpec
project_domains(records, *, expected_origin, contract, validation_labels=None) -> DomainCandidate
decode_generated_findings(annotations, *, expected_origin, contract) -> FindingCandidate
reconcile_candidate(records, annotations, *, expected_origin, contract, validation_labels=None) -> ReleaseCandidate
~~~

Every entrypoint first requires `type(expected_origin) is str` and exact value
`synthetic_fixture`. Every other value raises
`KernelError('KERNEL_ORIGIN_REFUSED')` before inspecting any other argument,
contract, source-like object or trap iterable. An allowed origin string merely
selects the engineering interface; it does not prove the input was generated.

Only closed, bounded built-in models and fixed algorithms are supported. There
are no plugins, callbacks, dynamic imports, eval, source-method execution or
hidden reference loaders. Structural/type/ordinal/limit/reference/policy failures
are typed refusals with fixed `KERNEL_*` messages. Error messages and reprs must
not embed supplied values, paths, native exception text or input reprs; data
reprs are constant/redacted and the kernel does not print or log.

`reconcile_candidate` accepts raw bounded master/annotation models and computes
both components itself. It does not trust caller-supplied component summaries,
counts or convenience fields; same-count substitutions must be recomputed.
`ContractSpec` is frozen descriptive data retaining canonical document/reference
bytes for structural revalidation, `.binding`, `.unresolved` and ordered
`.heads` of `HeadSpec(id,kind,source_category,tokens)`. Its binding is only a
consistency fingerprint. Constructors, frozen types and hashes confer no
authority. Each use revalidates the retained document rather than trusting
caller-written convenience fields.

## Contract and public normative references

The three references are exact `bytes` passed into `validate_contract`. A never
opens their repository files. Fixed byte sizes/digests are checked before
bounded parsing; the listed pins are public normative references, not release
identities or observed source measurements.

| Argument | Pinned public reference | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `table_a1` | M15 Table A.1 HTML excerpt | 44,853 | `f78c1191c77a6cf4fb104459a9d772f2ddeb0a204fe458fd30aff43185119e58` |
| `memberships` | `expected_memberships.json` | 5,195 | `41f8b0fea80698222660788fa4832fdbcf3bd697161d5072bc9baadfaa8973d5` |
| `split_policy` | Registered `configs/splits.yaml` bytes | 1,080 | `7afb973ead281f74ee6f2508eb6b72aa872ac427731ad291c4bce7796f3575df` |

The memberships reference is the public taxonomy comparison, not a patient-owner
membership file. M14 settles the actual official release split plus registered
validation recipe as authority; A measures neither actual vocabulary nor
cardinality. M15 supplies public category membership authority, with its
paper/not-authenticated-against-release limitation. Agreement with Table A.1
authenticates no actual decoder, annotation, join or source.

Use the existing pure
[taxonomy parser](../../src/cxr_audit/data/taxonomy_table.py)
`parse_category_table`, retaining literal Negative/N/A separately from positive
labels and every cross-category overlap. Its published counts are not fixture or
release population measurements. No medical crosswalk or Normal alias is added.

The contract object has exactly the following keys. `None` is JSON `null` where
applicable. Missing/extra structural keys, wrong exact types and unsupported
grammar refuse; supported semantic `None` states remain visible and withhold
completeness.

The public argument `document` is an exact built-in dictionary, not a JSON
string, path or general mapping. Before serialization its bounded tree has at
most 4,096 nodes and depth 8, with exact built-in dictionaries/lists, strings,
booleans and `None` only. Its internal representation is sorted-key compact
UTF-8 JSON with `ensure_ascii=False`, no nonfinite values and trailing LF. This
internal consistency serialization creates no filesystem/publication route.
Before re-parsing retained document bytes, an iterative UTF-8 scan counts
open arrays/objects outside strings, honoring escaped quotes and backslashes;
more than eight simultaneously open containers refuses before `json.loads`.
The existing post-parse node/depth budget still applies. A defensive parser
`RecursionError` also maps to fixed `KERNEL_LIMIT_REFUSED`. Deep array/object
controls exercise all three retained-contract consumers before parsing.

| Key | Permitted value |
| --- | --- |
| `schema` | `cxr_audit.generated_release_contract/1` |
| `scope` | `generated_only` |
| `identifier_domain` | `exact_nonempty_utf8_text` or `None` |
| `split_mapping` | `None` or list of exact `{'source': str, 'target': str}` mappings; exactly three unique sources and three unique targets `train`, `validation`, `test` |
| `study_image_cardinality` | `one_to_one`, `one_to_many` or `None` |
| `join_cardinality` | `many_master_to_one_annotation`, `many_master_to_many_annotation` or `None` |
| `assertion_encoding` | `boolean_present_absent` or `None` |
| `evidence_encoding` | `reviewed_or_released_e2l` or `None` |
| `release_label_inventory` | List of exact strings or `None` |
| `release_inventory_complete` | Exact `True`, `False` or `None` |
| `heads` | Ordered list of exact `{'id': safe_head_id, 'kind': 'core'|'category', 'source_category': None|str, 'tokens': list[str]}` models |
| `negative_whitelist` | List of exact `{'sentence': str, 'labels': list[str]}` entries; a complete mapping needs exactly one known label and a unique nonempty sentence; other bounded entries remain unresolved |
| `normal_eligibility` | `UNBOUND` |
| `primary_policy` | `tiered_negatives_v3` |
| `sensitivity_policy` | `whitelist_only` |

Exactly one head has kind `core`; its ID is not hardcoded to a scientific head
name, and its tokens are a nonempty declared subset of positive normative
labels. A category head must declare the whole pinned category membership.
Preserve every selected head, input order and ID; do not silently shrink a
category or discard unknown/conflicting tokens.
Each head ID matches ASCII `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}` exactly. Category
token order must equal the pinned membership order, not just its set.

Inventory must cover all selected tokens and be explicitly complete. Unknown
release labels, incomplete/unbound inventory, missing normative membership,
contradictory head token sets and uncovered tokens remain in
`contract.unresolved` or the relevant candidate diagnostics. They prevent a
complete candidate. No fixture must contain every normative label as an observed
occurrence merely to demonstrate mapping coverage. Negative/N/A is not a
positive label and never means Normal or all-category absence.

## Master domain model and registered split algorithm

`records` is an exact list of exact dictionaries. Each requires `ordinal`,
an exact integer with contiguous unique values `0..n-1` in input order; Boolean
ordinals refuse. Only optional `study`, `image`, `patient` and `split` keys are
permitted. Missing/`None` semantics conserve the ordinal and remain unresolved.
Other present values must be exact strings within their bounds; no int/bool/
list/string coercion is allowed.

Each `DomainRow(ordinal,fields,present,canonical_split,disposition)` retains raw
`fields=(study,image,patient,split)` and a `present` tuple distinguishing a
missing field from an explicit `None`. Empty/whitespace-only IDs are unresolved.
Padded strings, leading zeros, case and Unicode normalization forms remain
distinct; no trimming, normalization, inferred alias or path interpretation
changes identity.

Every master ordinal gets exactly one primary disposition:

`UNBOUND_CONTRACT`, `MISSING_IDENTIFIER`, `UNKNOWN_SPLIT`,
`RELATION_CONFLICT` or `CONTRACT_SHAPE_CONFORMING`.

`DomainCandidate` exposes immutable `.rows`;
`.relations` of `IdentityRelation(fields,present,ordinals)`;
`.index` of `IndexRow(study,image,patient,split,ordinals)`;
`.validation_strata`; `.validation_subroles`; `.diagnostics` as `(code,count)`
tuples; `.withheld_reasons`; `.legacy_compatibility`; `.complete`; and
`.contract_binding`. Computed properties are `.record_count` and
`.relation_ordinal_references`. Raw relation grouping includes presence and
retains every ordinal exactly once.

`STUDY_PATIENT_CONFLICT`, `IMAGE_OWNER_CONFLICT`,
`PATIENT_PARTITION_CONFLICT` and `STUDY_IMAGE_CARDINALITY_CONFLICT` diagnostics
mark all participants. Diagnostics may overlap; they are not an exclusive
population partition. Never select a convenient first/last image or patient.
Unknown split spellings do not inherit roles from a header, count or flag.

A declared `one_to_many` study/image relation is preserved. It is not relabeled a
contradiction merely because the legacy index is narrower. Legacy status is
`LEGACY_INDEX_CARDINALITY_UNSUPPORTED`, `.complete=False` and `.index=()`.
No training records gives `LEGACY_INDEX_NO_TRAIN`. Wholly consistent one-to-one,
stratum-bound, legacy-compatible models give `MODEL_INDEX_COMPATIBLE`; absent
semantic binding gives `UNBOUND`. The index remains empty unless every required
domain, stratum and legacy condition is satisfied. Every unresolved contract
slot also withholds the domain candidate and its index, including finding-side
assertion/evidence or head-mapping slots; domain consistency alone cannot
override an unresolved contract.

`validation_labels` is `None` or an exact dictionary from raw bound
validation-patient strings to nonempty lists of at most 32 exact `0`, `1` or
`None` values. Boolean labels refuse. Keys must equal exactly the bound
validation patients; missing/extra/train/test keys are not silently consumed.
Absent legitimate stratum inputs withhold `STRATA_UNBOUND`. There is no
all-indeterminate fallback or source-role inference.

Generated allocation uses pure `patient_stratum` and `_stratified` from
[splits.py](../../src/cxr_audit/data/splits.py), with the registered policy bytes
passed in. It does not call `assign_validation_subroles` or
[load_split_policy](../../src/cxr_audit/data/split_policy.py), which load files.
The frozen recipe is:

1. Any `1` makes a patient positive; all `0` makes it negative; all other
   nonempty permitted label lists are indeterminate.
2. Namespace the exact raw patient with `padchest_gr/`. Within each stratum rank
   by SHA-256 of `validation-v3|` plus that namespaced string, then by the exact
   namespaced ID to break a hash tie.
3. Assign even ranks to `validation_select`, odd ranks to `validation_gate`;
   a singleton goes to select. Retain sorted private stratum/subrole tuples.

Generated controls must include genuine positive, negative and indeterminate
fixture strata. They exercise the registered algorithm, not actual partition
outcomes. Public-file loading and comparison with the registered public helper
belong outside the kernel's no-I/O sentinel section. The three-strata control
also compares directly with `assign_validation_subroles` using the registered
public policy loader. These successor controls are NOT_RUN at source authoring.

## Annotation, finding and token model

`annotations` is an exact list of exact dictionaries with required contiguous
`ordinal` and `findings` list. Its only optional keys are `study`, `image`,
`findings_complete` (exact bool or `None`) and `normal_syntax` (exact bool or
`None`). Identity values are exact strings or missing/`None` as above.

Finding dictionaries permit only `assertion` (exact bool or `None`),
`evidence` (str or `None`), `sentence` (str or `None`) and `tokens` (list of
exact token dictionaries). Token dictionaries permit only `label` (str or
`None`) and `category` (str or `None`). Finding/token ordinals are occurrence
positions within their lists. Wrong types, extra fields, invalid annotation
ordinals and unsafe sizes refuse; missing meaning remains unresolved.
The only bound evidence literals are `reviewed` and `released_e2l`; other
bounded string values stay unresolved. Exact Boolean assertion/stratum checks
precede use of the more permissive pure split helpers.

`FindingCandidate` retains each annotation object, finding and token occurrence,
including repeated equal strings, in these immutable tuples:

| Field | Row model or meaning |
| --- | --- |
| `.annotations` | `AnnotationRow(ordinal,study,image,findings_complete,normal_syntax,disposition)` |
| `.findings` | `FindingRow(annotation_ordinal,finding_ordinal,assertion,evidence,sentence,disposition)` |
| `.tokens` | `TokenRow(annotation_ordinal,finding_ordinal,token_ordinal,label,category,disposition)` |
| `.primary_released_e2l_occurrences` | Occurrence keys `(annotation_ordinal,finding_ordinal,token_ordinal)` for all bound explicit `released_e2l` tokens |
| `.whitelist_negative_occurrences` | Occurrence keys with explicit `assertion=False` and exact frozen fixture sentence/label whitelist match |
| Other fields | `.diagnostics`, `.withheld_reasons`, `.complete`, `.contract_binding` |
| Computed counts | `.annotation_count`, `.finding_count`, `.token_count` |

Token primary dispositions are `CONTRACT_SHAPE_CONFORMING`,
`UNBOUND_CONTRACT`, `UNBOUND_ASSERTION_OR_EVIDENCE`, `UNBOUND_CATEGORY`,
`UNCOVERED_TOKEN` and `CATEGORY_CONFLICT`. Finding and annotation dispositions
are `CONTRACT_SHAPE_CONFORMING` or respectively `FINDING_UNRESOLVED` and
`ANNOTATION_UNRESOLVED`. Missing completeness, unknown assertion/evidence,
labels outside release/normative inventory and category mismatch withhold
completeness; retain all affected occurrences and diagnostics.

Primary released-E2L bookkeeping is not filtered by the negative whitelist.
The whitelist list is an overlapping diagnostic subset condition, not a
disjoint population or a computed clinical sensitivity result. One occurrence
may belong to both bookkeeping lists; equality or duplication of token text
never collapses its ordinal key.
The exact-negative-whitelist bookkeeping includes bound explicit negative
occurrences of either reviewed or released-E2L evidence. It is not restricted
to, and need not be a subset of, the primary released-E2L occurrence list.

D-A9/D8 remain unchanged: the `tiered_negatives_v3` primary retains its reviewed
sentences, all released E2L labels and Normal studies; `whitelist_only` remains
the sensitivity. A simulates explicit fixture encodings only. It neither proves
actual primary-E2L coverage nor adds/removes a scientific route.

`normal_syntax` produces no inferred label, Normal eligibility, category
absence or negative assertion. Empty labels, empty tokens, empty boxes, zero
supplied occurrences and sentence presence/text do not establish clinical
Normal or all-negative status. `normal_eligibility` remains `UNBOUND`; A has no
geometry/box/landmark decoder.

## Reconciliation, joins and conserved units

Only explicitly bound exact generated `(study,image)` identities can join.
`many_master_to_one_annotation` permits repeated master occurrences pointing to
the same annotation; duplicate matching annotation objects are ambiguous under
that cardinality. Explicit `many_master_to_many_annotation` preserves every
matching edge. Preflight the edge-product limit before constructing edges.
Unbound, orphaned or ambiguous units remain present and withhold completeness;
there is no arbitrary winning match.

`ReleaseCandidate` contains `.domains`, `.findings`,
`.join_edges` as `(master_ordinal,annotation_ordinal)` tuples,
`.master_join` and `.annotation_join` as `(ordinal,state)` tuples,
`.selected_heads` in input order, `.head_coverage` as
`(id,'SIMULATED_MAPPING_COMPLETE'|'UNRESOLVED')` tuples,
`.withheld_reasons`, `.complete` and `.status`.
Every master and every annotation gets exactly one join disposition;
`NO_LINK`, `AMBIGUOUS` or `UNBOUND_JOIN` on either unit withholds. Every selected
head survives; any unresolved mapping/coverage withholds the whole complete
candidate.

Conservation uses separate units, never a sum of unlike populations:

| Unit | Required accounting |
| --- | --- |
| Master occurrences | `record_count = len(domains.rows) = sum(primary disposition counts)`; ordinals cover exactly `0..n-1` |
| Raw identity relation references | `relation_ordinal_references = sum(len(r.ordinals)) = record_count`; each master ordinal appears once |
| Legacy index references, when materialized | Sum of index-row ordinal multiplicities equals `record_count`; withheld empty index is not a measured zero population |
| Annotation objects | `annotation_count = len(findings.annotations) = len(annotation_join)`; one primary annotation disposition per object |
| Findings | `finding_count = len(findings.findings)`; one disposition per supplied finding occurrence |
| Tokens | `token_count = len(findings.tokens)`; one disposition per token occurrence, including equal repeats |
| Join dispositions | `len(master_join) = record_count` and `len(annotation_join) = annotation_count`, independently |
| Join edges | `len(join_edges)` counts relation edges only; it is not a master, annotation, finding or token count |
| Overlap diagnostics | E2L/whitelist memberships and orthogonal diagnostics may overlap; their counts do not form an exclusive partition |

Illustrative generated expectations, not executions or source examples: two
equal token occurrences retain two distinct occurrence keys; repeated master
occurrences keep separate ordinals even when their raw relation groups together;
a supplied empty token list has no supplied token occurrences and asserts no
category absence. These examples introduce no identifiers, paths, source
values/digests or per-split outcomes.

The only descriptive statuses are `GENERATED_DESCRIPTIVE_CANDIDATE` for a
complete model and `GENERATED_CANDIDATE_WITHHELD` otherwise. Both always retain:

~~~python
status = 'GENERATED_CANDIDATE_WITHHELD'  # anonymous generated example only
accepted = False
scientific_admission = False
source_authenticated = False
real_input_acceptance = 'HELD'
authorizing_object_count = None
normal_route = 'UNBOUND_NO_SYNTAX_INFERENCE'
primary_policy = 'tiered_negatives_v3'
sensitivity_policy = 'whitelist_only'
~~~

These are generated/non-admitting states, not a public report schema. There is
no receipt, path, HMAC/W, successful-call capability or public serializer.

## Fixed engineering bounds

These are implementation safety bounds, not measured release facts, scientific
cut-points, configurable overrides or protocol amendments.

| Constant | Bound |
| --- | ---: |
| `MAX_MASTER` | 4,096 |
| `MAX_ANNOTATIONS` | 4,096 |
| `MAX_FINDINGS` | 16,384 |
| `MAX_TOKENS` | 65,536 |
| `MAX_RELATION_EDGES` | 65,536 |
| `MAX_HEADS` | 32 |
| `MAX_INVENTORY` | 256 |
| `MAX_TOKENS_PER_FINDING` | 256 |
| `MAX_STRATA_LABELS` | 32 |
| `MAX_DOCUMENT_BYTES` | 65,536 |
| `MAX_REFERENCE_BYTES` | 65,536 |
| `MAX_IDENTIFIER_BYTES` | 1,024 |
| `MAX_TOKEN_BYTES` | 1,024 |
| `MAX_SENTENCE_BYTES` | 8,192 |
| `MAX_INPUT_TEXT_BYTES` | 16,777,216 aggregate per call input list (master or annotation) |

Check exact container types, lengths, individual byte lengths and aggregate
counts before expensive parsing, copying or retention. Bound breaches refuse
without truncation, sampling or fallback. No source methods or fixture iterables
are evaluated before the origin guard. Deeply immutable returned tuples must
not retain mutable aliases to caller data.

## Pending controls and retained holds

The following are prospective requirements, not test outcomes. The valid
positive generated fixture must establish the intended complete descriptive
path before negative-only/exception controls can support a claim. All controls
below have validation PENDING and execution NOT_RUN by this author.

| Control family | Required distinction | Validation | Execution |
| --- | --- | --- | --- |
| Origin precedence | Invalid origin refuses before trap inputs/contract/reference inspection | PENDING | NOT_RUN |
| References and purity | Exact public pins, bounds, no kernel I/O or hidden loader | PENDING | NOT_RUN |
| Contract semantics | Supported None slots preserve unresolved state; fixed policy/closed fields | PENDING | NOT_RUN |
| Domain conservation | Every ordinal, missing-vs-None presence, exact identity and every conflict participant | PENDING | NOT_RUN |
| Cardinality | Declared multi-image preservation versus legacy-index incompatibility | PENDING | NOT_RUN |
| Registered strata | Genuine three-stratum fixtures, exact labels, namespace, frozen salt/rank/tie/singleton recipe; missing inputs withheld | PENDING | NOT_RUN |
| Findings and heads | Every object/finding/token occurrence, unknown/uncovered/conflicting tokens, all selected heads | PENDING | NOT_RUN |
| Negative bookkeeping | Primary released E2L remains independent of whitelist-only overlap; Normal/empty/zero gives no absence | PENDING | NOT_RUN |
| Joins and recomputation | Orphans, duplicate ambiguity, all declared edges, edge bound, same-count raw-input substitution | PENDING | NOT_RUN |
| Output/privacy | Deep immutability, fixed typed errors/redacted reprs, no publication or authority capability | PENDING | NOT_RUN |

Parent reconciliation names the exact head-ID grammar, document canonicalization
and evidence literals above. Current pure split helpers accept Boolean-like
labels in some branches, so the kernel's exact-type preflight precedes their
calls. The I/O-loading split wrapper is not called. These statements describe
the source; qualifying controls and independent review are separate evidence.

The [PI1857 component context](S01_RELEASE_STRUCTURE_PI1857.md) and Root1524
retain every actual authority gap. M14 needs no owner-membership form; M15
category authority is distinct from source authentication; M16 automated S02
technical observations, exclusion lineage and genuine geometry/landmarks remain
later dependencies. M18's closed predicates are not expanded by structural
characterization or a generated finding decoder. The accepted Normal1
observation remains `OBSERVED_NOT_ADMITTED` and scientific S01 remains `OPEN`.
The PI1435 Q02–Q04 drafting decisions grant this kernel no scientific authority.

All real acceptance/caller/signer/W, source/primary-E2L/final-head/shared-HMAC,
seals and HG-7/HG-8/HG-9 holds remain. Protected23/S05 lock, `uv.lock`,
`Dockerfile`, image, `pilot/`, configs, registry, SPEC and amendments are untouched.
Retain the old eight-plus-eight gaps/NONPASS and leave session `64893` alone.
No actual facade/local/production read, original/private capture, fit/resume,
acquisition, monitoring, cloud/SDK/credential/account/billing/ledger/spend/window,
tag/OSF/upload/push or B/C implementation follows from this authoring.

Runtime controls, focused/full CPU validation, Ruff, CRLF, fresh guards,
independent required review and preserved actual exits/failures belong to the
parent's later authorized process. Their status in this authoring record is
PENDING/NOT_RUN; no passing check, dated scientific row, admission or completed
required review is claimed.
