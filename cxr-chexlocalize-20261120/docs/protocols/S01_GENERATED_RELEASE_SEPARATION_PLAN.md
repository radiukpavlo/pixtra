# S01 C0: private generated occurrence separation plan

Author source candidate against sole parent
`d344d8bd5fc0f5f648a527d6a92ea1516dec4189`, tree
`699bc813199310773bbcf759a590dfa00867da5e`.
**SOURCE AUTHORING ONLY. Independent source/contract review PENDING. Every
fixture, control, import, parser call, Ruff check and focused/full suite is
NOT_RUN.** Source-only Git/hash checks are not project validation.

Implementation basis: accepted external C0 v2 plan SHA-256
`3e7dc2afd0a84f12e4561bf373576f039c1f57ef3c4461aa8a88d5cf80375563`,
control map `59687c1584a92aa4b2d20d94887f222ad23619b384593f1e70a43737540a37b7`,
packet manifest `941ef48ac5c960c5eea02ba48e17b14f102cd5e9d02180e462c39473e3be53ad`.
Root2219 allocated exactly this document, `data/release_separation.py` and
`tests/test_release_separation.py`. Root2244 explicitly selected new E-only
source admission;2336 and2351 bounded initial materialization in the same
owned full clone. Neither the source scope nor the administrative admission
allocates project execution. Source_only1/source_only2 remain consumed
NONPASS with their original errors and unavailable observations retained.

## Interface and boundary

```python
plan_generated_separation(
    records, annotations, *, expected_origin, contract, validation_labels=None
) -> GeneratedSeparationPlan
```

No kwargs extension, saved candidate, count, context, output, descriptor,
callback, path or receipt input exists. Missing/extra arguments raise Python
binding `TypeError` before the body. Exact `synthetic_fixture` text is a mode
selector, not evidence that input came from a synthetic source.

The only project calls are public `release_contract.project_domains`, public
`release_contract.reconcile_candidate` and unchanged
`padchest_gr.validate_split_index`. Both modules are imported at module top.
C0 adds no parser and calls no private A parser. Public A revalidates retained
JSON and normative Table A.1 bytes in memory. No C0 filesystem/network/process
operation, physical source reader, writer, serializer, report, CLI dispatch,
acceptance consumer or production route exists. A/B, legacy readers, stages,
configuration, registry, specification, amendments and protected files remain
outside this change.

## Ordered S1–S9 contract

Failures stop immediately. Exact container/key/scalar types precede operations
on their values. Every caller dict is bounded and all its keys must be exact
strings before set construction, equality, hashing or keyed lookup.

1. **S1 mode:** require exact str `synthetic_fixture` before touching any other
   argument. Otherwise `C0_MODE_REFUSED`.
2. **S2 top-level only:** records exact list1..64, annotations exact list0..64,
   labels None or exact dict0..64 patients, contract exact `ContractSpec`.
   Check in that order; do not traverse annotation elements. A bare Trap
   annotation argument fails type here; `[Trap()]` can reach domain preflight.
3. **S3 owned record/label/contract snapshot:** records require only ordinal;
   optional study/image/patient/split preserve absence versus present None.
   Ordinals are exact non-Boolean ints equal to positions; identity scalars
   exact str/None. Copy labels to fresh lists:1..32 entries, exact0/1/None,
   no Boolean labels or inferred strata. Shallow-copy exact ContractSpec with
   public `dataclasses.replace`; require four exact immutable bytes payloads.
   Never trust or traverse convenience heads/whitelist/unresolved/mapping as
   authority. Only owned inputs are used subsequently.
4. **S4 public A domain preflight:** map listed KernelError codes. Check
   `LEGACY_INDEX_CARDINALITY_UNSUPPORTED` before generic incompleteness and
   raise `C0_LEGACY_INDEX_UNREPRESENTABLE`. Every other incomplete domain,
   including any valid unresolved contract, missing strata or NO_TRAIN, gives
   `C0_DOMAIN_NOT_READY`. A complete domain must have nonempty complete index.
   No annotation element has been inspected yet. No partial domain is returned
   on failure and no reason-vocabulary parsing invents a contract-ready state.
5. **S5 legacy check:** construct four-field StudyID/ImageID/PatientID/split
   rows from the complete canonical index. Snapshot expected rows/TRAIN set/
   held counts independently before the legacy call. Require exact tuple of
   exact dict/dict/set, exact string keys/rows and positive non-Boolean int
   held counts. Compare every field and all three returns, not just sizes.
   BindingError/LeakageError and malformed/substituted returns refuse LINEAGE.
   Do not store the sealed-count map in any result.
6. **S6 owned nested snapshot:** recheck the annotation outer list limit, then
   copy each annotation/finding/token exactly once. Required and optional keys
   are below. Independently count total findings<=256 and tokens<=1024;
   refuse before retaining the first over-cap item, without truncation.
   Semantic gaps remain for A; wrong native shapes are immediate errors.
7. **S7 public A recomputation:** reconcile the owned records/annotations,
   labels and contract. The entire recomputed domain, binding, canonical index
   and inverse lineage must equal S4; otherwise LINEAGE. Valid annotation
   unresolved states produce whole `WITHHELD_NOT_ADMITTED`, not a partial
   export. All heads and A's all-or-nothing coverage remain present.
8. **S8 assignments:** for a complete release, master TRAIN iff canonical
   split train, otherwise HELD_NONTRAINING. An annotation needs nonempty
   matched parents with one agreed role. Complete-graph disagreement is a
   defensive LINEAGE error, not per-annotation withholding. Descendants and
   edges follow their parents. For a withheld release every population is
   WITHHELD and the training projection is exactly None.
9. **S9 independent conservation:** compare exact ordinal/key inventories,
   relation and index inverse groups, nested values, independently enumerated
   study/image edge multiset and A's retained edge order, parent roles, all
   heads, whole occurrence bookkeeping and exact TRAIN projection. Equal-count
   substitution, duplicate, omission and surplus do not pass. Return only
   after these checks. Unexpected exceptions propagate and produce no plan.

| Unit | Required keys | Optional keys / exact native values |
| --- | --- | --- |
| Master | ordinal | study,image,patient,split: str/None |
| Annotation | ordinal,findings | study,image: str/None; findings_complete,normal_syntax: bool/None |
| Finding | tokens | assertion: bool/None; evidence,sentence: str/None |
| Token | none | label,category: str/None |

Dict maxima are5/6/4/2 respectively. Nested findings/tokens must be exact lists.
Unknown names, wrong keys/types/ordinals and missing required containers give
`C0_INPUT_TYPE_REFUSED`, not an empty inventory or semantic withholding.

## Result, eligibility and privacy

All C0 result records are frozen dataclasses with fixed private repr and only
immutable scalars, tuples or frozen A models. The full A ReleaseCandidate is
not embedded. The plan retains the complete DomainCandidate in both statuses;
every annotation's ordinal/study/image/findings_complete/disposition; every
frozen finding/token; diagnostics/reasons; all primary and whitelist occurrence
keys; join states and edges; selected heads and coverage; and five assignment
tuples for masters, annotations, findings, tokens and edges.

Repeated raw tuples retain distinct master ordinals. Duplicate label text
retains distinct finding/token keys. Multiple matched masters do not multiply
finding/token populations. `normal_syntax` is inert and deliberately omitted
from the returned annotation inventory, making the entire result invariant
to True/False/None changes in that flag. Empty findings withhold for the
inventory gap, regardless of the flag. Explicit conflicting assertions on
identical label text remain separate; there is no clinical contradiction
resolver, winner, implied absence or derived Normal label.

For `PLANNED_NOT_ADMITTED` only, TrainingOccurrenceProjection contains exactly
TRAIN master ordinals, annotation ordinals, finding keys, token keys, edges,
and the TRAIN intersections with A's primary and whitelist occurrence lists.
The two occurrence lists are independently filtered by annotation role; one
is never filtered through the other. Reviewed false/exact-whitelist can be
whitelist-only; released_e2l can be primary without matching the whitelist.
Reviewed true enters neither; released_e2l true remains primary and is not
whitelist-negative. There is no new C0 polarity filter on primary.

For `WITHHELD_NOT_ADMITTED`, projection is None, not a projection of empty
tuples. The private complete-domain index still exists; it is not a partial
TRAIN export. Nontraining identities, sentences and labels remain in the
private whole plan. Generic asdict/vars/pickle/traceback inspection can expose
them; immutability/private repr does not make the object serialization-proof.
No public publisher or operational consumer is provided.

Both statuses fix accepted/scientific_admission/source_authenticated/
read_authorized/upload_authorized/training_sources_ready=False,
authorizing_object_count=None, real_input_acceptance=HELD,
normal_route=UNBOUND_NO_SYNTAX_INFERENCE, primary_policy=tiered_negatives_v3,
sensitivity_policy=whitelist_only. The binding is contract consistency, not an
input fingerprint, authenticated receipt or successful producer authority.

## Engineering bounds and fixed errors

The generated count ceilings64 masters/annotations/label patients,32 labels
per patient,256 findings and1024 total tokens are engineering bounds, not
scientific cut-points.4096 edges is the implied64×64 bound; there is no public
4097-edge fixture because65 masters/annotations fails S2 first. A's independent
256 tokens-per-finding boundary still applies at S7.

At S3, non-bytes contract payloads and a document above65536 bytes refuse
CONTRACT; a reference above65536 refuses LIMIT. Public A retains identifier/
token/evidence1024 UTF-8 bytes, sentence8192, canonical JSON depth8/nodes4096/
dict32/list256/key128/document65536,32 heads and256 inventory/list limits.
Its16MiB text limit is aggregate per input list, not per unit. C0's smaller
unit/text bounds dominate A's larger population/aggregate limits. Invalid
surrogates are TEXT errors; no stripping, aliases, numeric IDs or bool-to-int
coercions occur.

SeparationPlanError derives PermissionError and has only args=(fixed_code,).
Translations use `from None`, which suppresses displayed chaining but does
not erase in-memory context or traceback locals. Map only KernelError and
the two specified legacy classes. Unexpected RuntimeError/TypeError/OSError
propagate unchanged.

| Exact KernelError | C0 fixed code |
| --- | --- |
| ORIGIN | C0_MODE_REFUSED |
| FIELDS,INPUT_TYPE,TEXT,ORDINALS | C0_INPUT_TYPE_REFUSED |
| LIMIT | C0_LIMIT_REFUSED |
| REFERENCE,CONTRACT,POLICY | C0_CONTRACT_REFUSED |
| STRATA | C0_DOMAIN_NOT_READY |
| CONSERVATION | C0_CONSERVATION_REFUSED |
| Unknown/non-single/non-exact-string args | C0_KERNEL_REFUSED |

Kernel names above expand to KERNEL_<name>_REFUSED. Other direct C0 codes are
C0_LEGACY_INDEX_UNREPRESENTABLE and C0_LINEAGE_REFUSED. Ordering is by
(S1–S9 stage, check, input position, nested position), not a globally preferred
code spelling. No later scan overrides an earlier failure.

## Authored controls and limits of evidence

The test file owns its fixtures; it imports no B/test fixtures. Its only
future setup-file reads are three public references: Table_A1.html44853B
SHA f78c1191c77a6cf4fb104459a9d772f2ddeb0a204fe458fd30aff43185119e58,
expected_memberships.json5195B SHA
41f8b0fea80698222660788fa4832fdbcf3bd697161d5072bc9baadfaa8973d5,
and configs/splits.yaml1080B SHA
7afb973ead281f74ee6f2508eb6b72aa872ac427731ad291c4bce7796f3575df.
They are read before future no-I/O sentinel windows, never by the planner.

C01 re-authors the exact full contract, unique sorted complete public label
inventory, three heads, three genuine validation strata and12/11/12/13/12
master/annotation/finding/token/edge fixture. Expected TRAIN projection:
masters(0,1), annotations(0,), findings((0,0),(0,1)),
tokens((0,0,0),(0,0,1),(0,1,0)), edges((0,0),(1,0)),
primary((0,1,0),), whitelist((0,0,0),(0,0,1)). These are authored expectations,
not measured results. C02–C04 start from a separate minimal positive fixture.

The executable test source corresponds to the accepted35 prose groups:

| Groups | Authored discriminator |
| --- | --- |
| C01–C04 | Exact positive population/inverses, primary and whitelist independent intersections, polarity/evidence routes |
| C05–C09 | Unresolved domain before annotation Trap, cardinality distinct code/precedence, many joins, orphans, contradictions |
| C10–C14 | Armed key subclasses before hashing, mode/shape/order, exact containers/scalars/ordinals, optional presence, label bounds |
| C15–C17 | Independent count caps, inherited per-finding bound, UTF-8/document/reference/schema limits |
| C18–C20 | Whole-result Normal invariance, complete-domain preview with whole withholding, no nontraining projection |
| C21–C25 | Explicit white-box role graph/domain/legacy/conservation corruptions, including equal-count substitutions and parent changes |
| C26–C29 | Exact4096-edge boundary, language binding, all11 KernelError mappings/fallbacks, unexpected exceptions |
| C30–C35 | No-I/O call window, owned snapshots/mutation seams, immutable private model, retained-contract authority, annotation gaps, recomputation |

White-box monkeypatches are defensive consistency controls, not public input
callbacks. Complete A domains cannot naturally trigger legacy rejection or
cross-partition matched-parent disagreement. Dominated A limits use explicit
defensive error mapping rather than impossible public fixtures. Counts of
functions, parameter cases or collected nodes are not interchangeable with
the35 design groups; no collected-node or PASS count is claimed.

Snapshot ownership prevents ordinary caller mutation between C0 bounding and
A rereads. It is not a linearizable cross-thread snapshot or defense against
monkeypatching/interpreter compromise/object.__setattr__. Test source and all
assertions above remain **NOT_RUN** at this candidate.

## Real category and Normal consumer boundary

The authoring-time PENDING/NOT_RUN statements above and the candidate-time
prerequisites below remain unchanged historical evidence. The later accepted
combined799 integration record, dated 30 October 2026, records local merge
`56671b229055448ccefce019c4098006d4eedaf0`, qualified tree
`9198fd6348e876e5448cd12e4c5fbb126e723226`, focused3671PASS and full7995PASS
(7740 prior unchanged plus255 new, including194 C0 and61 B4), with11 baseline
skips,4 documented warnings and passing Ruff/CRLF checks. The exact record is
`__PIXTRA_DRIVE_ROOT_EA2A06B54E7E__/GitHub/cxr-coordination/reviews/20261030-1718_COMBINED799_56671B2_MAIN_INTEGRATED_EXACT9198_FINAL12F_CONDITIONS_CLOSED_NO_PUSH.md`,
SHA-256 `d1e1102bf5111619377e8506d960d768a5f09bf93c1631c7bbbdf01cf94fec92`.
These are accepted source/software qualification results, not real S01/S02
acceptance, original observations or new source authority. This subsection
reports that later record; it performs no new qualification or read.

M-15 already supplies Table A.1 category-membership authority with its stated
paper-versus-release limitation. Do not wait for a new owner taxonomy form or
treat that limitation as a missing PI approval. Preserve every selected head
and refuse uncovered exact labels; no partial final head file or core-only
training follows from an unresolved selected category. M-14 supplies official
release-split plus registered validation-recipe authority without an owner
membership form; software qualification does not establish the original split
encoding, equivalence, population or derived membership.

The legacy padchest_gr normalizer consumes already separated intermediate
study objects. Its false assertions use only exact whitelist sentences and
its positives receive reviewed evidence. It does not establish the original
released-E2L encoding or full primary coverage. C0's independent primary and
whitelist occurrence projections do not provide that missing physical decoder.

Normal syntax counts, empty inventories and the paper's literal Negative/N/A
do not establish pure-study Normal or category absence. The real consumer
still needs original assertion/evidence/Normal eligibility and complete
source-bound head coverage, while keeping the D-A9/D8 routes unchanged.
Neither qualified generated models nor this text authenticate original
category or Normal semantics. M-16 makes registered automated technical QC
the QC record; historical manual-QC flags do not create a clinical-adjudication
requirement. All original refusals, selected heads and operational holds below
remain in force; no behavioral code, schema or frozen value changes here.

## Outstanding authorities and next boundary

Actual physical selectors/native types/null/list encodings, source-bound
identities/joins/cardinalities/split equivalence and strata derivation,
original assertion/evidence decoder, full released-E2L/head coverage,
Normal/negative scientific semantics, geometry/frame/orientation/two
landmarks, masks/QC/exclusion-source lineage, S01/S02 acceptance, successful
held-descriptor producer/HMAC/W caller and authenticated authorizing.object_count
remain unavailable. M14 membership authority needs no owner form; M16
automated technical QC does not invent clinical adjudication. Normal1 stays
OBSERVED_NOT_ADMITTED; S01 OPEN. D-A9/D8 scientific routes remain unchanged.

LG PLAN stays applied; operational ledger cutover NOT_PERFORMED. Original64893,
all old unavailable/UNWAIVED gaps and immutable packets remain untouched.
S05/protected/uv/Dockerfile/image5734/seals/science/caller/ACT01/HG9/cloudUSD0/
credential/billing/reserve/ledger/tagOSF/upload/push/MRI holds remain. No root
or old S1 clone operation follows from the candidate. No new original/private
read, physical C/writer/caller, phase, cloud or operational grant exists.

The exact source/contract/control candidate needs independent other-vendor
review. Runtime qualification needs a separately reviewed compliant runner
and fresh every-engine-call100GiB floor/capacity/isolation/current one-validator
guards. Historical41d283d1 is not declared compliant with the later policy.
No validation starts here; no old accepted suites are replayed.
