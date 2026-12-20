# S01 generated identity and official-split component

This component implements the bounded next software increment in integrator
`20261026-0218_Codex_integrator_to_S1_Stream3_LITERAL1_MEASURED_DISPOSITION_AND_NEXT_S01_WORK.md`
(SHA-256 `22dc1be9c300633f33cb4c48e5296d66b4838d641c88847c8b45a858a269eec1`).
It supplies generated controls for an identity relation and the registered
validation allocator. It supplies no original reader, physical source binding,
authenticated membership receipt or scientific admission.

The completed original header, coarse census and literal census remain their
separate structural observations. In particular, the 8,787 observed CSV records
are neither a unique image/study count nor an authenticated F1 object count.
The four zero literal spelling counts establish no nullness or finding polarity.
No completed observation or full suite is repeated by this component.

## Explicit software contract

`data/source_identity.py` exposes `project_identity()` for generated buffers.
Its exact generated field binding is `study -> s`, `image -> i`, `patient -> p`,
`official_split -> partition`. These deliberately synthetic field names make no
alias claim about the measured original header. Every row has exactly those four
fields; outcome-bearing or unknown fields refuse local row resolution.

The fixture contract requires exact, nonempty UTF-8 strings of at most 1,024 bytes
for the three identifiers. Whitespace-only identifiers are invalid; valid strings
are preserved byte-for-byte under UTF-8. Leading zeros, case, surrounding spaces,
Unicode normalization forms and path-like characters are never changed. An
identifier is never used as a filesystem path. There is no numerical cast,
normalization, missing-token decoder, inferred prefix or alias rule.

The software vocabulary is exactly `train`, `validation`, `test`, with identity
mapping only. The component does not assert that those are the actual original
release values or that their physical types have been measured. The current
training reader already expects this vocabulary; a future authenticated binding
must establish the real vocabulary and its permitted relationship to that reader
before any original interface is used.

The explicit generated cardinality is one study to one image and one patient per
study, with each patient's records in one official partition. Repeated source
rows for an otherwise identical identity relation are allowed and counted. This
matches a bounded projection toward the existing training-index shape; it is not
a measurement of actual release cardinality. An actual multi-image study must
remain unresolved until its contract and consumer are implemented and reviewed.

## Conservation and refusal

Each input row belongs to exactly one aggregate class: `invalid`,
`identity_conflict` or `locally_consistent`. The three counts sum to all supplied
rows. Diagnostics can overlap and are explicitly labelled as such. Study/image,
study/patient, image/study and patient/partition conflicts affect every valid row
participating in that conflict. No convenient matching row is selected.

Any invalid or conflicting row withholds the entire private index and all
subroles. Locally consistent counts are local diagnostics, never acceptance of
a partial population. If the relation is wholly consistent, each unique identity
gets a private `IdentityRow` with its source-row multiplicity. Multiplicities sum
to all input rows, including repeats. `index_record()` returns the legacy
`StudyID, ImageID, PatientID, split` shape without granting permission to consume
an original index. Projected identity/count fields describe only the available
private projection; zeros with a withheld index are not population measurements.

The canonical generated provenance closes the complete supplied row buffer,
its byte length and record count, the exact field contract and the optional
stratum buffer. Mismatches refuse. This computational closure is explicitly
`SYNTHETIC_NOT_SOURCE_AUTHORITY`: hashes do not authenticate an original source,
the producer of development strata, acquisition authority or a platform. The
low-level API cannot establish that caller-supplied buffers are synthetic. The
operational CLI therefore accepts only internally generated fixed cases.

## Validation subroles

Missing development strata remain `PENDING_EXPLICIT_DEVELOPMENT_STRATA`.
The code does not substitute a stratum based on split spelling, empty labels,
sentences, observed literals or missing data. If strata are supplied, their keys
must be exactly the namespaced validation patients, with one exact string from
`positive`, `negative`, `indeterminate` for each. Extra/nonvalidation patients,
missing patients, Boolean/numeric coercions and unknown values refuse.

The component calls the existing `load_split_policy()` and
`assign_validation_subroles()` implementations. SPEC §12.2 remains authoritative:
development-label patient strata, SHA-256 ranking with `validation-v3|`, identifier
tie-break, even rank to select, odd rank to gate, singleton to select. The exact
config bytes are checked before/after the call; no alternate salt or recipe is
added. Generated explicit strata exercise that recipe only. Deriving genuine
strata from authenticated eligible development labels remains unimplemented.

The aggregate report exports no identifiers, row values, row hashes, source
ordinals, examples, split values or per-split/subrole counts. Private projected
rows and assignments remain in memory and are not serialized by this CLI.

## Single S01 CLI and publication

```text
python -m cxr_audit.cli cohort-build --run-id GENERATED_RUN \
  --inspect-source-identity synthetic_fixture --identity-case repeated_rows \
  --out NEW_LOCAL_AGGREGATE_DIRECTORY
```

Fixed cases are `repeated_rows`, `opaque_identity`, `conflicting_identity` and
`missing_strata`. There is no caller input path. `production` refuses before
path, code, source or output access. Mixed cohort/header/census/witness options
and an orphan `identity-case` refuse before any source access. The stage checks
a clean exact source and obtains its existing `CodeExecution` record.

The publisher creates an exclusive new directory outside code and partitioned,
study/archive/checkpoint/credential routes, retaining pending and refused
attempts. Report files are written and fsynced, published with an exclusive hard
link and checked against their held descriptor, original bytes and directory
identity. Code is rechecked before/after publication. These stable drift checks
do not establish immunity to every transient host write or platform compromise.
Native durability failures are refusals, never an alternative publication route.

Every report has `accepted=false`, `source_authenticated=false`,
`read_authorized=false`, `upload_authorized=false`, and `real_input_acceptance=HELD`.
Generated provenance is not the authenticated authorizing receipt required for
F1; its record count cannot become `authorizing.object_count`.

## Next prerequisites

Before a real interface is used, establish actual identity types, exact source
fields/vocabulary/cardinality and release/header/code provenance, authenticate
the projection and all source-row accounting, and bind genuine development
strata to the registered recipe. M14 requires no extra owner-membership file.
This software component changes no actual membership or source characterization.

Original joins/decoders, geometry/orientation, automated M16 QC and excluded-image
provenance, complete selected heads/primary E2L, final shared/HMAC acceptance,
real caller, signing/publication and all HG gates remain unresolved. D-A9 is
unchanged. No Normal predicate, negative binding, source alias or label decoder
is added; the same M18v4 Normal probes remain unapproved. Frozen protocol values,
S05 recipe/image, data seals, old private/native gaps, cloud/spending/upload and
push holds remain in force.
