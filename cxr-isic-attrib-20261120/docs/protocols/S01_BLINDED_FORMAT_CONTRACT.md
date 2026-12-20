# S01a blinded-format pure component

Status: SOURCE ONLY / controls AUTHORED_NOT_RUN. No source/privacy APPROVE,
qualification, merge or actual format observation is asserted by this document.

## Authority and selected boundary

PI FINAL `20261031-0056_PI_S01_companion_blinded_format_scope_A_FINAL.md`
(`0af5579fdc951102cc4562712cc356fcc498e9c0dec3b4c3cda64ba2dd518a9c`) says:
"Designate this exact file only as a candidate for this one format check, with the
fixed output above." Its exact fixed proposal is `3182394e…805e9` (the full pin is
`SCOPE_SHA256` in the component). It grants a conditional technical purpose, not
annotation meaning, source selection, clinical/cohort acceptance or an immediate
read. M13's master-table census is not fresh authority for the companion.

Root0236/`20005443…` selected only required design review f9f1's area E, after the
exact F1–F12 corrections in addendum `54816321…5dd0f` and corrected schemas
`0e15e21c…` / `305fa0e4…`. They supersede conflicting clauses of design0142.
This source child has exactly four paths: `data/blinded_format.py`, the narrow
single-CLI addition, `tests/test_blinded_format.py` and this document. No config,
registry, stage graph, scientific decoder, image, lock or dependency change.

The original-capability carrier remains UNSELECTED. There is no `observe_original`
function, source-discovery routine, default path, launcher, source-binding change
or original-capability token. Shape-valid pins are not approval or I/O authority.
The original private operator location, actual FD inheritance, native tuple,
carrier, code/merge/qualification/record/allocation bindings remain unselected.

`python -m cxr_audit.cli s01-blinded-format …` ALWAYS returns **2**, writes only
`S01 blinded format: original capability unbound.` plus LF to stderr and writes
no capsule/result FD. `argv=None` resolves through `sys.argv[1:]`; the exact first
command is intercepted before argparse or any component import. Every following
token, including help, unknown flags, FD numbers and plausible public pins, is
ignored. Nothing is read/opened/statted or written through a supplied descriptor.
Global help lists a stub; every other command retains its prior behavior.

Future bound worker COMPLETE0 / REFUSED4 / carrier held10 are contract conventions
only. No installed route uses them here. Only a separately selected bound carrier
may emit an AUTHORITY_NOT_BOUND capsule using legitimate public context. The
unbound CLI does not fabricate `reviewed_code_ref` or a capsule.

## Pure APIs and immutable policy

`scan_syntax(raw)` accepts exact built-in `bytes` only. It returns either
`{"tag":"COMPLETE","data":stats}` or `{"tag":"REFUSED","code":fixed_code}`.
`stats` has exactly `top_level_kind`, `max_container_depth`,
`syntax_node_totals`, `object_key_occurrence_total`. No partial stats on failure.
It performs no I/O, output, logging, hashing of private relations or semantic call.

`validate_public_binding(value)` checks closed public shapes and fixed scope/
candidate/inventory pins. Nested code/record/qualification/allocation references
must be lower-hex public pins with exact types/keys. It checks no external
approval, signature, merge, record application, freshness or origin. A returned
true cannot grant a read and is not a capability. Null/missing/unbound refs fail.

`finalize_capsule(binding, outcome, checks)` is a pure model constructor, not an
attestation. Binding shape must be valid or `FormatRefusal(AUTHORITY_NOT_BOUND)`
is raised. Checks have exactly `source_digest_matches`, `source_unchanged`,
`code_unchanged`, `delivery_ready` (exact booleans) and `refusal` (closed enum/null).
Malformed outcomes/checks become fixed refusal, without arbitrary formatting.
Postchecks override a provisional COMPLETE and discard all syntax statistics.
`validate_capsule` checks closed output types/invariants; `capsule_bytes` encodes
only a valid closed capsule, at most8192 bytes, with no default=str conversion.
Pure constructors and model checks do not establish any actual candidate result.

Only stdlib `codecs/hashlib/json/os/stat/sys` is needed by the component, plus
Linux-only `fcntl` inside generated descriptor helpers. CLI's existing imports,
including `stages` and `_stub`, remain in its future actual code closure. No
package install, image rebuild, `uv.lock`, S05-locked provenance helper or
scientific source/decoder change is required or authorized.

## One grammar and bounded syntax accounting

The sole hypothesis is strict UTF8, optional one initial EF BB BF, one complete
JSON document with only ASCII SP/HT/LF/CR whitespace. BOM and whitespace remain
in the raw size/hash. No UTF16/32, JSONL, fallback, normalization or retry. A
chunked strict decoder validates UTF8 without retaining a whole decoded string;
one iterative byte grammar scan follows. No JSON value tree is constructed.

Limits are fixed: input8388608 bytes maximum, original expected6287733 bytes and
the fixed candidate digest; container depth32; syntax nodes2000000; decoded
strictUTF8 bytes per key/value string1048576. Equality passes maxima; a max never
replaces the production exact size/hash. The pure scanner tests generated bytes
within the max; it does not pretend to verify the original receipt. No CLI/env/
optional-boolean override exists. No production hash is patched for synthetic data.

Depth counts simultaneously open arrays/objects: scalar root0, container root1.
Each JSON value contributes one node; each object-key string contributes one
STRING node as well. STRING includes key strings and value strings; key occurrences
are counted separately as a subset, not added twice. Value strings = STRING minus
keys. Containers count once, not again on close. BOOLEAN pools true and false;
NUMBER/NULL are counts only. No truth balance, magnitude, source value, split,
entity, label/head/category or geometry distribution is ever calculated or added.

Depth/node checks occur before frame/key/node bookkeeping; string decoded-byte
checks occur before appending its next scalar to a key buffer. Value strings are
validated/counted without retaining decoded values. Only active per-object key
sets are retained. No recursive descent or post-hoc `json.loads` tree guard is used
on candidate syntax. Python allocation overhead and memory/time bounds still
require generated measurement in a later reviewed worker profile; no RSS/time
claim is made. MemoryError maps to a whole RESOURCE_REFUSED, never partial success.

Object keys compare exact decoded scalar sequences within their own object, case
sensitive and without Unicode normalization. Literal/escaped equivalents collide;
different scopes can reuse a key. No silent duplicate collapse. JSON escapes are
exact; unescaped controls and invalid hex/escapes refuse. Paired surrogates decode
to one scalar; lone/reversed surrogates refuse under the explicit scalar profile.
No replacement/surrogatepass behavior is used. Numbers use grammar only, without
int/float conversion, value inference or a hidden numeric digit/magnitude policy.
NaN/Infinity/comments/single quotes/bare keys/trailing commas/missing punctuation
and trailing non-whitespace refuse. Empty/whitespace/BOM-only input refuses.

COMPLETE capsule invariants include: sum of six counts in1..2000000; exact integer
counters (never bool); keys<=STRING and keys<=value_nodes-1; positive keys imply
OBJECT>=1; OBJECT/ARRAY root implies that specific container count>=1 and depth
1..min(32,total containers). A scalar root has exactly its one node, depth0 and
keys0. There are no private value-derived capsule fields.

## Exactly sixteen public fields and fixed failure vocabulary

The field set is exactly `schema`, `state`, `approved_source_and_inventory_refs`,
`reviewed_code_ref`, `source_digest_matches`, `source_unchanged`, `code_unchanged`,
`complete_consumption`, `top_level_kind`, `max_container_depth`,
`syntax_node_totals`, `object_key_occurrence_total`, `refusal`,
`scientific_admission`, `annotation_role_accepted`, `caller_activation`.

Source refs contain only the already-public expected candidate/inventory/scope/PI
pins. Code refs contain only public source-manifest/merged-commit/review pins.
No observed private pin or location is emitted. COMPLETE requires every source/
code check true and complete consumption, with `refusal:null`. Kind is the fixed
OBJECT/ARRAY/STRING/NUMBER/BOOLEAN/NULL enum; JSON null's kind is the string NULL.
The three scientific/role/caller flags are ALWAYS false.

Every REFUSED, including late custody/code/delivery failure, sets kind, depth, the
ENTIRE totals object and key count to null, and complete_consumption=false. A false
unchanged/digest boolean means not established, not a claim of unobserved drift.
No prefix counts, progress, processed extent, offsets or source examples survive.

Closed codes: AUTHORITY_NOT_BOUND, REQUEST_REFUSED, PLATFORM_REFUSED,
PRIVATE_CHANNEL_REFUSED, SOURCE_CUSTODY_REFUSED, INPUT_BYTES_REFUSED,
SOURCE_DIGEST_REFUSED, CODE_CUSTODY_REFUSED, UTF8_REFUSED, JSON_SYNTAX_REFUSED,
DUPLICATE_KEY_REFUSED, DEPTH_LIMIT_REFUSED, NODE_LIMIT_REFUSED,
STRING_LIMIT_REFUSED, TRAILING_CONTENT_REFUSED, RESOURCE_REFUSED, IO_REFUSED,
INTERNAL_REFUSED, CAPSULE_DELIVERY_REFUSED. FormatRefusal stores only one such code;
no private exception, repr/str, class name, args, key, selector, path, example,
ordinal or private relation digest is added to the explicit code/args/public payload.
Raised Python exceptions still retain traceback locals and can retain suppressed
native exception context. Suppression is not erasure: a future carrier must render
only the fixed code and keep exception/traceback/context objects private. No native
privacy qualification is implied.

## Internal generated custody and transport models (F1/F2/F7/F8/F9)

`_observe_generated` is reachable only as an internal generated-fixture helper.
Its caller supplies its own admitted generated directory FD and a generated
receipt, never the production digest. It returns an explicit generated-only
envelope with candidate_observation=false, generated receipt, scan outcome and
custody checks. It emits no original capsule, grants no actual caller and leaves
code/delivery checks false. The CLI cannot select it or pass it any source path.

Traversal starts at the caller's held generated root, never slash. Reject dot,
dotdot, empty, trailing-separator, embedded-separator or escaping components.
Require positive Linux O_DIRECTORY/O_NOFOLLOW/O_NONBLOCK/O_NOCTTY/pread support.
Hold every parent; compare nonfollowing edges and FD identities before/after.
Leaf nonfollowing stat must first be regular and exact expected size (advisory).
Open read-only with O_NOFOLLOW|O_NONBLOCK|O_NOCTTY, then immediate fstat must be
regular with matching pre-open identity. Writerless/raced-in FIFO refuses without
waiting. A stat/open pair cannot prove zero device-open side effects under a
privileged hostile substitution: admitted RO custody/no such mutation is a future
carrier prerequisite. No arbitrary-host race immunity is claimed.

Acquire immutable bytes via bounded pread, never mmap/file-backed memoryview.
Digest and scan the same buffer. Postcheck uses a second bounded pread from0,
at most expected+1 observed bytes, without seek/shared-offset mutation, another
parse or source reopen by name. Known postcheck failures never restore success.
No atomic snapshot, ABA exclusion, source lock, durability or native platform
attestation is inferred. Generated helpers perform no cleanup or repair.

Generated administrative inputs are regular read-only FDs, bounded pread0 with
ceiling16384+1 and no pipe/socket/device/EOF wait. Public binding is depth exactly2,
private request exactly1; both must reject duplicates/nonfinite/lone surrogates/
trailing content/extra fields/wrong exact types. The request ownership acceptance helper first requires an eligible regular,
readonly bounded request FD above2 with a descriptor number different from binding
and result. Before acceptance the caller owns it; after acceptance it is closed
once on every later success/refusal, including other-channel and parse failures.
Binding/result remain caller-owned. No arbitrary invalid or shared-number caller
FD is closed. There is no source open here. The result is a private empty regular
write-only non-append file at initial offset0 under exclusive single-writer custody.
All3 channel identities must differ from each other and from fd0/1/2 by device/inode;
the standard descriptors may share identities with one another. The future carrier must also exclude all original objects;
integer/identity comparison alone cannot establish that exclusion.

Initial offset must be0; a displaced empty result refuses before any write.
With exclusive single-writer custody, a bounded result write can continue positive
short writes within its one buffer. Shared-offset mutation by another holder is
outside this generated contract and cannot be qualified by a shape check.
Zero progress or OSError stops once, no retry; a partial file remains evidence.
No raw partial is forwarded. Generated EPIPE/zero/error mocks exercise this fixed
failure class, not a live pipe transport. Bound public reconstruction/delivery is
not supplied by these helpers and is not implied by model tests.

## Deferred actual carrier (F3/F4/F5), prerequisites and frontier

Before ANY original access the separately reviewed carrier must capture worker
fd1/fd2 INSIDE the container to private local retention, disable Docker logging
(--log-driver=none or exact reviewed equivalent), and limit host-client output to
fixed safe status/public capsule. No raw attach/log/RTK tee/copy/private channel,
path/hash/count/traceback reaches an agent. Actual generated canaries must exercise
CLI/native/client/Docker-log/tee boundaries; library/model controls cannot qualify
them. Missing delivery/context is held, never a fabricated capsule or auto retry.

The future worker sets RLIMIT_CORE soft/hard0 before private request access; the
carrier also sets core0. No temp/core dump; native fault/warning/unraisable output
remains private. Isolated bootstrap must exclude env/user-site/pth/sitecustomize/
writable-cwd injection; `python -I` alone is not proof. Exact stdlib/package paths,
image5734 and every loaded cxr_audit origin/dependency (including stages/_stub)
must match the approved manifest before source access and afterward. These actual
native details remain UNSELECTED. `_generated_carrier_model` checks only a closed
set of boolean predicates; it never queries environment/core/engine/origins and
cannot convert a model true into runtime qualification.

Required source/privacy/contract/control APPROVE, normal generated and actual-tree
qualification, M27 merged code, normal dated record, separate exact root original
invocation and all fresh guards precede any original observation. The proposed
root-owned normal record must explicitly state STRING-includes-keys and boolean
pooling. No row/config/registry/SPEC change is applied by this source child. No new
PI form, science choice or per-run ladder is introduced.

All11 physical/semantic facts remain UNBOUND; joint14 IDs/owners/estimates unchanged.
Bundle2 FIRST+ALONE, S01 next eligible slot, operational ONE, every-engine fresh
100GiB/capacity/isolation/noMRI/source guards, S05/frozen/protected/image locks,
all seals/retention/unavailable evidence/original64893 and USD0/HG9/sign/tag/OSF/
upload/push/cleanup/scientific/caller/W holds remain. Source child is not acceptance.

## Root correction trace (source-only, not a new carrier)

The exact-command check uses a separate local command_argv; the original argv
continues unchanged into argparse and existing S01 cli_invocation. A real process
argv=None therefore remains python_process provenance, not explicit_cli_arguments.
Closed FormatRefusal codes propagate before broader OSError handling. The generated
request ownership point, offset0 admission and channel-versus-standard identity
rule above close the required first-review findings. All original controls and new
source-bound generated controls remain AUTHORED_NOT_RUN. Boundary outcomes and
targeted spies are not exhaustive proof against every arbitrary source mutation;
actual native isolation, RSS/time, standard-stream and exception retention facts
still require the separately reviewed carrier and real generated qualification.
