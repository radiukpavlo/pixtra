# S01 bounded ZIP/header component (generated only)

Authority: the integrator's 24 October 14:41 allocation in coordination request
`20261024-1441_Codex_integrator_to_S1_BOUNDED_HEADER_READER_ALLOCATION.md`
(SHA-256 `30de9da18105924cd02d81915fcdcf5e62780b1c358a269fbb0b31599aa239bf`).
The original documentation report, S01 draft and accepted typed refusal remain
immutable. This component does not activate an original-file read.

## Invocation and status

Use the existing CLI, with a clean verified checkout and an existing safe parent
directory outside the code checkout:

```text
python -m cxr_audit.cli S01 --run-id generated-header --inspect-zip-header synthetic_fixture --header-case deflated_bom_lf --out /tmp/new-header-attempt
```

`stored_lf`, `deflated_lf` and `deflated_bom_lf` construct fixed internally generated
CSV/ZIP bytes. `deflated_bom_crlf` is a refusal fixture under the conservative
terminator rule described below. No caller archive, header profile, source path,
binding or row values are accepted by this CLI mode. Mixed S01 options refuse;
the established N4 dispatch retains precedence and its original refusal class.

`--inspect-zip-header production` raises `HEADER_PRODUCTION_ACTIVATION_HELD`
before paths, source inputs or the source-code gate are accessed. A successful
fixture result is `SYNTHETIC_HEADER_OBSERVED_NOT_ACCEPTED`, with `accepted=false`,
signer null, binder allowlist empty and real caller HELD. It cannot serve as a
source descriptor, actual header observation or acceptance receipt.

## Framing and resource boundaries

`data.zip_header` uses the standard-library SHA-256 and raw-deflate primitives;
the framing checks do not implement a compression algorithm. It validates bounded
EOCD/central/local metadata before any member output. Only single-disk non-ZIP64
stored/deflated archives without encryption, comments or data descriptors are supported.
The end record must occupy the final 22 bytes; there is no backwards tail scan.
Directory/local fields, names, extra bytes, sizes, flags and methods must agree;
entries must be contiguous, nonoverlapping and in range, with one unambiguous CSV.
Duplicate/case-colliding names, unsafe paths and unsupported features refuse.
No member name is returned.

Technical maxima are 64 MiB of archive bytes, 256 KiB of metadata reads, 64 KiB of
central-directory allocation, 16 entries, 1,024 name bytes and 4,096 extra bytes.
At most 256 KiB of opaque compressed prefix is supplied. These are operational
guards, not scientific study values. Unsupported but otherwise valid archives
may therefore refuse. The expected source length/hash, regular single-link file,
captured descriptor and directory-entry identity are checked; lasting drift
refuses without repair. Hashing raw ZIP bytes never decompresses member values.

Stored payload reads request one uncompressed byte. Raw deflate uses
`decompress(..., max_length=1)` with at most one new compressed byte at a time,
draining pending output before another compressed read. It never calls `flush`.
No `ZipExtFile`, text wrapper or CSV streaming reader receives member content.
The output generator is closed immediately on success/refusal without advancing
it. Reported counters expose metadata/compressed/output bytes and requests.
The declared uncompressed size and 65,536-byte prefix cap bound output, including
any UTF-8 BOM and terminator. Full-member CRC and complete-stream integrity are
explicitly unverified; even an invalid trailing payload can remain unprocessed.

## Header confirmation and the settled LF-only policy

The one-byte compressed figure is a reader chunk size, not a measured native
zlib bit-lookahead distance. The report conservatively bounds all opaque payload
input supplied by the enforced compressed-prefix budget, including any native
opaque lookahead. Exact native compressed-bit consumption is explicitly
unobserved. Raw archive identity hashing and validated framing metadata are
separate bounded opaque-container operations, not logical member output.

Only strict UTF-8, optional UTF-8 BOM, and a single LF-terminated physical line
can succeed. After capture, CSV parsing is applied solely to that bounded line;
comma, semicolon and tab are considered, with strict double-quote parsing.
Exactly one interpretation must equal a predeclared generated profile with
nonempty, unique, case-distinct identifier names. The fixed CLI profile is
`FixtureColumn,FixtureKind`; it is generated-fixture knowledge, not original
release authority. No trimming, encoding fallback or name normalization occurs.
Unconfirmed/value-like records, malformed/multiline quoting, NUL and ambiguous
or missing fields refuse without exposing candidate bytes or values.

The raw-prefix SHA-256 domain includes all consumed uncompressed bytes, including
the optional BOM and LF. It is not a full-member checksum. **CR causes immediate
`HEADER_CR_REQUIRES_SEPARATE_DISPOSITION` refusal, with no next decoder request.**
Thus CRLF also refuses before producing LF. Integrator ruling
`20261024-1447_Codex_integrator_to_S1_LF_ONLY_CR_REFUSAL_RULING.md`
(SHA-256 `48b410fdf8f3f6012d45340286c22eb184b868e0e2e11ea497169b2ba9b22d62`)
settled request 1446: LF-only success and immediate CR refusal are the approved
current availability limit. This preserves the no-data-row-output boundary for
bare CR, including CR at byte 65,536. CRLF success and one-byte uncompressed
lookahead are not authorized.

## Publication, preservation and policy

The CLI creates a new private attempt directory exclusively. It retains
`pending.json`, the generated ZIP and any staged report; failures add only a
sanitized fixed-code failure record to the owned directory where safe. Existing
outputs are never modified, and failures are not cleaned up or called success.
The final report is linked exclusively from the fsynced staged bytes, with
directory, file/link, code and source identity rechecks. Files left after refusal
do not establish a successful producer return. POSIX hash/inode checks detect
lasting drift; transient writers between checks and native Windows
writer-denying behavior are not certified here.

D-A9 is `PI_POLICY_CONFIRMED_D_A9`, pinned to FINAL
`20261024-1431_PI_D-A1_negative_row_policy_FINAL.md`, SHA-256
`90086ebbcb1f0624bcf4ed18624d5b55e2cd74af359cc246ec1e458eb01e0cbd`:

> Negative sentences do not establish all-category absence, and missing labels/boxes do not establish negatives; retain only the existing registered Normal-study and exact-whitelist routes, with real-source encoding and all existing read/acceptance prerequisites still required. Add no sentence-to-label binding, alias or decoder under this answer.

Physical encoding stays `ORIGINAL_NEGATIVE_ROW_ENCODING_PENDING`; source format
authority stays `PENDING_SOURCE_CONTRACT`. Header spelling cannot establish
types, nullability, row classes, joins, negatives, population, QC or acceptance.
Every original/sealed/validation-label read and real-caller boundary remains
held until its own exact reviewed integration/activation disposition. The full
review process applies to this boundary code despite generated-only tests.
