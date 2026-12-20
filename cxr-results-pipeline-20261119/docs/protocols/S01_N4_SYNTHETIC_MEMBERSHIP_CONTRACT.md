# S01 N4 generated membership component

This increment imports the reviewed `provenance.membership_witness` codec from
main `6ecd5df9b568fc20b508911c0459d4588e932e69`. It implements no production
capture export, accepted real witness, signature verification or read permission.
L-A (the mask-binding BindingError message) remains a separate later increment.

The single CLI has two explicit N4 modes:

```
python -m cxr_audit.cli S01 --run-id synthetic-n4 --membership-witness synthetic_fixture --witness-case ordered_pair --out /tmp/new-witness.json
python -m cxr_audit.cli S01 --membership-witness production
```

The second command always refuses with
`N4_UPSTREAM_LABEL_FREE_ARTIFACT_PENDING`, before descriptor/path/stat/open or
checkout inspection. The first accepts only `ordered_pair` or `opaque_unicode`,
generates its captures internally, and accepts no caller input file. Cohort,
source, QC and head options cannot be combined with it. The output parent must
already exist. Stdout contains aggregate counts, reason codes and hashes only.
The generated-mode exclusion check derives from registered S01 options: every
other option must be absent or at its default, and unknown options refuse.
Attempt directories are rechecked as real, unlinked directories after creation
and before fixture writes. Each fixture is created exclusively with no-follow
semantics; no existing file or symlink target is truncated.
Shared codec refusals retain the aggregate `N4_WITNESS_CODEC_REFUSED` reason;
raw parser messages and input values are not reported.

The internal descriptor schema is
`cxr_audit.synthetic_membership_capture/1`, with exactly `schema`, `mode`,
`scope`, `split_capture`, `provenance_capture`, `expected`. Each reference is
exactly `path`, `sha256`, `bytes`; the path is the fixed adjacent filename
`split_capture.json` or `provenance_capture.json`. The expected object has
`source_release_identity`, `assignment_identity`, `capture_identity`,
`recipe_config_identities`, `member_identity_domain`, `member_count`. Fixed
expectations established before capture loading also retain the complete ordered
member tuple; changing all candidate hashes cannot replace those expectations.
These are generated consistency controls, never a human trust root.

Split schema `cxr_audit.synthetic_split_capture/1` has exactly `schema`, `mode`,
`scope`, `source_release_identity`, `assignment_identity`,
`member_identity_domain`, `member_count`, `members`. Provenance schema
`cxr_audit.synthetic_source_owner_provenance/1` has exactly `schema`, `mode`,
`scope`, `capture_identity`, `source_release_identity`, `split_capture_sha256`,
`recipe_config_identities`, `attribution`. All scopes are the object
`{"dataset":"padchest_gr","partition":"validation_select","purpose":"membership_only"}`.
The provenance hash binds the exact split bytes without a cycle. Its attribution
is only `synthetic_source_owner_attribution_only`.

W uses exactly the shared ten-field wire. Release identities must agree between
the two captures and the fixed expectations. Its split reference binds the
assignment identity and exact split byte hash/length; recipe identities copy the
four provenance hashes unchanged; the provenance reference binds its capture
identity and exact byte hash/length. Members and count come from the split in
order. Each member contains only ordinal and the exact opaque namespaced source
key, never a canvas/source digest. No member is interpreted as a filesystem path,
normalised, sorted or HMACed here. Future HMAC input remains the same complete
`padchest_gr/` plus unmodified ImageID string.

All numeric bounds come from the shared immutable limits. Descriptor shape,
nested reference bounds and paths are checked before referenced-file access.
Inputs are strict canonical UTF-8/LF JSON, with duplicate keys, floats,
nonfinite numbers, excess depth and unknown fields refused. A separately scoped
metadata guard rejects traversal, network, credential, symlink/reparse and
nonregular/hardlinked file routes. The global training-only firewall is unchanged.
Bounded reads check open-file identity and stable metadata, exact byte hashes and
lengths; rechecks precede publication. These checks cannot exclude a transient
writer between observations and authenticate no original source.

Every attempt retains generated captures and the staged witness in a unique
`.partial` directory under the output's `.execution` sibling. The witness is
fsynced before atomic exclusive hardlink publication; existing output is never
overwritten. Its creation descriptor stays open as an inode identity anchor.
Before publication, the actual staged regular file must have exactly one link,
match that inode and contain the exact canonical encoded bytes. After linking,
both staged and published routes must still name that inode with exactly two
links and matching stable bytes; reported digest/length come from the observed
published file. A mismatch refuses without deleting or repairing either path.
These observations do not exclude every transient writer after a recheck.
The two local names and two-link count are intentional for W. Future local W
consumers must use a W-specific byte/hash and path/inode check allowing that
representation; the capture-input reader's single-link rule is not a W-reader
contract. This does not authorize a real reader or transport raw W. Shared pure
`parse_witness` remains bytes-only and performs no filesystem/link policy.
Refusals retain attempts for inspection. No actual membership is
created, inferred or substituted when real upstream provenance is absent.
Raw W stays local. Real source/QC/whole-head/HMAC/shared acceptance,
F1 authority, HG-7/HG-8/HG-9, tag/OSF/upload, protected/image/lock and paid-run
holds remain unchanged. Generated component success authorizes no read or upload.
