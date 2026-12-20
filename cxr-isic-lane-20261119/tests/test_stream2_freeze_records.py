"""F-1 step 10 (increment 3): the OSF attestation, the HG-9 approval chains and the two endpoints.

Contract: addendum 2 (R-1 to R-6) and the integrator's binding disposition of 23 October 2026. Generated fixtures
only: ephemeral OpenSSL test keys sign every record, the bundle is the chain tests' synthetic world and W is the shared
codec's synthetic fixture. No real OSF record, PI key, source file or network is touched.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import json
import os
import subprocess
import types
from pathlib import Path

import pytest
import yaml
from test_stream2_freeze_chain import put, world
from test_stream2_freeze_evidence import TAGGER, Key, armor, sshsig_blob
from test_stream2_membership_witness import KEYS, _doc

from cxr_audit.provenance import freeze_evidence as fe
from cxr_audit.provenance import membership_witness as mw

LOCK = b'{"synthetic": "S05 recipe lock"}\n'
PDF = b"%PDF-1.4 synthetic rendering placeholder\n"
ARCHIVE = b"synthetic archived OSF registration export\n"
REPORT = b'{"synthetic": "initial-package report"}\n'
R = b'{"synthetic": "R descriptor"}\n'
W = mw.canonical_witness_bytes(_doc())
TAG_SECONDS = 1761177600                                      # TAGGER's time: 2025-10-23T00:00:00Z
SUBMITTED = "2025-10-24T08:00:00Z"
LOCAL_NOW = fe._instant("2025-10-24T11:00:00Z", "now")       # inside the validation_read window
REMOTE_NOW = fe._instant("2025-10-24T13:00:00Z", "now")      # inside the validation_upload window


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canon(doc):
    return (json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def approval(scope, *, manifest, predecessor, issued, until, sequence=1, supersedes=None, count=3, total=None):
    destination, exclusions = fe.HG9_SCOPES[scope]
    return {"schema": fe.HG9_SCHEMA, "scope": scope, "sequence": sequence, "supersedes_sha256": supersedes,
            "manifest_sha256": manifest, "predecessor_sha256": predecessor, "destination": dict(destination),
            "object_count": count, "total_bytes": total, "exclusions": list(exclusions),
            "issued_utc": issued, "valid_until": until}


INITIAL = approval("initial_upload", manifest=sha(REPORT), predecessor=None, total=3000,
                   issued="2025-10-24T09:00:00Z", until="2025-10-25T09:00:00Z")
READ = approval("validation_read", manifest=sha(W), predecessor=sha(REPORT),
                issued="2025-10-24T10:00:00Z", until="2025-10-25T10:00:00Z")
UPLOAD = approval("validation_upload", manifest=sha(R), predecessor=sha(canon(READ)), total=4000,
                  issued="2025-10-24T12:00:00Z", until="2025-10-26T12:00:00Z")
BASE = {"initial": INITIAL, "read": READ, "upload": UPLOAD}
# A7-REC-20261026-M17-HG9-TIMING: the same initial package approved before the tag (2025-10-23T00:00:00Z) and the OSF
# submission; it counts only inside the later verified tag and OSF chain.
PRE_OSF_INITIAL = dict(INITIAL, issued_utc="2025-10-22T09:00:00Z", valid_until="2025-10-23T09:00:00Z")


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    root = tmp_path_factory.mktemp("ephemeral-record-keys")
    return Key(root / "k1"), Key(root / "k2")


@pytest.fixture(scope="module")
def identity():
    return (fe.openssl_identity(),)


def _sentinel(*_args, **_kwargs):
    raise AssertionError("reached a step that must not run")


# ---- the synthetic scene: the chain world, its OSF attestation, the approvals and every referenced file ----

@dataclasses.dataclass
class Scene:
    w: object
    key: object
    osf: dict
    files: dict                                     # every referenced file, by SHA-256

    def docs(self, endpoint):
        return [self.osf, INITIAL, READ] + ([UPLOAD] if endpoint == "remote_upload" else [])


def scene(tmp_path, key, *, pinned=None):
    w = world(tmp_path, key, pinned_key=pinned, edit=lambda files: files.update({fe.S05_LOCK_PATH: LOCK}))
    store, tree = fe._Store(w.bundle.objects), fe.parse_commit(w.bundle.objects[w.tagged]).tree
    manifest = fe._blob_at(store, tree, fe.TAG_MANIFEST_PATH, fe.LIMITS.record_bytes)
    spec = fe._blob_at(store, tree, fe.SPECIFICATION_PATH, fe.LIMITS.record_bytes)
    tag_record = (f"tag {fe.TAG_NAME}\ncommit {w.tagged}\ntag_object {w.bundle.tag_object_id}\n"
                  f"tag_manifest_sha256 {sha(manifest)}\n").encode("ascii")
    named = {"S05_RECIPE_LOCK.json": LOCK, "SPECIFICATION.md": spec, "SPECIFICATION_v4.0.0.pdf": PDF,
             "tag_manifest_v4.0.0.sha256": manifest, "tag_record.txt": tag_record}
    osf = {"schema": fe.OSF_SCHEMA, "registration_id": "ab3d9", "project_id": "x7k2q", "doi": "10.17605/OSF.IO/AB3D9",
           "state": "embargoed", "submitted_utc": SUBMITTED, "embargo_end": "2026-10-24",
           "tag_object_id": w.bundle.tag_object_id, "tag_manifest_sha256": sha(manifest),
           "files": [{"name": name, "sha256": sha(data)} for name, data in sorted(named.items())],
           "archived_evidence": sha(ARCHIVE), "authority": fe.OSF_AUTHORITY}
    files = {sha(data): data for data in (*named.values(), ARCHIVE, REPORT, R)}
    return Scene(w, key, osf, files)


def sign(key, namespace, raw):
    return armor(sshsig_blob(key.public, namespace.encode("ascii"), key.sign(fe.sshsig_signed_data(namespace, raw))))


def signed(key, doc, namespace=None):
    raw = doc if type(doc) is bytes else canon(doc)
    if namespace is None:
        namespace = fe.RECORD_NAMESPACES[json.loads(raw)["schema"]]
    return raw, sign(key, namespace, raw)


def records(s, endpoint, *, docs=None, pairs=None, evidence=None):
    if pairs is None:
        pairs = [signed(s.key, doc) for doc in (s.docs(endpoint) if docs is None else docs)]
    if evidence is None:
        evidence = {k: v for k, v in s.files.items() if endpoint == "remote_upload" or v != R}
    return fe.RecordSet(records=tuple(pairs), evidence=evidence)


def local(s, identity, record_set=None, *, witness=W, now=LOCAL_NOW, bundle=None):
    return fe._verify_local_read(bundle or s.w.bundle, record_set or records(s, "local_read"), witness, s.w.signer,
                                 now=now, package_dir=s.w.package_dir, modules=s.w.modules,
                                 openssl_identities=identity)


def remote(s, identity, record_set=None, *, now=REMOTE_NOW, bundle=None):
    return fe._verify_remote_upload(bundle or s.w.bundle, record_set or records(s, "remote_upload"), s.w.signer,
                                    now=now, package_dir=s.w.package_dir, modules=s.w.modules,
                                    openssl_identities=identity)


# ---- the interface literals ----

def test_the_step10_literals_are_the_reviewed_values():
    assert fe.OSF_FILES == tuple(sorted(fe.OSF_FILES)) and len(fe.OSF_FILES) == 5
    assert fe.RECORD_NAMESPACES == {fe.OSF_SCHEMA: "cxr-audit-osf", fe.HG9_SCHEMA: "cxr-audit-hg9"}
    assert set(fe.RECORD_NAMESPACES.values()) < fe.NAMESPACES
    assert {scope: exclusions for scope, (_, exclusions) in fe.HG9_SCOPES.items()} == {
        "initial_upload": ["validation_select_labels", "validation_select_pixels"],
        "validation_read": ["labels", "transfer"], "validation_upload": ["labels"]}
    assert fe.PRE_OSF_SCOPES == frozenset({"initial_upload"})
    assert (fe.LIMITS.record_bytes, fe.LIMITS.record_depth, fe.LIMITS.record_string_bytes) == (2**20, 16, 4096)
    assert (fe.LIMITS.record_window_s, fe.LIMITS.bundle_bytes, fe.LIMITS.chain_objects) == (72 * 3600, 64 * 2**20,
                                                                                           10_000)
    assert list(inspect.signature(fe.verify_local_read).parameters) == ["bundle", "records", "witness_raw"]
    assert list(inspect.signature(fe.verify_remote_upload).parameters) == ["bundle", "records"]
    assert "witness_raw" not in inspect.signature(fe._verify_remote_upload).parameters


def test_the_destination_constants_equal_the_reviewed_cloud_config():
    cloud = yaml.safe_load((Path(fe.__file__).parents[3] / "configs/v4/cloud.yaml").read_text(encoding="utf-8"))
    modal = cloud["modal"]
    assert fe.MODAL_CANVASES == {"kind": "modal_volume", "workspace": modal["workspace"],
                                 "environment": modal["environment"], "volume": modal["volumes"]["canvases"]}
    assert fe.WORKSTATION_CANVASES == {"kind": "workstation_local", "path_class": "run_root_canvases"}


# ---- R-1: the strict canonical record parser ----

def _nested(levels):
    """A record whose deepest value sits at ``levels``, counted as the shared W codec counts nesting."""
    value = 0
    for _ in range(levels - 2):
        value = [value]
    return canon({"a": value})


def test_canonical_records_parse_with_their_bounds_inclusive():
    for doc in ({"a": 1, "b": [None, True, "x"]}, {"a": "é"}, {"a": 2**53 - 1}, {"a": "x" * 4096}):
        assert fe.parse_record(canon(doc)) == doc
    assert fe.parse_record(_nested(16))


RAW_FAULTS = {
    "duplicate_key": b'{"a":1,"a":1}\n', "float": b'{"a":1.5}\n', "exponent": b'{"a":1e3}\n',
    "nan": b'{"a":NaN}\n', "infinity": b'{"a":Infinity}\n', "negative": b'{"a":-1}\n',
    "past_2_53": canon({"a": 2**53}), "long_string": canon({"a": "x" * 4097}),
    "long_key": canon({"k" * 4097: 1}), "too_deep": _nested(17), "not_utf8": b'{"a":"\xff"}\n',
    "lone_surrogate": b'{"a":"\\ud800"}\n', "escaped_non_ascii": b'{"a":"\\u00e9"}\n', "array": b"[1]\n",
    "whitespace": b'{"a": 1}\n', "unsorted": b'{"b":1,"a":1}\n', "no_final_lf": b'{"a":1}',
    "crlf": b'{"a":1}\r\n', "two_lf": b'{"a":1}\n\n', "empty": b"", "text": '{"a":1}\n',
}


@pytest.mark.parametrize("name", sorted(RAW_FAULTS))
def test_every_non_strict_or_non_canonical_record_refuses(name):
    with pytest.raises(fe.FreezeEvidenceError):
        fe.parse_record(RAW_FAULTS[name])


def test_an_integer_past_the_decoder_digit_limit_is_a_typed_refusal():
    with pytest.raises(fe.FreezeEvidenceError, match="cannot convert"):
        fe.parse_record(b'{"a":' + b"1" * 5000 + b"}\n")


def test_the_record_byte_bound_refuses_before_decoding(monkeypatch):
    monkeypatch.setattr(fe, "LIMITS", dataclasses.replace(fe.LIMITS, record_bytes=8))
    monkeypatch.setattr(fe, "json", types.SimpleNamespace(loads=_sentinel, dumps=_sentinel,
                                                          JSONDecodeError=json.JSONDecodeError))
    with pytest.raises(fe.FreezeEvidenceError, match="not bounded bytes"):
        fe.parse_record(b'{"a":123}\n')


# ---- R-3: the shape of every HG-9 record ----

def test_every_approval_shape_verifies_including_an_exact_72_hour_window():
    for doc in BASE.values():
        assert fe._check_approval("0" * 64, doc).doc is doc
    widest = fe._check_approval("0" * 64, dict(INITIAL, valid_until="2025-10-27T09:00:00Z"))
    assert widest.until - widest.issued == 72 * 3600


SHAPE_FAULTS = [
    ("initial", {"scope": "validation"}, "scope must be"), ("initial", {"scope": None}, "scope must be"),
    ("initial", {"schema": fe.OSF_SCHEMA}, "schema"),
    ("initial", {"sequence": 0}, "sequence"), ("initial", {"sequence": True}, "sequence"),
    ("initial", {"sequence": "1"}, "sequence"), ("initial", {"supersedes_sha256": "A" * 64}, "supersedes"),
    ("initial", {"supersedes_sha256": ""}, "supersedes"), ("initial", {"manifest_sha256": "abc"}, "manifest"),
    ("initial", {"predecessor_sha256": "0" * 64}, "no predecessor"),
    ("read", {"predecessor_sha256": None}, "predecessor"), ("upload", {"predecessor_sha256": "0" * 63}, "predecessor"),
    ("initial", {"destination": dict(fe.WORKSTATION_CANVASES)}, "destination"),
    ("read", {"destination": dict(fe.MODAL_CANVASES)}, "destination"),
    ("upload", {"destination": dict(fe.MODAL_CANVASES, volume="cxr-runs")}, "destination"),
    ("upload", {"destination": dict(fe.MODAL_CANVASES, workspace="other")}, "destination"),
    ("upload", {"destination": dict(fe.MODAL_CANVASES, extra="x")}, "destination"),
    ("upload", {"destination": [dict(fe.MODAL_CANVASES)]}, "destination"),
    ("initial", {"exclusions": ["validation_select_labels"]}, "exclusions"),
    ("initial", {"exclusions": ["validation_select_pixels", "validation_select_labels"]}, "exclusions"),
    ("read", {"exclusions": ["labels"]}, "exclusions"),
    ("read", {"exclusions": ["labels", "transfer", "x"]}, "exclusions"),
    ("upload", {"exclusions": []}, "exclusions"), ("upload", {"exclusions": "labels"}, "exclusions"),
    ("initial", {"object_count": 0}, "object_count"), ("initial", {"object_count": True}, "object_count"),
    ("read", {"object_count": None}, "object_count"),
    ("read", {"total_bytes": 10}, "must be null"), ("read", {"total_bytes": 0}, "must be null"),
    ("upload", {"total_bytes": None}, "total_bytes"), ("initial", {"total_bytes": False}, "total_bytes"),
    ("initial", {"issued_utc": "2025-10-24T09:00:00"}, "issued_utc"),
    ("initial", {"issued_utc": "2025-10-24T09:00:00.000Z"}, "issued_utc"),
    ("initial", {"issued_utc": "2025-10-24T09:00:00+00:00"}, "issued_utc"),
    ("initial", {"issued_utc": "2025-10-24 09:00:00Z"}, "issued_utc"),
    ("initial", {"issued_utc": "2025-1O-24T09:00:00Z"}, "issued_utc"),
    ("initial", {"issued_utc": 1761296400}, "issued_utc"),
    ("initial", {"issued_utc": "2025-02-29T09:00:00Z"}, "calendar"),
    ("initial", {"issued_utc": "2025-10-24T24:00:00Z"}, "calendar"),
    ("initial", {"valid_until": "2025-10-24T09:00:00Z"}, "window"),
    ("initial", {"valid_until": "2025-10-24T08:59:59Z"}, "window"),
    ("initial", {"valid_until": "2025-10-27T09:00:01Z"}, "window"),
]


@pytest.mark.parametrize("base, change, message", SHAPE_FAULTS)
def test_every_approval_shape_violation_refuses(base, change, message):
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        fe._check_approval("0" * 64, dict(BASE[base], **change))


@pytest.mark.parametrize("change", ["extra", "missing"])
def test_an_approval_with_an_unknown_or_missing_key_refuses(change):
    doc = dict(READ, note="x") if change == "extra" else {k: v for k, v in READ.items() if k != "exclusions"}
    with pytest.raises(fe.FreezeEvidenceError, match="exactly the keys"):
        fe._check_approval("0" * 64, doc)


# ---- Q3 and Q7: the chains, the in-force records and the cross-scope links and order ----

def _force(docs, endpoint="local_read", submitted=SUBMITTED):
    approvals = [fe._check_approval(sha(canon(doc)), doc) for doc in docs]
    return fe._in_force(approvals, endpoint, fe._instant(submitted, "submitted"))


def test_the_in_force_records_are_the_heads_of_their_chains():
    assert set(_force([INITIAL, READ])) == {"initial_upload", "validation_read"}
    force = _force([UPLOAD, READ, INITIAL], "remote_upload")
    assert {scope: a.doc for scope, a in force.items()} == {"initial_upload": INITIAL, "validation_read": READ,
                                                          "validation_upload": UPLOAD}
    newer = dict(INITIAL, sequence=2, supersedes_sha256=sha(canon(INITIAL)), issued_utc="2025-10-24T09:30:00Z")
    assert _force([newer, INITIAL, READ])["initial_upload"].doc is newer
    same_time = dict(INITIAL, sequence=2, supersedes_sha256=sha(canon(INITIAL)))
    assert _force([INITIAL, same_time, READ])["initial_upload"].doc is same_time


def test_only_the_initial_upload_chain_may_precede_the_osf_submission():
    """A7-REC-20261026-M17-HG9-TIMING: the initial_upload records may predate the submission; the validation records
    may not, so a validation_read issued exactly at the submission is the earliest one accepted."""
    assert _force([PRE_OSF_INITIAL, READ])["initial_upload"].doc is PRE_OSF_INITIAL
    assert _force([UPLOAD, READ, PRE_OSF_INITIAL], "remote_upload")["initial_upload"].doc is PRE_OSF_INITIAL
    just_before = dict(INITIAL, issued_utc="2025-10-24T07:59:59Z")
    assert _force([just_before, READ])["initial_upload"].doc is just_before
    newer = dict(INITIAL, sequence=2, supersedes_sha256=sha(canon(PRE_OSF_INITIAL)))
    assert _force([PRE_OSF_INITIAL, newer, READ])["initial_upload"].doc is newer
    at_submission = dict(READ, issued_utc=SUBMITTED)
    assert _force([PRE_OSF_INITIAL, at_submission])["validation_read"].doc is at_submission
    same_instant = dict(INITIAL, issued_utc=READ["issued_utc"], valid_until="2025-10-25T10:00:00Z")
    assert _force([same_instant, READ])["initial_upload"].doc is same_instant


def _chain_faults():
    second = dict(READ, sequence=2, supersedes_sha256=sha(canon(READ)), issued_utc="2025-10-24T10:30:00Z")
    early_read = dict(READ, issued_utc="2025-10-24T07:59:59Z")                  # one second before the submission
    early_upload = dict(UPLOAD, issued_utc="2025-10-24T07:59:59Z")
    return {
        "gap": ([INITIAL, dict(READ, sequence=2, supersedes_sha256=sha(canon(READ)))], "local_read", "gapless"),
        "fork": ([INITIAL, READ, dict(READ, issued_utc="2025-10-24T10:05:00Z")], "local_read", "gapless"),
        "duplicate_sequence": ([INITIAL, READ, dict(READ, issued_utc="2025-10-24T10:05:00Z"), second],
                               "local_read", "gapless"),
        "first_supersedes": ([INITIAL, dict(READ, supersedes_sha256="0" * 64)], "local_read", "supersede exactly"),
        "wrong_supersedes": ([INITIAL, READ, dict(second, supersedes_sha256="0" * 64)], "local_read",
                             "supersede exactly"),
        "cross_scope_supersedes": ([INITIAL, READ, dict(second, supersedes_sha256=sha(canon(INITIAL)))],
                                   "local_read", "supersede exactly"),
        "reversed_supersession_time": ([INITIAL, READ, dict(second, issued_utc="2025-10-24T09:59:59Z")],
                                       "local_read", "issued before the record it supersedes"),
        "read_names_the_initial_record": ([INITIAL, dict(READ, predecessor_sha256=sha(canon(INITIAL)))],
                                          "local_read", "initial-package report"),
        "upload_names_the_report": ([INITIAL, READ, dict(UPLOAD, predecessor_sha256=sha(REPORT))], "remote_upload",
                                    "in-force validation_read record"),
        "upload_names_a_superseded_read": ([INITIAL, READ, second, UPLOAD], "remote_upload",
                                           "in-force validation_read record"),
        "read_before_osf": ([PRE_OSF_INITIAL, dict(READ, issued_utc="2025-10-24T07:59:59Z")], "local_read",
                            "validation_read and validation_upload approval must be issued at or after the OSF"),
        "superseded_read_before_osf": ([PRE_OSF_INITIAL, early_read, dict(READ, sequence=2,
                                        supersedes_sha256=sha(canon(early_read)))], "local_read",
                                       "at or after the OSF submission"),
        "upload_before_osf": ([PRE_OSF_INITIAL, early_read, dict(UPLOAD, predecessor_sha256=sha(canon(early_read)),
                               issued_utc="2025-10-24T07:59:59Z")], "remote_upload", "at or after the OSF submission"),
        "superseded_upload_before_osf": ([INITIAL, READ, early_upload, dict(UPLOAD, sequence=2,
                                          supersedes_sha256=sha(canon(early_upload)))], "remote_upload",
                                         "at or after the OSF submission"),
        "pre_osf_initial_fork": ([PRE_OSF_INITIAL, INITIAL, READ], "local_read", "gapless"),
        "pre_osf_initial_gap": ([dict(PRE_OSF_INITIAL, sequence=2, supersedes_sha256=sha(canon(INITIAL))), READ],
                                "local_read", "gapless"),
        "pre_osf_initial_first_supersedes": ([dict(PRE_OSF_INITIAL, supersedes_sha256="0" * 64), READ], "local_read",
                                             "supersede exactly"),
        "pre_osf_initial_superseded_by_an_earlier_record": (
            [INITIAL, dict(PRE_OSF_INITIAL, sequence=2, supersedes_sha256=sha(canon(INITIAL))), READ], "local_read",
            "issued before the record it supersedes"),
        "read_names_another_report_than_the_pre_osf_initial": (
            [dict(PRE_OSF_INITIAL, manifest_sha256="1" * 64), READ], "local_read", "initial-package report"),
        "pre_osf_initial_alone_local": ([PRE_OSF_INITIAL], "local_read", "consults exactly"),
        "pre_osf_initial_alone_remote": ([PRE_OSF_INITIAL], "remote_upload", "consults exactly"),
        "pre_osf_initial_and_upload_without_read": ([PRE_OSF_INITIAL, UPLOAD], "remote_upload", "consults exactly"),
        "initial_after_read": ([dict(INITIAL, issued_utc="2025-10-24T10:30:00Z"), READ], "local_read", "out of order"),
        "upload_before_read": ([INITIAL, READ, dict(UPLOAD, issued_utc="2025-10-24T09:59:59Z")], "remote_upload",
                               "precedes the validation_read"),
        "local_without_read": ([INITIAL], "local_read", "consults exactly"),
        "local_without_initial": ([READ], "local_read", "consults exactly"),
        "local_with_upload": ([INITIAL, READ, UPLOAD], "local_read", "consults exactly"),
        "remote_without_upload": ([INITIAL, READ], "remote_upload", "consults exactly"),
        "none": ([], "local_read", "consults exactly"),
    }


@pytest.mark.parametrize("name", sorted(_chain_faults()))
def test_every_chain_link_or_order_violation_refuses(name):
    docs, endpoint, message = _chain_faults()[name]
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        _force(docs, endpoint)


# ---- R-2: the OSF attestation ----

def _check_osf(s, doc, evidence=None, now=LOCAL_NOW):
    store, tree = fe._Store(s.w.bundle.objects), fe.parse_commit(s.w.bundle.objects[s.w.tagged]).tree
    chain = {"tag_object_id": s.w.bundle.tag_object_id, "tag_commit": s.w.tagged, "tagger": TAGGER.decode("ascii"),
             "tag_manifest_sha256": s.osf["tag_manifest_sha256"]}
    return fe._check_osf(doc, chain, store, tree, s.files if evidence is None else evidence, TAG_SECONDS, now)


@pytest.mark.parametrize("change", [{}, {"doi": None}, {"state": "pending_approval"}, {"state": "public"}])
def test_the_osf_attestation_verifies_in_every_state(tmp_path, keys, change):
    s = scene(tmp_path, keys[0])
    submitted, referenced = _check_osf(s, dict(s.osf, **change))
    assert submitted == fe._instant(SUBMITTED, "submitted")
    assert referenced == {item["sha256"] for item in s.osf["files"]} | {sha(ARCHIVE)}


def _file(doc, name):
    return next(item for item in doc["files"] if item["name"] == name)


def _retag(transform):
    def change(doc, evidence, s):
        item = _file(doc, "tag_record.txt")
        bad = transform(evidence.pop(item["sha256"]), s)
        evidence[sha(bad)] = bad
        item["sha256"] = sha(bad)
    return change


OSF_FAULTS = {
    "registration_upper": ({"registration_id": "AB3D9"}, "GUID"), "registration_short": ({"registration_id": "ab3d"},
                                                                                       "GUID"),
    "registration_long": ({"registration_id": "ab3d9x"}, "GUID"), "registration_int": ({"registration_id": 12345},
                                                                                     "GUID"),
    "project_symbol": ({"project_id": "x7k2!"}, "GUID"), "same_ids": ({"project_id": "ab3d9"}, "GUID"),
    "doi_lower": ({"doi": "10.17605/OSF.IO/ab3d9"}, "DOI"), "doi_other_registration": ({"doi": "10.17605/OSF.IO/X7K2Q"},
                                                                                       "DOI"),
    "doi_prefix": ({"doi": "10.1234/OSF.IO/AB3D9"}, "DOI"), "doi_empty": ({"doi": ""}, "DOI"),
    "doi_int": ({"doi": 5}, "DOI"), "state_draft": ({"state": "draft"}, "state"),
    "state_case": ({"state": "Public"}, "state"), "state_list": ({"state": ["public"]}, "state"),
    "submitted_no_z": ({"submitted_utc": "2025-10-24T08:00:00"}, "submitted_utc"),
    "submitted_fraction": ({"submitted_utc": "2025-10-24T08:00:00.5Z"}, "submitted_utc"),
    "submitted_offset": ({"submitted_utc": "2025-10-24T08:00:00+00:00"}, "submitted_utc"),
    "submitted_unreal": ({"submitted_utc": "2025-10-32T08:00:00Z"}, "calendar"),
    "submitted_before_tag": ({"submitted_utc": "2025-10-22T23:59:59Z"}, "follow the tag"),
    "embargo_null": ({"embargo_end": None}, "embargo_end"),
    "embargo_same_day": ({"embargo_end": "2025-10-24"}, "later than the submission"),
    "embargo_earlier": ({"embargo_end": "2025-10-23"}, "later than the submission"),
    "embargo_unreal": ({"embargo_end": "2026-02-29"}, "calendar"),
    "embargo_instant": ({"embargo_end": "2026-10-24T00:00:00Z"}, "embargo_end"),
    "authority": ({"authority": "pi_attested"}, "authority"),
    "tag_object": ({"tag_object_id": "0" * 40}, "another tag object"),
    "tag_manifest": ({"tag_manifest_sha256": "0" * 64}, "another tag manifest"),
    "archived_upper": ({"archived_evidence": "A" * 64}, "archived_evidence"),
    "archived_null": ({"archived_evidence": None}, "archived_evidence"),
    "schema": ({"schema": fe.HG9_SCHEMA}, "schema"),
}


@pytest.mark.parametrize("name", sorted(OSF_FAULTS))
def test_every_osf_value_violation_refuses(tmp_path, keys, name):
    s = scene(tmp_path, keys[0])
    change, message = OSF_FAULTS[name]
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        _check_osf(s, dict(s.osf, **change))


FILE_FAULTS = {
    "missing_file": (lambda doc, ev, s: doc["files"].pop(2), "OSF files must be exactly"),
    "extra_file": (lambda doc, ev, s: doc["files"].append({"name": "z.txt", "sha256": "0" * 64}),
                   "OSF files must be exactly"),
    "reordered": (lambda doc, ev, s: doc["files"].reverse(), "OSF files must be exactly"),
    "duplicate_name": (lambda doc, ev, s: doc["files"].__setitem__(1, dict(doc["files"][0])),
                       "OSF files must be exactly"),
    "extra_field": (lambda doc, ev, s: doc["files"][0].update(bytes=1), "OSF files must be exactly"),
    "upper_hex": (lambda doc, ev, s: _file(doc, "SPECIFICATION_v4.0.0.pdf").update(sha256="A" * 64),
                  "OSF files must be exactly"),
    "wrong_specification": (lambda doc, ev, s: _file(doc, "SPECIFICATION.md").update(sha256=sha(b"x")),
                            "SPECIFICATION.md is not the tagged one"),
    "wrong_manifest": (lambda doc, ev, s: _file(doc, "tag_manifest_v4.0.0.sha256").update(sha256=sha(b"x")),
                       "tag manifest is not the tagged one"),
    "wrong_lock": (lambda doc, ev, s: _file(doc, "S05_RECIPE_LOCK.json").update(sha256=sha(b"x")),
                   "not the tagged lock"),
    "tag_record_absent": (lambda doc, ev, s: ev.pop(_file(doc, "tag_record.txt")["sha256"]), "four-line record"),
    "tag_record_other_commit": (_retag(lambda b, s: b.replace(s.w.tagged.encode(), s.w.middle.encode())),
                                "four-line record"),
    "tag_record_other_tag_name": (_retag(lambda b, s: b.replace(b"protocol-v4.0.0", b"protocol-v4.0.1")),
                                  "four-line record"),
    "tag_record_no_final_lf": (_retag(lambda b, s: b[:-1]), "four-line record"),
    "tag_record_crlf": (_retag(lambda b, s: b.replace(b"\n", b"\r\n")), "four-line record"),
    "tag_record_fifth_line": (_retag(lambda b, s: b + b"extra line\n"), "four-line record"),
}


@pytest.mark.parametrize("name", sorted(FILE_FAULTS))
def test_every_osf_file_mismatch_refuses(tmp_path, keys, name):
    s = scene(tmp_path, keys[0])
    doc, evidence = copy.deepcopy(s.osf), dict(s.files)
    change, message = FILE_FAULTS[name]
    change(doc, evidence, s)
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        _check_osf(s, doc, evidence)


def test_an_osf_submission_after_the_decision_clock_refuses(tmp_path, keys):
    s = scene(tmp_path, keys[0])
    with pytest.raises(fe.FreezeEvidenceError, match="precede the decision clock"):
        _check_osf(s, s.osf, now=fe._instant(SUBMITTED, "submitted") - 1)


@pytest.mark.parametrize("change", ["extra", "missing"])
def test_an_osf_attestation_with_an_unknown_or_missing_key_refuses(tmp_path, keys, change):
    s = scene(tmp_path, keys[0])
    doc = dict(s.osf, note="x") if change == "extra" else {k: v for k, v in s.osf.items() if k != "doi"}
    with pytest.raises(fe.FreezeEvidenceError, match="exactly the keys"):
        _check_osf(s, doc)


# ---- the verified tag's time ----

def test_the_tagger_time_is_the_terminal_utc_seconds():
    assert fe._tagger_instant(TAGGER.decode("ascii")) == TAG_SECONDS
    assert fe._tagger_instant("Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> 0 -0530") == 0


@pytest.mark.parametrize("tagger", [
    "Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__>", "Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> 1761177600",
    "Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> 01761177600 +0000",
    "Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> 1761177600 +0000 extra",
    "Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> 1761177600 0000",
    "Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> 1761177600 +1500",
    "Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> 1761177600 +0060",
    "Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> -1 +0000",
    "Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__> 12345678901234567 +0000",
    "Synthetic Tester __PIXTRA_CONTACT_FAA296D58B7D__ 1761177600 +0000", "x" * 2000 + " <a@b> 1 +0000", None,
])
def test_a_tagger_line_without_a_strict_time_refuses(tagger):
    with pytest.raises(fe.FreezeEvidenceError, match="no strict terminal timestamp"):
        fe._tagger_instant(tagger)


def test_a_tag_without_a_strict_tagger_time_refuses_before_any_record(tmp_path, keys, identity, monkeypatch):
    s = scene(tmp_path, keys[0])
    payload = (b"object " + s.w.tagged.encode("ascii") + b"\ntype commit\ntag " + fe.TAG_NAME.encode("ascii")
               + b"\ntagger Synthetic Tester <__PIXTRA_CONTACT_FAA296D58B7D__>\n\nSynthetic protocol tag fixture\n")
    raw = payload + armor(sshsig_blob(s.key.public, b"git", s.key.sign(fe.sshsig_signed_data("git", payload))))
    bundle = dataclasses.replace(s.w.bundle, tag_raw=raw, tag_object_id=fe.git_object_id("tag", raw))
    record_set = records(s, "local_read")
    monkeypatch.setattr(fe, "parse_record", _sentinel)
    with pytest.raises(fe.FreezeEvidenceError, match="no strict terminal timestamp"):
        local(s, identity, record_set, bundle=bundle)


# ---- the two endpoints: positives ----

def test_the_local_read_endpoint_verifies_and_records_the_decision(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    receipt = local(s, identity)
    assert receipt["endpoint"] == "local_read" and receipt["decision_clock"] == LOCAL_NOW
    assert receipt["witness"] == {"sha256": sha(W), "status": "verified_local"}
    assert receipt["hg9"] == {"initial_upload": {"in_force_sha256": sha(canon(INITIAL)), "sequence": 1},
                              "validation_read": {"in_force_sha256": sha(canon(READ)), "sequence": 1}}
    assert receipt["osf"]["record_sha256"] == sha(canon(s.osf)) and receipt["osf"]["authority"] == fe.OSF_AUTHORITY
    assert receipt["authorizing"]["scope"] == "validation_read" and receipt["authorizing"]["total_bytes"] is None
    assert receipt["tag_utc_seconds"] == TAG_SECONDS and receipt["evidence_files"] == 7
    assert receipt["ancestry_path"] == [s.w.executing, s.w.middle, s.w.tagged] and "r_sha256" not in receipt
    assert receipt["stated_limits"] == list(fe.STATED_LIMITS)


def test_the_remote_upload_endpoint_verifies_without_w(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    receipt = remote(s, identity)
    assert receipt["witness"] == {"sha256": sha(W), "status": "restricted_predecessor_unavailable"}
    assert receipt["r_sha256"] == sha(R) and receipt["evidence_files"] == 8
    assert receipt["authorizing"] == {key: UPLOAD[key] for key in receipt["authorizing"]}
    assert set(receipt["hg9"]) == set(fe.ENDPOINT_SCOPES["remote_upload"])


def test_a_superseded_chain_of_length_two_needs_no_old_w_preimage(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    old = dict(READ, manifest_sha256=sha(b"a superseded W that is never supplied\n"),
               issued_utc="2025-10-24T09:30:00Z", valid_until="2025-10-25T09:30:00Z")
    new = dict(READ, sequence=2, supersedes_sha256=sha(canon(old)))
    receipt = local(s, identity, records(s, "local_read", docs=[s.osf, INITIAL, old, new]))
    assert receipt["hg9"]["validation_read"] == {"in_force_sha256": sha(canon(new)), "sequence": 2}


def test_a_valid_past_but_expired_predecessor_still_supports_the_upload(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    later = fe._instant("2025-10-25T11:00:00Z", "now")       # validation_read expired at 10:00 that day
    assert remote(s, identity, now=later)["authorizing"]["valid_until"] == "2025-10-26T12:00:00Z"


# ---- A7-REC-20261026-M17-HG9-TIMING: a pre-tag, pre-OSF initial_upload inside the later verified chain ----

def test_a_pre_osf_initial_upload_supports_both_endpoints_in_the_verified_chain(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    assert fe._instant(PRE_OSF_INITIAL["issued_utc"], "issued") < TAG_SECONDS < fe._instant(SUBMITTED, "submitted")
    receipt = local(s, identity, records(s, "local_read", docs=[s.osf, PRE_OSF_INITIAL, READ]))
    assert receipt["hg9"]["initial_upload"] == {"in_force_sha256": sha(canon(PRE_OSF_INITIAL)), "sequence": 1}
    assert receipt["authorizing"]["scope"] == "validation_read" and receipt["witness"]["status"] == "verified_local"
    receipt = remote(s, identity, records(s, "remote_upload", docs=[s.osf, PRE_OSF_INITIAL, READ, UPLOAD]))
    assert receipt["hg9"]["initial_upload"]["in_force_sha256"] == sha(canon(PRE_OSF_INITIAL))
    assert receipt["authorizing"]["scope"] == "validation_upload" and receipt["r_sha256"] == sha(R)


def _pre_osf_pairs(s, initial_pair):
    return records(s, "local_read", pairs=[signed(s.key, s.osf), initial_pair, signed(s.key, READ)])


def _pre_osf_tampered(s):
    raw, signature = signed(s.key, PRE_OSF_INITIAL)
    assert raw.count(b"2025-10-22T09:00:00Z") == 1
    return _pre_osf_pairs(s, (raw.replace(b"2025-10-22T09:00:00Z", b"2025-10-24T09:00:00Z"), signature))


PRE_OSF_FAULTS = {
    "another_signer": lambda s, keys: ("local_read", _pre_osf_pairs(s, signed(keys[1], PRE_OSF_INITIAL)),
                                       LOCAL_NOW, "key other than the independently pinned signer"),
    "another_namespace": lambda s, keys: ("local_read", _pre_osf_pairs(s, signed(s.key, PRE_OSF_INITIAL,
                                                                                  "cxr-audit-osf")),
                                          LOCAL_NOW, "must be signed in the cxr-audit-hg9 namespace"),
    "tampered_issue_time": lambda s, keys: ("local_read", _pre_osf_tampered(s), LOCAL_NOW,
                                            "record signature does not verify"),
    "with_a_predecessor": lambda s, keys: ("local_read", records(s, "local_read", docs=[
        s.osf, dict(PRE_OSF_INITIAL, predecessor_sha256=sha(W)), READ]), LOCAL_NOW, "has no predecessor"),
    "another_destination": lambda s, keys: ("local_read", records(s, "local_read", docs=[
        s.osf, dict(PRE_OSF_INITIAL, destination=dict(fe.WORKSTATION_CANVASES)), READ]), LOCAL_NOW,
        "must name exactly the destination"),
    "missing_osf": lambda s, keys: ("local_read", records(s, "local_read", docs=[PRE_OSF_INITIAL, READ]), LOCAL_NOW,
                                    "exactly one OSF attestation"),
    "osf_names_another_tag": lambda s, keys: ("local_read", records(s, "local_read", docs=[
        dict(s.osf, tag_object_id="0" * 40), PRE_OSF_INITIAL, READ]), LOCAL_NOW, "names another tag object"),
    "missing_report": lambda s, keys: ("local_read", records(s, "local_read", docs=[s.osf, PRE_OSF_INITIAL, READ],
                                                             evidence={k: v for k, v in s.files.items()
                                                                       if v not in (REPORT, R)}),
                                       LOCAL_NOW, "missing from the evidence"),
    "alone_local": lambda s, keys: ("local_read", records(s, "local_read", docs=[s.osf, PRE_OSF_INITIAL]),
                                    LOCAL_NOW, "consults exactly"),
    "alone_remote": lambda s, keys: ("remote_upload", records(s, "remote_upload", docs=[s.osf, PRE_OSF_INITIAL]),
                                     REMOTE_NOW, "consults exactly"),
    "read_expired": lambda s, keys: ("local_read", records(s, "local_read", docs=[s.osf, PRE_OSF_INITIAL, READ]),
                                     fe._instant("2025-10-25T10:00:00Z", "now"), "not valid at the decision clock"),
    "read_before_osf": lambda s, keys: ("local_read", records(s, "local_read", docs=[
        s.osf, PRE_OSF_INITIAL, dict(READ, issued_utc="2025-10-24T07:59:59Z")]), LOCAL_NOW,
        "at or after the OSF submission"),
}


@pytest.mark.parametrize("name", sorted(PRE_OSF_FAULTS))
def test_a_pre_osf_initial_upload_outside_the_genuine_chain_refuses(tmp_path, keys, identity, name):
    s = scene(tmp_path, keys[0])
    endpoint, record_set, now, message = PRE_OSF_FAULTS[name](s, keys)
    run = local if endpoint == "local_read" else remote
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        run(s, identity, record_set, now=now)


def test_a_pre_osf_initial_upload_with_a_forged_tag_refuses_before_any_record(tmp_path, keys, identity, monkeypatch):
    s = scene(tmp_path, keys[1], pinned=keys[0])
    record_set = records(s, "local_read", docs=[s.osf, PRE_OSF_INITIAL, READ])
    monkeypatch.setattr(fe, "parse_record", _sentinel)
    with pytest.raises(fe.FreezeEvidenceError, match="tag is signed by a key other than"):
        local(s, identity, record_set)


@pytest.mark.parametrize("endpoint, now, ok", [
    ("local_read", "2025-10-24T10:00:00Z", True), ("local_read", "2025-10-24T09:59:59Z", False),
    ("local_read", "2025-10-25T09:59:59Z", True), ("local_read", "2025-10-25T10:00:00Z", False),
    ("remote_upload", "2025-10-24T11:59:59Z", False), ("remote_upload", "2025-10-26T12:00:00Z", False),
])
def test_only_the_authorizing_record_is_checked_against_the_clock(tmp_path, keys, identity, endpoint, now, ok):
    s = scene(tmp_path, keys[0])
    run = local if endpoint == "local_read" else remote
    if ok:
        assert run(s, identity, now=fe._instant(now, "now"))["endpoint"] == endpoint
    else:
        with pytest.raises(fe.FreezeEvidenceError, match="not valid at the decision clock"):
            run(s, identity, now=fe._instant(now, "now"))


@pytest.mark.parametrize("now", [0, -1, float("nan"), float("inf"), True, "2025-10-24T11:00:00Z", None])
def test_the_decision_clock_must_be_a_finite_positive_time(tmp_path, keys, identity, now):
    s = scene(tmp_path, keys[0])
    with pytest.raises(fe.FreezeEvidenceError, match="decision clock must be"):
        local(s, identity, now=now)


# ---- R-1: signatures ----

def test_records_signed_by_another_key_refuse(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    pairs = [signed(keys[1], doc) for doc in s.docs("local_read")]
    with pytest.raises(fe.FreezeEvidenceError, match="key other than the independently pinned signer"):
        local(s, identity, records(s, "local_read", pairs=pairs))


def test_a_forged_k2_bundle_with_k2_records_refuses_before_any_record(tmp_path, keys, identity, monkeypatch):
    s = scene(tmp_path, keys[1], pinned=keys[0])     # the tag, allowed_signers and records all consistently by K2
    record_set = records(s, "local_read")
    monkeypatch.setattr(fe, "parse_record", _sentinel)
    with pytest.raises(fe.FreezeEvidenceError, match="tag is signed by a key other than"):
        local(s, identity, record_set)


@pytest.mark.parametrize("target, namespace", [("osf", "cxr-audit-hg9"), ("osf", "git"),
                                               ("hg9", "cxr-audit-osf"), ("hg9", "git")])
def test_a_record_signed_in_another_namespace_refuses(tmp_path, keys, identity, target, namespace):
    s = scene(tmp_path, keys[0])
    pairs = [signed(s.key, s.osf, namespace if target == "osf" else None),
             signed(s.key, INITIAL, namespace if target == "hg9" else None), signed(s.key, READ)]
    with pytest.raises(fe.FreezeEvidenceError, match="must be signed in the cxr-audit-"):
        local(s, identity, records(s, "local_read", pairs=pairs))


def test_a_tampered_record_byte_refuses(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    raw, signature = signed(s.key, s.osf)
    pairs = [(raw.replace(b"embargoed", b"embargoes"), signature), signed(s.key, INITIAL), signed(s.key, READ)]
    with pytest.raises(fe.FreezeEvidenceError, match="record signature does not verify"):
        local(s, identity, records(s, "local_read", pairs=pairs))


def test_a_tampered_signature_refuses(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    raw = canon(s.osf)
    good = s.key.sign(fe.sshsig_signed_data("cxr-audit-osf", raw))
    forged = armor(sshsig_blob(s.key.public, b"cxr-audit-osf", bytes([good[0] ^ 1]) + good[1:]))
    pairs = [(raw, forged), signed(s.key, INITIAL), signed(s.key, READ)]
    with pytest.raises(fe.FreezeEvidenceError, match="record signature does not verify"):
        local(s, identity, records(s, "local_read", pairs=pairs))


def test_a_non_canonical_record_the_signer_signed_exactly_refuses(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    raw = (json.dumps(s.osf, sort_keys=True, indent=1) + "\n").encode("utf-8")
    pairs = [signed(s.key, raw, "cxr-audit-osf"), signed(s.key, INITIAL), signed(s.key, READ)]
    with pytest.raises(fe.FreezeEvidenceError, match="not its canonical serialization"):
        local(s, identity, records(s, "local_read", pairs=pairs))


def test_a_record_with_an_unknown_schema_refuses(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    pairs = [signed(s.key, s.osf), signed(s.key, INITIAL), signed(s.key, READ),
             signed(s.key, {"schema": "cxr_audit.other/1"}, "cxr-audit-hg9")]
    with pytest.raises(fe.FreezeEvidenceError, match="unknown schema"):
        local(s, identity, records(s, "local_read", pairs=pairs))


@pytest.mark.parametrize("case", ["missing", "duplicate_bytes", "competing"])
def test_anything_but_one_osf_attestation_refuses(tmp_path, keys, identity, case):
    s = scene(tmp_path, keys[0])
    osf = {"missing": [], "duplicate_bytes": [s.osf, s.osf], "competing": [s.osf, dict(s.osf, state="public")]}[case]
    message = "supplied twice" if case == "duplicate_bytes" else "exactly one OSF attestation"
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        local(s, identity, records(s, "local_read", docs=[*osf, INITIAL, READ]))


def test_an_approval_supplied_twice_refuses(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    with pytest.raises(fe.FreezeEvidenceError, match="supplied twice"):
        local(s, identity, records(s, "local_read", docs=[s.osf, INITIAL, READ, READ]))


def test_the_local_read_consults_no_upload_record(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    with pytest.raises(fe.FreezeEvidenceError, match="consults exactly the initial_upload, validation_read"):
        local(s, identity, records(s, "local_read", docs=[s.osf, INITIAL, READ, UPLOAD]))


# ---- R-5: closure, and the one aggregate budget ----

@pytest.mark.parametrize("case, message", [
    ("extra_file", "no consulted record references"), ("r_at_local", "no consulted record references"),
    ("missing_archive", "missing from the evidence"), ("missing_report", "missing from the evidence"),
    ("missing_pdf", "missing from the evidence"), ("wrong_key", "does not hash to its key"),
])
def test_the_evidence_is_exactly_the_referenced_files(tmp_path, keys, identity, case, message):
    s = scene(tmp_path, keys[0])
    evidence = {k: v for k, v in s.files.items() if v != R}
    if case == "extra_file":
        evidence[sha(b"an unreferenced file\n")] = b"an unreferenced file\n"
    elif case == "r_at_local":
        evidence[sha(R)] = R
    elif case == "wrong_key":
        evidence[sha(b"a")] = b"b"
    else:
        evidence.pop(sha({"missing_archive": ARCHIVE, "missing_report": REPORT, "missing_pdf": PDF}[case]))
    with pytest.raises(fe.FreezeEvidenceError, match=message):
        local(s, identity, records(s, "local_read", evidence=evidence))


def test_the_remote_upload_needs_r_in_its_evidence(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    evidence = {k: v for k, v in s.files.items() if v != R}
    with pytest.raises(fe.FreezeEvidenceError, match="missing from the evidence"):
        remote(s, identity, records(s, "remote_upload", evidence=evidence))


def test_one_byte_budget_covers_the_bundle_and_the_records_together(tmp_path, keys, identity, monkeypatch):
    s = scene(tmp_path, keys[0])
    record_set = records(s, "local_read")
    bundle_bytes = len(s.w.bundle.tag_raw) + sum(len(raw) for raw in s.w.bundle.objects.values())
    total = bundle_bytes + sum(len(a) + len(b) for a, b in record_set.records)
    total += sum(len(raw) for raw in record_set.evidence.values())
    monkeypatch.setattr(fe, "LIMITS", dataclasses.replace(fe.LIMITS, bundle_bytes=total))
    assert local(s, identity, record_set)["endpoint"] == "local_read"
    monkeypatch.setattr(fe, "LIMITS", dataclasses.replace(fe.LIMITS, bundle_bytes=total - 1))
    monkeypatch.setattr(fe, "_bounded_run", _sentinel)           # refused before any subprocess or known answer
    assert bundle_bytes <= total - 1                             # the bundle alone would fit
    with pytest.raises(fe.FreezeEvidenceError, match="exceeds the one"):
        local(s, identity, record_set)


def test_one_entry_cap_covers_objects_records_and_files(tmp_path, keys, identity, monkeypatch):
    s = scene(tmp_path, keys[0])
    record_set = records(s, "local_read")
    count = len(s.w.bundle.objects) + len(record_set.records) + len(record_set.evidence)
    monkeypatch.setattr(fe, "LIMITS", dataclasses.replace(fe.LIMITS, chain_objects=count))
    assert local(s, identity, record_set)["endpoint"] == "local_read"
    monkeypatch.setattr(fe, "LIMITS", dataclasses.replace(fe.LIMITS, chain_objects=count - 1))
    monkeypatch.setattr(fe, "_bounded_run", _sentinel)
    with pytest.raises(fe.FreezeEvidenceError, match="more entries than the chain bound"):
        local(s, identity, record_set)


@pytest.mark.parametrize("change", [
    {"records": [(b"{}\n", b"")]}, {"records": ((b"{}\n",),)}, {"records": (("text", b""),)},
    {"evidence": {"A" * 64: b""}}, {"evidence": {"0" * 64: "text"}}, {"evidence": [("0" * 64, b"")]},
])
def test_a_malformed_record_set_refuses_before_any_subprocess(tmp_path, keys, identity, monkeypatch, change):
    s = scene(tmp_path, keys[0])
    record_set = dataclasses.replace(records(s, "local_read"), **change)
    monkeypatch.setattr(fe, "_bounded_run", _sentinel)
    with pytest.raises(fe.FreezeEvidenceError, match="record|evidence"):
        local(s, identity, record_set)


def test_an_oversize_record_or_signature_refuses_before_any_subprocess(tmp_path, keys, identity, monkeypatch):
    s = scene(tmp_path, keys[0])
    record_set = records(s, "local_read")
    monkeypatch.setattr(fe, "_bounded_run", _sentinel)
    for pair in ((b"x" * (fe.LIMITS.record_bytes + 1), b""), (b"{}\n", b"x" * (fe.LIMITS.armor_bytes + 1))):
        with pytest.raises(fe.FreezeEvidenceError, match="exceeds its bound"):
            local(s, identity, dataclasses.replace(record_set, records=(*record_set.records, pair)))


# ---- R-4: the two forms of W ----

def test_w_in_the_remote_evidence_refuses(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    evidence = dict(records(s, "remote_upload").evidence, **{sha(W): W})
    with pytest.raises(fe.FreezeEvidenceError, match="bytes equal to the restricted W"):
        remote(s, identity, records(s, "remote_upload", evidence=evidence))


def test_w_supplied_as_git_object_bytes_to_the_remote_endpoint_refuses(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    objects = dict(s.w.bundle.objects)
    put(objects, "blob", W)
    with pytest.raises(fe.FreezeEvidenceError, match="bytes equal to the restricted W"):
        remote(s, identity, bundle=dataclasses.replace(s.w.bundle, objects=objects))


def test_a_local_w_other_than_the_approved_one_refuses(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    with pytest.raises(fe.FreezeEvidenceError, match="not the W the in-force validation_read approves"):
        local(s, identity, witness=mw.canonical_witness_bytes(_doc(KEYS[:2])))


def test_a_local_member_count_mismatch_refuses(tmp_path, keys, identity):
    s = scene(tmp_path, keys[0])
    with pytest.raises(fe.FreezeEvidenceError, match="member count differs"):
        local(s, identity, records(s, "local_read", docs=[s.osf, INITIAL, dict(READ, object_count=2)]))


@pytest.mark.parametrize("witness", [b"not json\n", W.replace(b"\n", b" \n"), W[:-1]])
def test_a_local_w_the_shared_parser_refuses_is_a_typed_refusal(tmp_path, keys, identity, witness):
    s = scene(tmp_path, keys[0])
    with pytest.raises(fe.FreezeEvidenceError, match="shared membership-witness parser"):
        local(s, identity, witness=witness)


# The oversize W is built in the test body. As a parametrize value it would be held for the whole session, and pytest
# would also make its ID from the whole value: 47dceed's full1 was OOM-killed with it.
_OVERSIZE_W = object()


@pytest.mark.parametrize("witness", ["text", None, _OVERSIZE_W], ids=["str", "none", "oversize"])
def test_a_local_w_that_is_not_bounded_bytes_refuses_first(tmp_path, keys, identity, monkeypatch, witness):
    if witness is _OVERSIZE_W:
        witness = b"x" * (mw.WITNESS_LIMITS.max_witness_bytes + 1)
    s = scene(tmp_path, keys[0])
    record_set = records(s, "local_read")
    monkeypatch.setattr(fe, "_bounded_run", _sentinel)
    with pytest.raises(fe.FreezeEvidenceError, match="local W must be bounded bytes"):
        local(s, identity, record_set, witness=witness)


def test_a_local_w_published_by_two_hard_links_is_read_by_its_bytes_alone(tmp_path, keys, identity):
    # S1 N4 I-1: the producer publishes W as attempt/witness.json and out, two names of one inode. The endpoint takes
    # W's exact bytes and has no link-count rule, so the bytes read through either name verify.
    s = scene(tmp_path, keys[0])
    published = tmp_path / "published"
    (published / "attempt").mkdir(parents=True)
    names = (published / "attempt" / "witness.json", published / "out")
    names[0].write_bytes(W)
    os.link(names[0], names[1])
    first, second = (os.lstat(name) for name in names)
    assert (first.st_dev, first.st_ino, first.st_nlink) == (second.st_dev, second.st_ino, 2)
    for name in names:
        receipt = local(s, identity, witness=name.read_bytes())
        assert receipt["witness"] == {"sha256": sha(W), "status": fe.WITNESS_VERIFIED_LOCAL}


# ---- production refusals ----

@pytest.mark.parametrize("endpoint", ["local_read", "remote_upload"])
def test_the_production_endpoints_refuse_at_step_one_before_any_record_io(tmp_path, keys, monkeypatch, endpoint):
    s = scene(tmp_path, keys[0])
    record_set = records(s, endpoint)                         # signed by an ephemeral test key
    for name in ("_aggregate_bounds", "_verify_chain", "_records", "parse_record", "parse_witness",
                 "parse_sshsig_armor", "ed25519_verify", "openssl_identity", "self_test", "_store", "_bounded_run",
                 "_unlinked_directory", "_check_osf", "_in_force"):
        monkeypatch.setattr(fe, name, _sentinel)
    monkeypatch.setattr(fe, "time", types.SimpleNamespace(time=_sentinel))
    monkeypatch.setattr(subprocess, "Popen", _sentinel)
    monkeypatch.setattr(os, "scandir", _sentinel)
    monkeypatch.setattr(fe, "PRODUCTION_SIGNER", None)                     # the endpoints as before the D-2 pin
    with pytest.raises(fe.FreezeEvidenceError, match="trust root not established"):
        if endpoint == "local_read":
            fe.verify_local_read(s.w.bundle, record_set, W)
        else:
            fe.verify_remote_upload(s.w.bundle, record_set)


# ---- the module's own memory ----

def _parameter_size(value):
    if isinstance(value, (bytes, str)):
        return len(value)
    if isinstance(value, (tuple, list)):
        return sum(_parameter_size(item) for item in value)
    if isinstance(value, dict):
        return sum(_parameter_size(key) + _parameter_size(item) for key, item in value.items())
    return 0


def test_every_parametrize_value_in_this_module_is_small():
    """Large inputs are built inside a test, never at collection, so none is held for the session or becomes an ID."""
    marks = [mark for value in list(globals().values()) if callable(value)
             for mark in getattr(value, "pytestmark", ()) if mark.name == "parametrize"]
    assert len(marks) == Path(__file__).read_text(encoding="utf-8").count("\__PIXTRA_CONTACT_FF5838CED1B3__(")
    for mark in marks:
        assert all(_parameter_size(value) <= 64 * 1024 for value in mark.args[1]), mark.args[0]
