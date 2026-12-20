"""F-1 W-1: the path-free binding of W to a successful producer report before the local read endpoint.

Contract: W-1 of ``requests/20261023-2152_stream2_F1_inc3_step10_b31b30c_REVIEW_REQUEST.md`` and the integrator's
rulings Q1 to Q6 of 24 October 2026 in
``requests/20261024-1406_Codex_integrator_to_Stream2_F1_Q1_Q6_and_rehearsal_base_RULINGS.md``. Generated fixtures
only: S1's unchanged generated producer publishes W in a temporary directory, ephemeral OpenSSL test keys sign every
record and the endpoint runs on its internal route. No real input, PI key, source file or network is touched.
"""
from __future__ import annotations

import builtins
import contextlib
import dataclasses
import inspect
import io
import os
import pathlib
import types
from pathlib import Path

import pytest
from test_stream2_freeze_evidence import Key
from test_stream2_freeze_records import (
    INITIAL,
    LOCAL_NOW,
    READ,
    _parameter_size,
    _sentinel,
    local,
    records,
    scene,
    sha,
)

from cxr_audit.data import membership_capture as n4
from cxr_audit.provenance import freeze_evidence as fe
from cxr_audit.provenance import local_read_binding as lrb
from cxr_audit.provenance import membership_witness as mw

GENERATED = lrb.GENERATED_SUCCESS_STATUSES
MARK = "RAW-REPORT-VALUE"                                     # must never appear in a diagnostic


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    return (Key(tmp_path_factory.mktemp("ephemeral-binding-keys") / "k1"),)


@pytest.fixture(scope="module")
def identity():
    return (fe.openssl_identity(),)


def _unchanged():
    return types.SimpleNamespace(require_unchanged=lambda: None)


def produce(root, case="ordered_pair"):
    """S1's unchanged generated producer: its success report and the path at which it published W."""
    root.mkdir()
    out = root / "w.json"
    return n4.produce_membership_witness(mode="synthetic_fixture", case=case, out=out, code_execution=_unchanged()), out


def approving(s, witness, count):
    """A local record set whose in-force validation_read approves exactly ``witness`` with ``count`` members."""
    read = dict(READ, manifest_sha256=sha(witness), object_count=count)
    return records(s, "local_read", docs=[s.osf, INITIAL, read])


def verified(report):
    return {"witness": {"sha256": report["witness_sha256"], "status": fe.WITNESS_VERIFIED_LOCAL}}


class Endpoint:
    """A stub local read endpoint that records every W it is given."""

    def __init__(self, receipt=None):
        self.calls, self.receipt = [], receipt

    def __call__(self, raw):
        self.calls.append(raw)
        return self.receipt


@contextlib.contextmanager
def no_file_io():
    """Inside this block any file call, directory listing or W parse raises."""
    with pytest.MonkeyPatch.context() as patch:
        for owner, name in ((builtins, "open"), (io, "open"), (os, "open"), (os, "stat"), (os, "lstat"),
                            (os, "scandir"), (pathlib.Path, "open"), (pathlib.Path, "read_bytes"),
                            (pathlib.Path, "stat"), (pathlib.Path, "lstat"), (mw, "parse_witness"),
                            (fe, "parse_witness")):
            patch.setattr(owner, name, _sentinel)
        yield


# ---- the interface literals ----

def test_the_binder_literals_are_the_reviewed_values(tmp_path):
    report, _ = produce(tmp_path / "producer")
    assert set(report) == lrb.REPORT_FIELDS and report["status"] in GENERATED   # the actual producer's return
    assert GENERATED == {"N4_SYNTHETIC_COMPONENT_ONLY"} and lrb.REPORT_STAGE == report["stage"] == "S01"
    assert lrb.PRODUCTION_SUCCESS_STATUSES == frozenset()
    assert fe.PRODUCTION_SIGNER.line_sha256 == "ddeec7b58b2f9d9b0288b597a90a767e22a4aafdb4abc974a59fffdaffcc3de9"
    assert list(inspect.signature(lrb.bind_local_read).parameters) == ["report", "witness_raw", "bundle", "records"]
    assert list(inspect.signature(fe.verify_local_read).parameters) == ["bundle", "records", "witness_raw"]


# ---- W-1 rules 1 to 5 end to end, with S1's unchanged producer ----

@pytest.mark.parametrize("case", n4.FIXTURE_CASES)
def test_a_successful_generated_report_and_its_exact_bytes_verify_local(tmp_path, keys, identity, case):
    report, out = produce(tmp_path / "producer", case)
    witness = out.read_bytes()                    # the test plays S1's caller: one read of the published W
    s = scene(tmp_path, keys[0])
    record_set = approving(s, witness, report["member_count"])
    receipt = lrb._bind_local_read(report, witness, lambda raw: local(s, identity, record_set, witness=raw),
                                   success_statuses=GENERATED)
    assert receipt["endpoint"] == "local_read" and receipt["decision_clock"] == LOCAL_NOW
    assert receipt["witness"] == {"sha256": report["witness_sha256"], "status": "verified_local"}


def _refuse_after_link(monkeypatch, out, kind):
    """Make S1's unchanged producer refuse after ``os.link``, so W is already published at ``out`` when it refuses."""
    if kind == "exact_bytes":
        original_fsync = n4.fsync_dir

        def fsync_dir(path):
            if os.fspath(path) == os.fspath(out.parent):
                raise OSError("generated failure after os.link")
            original_fsync(path)

        monkeypatch.setattr(n4, "fsync_dir", fsync_dir)
        return "N4_CAPTURE_REFUSED_PRESERVE_ATTEMPT"
    original_link = n4.os.link

    def link(source, destination):
        original_link(source, destination)
        published = destination.read_bytes()
        tampered = published.replace(b"synthetic-B", b"synthetic-C")
        assert tampered != published and len(tampered) == len(published)
        destination.write_bytes(tampered)                    # in place: the same inode as the staged name

    monkeypatch.setattr(n4.os, "link", link)
    return "N4_WITNESS_PUBLICATION_DRIFT"


@pytest.mark.parametrize("kind", ["exact_bytes", "tampered_bytes"])
def test_a_leftover_w_at_out_without_a_successful_report_is_never_read_or_passed(tmp_path, keys, identity,
                                                                                 monkeypatch, kind):
    # Claude main's N4 N-1: after a post-link refusal a W remains at out. No report exists, so the binder must never
    # read or pass it, however the caller came by its bytes.
    out = tmp_path / "producer" / "w.json"
    out.parent.mkdir()
    reason = _refuse_after_link(monkeypatch, out, kind)
    with pytest.raises(n4.MembershipCaptureError, match=reason):
        n4.produce_membership_witness(mode="synthetic_fixture", case="ordered_pair", out=out,
                                     code_execution=_unchanged())
    monkeypatch.undo()
    leftover = out.read_bytes()
    if kind == "exact_bytes":
        # The leftover is the exact W, so the endpoint alone, given a record approving it, would verify it.
        s = scene(tmp_path, keys[0])
        record_set = approving(s, leftover, 2)                   # ordered_pair has two members
        assert local(s, identity, record_set, witness=leftover)["witness"]["status"] == fe.WITNESS_VERIFIED_LOCAL
    refused = {"stage": "S01", "status": reason, "member_count": 2, "witness_sha256": sha(leftover),
               "witness_bytes": len(leftover), "analysis_eligible": False, "read_authorized": False,
               "upload_authorized": False, "remaining_requirements": [reason]}
    endpoint = Endpoint(verified(refused))
    for report in (None, {}, {"status": reason}, refused):
        with no_file_io(), pytest.raises(fe.FreezeEvidenceError, match="producer report"):
            lrb._bind_local_read(report, leftover, endpoint, success_statuses=GENERATED)
    assert endpoint.calls == []


@pytest.mark.parametrize("fault", ["tampered", "truncated", "extended", "report_length", "report_sha256"])
def test_w_must_have_the_same_reports_length_and_sha256(tmp_path, fault):
    report, out = produce(tmp_path / "producer")
    witness = out.read_bytes()
    if fault == "tampered":
        tampered = witness.replace(b"synthetic-B", b"synthetic-C")
        assert tampered != witness and len(tampered) == report["witness_bytes"]
        witness = tampered
    elif fault == "truncated":
        witness = witness[:-1]
    elif fault == "extended":
        witness += b"\n"
    elif fault == "report_length":
        report = dict(report, witness_bytes=report["witness_bytes"] + 1)
    else:
        report = dict(report, witness_sha256=sha(witness + b"other"))
    endpoint = Endpoint(verified(report))
    with pytest.raises(fe.FreezeEvidenceError, match="SHA-256" if fault in ("tampered", "report_sha256") else "length"):
        lrb._bind_local_read(report, witness, endpoint, success_statuses=GENERATED)
    assert endpoint.calls == []


def test_a_self_consistent_report_for_a_w_the_signed_record_does_not_approve_refuses(tmp_path, keys, identity):
    approved, approved_out = produce(tmp_path / "approved", "ordered_pair")
    other, other_out = produce(tmp_path / "other", "opaque_unicode")
    s = scene(tmp_path, keys[0])
    record_set = approving(s, approved_out.read_bytes(), approved["member_count"])
    with pytest.raises(fe.FreezeEvidenceError, match="not the W the in-force validation_read approves"):
        lrb._bind_local_read(other, other_out.read_bytes(), lambda raw: local(s, identity, record_set, witness=raw),
                             success_statuses=GENERATED)


@pytest.mark.parametrize("fault", ["none", "not_a_dict", "no_witness", "other_w", "unavailable_status", "extra_key",
                                   "witness_list"])
def test_a_receipt_that_does_not_bind_the_reports_w_refuses(tmp_path, fault):
    report, out = produce(tmp_path / "producer")
    witness = out.read_bytes()
    bound = verified(report)["witness"]
    receipt = {"none": None, "not_a_dict": [bound], "no_witness": {"endpoint": "local_read"},
               "other_w": {"witness": dict(bound, sha256=sha(b"other"))},
               "unavailable_status": {"witness": dict(bound, status=fe.WITNESS_UNAVAILABLE)},
               "extra_key": {"witness": dict(bound, extra=None)}, "witness_list": {"witness": [bound]}}[fault]
    endpoint = Endpoint(receipt)
    with pytest.raises(fe.FreezeEvidenceError, match="receipt does not bind"):
        lrb._bind_local_read(report, witness, endpoint, success_statuses=GENERATED)
    assert len(endpoint.calls) == 1 and endpoint.calls[0] is witness


def test_an_endpoint_refusal_fails_closed(tmp_path):
    report, out = produce(tmp_path / "producer")

    def refuse(_raw):
        raise fe.FreezeEvidenceError("generated endpoint refusal")

    with pytest.raises(fe.FreezeEvidenceError, match="generated endpoint refusal"):
        lrb._bind_local_read(report, out.read_bytes(), refuse, success_statuses=GENERATED)


# ---- W-1 rule 1: the exact report shape and the success allowlist ----

def _with(**changes):
    return lambda report: dict(report, **changes)


def _without(field):
    return lambda report: {key: value for key, value in report.items() if key != field}


SHAPE_FAULTS = {
    **{f"missing_{field}": _without(field) for field in sorted(lrb.REPORT_FIELDS)},
    "extra_key": _with(path=MARK), "non_str_key": lambda report: {**report, 1: MARK},
    "dict_subclass": lambda report: type("Report", (dict,), {})(report),
    "mapping_proxy": types.MappingProxyType,
    "stage_other": _with(stage="S02"), "stage_none": _with(stage=None),
    "member_count_bool": _with(member_count=True), "member_count_zero": _with(member_count=0),
    "member_count_float": _with(member_count=2.0),
    "member_count_over": _with(member_count=mw.WITNESS_LIMITS.max_members + 1),
    "witness_bytes_bool": _with(witness_bytes=True), "witness_bytes_zero": _with(witness_bytes=0),
    "witness_bytes_negative": _with(witness_bytes=-1), "witness_bytes_str": _with(witness_bytes="12"),
    "witness_bytes_over": _with(witness_bytes=mw.WITNESS_LIMITS.max_witness_bytes + 1),
    "sha_upper": lambda report: dict(report, witness_sha256=report["witness_sha256"].upper()),
    "sha_short": lambda report: dict(report, witness_sha256=report["witness_sha256"][:63]),
    "sha_newline": lambda report: dict(report, witness_sha256=report["witness_sha256"] + "\n"),
    "sha_bytes": lambda report: dict(report, witness_sha256=report["witness_sha256"].encode("ascii")),
    "read_authorized_true": _with(read_authorized=True), "upload_authorized_zero": _with(upload_authorized=0),
    "analysis_eligible_none": _with(analysis_eligible=None),
    "requirements_tuple": lambda report: dict(report, remaining_requirements=tuple(report["remaining_requirements"])),
    "requirements_empty": _with(remaining_requirements=[]),
    "requirements_free_text": _with(remaining_requirements=[MARK]),
    "requirements_non_str": _with(remaining_requirements=[1]),
    "requirements_too_many": _with(remaining_requirements=["X"] * (lrb.MAX_REQUIREMENTS + 1)),
    "status_refused": _with(status="N4_CAPTURE_REFUSED_PRESERVE_ATTEMPT"),
    "status_unlisted": _with(status=MARK), "status_none": _with(status=None),
    "status_str_subclass": lambda report: dict(report, status=type("Status", (str,), {})(report["status"])),
}


@pytest.mark.parametrize("fault", sorted(SHAPE_FAULTS))
def test_every_report_shape_or_status_violation_refuses_before_w_is_hashed(tmp_path, monkeypatch, fault):
    report, out = produce(tmp_path / "producer")
    witness = out.read_bytes()
    endpoint = Endpoint(verified(report))
    monkeypatch.setattr(lrb, "hashlib", types.SimpleNamespace(sha256=_sentinel))
    with pytest.raises(fe.FreezeEvidenceError, match="producer report") as refusal:
        lrb._bind_local_read(SHAPE_FAULTS[fault](report), witness, endpoint, success_statuses=GENERATED)
    assert endpoint.calls == []
    assert MARK not in str(refusal.value) and report["witness_sha256"] not in str(refusal.value)


# ---- W-1 rule 3: exact, bounded bytes ----

@pytest.mark.parametrize("kind", ["bytearray", "memoryview", "str", "none"])
def test_w_must_be_exact_bytes(tmp_path, monkeypatch, kind):
    report, out = produce(tmp_path / "producer")
    raw = out.read_bytes()
    witness = {"bytearray": bytearray(raw), "memoryview": memoryview(raw), "str": raw.decode("utf-8"),
               "none": None}[kind]
    endpoint = Endpoint(verified(report))
    monkeypatch.setattr(lrb, "hashlib", types.SimpleNamespace(sha256=_sentinel))
    with pytest.raises(fe.FreezeEvidenceError, match="W must be exact bytes"):
        lrb._bind_local_read(report, witness, endpoint, success_statuses=GENERATED)
    assert endpoint.calls == []


def test_an_oversize_w_refuses_before_its_length_or_hash_is_compared(tmp_path, monkeypatch):
    # The bound is reduced rather than a 64 MiB W allocated (47dceed's full1 OOM).
    report, out = produce(tmp_path / "producer")
    witness = out.read_bytes()
    limit = len(witness) - 1
    monkeypatch.setattr(mw, "WITNESS_LIMITS", dataclasses.replace(mw.WITNESS_LIMITS, max_witness_bytes=limit))
    monkeypatch.setattr(lrb, "hashlib", types.SimpleNamespace(sha256=_sentinel))
    report = dict(report, witness_bytes=limit)            # within the reduced bound, so the report shape passes
    endpoint = Endpoint(verified(report))
    with pytest.raises(fe.FreezeEvidenceError, match="exceeds the shared byte bound"):
        lrb._bind_local_read(report, witness, endpoint, success_statuses=GENERATED)
    assert endpoint.calls == []


# ---- W-1 rule 5: exactly the checked bytes, once; the binder itself reads and parses nothing ----

def test_exactly_the_checked_bytes_reach_the_endpoint_once_with_no_file_call_or_w_parse(tmp_path):
    report, out = produce(tmp_path / "producer")
    witness = out.read_bytes()
    endpoint = Endpoint(verified(report))
    with no_file_io():
        receipt = lrb._bind_local_read(report, witness, endpoint, success_statuses=GENERATED)
    assert receipt is endpoint.receipt and len(endpoint.calls) == 1 and endpoint.calls[0] is witness


# ---- production ----

def test_the_production_binding_refuses_every_report_before_w_is_passed(tmp_path, monkeypatch):
    report, out = produce(tmp_path / "producer")
    witness = out.read_bytes()
    for name in ("verify_local_read", "_verify_local_read", "_verify_endpoint", "_production_route"):
        monkeypatch.setattr(fe, name, _sentinel)
    monkeypatch.setattr(lrb, "hashlib", types.SimpleNamespace(sha256=_sentinel))
    assert lrb.PRODUCTION_SUCCESS_STATUSES == frozenset()                 # refuses with the D-2 signer pinned
    with pytest.raises(fe.FreezeEvidenceError, match="not a listed success"):
        lrb.bind_local_read(report, witness, object(), object())     # the bundle and records are never consulted


def test_behind_the_binder_the_production_endpoint_still_refuses_at_step_one(tmp_path, monkeypatch):
    report, out = produce(tmp_path / "producer")
    monkeypatch.setattr(lrb, "PRODUCTION_SUCCESS_STATUSES", GENERATED)   # only to reach the endpoint in this test
    monkeypatch.setattr(fe, "PRODUCTION_SIGNER", None)                     # the unpinned route, as before the D-2 pin
    with pytest.raises(fe.FreezeEvidenceError, match="trust root not established"):
        lrb.bind_local_read(report, out.read_bytes(), object(), object())


def test_behind_the_binder_the_pinned_endpoint_refuses_without_a_bundle_and_records(tmp_path, monkeypatch):
    report, out = produce(tmp_path / "producer")
    monkeypatch.setattr(lrb, "PRODUCTION_SUCCESS_STATUSES", GENERATED)   # only to reach the endpoint in this test
    assert fe.PRODUCTION_SIGNER is not None                                # the D-2 signer is pinned
    with pytest.raises(fe.FreezeEvidenceError, match="a FreezeBundle and a RecordSet are required"):
        lrb.bind_local_read(report, out.read_bytes(), object(), object())


# ---- the module's own memory ----

def test_every_parametrize_value_in_this_module_is_small():
    """Large inputs are built inside a test, never at collection, so none is held for the session or becomes an ID."""
    marks = [mark for value in list(globals().values()) if callable(value)
             for mark in getattr(value, "pytestmark", ()) if mark.name == "parametrize"]
    assert len(marks) == Path(__file__).read_text(encoding="utf-8").count("\__PIXTRA_CONTACT_FF5838CED1B3__(")
    for mark in marks:
        assert all(_parameter_size(value) <= 64 * 1024 for value in mark.args[1]), mark.args[0]
