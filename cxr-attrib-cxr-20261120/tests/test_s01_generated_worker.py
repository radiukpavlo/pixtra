"""Generated cases and pure native-requirement plans; all authored not run."""

import os

import pytest

from cxr_audit.data import blinded_format as bf
from cxr_audit.data import s01_generated_contract as contract
from cxr_audit.data import s01_generated_transport as transport
from cxr_audit.data import s01_generated_worker as worker


def plan(case="N01", fixture="zero", subcase="generated", filesystem="TMPFS_INTERFACE_ONLY"):
    return {"case_id": case, "fixture_id": fixture, "subcase_id": subcase,
            "filesystem_class": filesystem, "required_witness_ids": ()}


@pytest.fixture
def generated():
    fixture = transport._make_fixture(transport._fixture_spec("N01", "zero"))
    lease = transport.prepare_generated_channels(fixture, transport._public_shape_model())
    try:
        yield fixture, lease
    finally:
        transport._close_caller_owned(lease)


def test_N01_generated_scan_and_held_frame_are_distinct(generated):
    fixture, lease = generated
    result = worker.run_generated_case(plan(), fixture, lease)
    assert result["scan_outcome"]["tag"] == "COMPLETE"
    assert result["scan_outcome"]["data"]["syntax_node_totals"]["number"] == 1
    assert result["model_only"] is True and result["candidate_observation"] is False
    assert result["frame_model"]["wire_bytes"] == b"CARRIER_HELD\n"
    assert result["generated_readback"]["complete_record"] is True
    assert result["required_native_witnesses"] is None
    assert lease.state == "READ_BACK"


def test_N02_initial_generated_digest_failure_never_scans(generated, monkeypatch):
    fixture, lease = generated
    fixture.receipt["sha256"] = "0" * 64
    called = []

    def scan(_raw):
        called.append(True)
        raise AssertionError("must authenticate first")

    monkeypatch.setattr(bf, "scan_syntax", scan)
    # No admin parsing occurs: this separately exercises the generated-source
    # observer. It is not coverage of the adapter's earlier channel admission.
    with pytest.raises(bf.FormatRefusal, match="SOURCE_DIGEST_REFUSED"):
        bf._observe_generated(fixture.root_fd, fixture.relative_parts, fixture.receipt)
    assert called == []
    assert lease.state == "READY"


def test_N03_leaf_change_after_scan_nulls_all_stats(generated, monkeypatch):
    fixture, _lease = generated
    real = bf.scan_syntax

    def mutate(raw):
        outcome = real(raw)
        fd = os.open("source.json", os.O_WRONLY | os.O_NOFOLLOW, dir_fd=fixture.root_fd)
        try:
            assert os.write(fd, b"1") == 1
        finally:
            os.close(fd)
        return outcome

    monkeypatch.setattr(bf, "scan_syntax", mutate)
    result = bf._observe_generated(fixture.root_fd, fixture.relative_parts, fixture.receipt)
    assert result["scan_outcome"] == {"tag": "REFUSED", "code": "SOURCE_CUSTODY_REFUSED"}
    assert result["custody_checks"]["source_unchanged"] is False


@pytest.mark.parametrize("case", sorted(contract.NATIVE_VARIANTS))
def test_native_variants_remain_description_only_even_with_shape_valid_witness(case, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("planner cannot perform IO")

    monkeypatch.setattr(os, "open", forbidden)
    monkeypatch.setattr(transport.tempfile, "mkdtemp", forbidden)
    variant = contract.NATIVE_VARIANTS[case][0]
    request = plan(case, fixture="input8m" if case == "N27" else "zero", subcase=variant)
    absent = worker.plan_generated_child(request, None)
    forged = worker.plan_generated_child(request, {"reviewed": True, "producer": "shape-only"})
    assert absent["state"] == forged["state"] == "HELD"
    assert absent["coverage"] == "DESCRIPTION_ONLY"
    assert absent["missing_witnesses"]
    assert absent["case_id"] == case and absent["subcase_id"] == variant
    assert forged["reason"] == "NONNULL_WITNESS_NOT_ADMITTED"
    assert forged["actual_native_producer"] is None


@pytest.mark.parametrize(("case", "required"), [
    ("N04", ["INDEPENDENT_PARENT_PRECHECK", "POSTCHECK_AFTER_LAST_LAZY_IMPORT"]),
    ("N20", ["H1_LAUNCH_BEFORE_H1_LOAD", "PRE_L0_DISCARDED_NOT_CAPTURED", "WINDOWS_ENGINE_PERSISTENCE"]),
    ("N23", ["OWNED_CUTOFF_CASE_NOT_SUITE_DEADLINE", "HOST_ENGINE_CUT_INTERRUPTED", "ARCHIVE_VERIFY"]),
    ("N26", ["EXACT_S1_GUARD_FLOOR_RETENTION_ABI", "NO_RO_WEAKENING_OR_RW_ASSUMPTION"]),
])
def test_native_plans_discriminate_required_order_and_missing_ABI(case, required):
    request = plan(case, subcase=contract.NATIVE_VARIANTS[case][0])
    result = worker.plan_generated_child(request, None)
    assert result["required_native_properties"] == required
    assert result["state"] == "HELD"


def test_pure_plan_is_planned_not_launched_and_unknown_variants_refuse():
    result = worker.plan_generated_child(plan(), None)
    assert result["state"] == "PLANNED_ONLY" and result["actual_child_launch"] is None
    with pytest.raises(bf.FormatRefusal, match="REQUEST_REFUSED"):
        worker.plan_generated_child(plan(subcase="arbitrary-command"), None)


@pytest.mark.parametrize(("kind", "code"), [
    ("native", "REQUEST_REFUSED"), ("required_witness", "REQUEST_REFUSED"),
    ("mismatched_spec", "PRIVATE_CHANNEL_REFUSED"), ("wrong_lease", "PRIVATE_CHANNEL_REFUSED"),
])
def test_bad_or_native_run_plan_refuses_before_request_or_source(generated, monkeypatch, kind, code):
    fixture, lease = generated

    def forbidden(*_args):
        raise AssertionError("must refuse before acceptance")

    monkeypatch.setattr(transport, "accept_generated_request", forbidden)
    request = plan()
    if kind == "native":
        request = plan("N20", subcase=contract.NATIVE_VARIANTS["N20"][0])
    elif kind == "required_witness":
        request["required_witness_ids"] = ("MOUNT",)
    elif kind == "mismatched_spec":
        request = plan("N02")
    previous_fixture = lease.fixture
    if kind == "wrong_lease":
        lease.fixture = object()
    try:
        with pytest.raises(bf.FormatRefusal, match=code):
            worker.run_generated_case(request, fixture, lease)
        assert lease.state == "READY"
    finally:
        lease.fixture = previous_fixture


def test_missing_and_extra_plan_fields_are_fixed_refusals():
    for value in ({}, dict(plan(), native=True), dict(plan(), required_witness_ids=["MOUNT"])):
        with pytest.raises(bf.FormatRefusal, match="REQUEST_REFUSED"):
            worker.plan_generated_child(value, None)


@pytest.mark.parametrize(("fixture", "size", "kind", "depth", "counts", "keys"), [
    ("input8m", 8388608, "NUMBER", 0, (0, 0, 0, 1, 0, 0), 0),
    ("nodes2m", 3999999, "ARRAY", 1, (0, 1, 0, 1999999, 0, 0), 0),
    ("depth32", 65, "ARRAY", 32, (0, 32, 0, 1, 0, 0), 0),
    ("value1m", 1048578, "STRING", 0, (0, 0, 1, 0, 0, 0), 0),
    ("key1m", 1048582, "OBJECT", 1, (1, 0, 1, 1, 0, 0), 1),
    ("multibyte1m", 1048578, "STRING", 0, (0, 0, 1, 0, 0, 0), 0),
])
def test_N27_lazy_fixtures_have_independent_expected_syntax(fixture, size, kind, depth, counts, keys):
    raw = transport._fixture_bytes(fixture)
    assert len(raw) == size
    outcome = bf.scan_syntax(raw)
    assert outcome == {"tag": "COMPLETE", "data": {
        "top_level_kind": kind, "max_container_depth": depth,
        "syntax_node_totals": dict(zip(("object", "array", "string", "number", "boolean", "null"), counts, strict=True)),
        "object_key_occurrence_total": keys}}
