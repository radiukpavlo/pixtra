"""Authored pure S01b model controls. No native or original qualification."""

import copy

import pytest

from cxr_audit.data import blinded_format as bf
from cxr_audit.data import s01_generated_contract as contract


def spec(case="N01", fixture="zero", filesystem="TMPFS_INTERFACE_ONLY"):
    return {"schema": "cxr.s01.generated-fixture-spec/1", "case_id": case,
            "fixture_id": fixture, "filesystem_class": filesystem,
            "bounds_id": "PI0056_FIXED_SYNTAX_LIMITS"}


def binding_model():
    # These literals are public shape models, never approval/merge observations.
    return {"schema": "cxr.s01.blinded-format-public-binding/1", "scope_sha256": bf.SCOPE_SHA256,
            "pi_final_sha256": bf.PI_SHA256,
            "source_ref": {"candidate_sha256": bf.CANDIDATE_SHA256,
                           "candidate_bytes": bf.EXPECTED_INPUT_BYTES, "inventory_sha256": bf.INVENTORY_SHA256},
            "code_ref": {"source_manifest_sha256": "a" * 64, "merged_commit": "b" * 40, "review_sha256": "c" * 64},
            "normal_record_ref": {"row_sha256": "d" * 64, "application_receipt_sha256": "e" * 64},
            "qualification_ref": {"receipt_sha256": "f" * 64, "disposition_sha256": "1" * 64},
            "root_allocation_ref": {"request_sha256": "2" * 64, "invocation_binding_sha256": "3" * 64},
            "carrier_binding_sha256": "4" * 64}


def capsule_model(raw=b"0"):
    return bf.finalize_capsule(binding_model(), bf.scan_syntax(raw),
                               {"source_digest_matches": True, "source_unchanged": True,
                                "code_unchanged": True, "delivery_ready": True, "refusal": None})


def test_closed_finite_spec_accepts_catalogue_without_authority():
    assert contract.validate_generated_fixture_spec(spec()) is True
    for fixture in contract.MAX_FIXTURES:
        assert contract.validate_generated_fixture_spec(spec("N27", fixture)) is True


@pytest.mark.parametrize("change", [
    {"source_path": "/never-open"}, {"case_id": True}, {"case_id": "N28"},
    {"fixture_id": b"zero"}, {"fixture_id": "arbitrary"}, {"fixture_id": "input8m"},
    {"filesystem_class": "ORIGINAL"}, {"bounds_id": "override"}, {"schema": None},
])
def test_spec_rejects_overrides_types_and_cross_case_large_fixture(change):
    value = spec()
    value.update(change)
    assert contract.validate_generated_fixture_spec(value) is False


def test_spec_rejects_dict_subclass_and_missing_field():
    class Mapping(dict):
        pass

    assert contract.validate_generated_fixture_spec(Mapping(spec())) is False
    value = spec()
    del value["bounds_id"]
    assert contract.validate_generated_fixture_spec(value) is False


def test_N20_stage0_models_discard_and_early_gap_not_native_capture():
    inputs = {"capture_established": True, "logging_none": True, "no_attach": True,
              "core_limits_zero": True, "startup_complete": True}
    planned = contract.plan_generated_stage0(spec(), inputs)
    assert planned["state"] == "PLANNED_ONLY"
    assert planned["pre_L0_PID1_disposition"] == "DISCARDED_NOT_CAPTURED"
    assert planned["actual_H1_LAUNCH_L0_capture_producer"] is None
    inputs["startup_complete"] = False
    held = contract.plan_generated_stage0(spec(), inputs)
    assert held["state"] == "HELD"
    assert held["missing_model_conditions"] == ["startup_complete"]
    assert held["early_fault_branch"] == "CARRIER_HELD_EXIT10_NO_CAPSULE"


def test_unprovided_filesystem_and_nonboolean_stage0_refuse_without_io():
    model = {"capture_established": True, "logging_none": True, "no_attach": True,
             "core_limits_zero": True, "startup_complete": True}
    result = contract.plan_generated_stage0(spec(filesystem="HOST_SHARE_SYNTHETIC_REQUIRED"), model)
    assert result["state"] == "HELD"
    assert "FILESYSTEM_PRODUCER" in result["missing_model_conditions"]
    model["core_limits_zero"] = 1
    with pytest.raises(bf.FormatRefusal, match="REQUEST_REFUSED"):
        contract.plan_generated_stage0(spec(), model)


@pytest.mark.parametrize(("branch", "exit_code", "wire"), [
    ("NOT_ADMITTED", 2, b"CARRIER_NOT_ADMITTED\n"), ("HELD", 10, b"CARRIER_HELD\n"),
])
def test_exact_one_line_models_are_not_publishers(branch, exit_code, wire):
    result = contract.frame_generated_model_branch({"model_only": True, "branch": branch,
        "capsule_model": None, "context_model_complete": False, "publication_model_complete": False})
    assert result == {"model_only": True, "publish_allowed": False, "exit_code": exit_code,
                      "wire_bytes": wire, "wire_kind": branch}


@pytest.mark.parametrize(("raw", "exit_code"), [(b"0", 0), (b"[", 4)])
def test_capsule_model_is_alone_and_cannot_publish(raw, exit_code):
    capsule = capsule_model(raw)
    result = contract.frame_generated_model_branch({"model_only": True, "branch": "CAPSULE",
        "capsule_model": capsule, "context_model_complete": True, "publication_model_complete": True})
    assert result["wire_bytes"] == bf.capsule_bytes(capsule)
    assert result["exit_code"] == exit_code
    assert result["publish_allowed"] is False
    assert b"CARRIER_DELIVERED" not in result["wire_bytes"]
    assert all(capsule[k] is False for k in
               ("scientific_admission", "annotation_role_accepted", "caller_activation"))


@pytest.mark.parametrize(("context", "publication", "kind"), [
    (False, True, "NOT_ADMITTED"), (True, False, "HELD"),
])
def test_N16_N25_model_gates_precede_capsule(context, publication, kind):
    result = contract.frame_generated_model_branch({"model_only": True, "branch": "CAPSULE",
        "capsule_model": capsule_model(), "context_model_complete": context,
        "publication_model_complete": publication})
    assert result["wire_kind"] == kind
    assert result["wire_bytes"] in (b"CARRIER_NOT_ADMITTED\n", b"CARRIER_HELD\n")


@pytest.mark.parametrize("mutation", ["extra", "semantic", "partial_refusal", "bad_code"])
def test_N24_invalid_capsule_model_is_held_without_partial_forwarding(mutation):
    capsule = copy.deepcopy(capsule_model(b"["))
    if mutation == "extra":
        capsule["diagnostic"] = "generated-canary"
    elif mutation == "semantic":
        capsule["scientific_admission"] = True
    elif mutation == "partial_refusal":
        capsule["top_level_kind"] = "ARRAY"
    else:
        capsule["refusal"] = "NEW_CODE_NOT_ALLOWED"
    result = contract.frame_generated_model_branch({"model_only": True, "branch": "CAPSULE",
        "capsule_model": capsule, "context_model_complete": True, "publication_model_complete": True})
    assert result["wire_bytes"] == b"CARRIER_HELD\n"
    assert result["exit_code"] == 10


def test_frame_shape_rejects_coercion_and_unknown_public_branch():
    model = {"model_only": True, "branch": "CARRIER_DELIVERED", "capsule_model": None,
             "context_model_complete": True, "publication_model_complete": True}
    with pytest.raises(bf.FormatRefusal, match="REQUEST_REFUSED"):
        contract.frame_generated_model_branch(model)
    model.update(branch="HELD", context_model_complete=1)
    with pytest.raises(bf.FormatRefusal, match="REQUEST_REFUSED"):
        contract.frame_generated_model_branch(model)
    model.update(context_model_complete=True, model_only=1)
    with pytest.raises(bf.FormatRefusal, match="REQUEST_REFUSED"):
        contract.frame_generated_model_branch(model)
    model["model_only"] = False
    with pytest.raises(bf.FormatRefusal, match="REQUEST_REFUSED"):
        contract.frame_generated_model_branch(model)
