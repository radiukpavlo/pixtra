"""Finite generated-case adapter and pure child requirements planner.

No child process, CLI, H1/MOUNT, original W, guard or public publisher exists.
"""

from cxr_audit.data import blinded_format as bf
from cxr_audit.data import s01_generated_contract as contract
from cxr_audit.data import s01_generated_transport as transport


def _checked_plan(plan):
    fields = ("case_id", "fixture_id", "subcase_id", "filesystem_class", "required_witness_ids")
    contract._require(contract._record(plan, fields))
    spec = transport._fixture_spec(plan["case_id"], plan["fixture_id"], plan["filesystem_class"])
    variants = ("generated",) + contract.NATIVE_VARIANTS.get(plan["case_id"], ()) if type(plan["case_id"]) is str else ()
    witnesses = plan["required_witness_ids"]
    contract._require(contract.validate_generated_fixture_spec(spec) and type(plan["subcase_id"]) is str
                      and plan["subcase_id"] in variants and type(witnesses) is tuple
                      and all(type(w) is str and w in contract.WITNESS_IDS for w in witnesses)
                      and len(set(witnesses)) == len(witnesses))
    return spec


def plan_generated_child(plan, native_producer_witness):
    """Pure plan only. Nonnull shape-valid witnesses are never admitted or used."""
    spec = _checked_plan(plan)
    native = plan["subcase_id"] != "generated"
    missing = list(plan["required_witness_ids"])
    if native:
        missing.append("ACTUAL_NATIVE_PRODUCER")
    if spec["filesystem_class"] != "TMPFS_INTERFACE_ONLY":
        missing.append("FILESYSTEM_PRODUCER")
    if native_producer_witness is not None:
        missing.append("AUTHENTICATED_WITNESS_ABI")
    return {"model_only": True, "state": "HELD" if missing else "PLANNED_ONLY",
            "case_id": plan["case_id"], "subcase_id": plan["subcase_id"],
            "coverage": "DESCRIPTION_ONLY" if native else "PURE_OR_GENERATED_FD_INTENT",
            "reason": "NONNULL_WITNESS_NOT_ADMITTED" if native_producer_witness is not None
            else "MISSING_PRODUCERS" if missing else "PLAN_ONLY_NO_LAUNCH",
            "missing_witnesses": missing, "actual_native_producer": None, "actual_child_launch": None,
            "required_native_properties": list(contract.NATIVE_REQUIREMENTS.get(plan["case_id"], ())) if native else [],
            "original_H1_MOUNT_operator_publication_producers": None}


def run_generated_case(plan, fixture, lease):
    """Run only the finite internal fixture adapter, never a native/original route.

    This callable library does generated FD work only when separately qualified.
    The request string is validated but NEVER used as a source path. Source
    construction/held root/finite fixture identity select the generated leaf.
    Code/publication checks remain false; successful generated readback does
    not turn an in-memory capsule model into a public original result.
    """
    spec = _checked_plan(plan)
    contract._require(plan["subcase_id"] == "generated" and not plan["required_witness_ids"]
                      and spec["filesystem_class"] == "TMPFS_INTERFACE_ONLY")
    contract._require(type(fixture) is transport._GeneratedFixture
                      and type(lease) is transport._GeneratedChannelLease and lease.fixture is fixture
                      and fixture.spec == spec, "PRIVATE_CHANNEL_REFUSED")
    admission = transport.accept_generated_request(lease)
    try:
        observed = bf._observe_generated(fixture.root_fd, fixture.relative_parts, fixture.receipt)
        capsule = bf.finalize_capsule(admission["public_shape"], observed["scan_outcome"], observed["custody_checks"])
        readback = transport.write_and_readback_generated_result(lease, bf.capsule_bytes(capsule))
        frame = contract.frame_generated_model_branch({"model_only": True, "branch": "HELD", "capsule_model": None,
            "context_model_complete": False, "publication_model_complete": False})
        return {"schema": "cxr.s01.generated-case-report/1", "case_id": plan["case_id"],
                "model_only": True, "candidate_observation": False, "scan_outcome": observed["scan_outcome"],
                "checks_model": observed["custody_checks"], "generated_readback": readback,
                "frame_model": frame, "required_native_witnesses": None}
    except BaseException:
        lease.state = "POISONED"
        raise
