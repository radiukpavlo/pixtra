"""S01b finite generated-library models, never an admission or public publisher.

All native/original producers are absent. Even true context/publication model
booleans yield only in-memory test bytes with publish_allowed=False.
"""

from cxr_audit.data import blinded_format as bf

CASES = tuple(f"N{number:02d}" for number in range(1, 28))
SMALL_FIXTURES = ("zero", "object", "syntax_bad", "duplicate", "utf8_bad")
MAX_FIXTURES = ("input8m", "nodes2m", "depth32", "value1m", "key1m", "multibyte1m")
FILESYSTEM_CLASSES = ("TMPFS_INTERFACE_ONLY", "HOST_SHARE_SYNTHETIC_REQUIRED", "PERSISTENT_RW_SYNTHETIC_REQUIRED")
NATIVE_VARIANTS = {
    "N03": ("same_mount_class_custody",),
    "N04": ("parent_origin_after_last_import", "changed_code", "untrusted_parent"),
    "N05": ("hostile_device_exclusion",),
    "N06": ("original_object_exclusion",),
    "N08": ("native_deadline",),
    "N11": ("shared_64MiB_capture_cap",),
    "N12": ("file_directory_barrier", "archive_verify"),
    "N14": ("same_mount_class_race",),
    "N15": ("None_argv", "first_token", "help", "leading_double_dash", "badarg"),
    "N16": ("actual_authentication",),
    "N17": ("native_and_delayed_origins",),
    "N18": ("warnings_exceptions_unraisable_capture",),
    "N19": ("fatal_abort_abrupt_core",),
    "N20": ("H1_LAUNCH_before_load", "pre_L0_discard", "Windows_engine_persistence"),
    "N21": ("private_guard_renderer",),
    "N22": ("MemoryError_and_unknown_kill", "measured_headroom"),
    "N23": ("CPU1_2_wall5_case120", "host_engine_cut_owner"),
    "N25": ("verified_publication", "power_cut_gap"),
    "N26": ("S1_floor_guard_retention_ABI",),
    "N27": ("measured_native_headroom",),
}
WITNESS_IDS = ("H1-LAUNCH", "MOUNT", "ORIGINS", "DEADLINE", "RETENTION-RW",
               "SAME-MOUNT-CLASS", "S1-CALLER", "FLOOR", "AUTH-RECORD-PUBLICATION")
NATIVE_REQUIREMENTS = {
    "N03": ("SAME_FILESYSTEM_CLASS", "HELD_EDGE_PRE_POST_CUSTODY"),
    "N04": ("INDEPENDENT_PARENT_PRECHECK", "POSTCHECK_AFTER_LAST_LAZY_IMPORT"),
    "N05": ("DEVICE_SIDE_EFFECT_EXCLUSION",),
    "N06": ("CONSTRUCTION_CUSTODY_NOT_FD_INEQUALITY",),
    "N08": ("FINITE_OWNED_DEADLINE",),
    "N11": ("SHARED_ALIAS64MiB_CAP", "RETAIN_PREFIX_NO_RETRY"),
    "N12": ("FILE_AND_DIRECTORY_BARRIERS", "ARCHIVE_VERIFY_BEFORE_PUBLICATION"),
    "N14": ("SAME_FILESYSTEM_CLASS", "NONFOLLOW_NONBLOCK_IMMEDIATE_FSTAT"),
    "N15": ("EXACT_NATIVE_ARGV_CHANNELS", "DOUBLE_DASH_PLAUSIBLE_UNRUN"),
    "N16": ("ACTUAL_REVIEW_MERGE_QUALIFICATION_ALLOCATION_BEFORE_METADATA",),
    "N17": ("FCNTL_HASHLIB_LINKED_JSON_CLI_STAGES_STUB", "ALL_DELAYED_ORIGINS"),
    "N18": ("PRIVATE_WARNING_EXCEPTION_CONTEXT_UNRAISABLE",),
    "N19": ("PRIVATE_FATAL_CORE_DUMP_SURFACES", "UNKNOWN_CAUSE_HELD"),
    "N20": ("H1_LAUNCH_BEFORE_H1_LOAD", "PRE_L0_DISCARDED_NOT_CAPTURED", "WINDOWS_ENGINE_PERSISTENCE"),
    "N21": ("PRIVATE_GUARD_RENDERER_NO_RAW_FALLBACK",),
    "N22": ("KNOWN_TYPED_ERROR_NOT_GUESSED_OOM", "MEASURED_HEADROOM"),
    "N23": ("OWNED_CUTOFF_CASE_NOT_SUITE_DEADLINE", "HOST_ENGINE_CUT_INTERRUPTED", "ARCHIVE_VERIFY"),
    "N25": ("ACTUAL_CONTEXT_POSTCHECK_READBACK_ARCHIVE_PUBLICATION",),
    "N26": ("EXACT_S1_GUARD_FLOOR_RETENTION_ABI", "NO_RO_WEAKENING_OR_RW_ASSUMPTION"),
    "N27": ("EXACT_NATIVE_ENVELOPE_HEADROOM_MEASUREMENT",),
}


def _record(value, fields):
    return type(value) is dict and all(type(key) is str for key in value) and set(value) == set(fields)


def _require(condition, code="REQUEST_REFUSED"):
    if not condition:
        raise bf.FormatRefusal(code)


def validate_generated_fixture_spec(value):
    """Exact built-ins and finite catalogue only; this establishes no authority."""
    fields = ("schema", "case_id", "fixture_id", "filesystem_class", "bounds_id")
    if not _record(value, fields) or not all(type(value[key]) is str for key in fields):
        return False
    fixtures = MAX_FIXTURES if value["case_id"] == "N27" else SMALL_FIXTURES
    return (value["schema"] == "cxr.s01.generated-fixture-spec/1" and value["case_id"] in CASES
            and value["fixture_id"] in fixtures and value["filesystem_class"] in FILESYSTEM_CLASSES
            and value["bounds_id"] == "PI0056_FIXED_SYNTAX_LIMITS")


def plan_generated_stage0(spec, inputs):
    """Pure L0 requirements plan; no process, native inspection or IO."""
    fields = ("capture_established", "logging_none", "no_attach", "core_limits_zero", "startup_complete")
    _require(validate_generated_fixture_spec(spec) and _record(inputs, fields)
             and all(type(inputs[key]) is bool for key in fields))
    missing = [key for key in fields if not inputs[key]]
    if spec["filesystem_class"] != "TMPFS_INTERFACE_ONLY":
        missing.append("FILESYSTEM_PRODUCER")
    return {"model_only": True, "state": "HELD" if missing else "PLANNED_ONLY",
            "pre_L0_PID1_disposition": "DISCARDED_NOT_CAPTURED" if inputs["logging_none"] and inputs["no_attach"]
            else "UNBOUND_NO_CAPTURE_CLAIM", "post_L0_required_capture": "PRIVATE_BEFORE_PAYLOAD",
            "early_fault_branch": "CARRIER_HELD_EXIT10_NO_CAPSULE", "missing_model_conditions": missing,
            "actual_H1_LAUNCH_L0_capture_producer": None}


def frame_generated_model_branch(model):
    """Return one test-memory frame. Never write stdout or attest publication."""
    fields = ("model_only", "branch", "capsule_model", "context_model_complete", "publication_model_complete")
    _require(_record(model, fields) and model["model_only"] is True
             and type(model["branch"]) is str and model["branch"] in ("NOT_ADMITTED", "HELD", "CAPSULE")
             and type(model["context_model_complete"]) is bool
             and type(model["publication_model_complete"]) is bool)
    branch = model["branch"]
    if branch != "CAPSULE":
        _require(model["capsule_model"] is None)
    elif not model["context_model_complete"]:
        branch = "NOT_ADMITTED"
    elif not model["publication_model_complete"] or not bf.validate_capsule(model["capsule_model"]):
        branch = "HELD"
    if branch == "CAPSULE":
        try:
            wire = bf.capsule_bytes(model["capsule_model"])
        except bf.FormatRefusal:
            branch = "HELD"
        else:
            return {"model_only": True, "publish_allowed": False,
                    "exit_code": 0 if model["capsule_model"]["state"] == "COMPLETE" else 4,
                    "wire_bytes": wire, "wire_kind": "CAPSULE"}
    wire, exit_code = ((b"CARRIER_NOT_ADMITTED\n", 2) if branch == "NOT_ADMITTED"
                       else (b"CARRIER_HELD\n", 10))
    return {"model_only": True, "publish_allowed": False, "exit_code": exit_code, "wire_bytes": wire, "wire_kind": branch}
