"""Generated B controls; source authoring status NOT_RUN.

No original/private capture, actual decoder, real caller or acceptance route.
The positive producer uses the real clean-checkout CodeExecution in the container.
"""
from __future__ import annotations

import copy
import io
import json
import os
import stat
import zipfile
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from cxr_audit.data import identity_projection as projection
from cxr_audit.data import release_candidate as facade
from cxr_audit.data import release_contract as kernel
from cxr_audit.data import release_structure as transport
from cxr_audit.data import splits
from cxr_audit.provenance import acceptance_components, stage_start
from cxr_audit.provenance.stage_start import CodeExecution

PUBLIC_KEYS = {"schema", "stage", "mode", "case", "status", "attribution", "code_commit", "candidate_complete",
    "totals", "accepted", "scientific_admission", "source_authenticated", "read_authorized", "upload_authorized",
    "real_input_acceptance", "authorizing_object_count", "normal_route"}
TOTAL_KEYS = {"master_ordinals", "raw_identity_relations", "relation_ordinal_references", "annotation_objects",
    "findings", "token_occurrences", "join_edges", "selected_heads", "unresolved_master_ordinals",
    "unresolved_annotation_objects", "unresolved_token_occurrences"}
CANARY = "INVENTED_PRIVATE_EXCEPTION_CANARY"


@pytest.fixture(scope="module")
def execution():
    # Genuine, unpatched code identity; constructor strings alone are not proof.
    current = stage_start.require_clean_checkout()
    return CodeExecution(stage="S01", run_id="generated-B-tests", code_commit=current["commit"])


def invoke(tmp_path, execution, case="complete_three_strata", suffix="one"):
    private, public = tmp_path / ("private-" + suffix), tmp_path / ("public-" + suffix)
    report = facade.inspect_release_candidate(mode="synthetic_fixture", case=case,
        private_out=private, out=public, code_execution=execution)
    return report, private, public


def refused(call, code):
    with pytest.raises(facade.GeneratedReleaseError) as error:
        call()
    assert str(error.value) == code and error.value.reason == code
    assert code in facade.REASONS and CANARY not in str(error.value)
    return error.value


def held_public(report):
    assert set(report) == PUBLIC_KEYS and set(report["totals"]) == TOTAL_KEYS
    assert report["schema"] == "cxr_audit.generated_release_facade_public/1"
    assert report["stage"] == "S01" and report["mode"] == "synthetic_fixture"
    assert report["attribution"] == "INTERNALLY_CONSTRUCTED_FIXTURE_NOT_SOURCE_AUTHORITY"
    assert report["accepted"] is report["scientific_admission"] is report["source_authenticated"] is False
    assert report["read_authorized"] is report["upload_authorized"] is False
    assert report["real_input_acceptance"] == "HELD" and report["authorizing_object_count"] == "UNAVAILABLE"
    assert report["normal_route"] == "UNBOUND_NO_SYNTAX_INFERENCE"
    assert all(type(value) is int and value >= 0 for value in report["totals"].values())


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def positive_files(private, public, report):
    assert load(public / "report.json") == report
    assert (public / "report.json").read_bytes() == (public / "report.json.pending").read_bytes()
    assert (public / "report.json").stat().st_ino == (public / "report.json.pending").stat().st_ino
    assert (public / "report.json").stat().st_nlink == 2
    for name in ("candidate", "descriptor"):
        assert (private / (name + ".json")).read_bytes() == (private / (name + ".json.pending")).read_bytes()
        assert (private / (name + ".json")).stat().st_nlink == 2
    assert load(private / "pending.json") == {"status": "INCOMPLETE_GENERATED_ATTEMPT"}
    assert not (private / "failure.json").exists() and not (public / "failure.json").exists()
    descriptor = load(private / "descriptor.json")
    assert descriptor["status"] == "GENERATED_TECHNICAL_RECORD_NOT_ADMITTED"
    assert descriptor["source_before"] == descriptor["source_after"]
    candidate_raw = (private / "candidate.json").read_bytes()
    assert descriptor["candidate"] == {"bytes": len(candidate_raw), "sha256": sha256(candidate_raw).hexdigest()}
    for role, expected in descriptor["files"].items():
        raw = (private / role).read_bytes()
        assert expected == {"bytes": len(raw), "sha256": sha256(raw).hexdigest()}


def test_real_unpatched_positive_facade_conserves_actual_generated_content_and_stays_held(tmp_path, execution):
    # First control is the successful real producer, not a mocked/no-op code gate.
    report, private, public = invoke(tmp_path, execution)
    held_public(report)
    assert report["candidate_complete"] is True
    assert report["status"] == "GENERATED_CANDIDATE_COMPLETE_NOT_ADMITTED"
    assert report["code_commit"] == stage_start.require_clean_checkout()["commit"] == execution.code_commit
    assert report["totals"] == {"master_ordinals": 12, "raw_identity_relations": 11,
        "relation_ordinal_references": 12, "annotation_objects": 11, "findings": 11,
        "token_occurrences": 11, "join_edges": 12, "selected_heads": 3,
        "unresolved_master_ordinals": 0, "unresolved_annotation_objects": 0, "unresolved_token_occurrences": 0}
    positive_files(private, public, report)
    candidate = load(private / "candidate.json")
    assert [row["ordinal"] for row in candidate["master_rows"]] == list(range(12))
    assert candidate["master_rows"][0]["fields"] == candidate["master_rows"][1]["fields"]
    assert sorted(i for row in candidate["relations"] for i in row["ordinals"]) == list(range(12))
    assert any(row["ordinals"] == [0, 1] for row in candidate["relations"])
    assert candidate["join_edges"][:2] == [[0, 0], [1, 0]]
    assert candidate["selected_heads"] == ["fixture_core", "fixture_spine", "fixture_heart"]
    assert sorted(value for _, value in candidate["validation_strata"]) == [
        "indeterminate"] * 3 + ["negative"] * 3 + ["positive"] * 3
    assignments = dict(candidate["validation_subroles"])
    assert assignments == splits.assign_validation_subroles(dict(candidate["validation_strata"]))
    assert candidate["primary_released_e2l_occurrences"] == [[0, 0, 0], [2, 0, 0]]
    assert candidate["whitelist_negative_occurrences"] == [[0, 0, 0], [1, 0, 0]]
    # The old identity layer was not semantically rebound by B.
    identity_rows = [json.loads(line) for line in (private / "rows.jsonl").read_text().splitlines()]
    assert len(identity_rows) == 12 and {row["disposition"] for row in identity_rows} == {"UNBOUND"}
    assert load(private / "input_descriptor.json")["semantic_domains"] == "UNBOUND"
    text = json.dumps(report)
    for forbidden in (str(private), "generated-train-study", "fixture_core", facade.SENTENCE, facade.LABEL,
                      "NEVER_RETAIN_GENERATED_OUTCOME_CANARY"):
        assert forbidden not in text


@pytest.mark.parametrize("case", facade.CASES[1:])
def test_all_withheld_cases_preserve_units_and_conflicts_without_admission(tmp_path, execution, case):
    report, private, public = invoke(tmp_path, execution, case)
    held_public(report)
    positive_files(private, public, report)
    assert report["candidate_complete"] is False
    assert report["status"] == "GENERATED_CANDIDATE_WITHHELD_NOT_ADMITTED"
    candidate = load(private / "candidate.json")
    assert candidate["withheld_reasons"] and len(candidate["selected_heads"]) == 3
    assert len(candidate["master_rows"]) == report["totals"]["master_ordinals"]
    assert len(candidate["annotations"]) == report["totals"]["annotation_objects"]
    assert len(candidate["tokens"]) == report["totals"]["token_occurrences"]
    if case == "unbound_semantics":
        assert candidate["index"] == [] and candidate["join_edges"] == []
        assert {state for _, state in candidate["master_join"]} == {"UNBOUND_JOIN"}
        assert len(candidate["master_rows"]) == 12 and len(candidate["annotations"]) == 11
    elif case == "declared_multi_image":
        assert len(candidate["master_rows"]) == 13 and len(candidate["annotations"]) == 12
        assert len(candidate["join_edges"]) == 13 and candidate["index"] == []
        assert candidate["legacy_compatibility"] == "LEGACY_INDEX_CARDINALITY_UNSUPPORTED"
    else:
        assert len(candidate["master_rows"]) == len(candidate["annotations"]) == 12
        assert len(candidate["join_edges"]) == 14
        master_states = dict(candidate["master_join"])
        annotation_states = dict(candidate["annotation_join"])
        assert master_states[0] == master_states[1] == "AMBIGUOUS"
        assert annotation_states[0] == annotation_states[11] == "AMBIGUOUS"


class Trap:
    def __getattribute__(self, _name):
        raise AssertionError("inaccessible object inspected")

    def __fspath__(self):
        raise AssertionError("inaccessible path inspected")


@pytest.mark.parametrize("mode", [None, False, 0, "", "production", "local_metadata", "real", "trap"])
def test_bad_mode_refuses_before_case_code_or_paths(mode):
    mode = Trap() if mode == "trap" else mode
    refused(lambda: facade.inspect_release_candidate(mode=mode, case=Trap(), private_out=Trap(), out=Trap(),
                                                     code_execution=Trap()), "B_MODE_REFUSED")


@pytest.mark.parametrize("case", [None, False, 0, "", "unknown", "trap"])
def test_bad_case_refuses_before_code_or_paths(case):
    case = Trap() if case == "trap" else case
    refused(lambda: facade.inspect_release_candidate(mode="synthetic_fixture", case=case,
        private_out=Trap(), out=Trap(), code_execution=Trap()), "B_CASE_REFUSED")


def test_missing_keyword_mode_is_a_prebody_type_error():
    with pytest.raises(TypeError, match="mode"):
        facade.inspect_release_candidate(case=Trap(), private_out=Trap(), out=Trap(), code_execution=Trap())


@pytest.mark.parametrize("name", ["source", "source_receipt", "data_root", "records", "annotations", "contract",
    "context", "callback", "decoder", "expected_sha256", "limits", "capability", "W"])
def test_public_api_has_no_external_data_or_authority_parameter(name):
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        facade.inspect_release_candidate(mode="production", case=Trap(), private_out=Trap(), out=Trap(),
                                          code_execution=Trap(), **{name: Trap()})


def test_unsupported_platform_refuses_without_inspecting_code_or_paths(monkeypatch):
    with monkeypatch.context() as local:
        local.setattr(facade.sys, "platform", "win32")
        refused(lambda: facade.inspect_release_candidate(mode="synthetic_fixture", case=facade.CASES[0],
            private_out=Trap(), out=Trap(), code_execution=Trap()), "B_PLATFORM_REFUSED")


@pytest.mark.parametrize("kind", ["duck", "subclass", "shadow", "stage", "run", "commit", "wrong_commit"])
def test_forged_or_incompatible_code_binding_refuses_before_normative_and_output(tmp_path, execution, monkeypatch, kind):
    class Duck:
        stage, run_id, code_commit = "S01", "fake", execution.code_commit

        def require_unchanged(self):
            pass

    class Subclass(CodeExecution):
        def require_unchanged(self):
            pass

    if kind == "duck":
        value = Duck()
    elif kind == "subclass":
        value = Subclass(stage="S01", run_id="fake", code_commit=execution.code_commit)
    elif kind == "shadow":
        value = replace(execution)
        object.__setattr__(value, "require_unchanged", lambda: None)
    else:
        changes = {"stage": {"stage": "S02"}, "run": {"run_id": "../PRIVATE"},
                   "commit": {"code_commit": "APPROVED"}, "wrong_commit": {"code_commit": "0" * 40}}
        value = replace(execution, **changes[kind])

    def forbidden(*_args, **_kwargs):
        pytest.fail("bad code binding reached normative/output access")

    monkeypatch.setattr(facade, "_normative", forbidden)
    monkeypatch.setattr(projection, "_new_root", forbidden)
    refused(lambda: invoke(tmp_path, value), "B_CODE_REFUSED")
    assert list(tmp_path.iterdir()) == []


def test_code_anchor_ignores_config_root_override(tmp_path, execution, monkeypatch):
    monkeypatch.setenv("CXR_CONFIG_ROOT", str(tmp_path / "not-a-code-checkout"))
    report, _, _ = invoke(tmp_path, execution)
    assert report["code_commit"] == execution.code_commit and report["candidate_complete"]


@pytest.mark.parametrize("drift", ["before_references", "after_kernel", "source_finally"])
def test_real_code_guard_failure_is_sticky_at_independent_checkpoints(tmp_path, execution, monkeypatch, drift):
    original = CodeExecution.require_unchanged
    original_private = facade._private_value
    calls = []
    armed = [drift == "before_references"]

    def check(self):
        calls.append(True)
        if armed[0]:
            raise PermissionError(CANARY)
        return original(self)

    if drift == "after_kernel":
        def private_value(value):
            armed[0] = True
            return original_private(value)
        monkeypatch.setattr(facade, "_private_value", private_value)
    elif drift == "source_finally":
        source_rows = facade._source_rows

        def rows(source, profile):
            result = source_rows(source, profile)
            armed[0] = True
            return result
        monkeypatch.setattr(facade, "_source_rows", rows)
    monkeypatch.setattr(CodeExecution, "require_unchanged", check)
    error = None
    with pytest.raises(facade.GeneratedReleaseError) as observed:
        invoke(tmp_path, execution)
    error = observed.value
    assert str(error) in {"B_CODE_REFUSED", "B_CAPTURE_REFUSED"} and CANARY not in str(error)
    assert calls and not (tmp_path / "public-one" / "report.json").exists()
    if drift == "before_references":
        assert list(tmp_path.iterdir()) == []
    else:
        assert len(calls) > 3 and load(tmp_path / "public-one" / "failure.json")["status"] == "INCOMPLETE_REFUSED"


def capture_consumer(monkeypatch, transform):
    original = facade._make_consumer
    seen = {}

    def make(source, identity_held, extra, bindings, recipe, references, execution, root, identity):
        seen.update(source=source, identity_held=identity_held, extra=extra, bindings=bindings,
                    recipe=recipe, root=root)
        context, consume = original(source, identity_held, extra, bindings, recipe, references, execution, root, identity)
        seen["context"] = context
        return context, transform(context, consume, seen)

    monkeypatch.setattr(facade, "_make_consumer", make)
    return seen


@pytest.mark.parametrize("kind", ["copied", "serialized", "object", "inactive"])
def test_context_identity_is_not_a_class_serialization_or_flag(tmp_path, execution, monkeypatch, kind):
    def transform(context, consume, _seen):
        def call(_candidate):
            if kind == "copied":
                invalid = copy.copy(context)
            elif kind == "serialized":
                invalid = b'{"active":true,"mode":"synthetic_fixture"}'
            elif kind == "inactive":
                context.active = False
                invalid = context
            else:
                invalid = object()
            return consume(invalid)
        return call

    seen = capture_consumer(monkeypatch, transform)
    refused(lambda: invoke(tmp_path, execution), "B_CONTEXT_REFUSED")
    assert not seen["context"].active and not seen["source"].active
    assert seen["source"].stream.closed
    assert all(value.stream.closed for value in [*seen["identity_held"].values(), *seen["extra"].values()])
    assert not (tmp_path / "public-one" / "report.json").exists()


def test_second_consumer_use_refuses_and_first_success_closes_all_descriptors(tmp_path, execution, monkeypatch):
    def transform(context, consume, _seen):
        def call(candidate):
            result = consume(candidate)
            with pytest.raises(projection.ProjectionError, match="^PROJECTION_CONTEXT_REUSED$") as error:
                consume(context)
            assert error.value.reason == "CONTEXT_REUSED"
            return result
        return call

    seen = capture_consumer(monkeypatch, transform)
    report, _, _ = invoke(tmp_path, execution)
    assert report["candidate_complete"]
    assert not seen["context"].active and seen["source"].stream.closed
    assert all(value.stream.closed for value in [*seen["identity_held"].values(), *seen["extra"].values()])


def test_rejected_first_attempt_consumes_closure_before_kernel(tmp_path, execution, monkeypatch):
    calls = []
    real_kernel = kernel.reconcile_candidate

    def kernel_spy(*args, **kwargs):
        calls.append(True)
        return real_kernel(*args, **kwargs)

    def transform(context, consume, _seen):
        def call(_candidate):
            with pytest.raises(projection.ProjectionError, match="^PROJECTION_CONTEXT_REFUSED$") as error:
                consume(object())
            assert error.value.reason == "CONTEXT_REFUSED"
            return consume(context)
        return call

    monkeypatch.setattr(kernel, "reconcile_candidate", kernel_spy)
    capture_consumer(monkeypatch, transform)
    refused(lambda: invoke(tmp_path, execution), "B_CONTEXT_REUSED")
    assert calls == []


def test_previous_closed_context_cannot_authorize_current_call(tmp_path, execution, monkeypatch):
    previous = []

    def transform(context, consume, _seen):
        previous.append(context)
        return consume

    capture_consumer(monkeypatch, transform)
    invoke(tmp_path, execution, suffix="old")
    assert not previous[0].active
    original_make = facade._make_consumer

    def replacement(*args, **kwargs):
        context, consume = original_make(*args, **kwargs)
        return context, lambda _candidate: consume(previous[0])

    monkeypatch.setattr(facade, "_make_consumer", replacement)
    refused(lambda: invoke(tmp_path, execution, suffix="new"), "B_CONTEXT_REFUSED")


@pytest.mark.parametrize("role", ["annotations.jsonl", "contract.json", "strata.json"])
def test_extra_payload_same_size_changed_bytes_cannot_be_resealed_or_re_pinned(tmp_path, execution, monkeypatch, role):
    original = facade._bind_extras

    def bind(held, recipe, root, identity):
        value = held[role]
        raw = value.path.read_bytes()
        assert b"generated" in raw or role == "contract.json"
        changed = raw.replace(b"generated", b"fabricate", 1) if b"generated" in raw else raw.replace(b"fixture", b"forgery", 1)
        assert changed != raw and len(changed) == len(raw)
        value.path.write_bytes(changed)
        value.identity = projection._signature(os.fstat(value.stream.fileno()))
        value.digest = sha256(changed).hexdigest()
        return original(held, recipe, root, identity)

    monkeypatch.setattr(facade, "_bind_extras", bind)
    refused(lambda: invoke(tmp_path, execution), "B_PAYLOAD_REFUSED")
    assert not (tmp_path / "public-one" / "report.json").exists()


def test_identity_ledger_forged_before_existing_mac_still_requires_fresh_source_rederivation(tmp_path, execution, monkeypatch):
    original = facade._make_consumer

    def make(source, identity_held, *args):
        value = identity_held["rows.jsonl"]
        raw = value.path.read_bytes()
        changed = raw.replace(b"generated-train-study", b"fabricate-train-study", 1)
        assert len(changed) == len(raw) and changed != raw
        value.path.write_bytes(changed)
        value.identity = projection._signature(os.fstat(value.stream.fileno()))
        value.digest = sha256(changed).hexdigest()
        return original(source, identity_held, *args)

    monkeypatch.setattr(facade, "_make_consumer", make)
    refused(lambda: invoke(tmp_path, execution), "B_PAYLOAD_REFUSED")


@pytest.mark.parametrize("change", ["replace_stream", "close_stream", "replace_object", "same_count_content"])
def test_extra_descriptor_and_content_are_bound_before_consumer_use(tmp_path, execution, monkeypatch, change):
    def transform(_context, consume, seen):
        def call(candidate):
            held = seen["extra"]["annotations.jsonl"]
            if change == "replace_stream":
                with open(held.path, "rb") as replacement:
                    held.stream = replacement
                    return consume(candidate)
            if change == "close_stream":
                held.stream.close()
            elif change == "replace_object":
                seen["extra"]["annotations.jsonl"] = copy.copy(held)
            else:
                raw = held.path.read_bytes()
                held.path.write_bytes(raw.replace(b"scoliosis", b"fabricate", 1))
            return consume(candidate)
        return call

    capture_consumer(monkeypatch, transform)
    with pytest.raises(facade.GeneratedReleaseError) as error:
        invoke(tmp_path, execution)
    assert str(error.value) in {"B_CONTEXT_REFUSED", "B_PAYLOAD_REFUSED"}
    assert not (tmp_path / "public-one" / "report.json").exists()


def test_cached_source_snapshot_never_replaces_actual_same_fd_input(tmp_path, execution, monkeypatch):
    def transform(_context, consume, seen):
        def call(candidate):
            seen["source"].raw = b"INVENTED_CACHED_SOURCE_NOT_A_ZIP"
            return consume(candidate)
        return call

    capture_consumer(monkeypatch, transform)
    report, private, _ = invoke(tmp_path, execution)
    assert report["candidate_complete"]
    assert load(private / "candidate.json")["master_rows"][0]["fields"][0] == "generated-train-study"


def test_payload_tamper_after_kernel_still_blocks_final_publication(tmp_path, execution, monkeypatch):
    seen = capture_consumer(monkeypatch, lambda _context, consume, _seen: consume)
    original = facade._private_value

    def private_value(candidate):
        result = original(candidate)
        path = seen["extra"]["annotations.jsonl"].path
        path.write_bytes(path.read_bytes().replace(b"scoliosis", b"fabricate", 1))
        return result

    monkeypatch.setattr(facade, "_private_value", private_value)
    refused(lambda: invoke(tmp_path, execution), "B_PAYLOAD_REFUSED")
    assert not (tmp_path / "public-one" / "report.json").exists()
    assert (tmp_path / "private-one" / "candidate.json").exists()
    assert seen["source"].stream.closed and not seen["context"].active


@pytest.mark.parametrize("change", ["bytes", "replace_path", "hardlink"])
def test_actual_source_fd_path_and_link_identity_are_rechecked(tmp_path, execution, monkeypatch, change):
    def transform(_context, consume, seen):
        def call(candidate):
            source = seen["source"]
            if change == "bytes":
                raw = bytearray(source.path.read_bytes())
                raw[20] ^= 1
                source.path.write_bytes(raw)
            elif change == "replace_path":
                other = source.path.with_name("replacement.zip")
                other.write_bytes(source.path.read_bytes())
                os.replace(other, source.path)
            else:
                os.link(source.path, source.path.with_name("extra-link.zip"))
            return consume(candidate)
        return call

    seen = capture_consumer(monkeypatch, transform)
    refused(lambda: invoke(tmp_path, execution), "B_CAPTURE_REFUSED")
    assert seen["source"].stream.closed and not seen["context"].active


def test_kernel_failure_still_checks_source_and_genuine_code_in_finally(tmp_path, execution, monkeypatch):
    calls = []
    recheck, code = transport._CapturedSource.recheck, CodeExecution.require_unchanged

    def source_check(self):
        calls.append("source")
        return recheck(self)

    def code_check(self):
        calls.append("code")
        return code(self)

    def broken(*_args, **_kwargs):
        calls.append("kernel")
        raise kernel.KernelError(CANARY)

    monkeypatch.setattr(transport._CapturedSource, "recheck", source_check)
    monkeypatch.setattr(CodeExecution, "require_unchanged", code_check)
    monkeypatch.setattr(kernel, "reconcile_candidate", broken)
    refused(lambda: invoke(tmp_path, execution), "B_KERNEL_REFUSED")
    after = calls[calls.index("kernel") + 1:]
    assert "source" in after and "code" in after and after[-1] == "code"


@pytest.mark.parametrize("role", list(facade.REFERENCES))
def test_wrong_public_normative_pin_refuses_before_any_fixture_root(tmp_path, execution, monkeypatch, role):
    name, size, _ = facade.REFERENCES[role]
    monkeypatch.setitem(facade.REFERENCES, role, (name, size, "0" * 64))
    refused(lambda: invoke(tmp_path, execution), "B_PAYLOAD_REFUSED")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("raw,code", [(b"[" * 9 + b"0" + b"]" * 9, "B_LIMIT_REFUSED"),
    (b"]", "B_PAYLOAD_REFUSED"), (b'{"a":1,"a":2}', "B_PAYLOAD_REFUSED"),
    (b'{"a":NaN}', "B_PAYLOAD_REFUSED"), (b"\xff", "B_PAYLOAD_REFUSED"),
    (b'{"a":', "B_PAYLOAD_REFUSED")])
def test_private_generated_json_is_bounded_strict_and_typed(raw, code):
    refused(lambda: facade._decode(raw, 65536), code)


def test_deep_private_json_cannot_reach_parser(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("overdepth input reached JSON parser")

    monkeypatch.setattr(facade.json, "loads", forbidden)
    refused(lambda: facade._decode(b'{"a":' * 1000, 65536), "B_LIMIT_REFUSED")


@pytest.mark.parametrize("cap", [1, 2, 7, 8])
def test_output_byte_cap_refuses_before_overcap_extension(cap):
    value = {"x": "12345"}
    refused(lambda: facade._encode(value, cap), "B_LIMIT_REFUSED")
    raw = facade._encode(value, 128)
    assert facade._encode(value, len(raw)) == raw
    refused(lambda: facade._encode(value, len(raw) - 1), "B_LIMIT_REFUSED")


def test_annotation_concat_bound_stops_before_retaining_overcap_output():
    assert facade._concat([b"1234", b"5678"], 8) == b"12345678"
    seen = []

    def chunks():
        for block in (b"1234", b"56789", b"MUST_NOT_CONSUME"):
            seen.append(block)
            yield block

    refused(lambda: facade._concat(chunks(), 8), "B_LIMIT_REFUSED")
    assert seen == [b"1234", b"56789"]


def test_archive_writer_refuses_at_exact_bound_before_buffer_growth(monkeypatch):
    monkeypatch.setattr(facade, "ARCHIVE_BYTES", 8)
    with facade._ArchiveBuffer() as stream:
        assert stream.write(b"12345678") == 8
        refused(lambda: stream.write(b"9"), "B_LIMIT_REFUSED")
        assert stream.getvalue() == b"12345678" and stream.tell() == 8


@pytest.mark.parametrize("kind", ["master", "annotations", "findings", "tokens", "edges"])
def test_independent_unit_limits_refuse_before_kernel_retention(kind):
    records = [{"ordinal": 0}]
    annotations = [{"findings": [{"tokens": []}]}]
    if kind == "master":
        records *= facade.MAX_MASTER + 1
    elif kind == "annotations":
        annotations *= facade.MAX_ANNOTATIONS + 1
    elif kind == "findings":
        annotations[0]["findings"] *= facade.MAX_FINDINGS + 1
    elif kind == "tokens":
        annotations[0]["findings"][0]["tokens"] = [None] * (facade.MAX_TOKENS + 1)
    else:
        # The two declared list bounds already imply <=4096 possible edges.
        assert facade.MAX_MASTER * facade.MAX_ANNOTATIONS == facade.MAX_EDGES
        records *= facade.MAX_MASTER + 1
        annotations *= facade.MAX_ANNOTATIONS
    refused(lambda: facade._model_limits(records, annotations), "B_LIMIT_REFUSED")


def test_exact_unit_caps_are_admitted_by_the_engineering_bound_check():
    records = [{"ordinal": index} for index in range(64)]
    annotations = [{"ordinal": index, "findings": [{"tokens": [{}, {}, {}, {}]} for _ in range(4)]}
                   for index in range(64)]
    assert len(records) == len(annotations) == 64
    assert sum(len(item["findings"]) for item in annotations) == 256
    assert sum(len(finding["tokens"]) for item in annotations for finding in item["findings"]) == 1024
    assert len(records) * len(annotations) == 4096
    # This tests the independent size guard, not semantic admission of these placeholders.
    assert facade._model_limits(records, annotations) is None


@pytest.mark.parametrize("flaw", ["bad_zip", "invalid_utf8", "duplicate_member", "wrong_width"])
def test_malformed_generated_archive_refuses_privately_with_source_finally(tmp_path, execution, monkeypatch, flaw):
    real_recipe = facade._recipe
    observations = []
    recheck = transport._CapturedSource.recheck

    def checked(self):
        observations.append(True)
        return recheck(self)

    def malformed(case, references):
        recipe = real_recipe(case, references)
        if flaw == "bad_zip":
            raw = CANARY.encode()
        else:
            columns = b"StudyID,ImageID,PatientID,split,Unselected\n"
            payload = columns + (b"\xff,a,b,c,d\n" if flaw == "invalid_utf8" else b"a,b\n")
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                archive.writestr("generated.csv", payload)
                if flaw == "duplicate_member":
                    archive.writestr("generated.csv", payload)
            raw = buffer.getvalue()
        receipt = {**recipe.profile.receipt, "bytes": len(raw), "sha256": sha256(raw).hexdigest()}
        profile = replace(recipe.profile, receipt=receipt)
        if flaw != "bad_zip":
            profile = replace(profile, member_bytes=len(payload))
        return replace(recipe, archive=raw, profile=profile)

    monkeypatch.setattr(facade, "_recipe", malformed)
    monkeypatch.setattr(transport._CapturedSource, "recheck", checked)
    with pytest.raises(facade.GeneratedReleaseError) as error:
        invoke(tmp_path, execution)
    assert str(error.value) in facade.REASONS and CANARY not in str(error.value)
    assert observations and not (tmp_path / "public-one" / "report.json").exists()


@pytest.mark.parametrize("which", ["private", "public", "source"])
def test_existing_roots_never_grant_ownership_or_failure_writes(tmp_path, execution, which):
    private, public = tmp_path / "private-one", tmp_path / "public-one"
    target = {"private": private, "public": public, "source": private.with_name(private.name + ".source")}[which]
    target.mkdir()
    sentinel = target / "unowned.txt"
    sentinel.write_text(CANARY)
    refused(lambda: invoke(tmp_path, execution), "B_OUTPUT_EXISTS")
    assert list(target.iterdir()) == [sentinel] and sentinel.read_text() == CANARY


def test_failed_mkdir_does_not_mark_unknown_directory_owned(tmp_path, execution, monkeypatch):
    real_mkdir = Path.mkdir
    target = tmp_path / "private-one"

    def fail(self, *args, **kwargs):
        if self == target:
            real_mkdir(self, *args, **kwargs)
            (self / "unowned.txt").write_text(CANARY)
            raise OSError(CANARY)
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", fail)
    refused(lambda: invoke(tmp_path, execution), "B_PRIVATE_OPERATION_REFUSED")
    assert sorted(path.name for path in target.iterdir()) == ["unowned.txt"]
    assert not (tmp_path / "public-one").exists()


def test_replaced_owned_directory_is_not_given_failure_write_authority(tmp_path, execution, monkeypatch):
    original = facade._own_root
    private = tmp_path / "private-one"

    def own(path, owned):
        identity = original(path, owned)
        if path == private:
            retained = tmp_path / "retained-original-private"
            assert path.parent == retained.parent == tmp_path
            path.rename(retained)
            path.mkdir()
            (path / "unowned.txt").write_text(CANARY)
        return identity

    monkeypatch.setattr(facade, "_own_root", own)
    refused(lambda: invoke(tmp_path, execution), "B_PRIVATE_OPERATION_REFUSED")
    assert sorted(path.name for path in private.iterdir()) == ["unowned.txt"]
    assert (private / "unowned.txt").read_text() == CANARY
    assert not (tmp_path / "public-one" / "report.json").exists()


@pytest.mark.parametrize("part", ["validation_select", "validation_gate", "test", "rsna", "mimic", "sealed", "archive", "ckpt", ".git", "credentials"])
def test_forbidden_destination_components_refuse_before_owned_roots(tmp_path, execution, part):
    parent = tmp_path / part
    parent.mkdir()
    refused(lambda: facade.inspect_release_candidate(mode="synthetic_fixture", case=facade.CASES[0],
        private_out=parent / "private", out=tmp_path / "public", code_execution=execution), "B_PATH_REFUSED")
    assert list(parent.iterdir()) == [] and not (tmp_path / "public").exists()


def test_linked_private_parent_refuses_before_fixture_creation(tmp_path, execution):
    actual, alias = tmp_path / "actual", tmp_path / "alias"
    actual.mkdir()
    alias.symlink_to(actual, target_is_directory=True)
    refused(lambda: facade.inspect_release_candidate(mode="synthetic_fixture", case=facade.CASES[0],
        private_out=alias / "private", out=tmp_path / "public", code_execution=execution), "B_PATH_REFUSED")
    assert list(actual.iterdir()) == []


@pytest.mark.parametrize("relation", ["same", "public_inside_private", "private_inside_public"])
def test_overlapping_roots_refuse_without_owning_anything(tmp_path, execution, relation):
    private, public = tmp_path / "private", tmp_path / "public"
    if relation == "same":
        public = private
    elif relation == "public_inside_private":
        public = private / "child"
    else:
        private = public / "child"
    refused(lambda: facade.inspect_release_candidate(mode="synthetic_fixture", case=facade.CASES[0],
        private_out=private, out=public, code_execution=execution), "B_PATH_REFUSED")
    assert list(tmp_path.iterdir()) == []


def test_public_root_colliding_with_implicit_source_reaches_disjoint_check(tmp_path, execution, monkeypatch):
    private = tmp_path / "private"
    public = private.with_name(private.name + ".source")
    original = projection._disjoint
    observed = []

    def disjoint(*paths):
        observed.append(paths)
        return original(*paths)

    monkeypatch.setattr(projection, "_disjoint", disjoint)
    refused(lambda: facade.inspect_release_candidate(mode="synthetic_fixture", case=facade.CASES[0],
        private_out=private, out=public, code_execution=execution), "B_PATH_REFUSED")
    assert observed == [(private, public, public)]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("where", ["parent", "payload", "final_public"])
def test_strict_directory_flush_failure_is_typed_and_never_claims_success(tmp_path, execution, monkeypatch, where):
    real_sync, real_fsync = facade._sync_owned_directory, os.fsync
    armed = [False]

    def sync(path, identity):
        trigger = (where == "parent" and path == tmp_path
            or where == "payload" and path.name == "private-one" and (path / "annotations.jsonl").exists()
            or where == "final_public" and path.name == "public-one" and (path / "report.json").exists())
        armed[0] = trigger
        try:
            return real_sync(path, identity)
        finally:
            armed[0] = False

    def fsync(fd):
        if armed[0] and stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(CANARY)
        return real_fsync(fd)

    monkeypatch.setattr(facade, "_sync_owned_directory", sync)
    monkeypatch.setattr(os, "fsync", fsync)
    refused(lambda: invoke(tmp_path, execution), "B_PUBLICATION_REFUSED")
    public = tmp_path / "public-one"
    if where == "final_public":
        assert (public / "report.json").exists() and (public / "report.json.pending").exists()
        failure = load(public / "failure.json")
        assert failure["status"] == "INCOMPLETE_REFUSED"
        assert failure["reason"] == "B_PUBLICATION_REFUSED"
    else:
        assert not (public / "report.json").exists()


@pytest.mark.parametrize("fault", ["link", "existing_final", "readback"])
def test_late_publication_fault_retains_pending_ambiguous_files_and_failure(tmp_path, execution, monkeypatch, fault):
    real_link, real_read = os.link, projection._read_held
    real_publish = facade._publish

    def link(source, target, *args, **kwargs):
        if Path(target).name == "report.json" and fault == "link":
            raise OSError(CANARY)
        return real_link(source, target, *args, **kwargs)

    def read(held, *, links=1):
        if fault == "readback" and held.path.name == "report.json.pending" and links == 2:
            raise projection.ProjectionError("PAYLOAD_DRIFT")
        return real_read(held, links=links)

    def publish(root, identity, held, name):
        if fault == "existing_final" and name == "report.json":
            (root / name).write_text(CANARY)
        return real_publish(root, identity, held, name)

    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(projection, "_read_held", read)
    monkeypatch.setattr(facade, "_publish", publish)
    refused(lambda: invoke(tmp_path, execution), "B_PUBLICATION_REFUSED")
    public = tmp_path / "public-one"
    assert (public / "report.json.pending").exists()
    failure = load(public / "failure.json")
    assert set(failure) == {"schema", "stage", "status", "reason"}
    assert failure["reason"] == "B_PUBLICATION_REFUSED" and CANARY not in json.dumps(failure)
    if fault == "existing_final":
        assert (public / "report.json").read_text() == CANARY
    elif fault == "link":
        assert not (public / "report.json").exists()
    else:
        assert (public / "report.json").exists()


def test_no_source_or_code_check_is_added_after_final_publication(tmp_path, execution, monkeypatch):
    published = [False]
    code = CodeExecution.require_unchanged
    source = transport._CapturedSource.recheck
    publish = facade._publish

    def check(self):
        assert not published[0]
        return code(self)

    def recheck(self):
        assert not published[0]
        return source(self)

    def final(root, identity, held, name):
        result = publish(root, identity, held, name)
        if name == "report.json":
            published[0] = True
        return result

    monkeypatch.setattr(CodeExecution, "require_unchanged", check)
    monkeypatch.setattr(transport._CapturedSource, "recheck", recheck)
    monkeypatch.setattr(facade, "_publish", final)
    invoke(tmp_path, execution)
    assert published[0]


def test_native_exception_and_diagnostic_failure_do_not_escape_fixed_producer_boundary(tmp_path, execution, monkeypatch):
    original_write = facade._write

    def write(root, identity, name, raw, cap, stack):
        if name in {"candidate.json.pending", "failure.json"}:
            raise OSError(CANARY)
        return original_write(root, identity, name, raw, cap, stack)

    monkeypatch.setattr(facade, "_write", write)
    error = refused(lambda: invoke(tmp_path, execution), "B_PRIVATE_OPERATION_REFUSED")
    assert error.__cause__ is None and error.__suppress_context__ is True
    assert not (tmp_path / "public-one" / "report.json").exists()
    assert (tmp_path / "private-one" / "pending.json").exists()


def test_diagnostic_failure_does_not_replace_a_different_original_typed_reason(tmp_path, execution, monkeypatch):
    original = facade._write
    seen = []

    def write(root, identity, name, raw, cap, stack):
        if name == "candidate.json.pending":
            seen.append("original_limit")
            raise facade.GeneratedReleaseError("B_LIMIT_REFUSED")
        if name == "failure.json":
            seen.append("diagnostic_native")
            raise OSError(CANARY)
        return original(root, identity, name, raw, cap, stack)

    monkeypatch.setattr(facade, "_write", write)
    error = refused(lambda: invoke(tmp_path, execution), "B_LIMIT_REFUSED")
    assert seen == ["original_limit", "diagnostic_native", "diagnostic_native"]
    assert error.__cause__ is None and error.__suppress_context__ is True
    assert not (tmp_path / "public-one" / "report.json").exists()


def test_public_schema_has_distinct_units_and_never_becomes_real_input_acceptance(tmp_path, execution):
    report, private, _ = invoke(tmp_path, execution)
    held_public(report)
    assert report["totals"]["master_ordinals"] != report["totals"]["annotation_objects"]
    assert report["totals"]["master_ordinals"] == report["totals"]["relation_ordinal_references"]
    assert "authorizing_object_count" not in load(private / "candidate.json")["master_rows"][0]
    with pytest.raises(acceptance_components.ComponentInspectionError, match="Real input admission is blocked"):
        acceptance_components.require_real_input_acceptance()
