"""Generated-only N4 provenance, exact membership, bounded snapshots and CLI refusal."""
import copy
import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from cxr_audit import cli, stages
from cxr_audit.data import membership_capture as n4
from cxr_audit.data import padchest_gr
from cxr_audit.provenance import membership_witness as wire
from cxr_audit.provenance.acceptance_components import (
    ComponentInspectionError,
    _training_path,
)


@pytest.fixture
def captures(tmp_path):
    return n4._fixture(tmp_path, "ordered_pair")


def rewrite(path, doc):
    path.write_bytes(n4._json_bytes(doc))


def change_capture(descriptor, role, change):
    doc = json.loads(descriptor.read_bytes())
    path = descriptor.parent / doc[role]["path"]
    capture = json.loads(path.read_bytes())
    change(capture)
    rewrite(path, capture)
    doc[role].update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size)
    if role == "split_capture":
        provenance = descriptor.parent / doc["provenance_capture"]["path"]
        p = json.loads(provenance.read_bytes())
        p["split_capture_sha256"] = doc[role]["sha256"]
        rewrite(provenance, p)
        doc["provenance_capture"].update(sha256=hashlib.sha256(provenance.read_bytes()).hexdigest(),
                                         bytes=provenance.stat().st_size)
    rewrite(descriptor, doc)


def test_imports_the_reviewed_codec_without_local_fallback():
    assert n4.parse_witness is wire.parse_witness
    assert n4.canonical_witness_bytes is wire.canonical_witness_bytes
    assert n4.WITNESS_LIMITS is wire.WITNESS_LIMITS


def test_fixed_independent_expected_mapping_and_exact_input_bytes(captures):
    path, expected = captures
    encoded, snapshot = n4._produce_from_capture(path, expected)
    parsed = wire.parse_witness(encoded)
    assert parsed.member_keys == ("padchest_gr/synthetic-B", "padchest_gr/synthetic-A")
    d = parsed.document
    assert len(d) == 10
    assert d["scope"] == {"dataset": "padchest_gr", "partition": "validation_select", "purpose": "membership_only"}
    assert d["member_identity_domain"] == "cxr_audit.s01.meta.sample_id/padchest_gr"
    assert d["source_release_identity"] == {"dataset": "padchest_gr", "release_id": "synthetic-release-v1"}
    assert d["recipe_config_identities"] == {"preprocessing_sha256": "1" * 64, "adapter_sha256": "2" * 64,
                                             "cohort_config_sha256": "3" * 64, "split_config_sha256": "4" * 64}
    for role, field, identity in (("split_capture", "s01_split_assignment", "assignment_identity"),
                                 ("provenance_capture", "source_owner_provenance", "capture_identity")):
        raw = (path.parent / (role + ".json")).read_bytes()
        assert d[field]["sha256"] == hashlib.sha256(raw).hexdigest()
        assert d[field]["bytes"] == len(raw)
        assert d[field][identity] == ("synthetic-split-v1" if role == "split_capture" else "synthetic-owner-v1")
    assert d["source_owner_provenance"]["attribution"] == "synthetic_source_owner_attribution_only"
    assert d["members"] == [{"ordinal": 0, "source_member_key": "padchest_gr/synthetic-B"},
                             {"ordinal": 1, "source_member_key": "padchest_gr/synthetic-A"}]
    assert len(snapshot.files) == 3
    assert all(set(member) == {"ordinal", "source_member_key"} for member in d["members"])


def test_opaque_unicode_keys_never_become_paths_or_normalized(tmp_path):
    descriptor, expected = n4._fixture(tmp_path, "opaque_unicode")
    encoded, _ = n4._produce_from_capture(descriptor, expected)
    assert wire.parse_witness(encoded).member_keys == (
        "padchest_gr/ Synthetic/../é ", "padchest_gr/ Synthetic/../e\u0301 ")
    assert not (tmp_path / "é ").exists()


@pytest.mark.parametrize("role,field", [(role, field) for role, fields in (
    ("split_capture", ("schema", "mode", "scope", "source_release_identity", "assignment_identity",
                       "member_identity_domain", "member_count", "members")),
    ("provenance_capture", ("schema", "mode", "scope", "source_release_identity", "capture_identity",
                            "split_capture_sha256", "recipe_config_identities", "attribution"))) for field in fields])
@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_exact_capture_fields_both_directions(captures, role, field, mutation):
    path, expected = captures
    def change(doc):
        if mutation == "missing":
            doc.pop(field)
        else:
            doc["labels"] = ["PRIVATE_GENERATED_SENTINEL"]
    change_capture(path, role, change)
    with pytest.raises(n4.MembershipCaptureError):
        n4._produce_from_capture(path, expected)


@pytest.mark.parametrize("role,field,value", [
    ("split_capture", "assignment_identity", "different"),
    ("split_capture", "source_release_identity", {"dataset": "padchest_gr", "release_id": "other"}),
    ("split_capture", "member_identity_domain", "ImageID"),
    ("split_capture", "scope", "padchest_gr/validation_select"),
    ("split_capture", "mode", "production"),
    ("split_capture", "member_count", True), ("split_capture", "member_count", 1.0),
    ("provenance_capture", "capture_identity", "different"),
    ("provenance_capture", "source_release_identity", {"dataset": "padchest_gr", "release_id": "other"}),
    ("provenance_capture", "recipe_config_identities", {"preprocessing_sha256": "a" * 64}),
    ("provenance_capture", "split_capture_sha256", "0" * 64),
    ("provenance_capture", "attribution", "approved"),
])
def test_recomputed_capture_hashes_do_not_replace_independent_expectations(captures, role, field, value):
    path, expected = captures
    change_capture(path, role, lambda d: d.update({field: value}))
    with pytest.raises((n4.MembershipCaptureError, wire.WitnessError)):
        n4._produce_from_capture(path, expected)


@pytest.mark.parametrize("mutation", ["omit", "extra", "reorder", "duplicate", "alias", "case", "space", "ordinal"])
def test_membership_exactness_not_just_internal_consistency(captures, mutation):
    path, expected = captures
    def change(d):
        members = d["members"]
        if mutation == "omit": members.pop()
        elif mutation == "extra": members.append({"ordinal": 2, "source_member_key": "padchest_gr/extra"})
        elif mutation == "reorder": members.reverse()
        elif mutation == "duplicate": members[1] = copy.deepcopy(members[0])
        elif mutation == "alias": members[0]["source_member_key"] = "synthetic-B"
        elif mutation == "case": members[0]["source_member_key"] = "padchest_gr/Synthetic-B"
        elif mutation == "space": members[0]["source_member_key"] += " "
        elif mutation == "ordinal": members[0]["ordinal"] = True
        if mutation != "ordinal":
            for i, member in enumerate(members): member["ordinal"] = i
        d["member_count"] = len(members)
    change_capture(path, "split_capture", change)
    with pytest.raises((n4.MembershipCaptureError, wire.WitnessError)):
        n4._produce_from_capture(path, expected)


def test_descriptor_expectation_replacement_refuses(captures):
    path, expected = captures
    doc = json.loads(path.read_bytes())
    doc["expected"]["capture_identity"] = "forged"
    rewrite(path, doc)
    with pytest.raises(n4.MembershipCaptureError):
        n4._produce_from_capture(path, expected)


@pytest.mark.parametrize("role", ["split_capture", "provenance_capture"])
@pytest.mark.parametrize("change", ["missing", "path", "bool_size", "zero_size", "oversize", "extra", "sha"])
def test_all_reference_shapes_bounds_validated_before_referenced_io(captures, monkeypatch, role, change):
    path, expected = captures
    doc = json.loads(path.read_bytes())
    if change == "missing": doc.pop(role)
    elif change == "path": doc[role]["path"] = "../private.json"
    elif change == "bool_size": doc[role]["bytes"] = True
    elif change == "zero_size": doc[role]["bytes"] = 0
    elif change == "oversize": doc[role]["bytes"] = wire.WITNESS_LIMITS.max_metadata_input_bytes + 1
    elif change == "extra": doc[role]["labels"] = "secret"
    elif change == "sha": doc[role]["sha256"] = "A" * 64
    rewrite(path, doc)
    original = n4._Snapshot.capture
    def capture(self, captured, *args, **kwargs):
        assert captured == path, "Referenced I/O preceded descriptor validation"
        return original(self, captured, *args, **kwargs)
    monkeypatch.setattr(n4._Snapshot, "capture", capture)
    with pytest.raises(n4.MembershipCaptureError):
        n4._produce_from_capture(path, expected)


@pytest.mark.parametrize("target", ["capture.json", "split_capture.json", "provenance_capture.json"])
def test_missing_capture_is_pending(captures, target):
    path, expected = captures
    (path.parent / target).unlink()
    with pytest.raises(n4.MembershipCaptureError, match=n4.PENDING):
        n4._produce_from_capture(path, expected)


@pytest.mark.parametrize("target", ["split_capture.json", "provenance_capture.json"])
def test_changed_bytes_refuse_without_repair(captures, target):
    path, expected = captures
    file = path.parent / target
    before = file.read_bytes() + b" "
    file.write_bytes(before)
    with pytest.raises(n4.MembershipCaptureError):
        n4._produce_from_capture(path, expected)
    assert file.read_bytes() == before


@pytest.mark.parametrize("payload", [b'{"schema":1,"schema":2}\n', b'{"a":1.0}\n', b'{"a":NaN}\n',
                                     b'{"a":' + b'9' * 5000 + b'}\n', b'\xff', b'{}',
                                     b'[' * 25 + b'0' + b']' * 25])
def test_strict_capture_decoder(payload):
    with pytest.raises(n4.MembershipCaptureError):
        n4._metadata(payload)


@pytest.mark.parametrize("kind", ["file_symlink", "parent_symlink", "hardlink", "directory"])
def test_link_and_nonregular_routes_refuse(captures, kind, tmp_path):
    path, expected = captures
    split = tmp_path / "split_capture.json"
    if kind == "parent_symlink":
        linked = tmp_path / "linked"
        linked.symlink_to(tmp_path, target_is_directory=True)
        path = linked / path.name
    else:
        saved = split.read_bytes()
        split.unlink()
        if kind == "directory": split.mkdir()
        else:
            target = tmp_path / "saved.json"
            target.write_bytes(saved)
            if kind == "file_symlink": split.symlink_to(target)
            else: split.hardlink_to(target)
    with pytest.raises(n4.MembershipCaptureError):
        n4._produce_from_capture(path, expected)


def test_rechecks_refuse_input_drift(captures):
    path, expected = captures
    _, snapshot = n4._produce_from_capture(path, expected)
    split = path.parent / "split_capture.json"
    split.write_bytes(split.read_bytes().replace(b"synthetic-B", b"synthetic-C"))
    with pytest.raises(n4.MembershipCaptureError):
        snapshot.verify()


def test_shared_bounds_reach_producer_with_positive_controls(captures, monkeypatch):
    path, expected = captures
    n4._produce_from_capture(path, expected)
    for field, bound in (("max_descriptor_bytes", path.stat().st_size - 1),
                         ("max_metadata_input_bytes", 1), ("max_total_input_bytes", 1),
                         ("max_provenance_refs", 1)):
        with monkeypatch.context() as m:
            m.setattr(n4, "WITNESS_LIMITS", replace(wire.WITNESS_LIMITS, **{field: bound}))
            with pytest.raises(n4.MembershipCaptureError):
                n4._produce_from_capture(path, expected)


def test_train_firewall_still_refuses_validation_metadata(tmp_path):
    with pytest.raises(ComponentInspectionError):
        _training_path(tmp_path / "validation_select" / "split_capture.json")
    allowed = tmp_path / "validation_select"
    allowed.mkdir()
    path, expected = n4._fixture(allowed, "ordered_pair")
    n4._produce_from_capture(path, expected)


def no_io(*args, **kwargs):
    raise AssertionError("I/O is forbidden before production refusal")


def test_production_refuses_before_path_or_clean_checkout(monkeypatch):
    monkeypatch.setattr(n4, "_path", no_io)
    monkeypatch.setattr(padchest_gr, "require_clean_checkout", no_io)
    monkeypatch.setattr(padchest_gr, "Path", no_io)
    with pytest.raises(n4.MembershipCaptureError, match=n4.PENDING):
        padchest_gr.cohort_build(membership_witness="production", out="PRIVATE_GENERATED_SENTINEL")
    with pytest.raises(n4.MembershipCaptureError, match=n4.PENDING):
        n4.produce_membership_witness(mode="production", out=object())


@pytest.mark.parametrize("option,value", [
    (opt.name.replace("-", "_"), True if opt.type == "flag" else opt.default + 1 if opt.type == "int" else "private")
    for opt in stages.get_stage("S01").options if opt.name not in {"membership-witness", "witness-case", "out"}
] + [("run_root", "private"), ("unregistered_input", "private")])
def test_fixture_cannot_enable_caller_input_route(monkeypatch, option, value):
    monkeypatch.setattr(padchest_gr, "require_clean_checkout", no_io)
    with pytest.raises(n4.MembershipCaptureError, match="N4_GENERATED_ONLY_OPTIONS_REQUIRED"):
        padchest_gr.cohort_build(membership_witness="synthetic_fixture", witness_case="ordered_pair",
                                out="private", **{option: value})


def test_future_registered_option_is_refused_without_updating_a_deny_list(monkeypatch):
    stage = stages.get_stage("S01")
    future = replace(stage, options=(*stage.options, stages.Option("future-input", "path")))
    monkeypatch.setitem(stages.STAGE_BY_KEY, "S01", future)
    monkeypatch.setattr(padchest_gr, "require_clean_checkout", no_io)
    with pytest.raises(n4.MembershipCaptureError, match="N4_GENERATED_ONLY_OPTIONS_REQUIRED"):
        padchest_gr.cohort_build(membership_witness="synthetic_fixture", witness_case="ordered_pair",
                                out="private", future_input="private")


@pytest.mark.parametrize("name", ["split_capture.json", "provenance_capture.json", "capture.json"])
@pytest.mark.parametrize("linked", [False, True])
def test_fixture_creation_is_exclusive_and_preserves_existing_bytes(tmp_path, name, linked):
    target = tmp_path / "existing.json"
    target.write_bytes(b"GENERATED_EXISTING_SENTINEL")
    path = tmp_path / name
    if linked:
        path.symlink_to(target)
    else:
        path.write_bytes(b"GENERATED_EXISTING_SENTINEL")
    with pytest.raises((OSError, n4.MembershipCaptureError)):
        n4._fixture(tmp_path, "ordered_pair")
    assert path.read_bytes() == target.read_bytes() == b"GENERATED_EXISTING_SENTINEL"


@pytest.mark.parametrize("level", ["attempts", "attempt"])
def test_attempt_directory_swap_refuses_before_fixture_writes(tmp_path, monkeypatch, level):
    out = tmp_path / "w.json"
    attempts = tmp_path / "w.json.execution"
    target = tmp_path / "redirect"
    target.mkdir()
    path_type = type(out)
    original = path_type.mkdir
    attacked = []

    def mkdir(path, *args, **kwargs):
        if (level == "attempts" and path == attempts or level == "attempt" and path.parent == attempts) and not attacked:
            attacked.append(path)
            path.symlink_to(target, target_is_directory=True)
            if level == "attempt":
                return None
        return original(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "mkdir", mkdir)
    with pytest.raises(n4.MembershipCaptureError):
        n4.produce_membership_witness(mode="synthetic_fixture", case="ordered_pair", out=out,
                                     code_execution=SimpleNamespace(require_unchanged=lambda: None))
    assert attacked and not out.exists() and not list(target.iterdir())


@pytest.mark.parametrize("function", ["canonical_witness_bytes", "parse_witness"])
def test_codec_refusal_retains_aggregate_typed_reason(tmp_path, monkeypatch, function):
    def refuse(*args, **kwargs):
        raise wire.WitnessError("PRIVATE_GENERATED_SENTINEL")
    monkeypatch.setattr(n4, function, refuse)
    with pytest.raises(n4.MembershipCaptureError, match="^N4_WITNESS_CODEC_REFUSED$"):
        n4.produce_membership_witness(mode="synthetic_fixture", case="ordered_pair", out=tmp_path / "w.json",
                                     code_execution=SimpleNamespace(require_unchanged=lambda: None))
    assert not (tmp_path / "w.json").exists()


def test_atomic_no_overwrite_and_preserved_attempt(tmp_path):
    out = tmp_path / "w.json"
    calls = []
    execution = SimpleNamespace(require_unchanged=lambda: calls.append(True))
    result = n4.produce_membership_witness(mode="synthetic_fixture", case="ordered_pair", out=out,
                                         code_execution=execution)
    assert len(calls) == 2 and result["member_count"] == 2
    assert result["witness_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert result["witness_bytes"] == len(out.read_bytes())
    staged = next(tmp_path.glob("w.json.execution/*.partial/witness.json"))
    assert (out.stat().st_dev, out.stat().st_ino) == (staged.stat().st_dev, staged.stat().st_ino)
    assert out.stat().st_nlink == staged.stat().st_nlink == 2
    before = out.read_bytes()
    with pytest.raises(n4.MembershipCaptureError):
        n4.produce_membership_witness(mode="synthetic_fixture", case="ordered_pair", out=out, code_execution=execution)
    assert out.read_bytes() == before
    assert len(list(tmp_path.glob("w.json.execution/*.partial/capture.json"))) == 1
    assert "synthetic-B" not in json.dumps(result)


def test_failed_prepublication_recheck_preserves_inputs_and_no_witness(tmp_path, monkeypatch):
    out = tmp_path / "w.json"
    original = n4._Snapshot.verify
    calls = []
    def verify(self):
        calls.append(True)
        if len(calls) == 2:
            path = next(p for p in self.files if p.name == "split_capture.json")
            path.write_bytes(path.read_bytes() + b" ")
        original(self)
    monkeypatch.setattr(n4._Snapshot, "verify", verify)
    with pytest.raises(n4.MembershipCaptureError):
        n4.produce_membership_witness(mode="synthetic_fixture", case="ordered_pair", out=out,
                                     code_execution=SimpleNamespace(require_unchanged=lambda: None))
    assert not out.exists()
    assert len(list(tmp_path.glob("w.json.execution/*.partial/capture.json"))) == 1


def tamper_witness(path, kind):
    raw = path.read_bytes()
    changed = raw.replace(b"synthetic-B", b"synthetic-C")
    assert changed != raw
    if kind == "edit":
        path.write_bytes(changed)
    elif kind in {"replace", "replace_same_bytes"}:
        path.unlink()
        path.write_bytes(raw if kind == "replace_same_bytes" else changed)
    elif kind == "symlink":
        path.unlink()
        target = path.with_name("tampered.json")
        target.write_bytes(changed)
        path.symlink_to(target)
    elif kind == "hardlink":
        path.with_name("extra-link.json").hardlink_to(path)
    elif kind == "directory":
        path.unlink()
        path.mkdir()
    elif kind == "rename_over":
        replacement = path.with_name("replacement.json")
        replacement.write_bytes(changed)
        replacement.replace(path)
    return raw


@pytest.mark.parametrize("hook", ["input_recheck", "code_recheck"])
@pytest.mark.parametrize("kind", ["edit", "replace", "rename_over", "replace_same_bytes", "symlink", "hardlink", "directory"])
def test_staged_witness_tamper_during_callbacks_refuses(tmp_path, monkeypatch, hook, kind):
    out = tmp_path / "w.json"
    calls = []
    original = n4._Snapshot.verify

    def intervene():
        staged = next(tmp_path.glob("w.json.execution/*.partial/witness.json"))
        tamper_witness(staged, kind)

    def verify(snapshot):
        calls.append(True)
        if len(calls) == 2:
            intervene()
        original(snapshot)

    def unchanged():
        calls.append(True)
        if len(calls) == 2:
            intervene()

    if hook == "input_recheck":
        monkeypatch.setattr(n4._Snapshot, "verify", verify)
    execution = SimpleNamespace(require_unchanged=unchanged if hook == "code_recheck" else lambda: None)
    with pytest.raises(n4.MembershipCaptureError):
        n4.produce_membership_witness(mode="synthetic_fixture", case="ordered_pair", out=out,
                                     code_execution=execution)
    assert not out.exists()
    staged = next(tmp_path.glob("w.json.execution/*.partial/witness.json"))
    assert staged.is_symlink() if kind == "symlink" else staged.exists()
    assert len(list(tmp_path.glob("w.json.execution/*.partial/capture.json"))) == 1
    if kind in {"edit", "replace"}:
        assert b"synthetic-C" in staged.read_bytes()  # refused bytes retained, never repaired


@pytest.mark.parametrize("timing", ["before_link", "after_link"])
@pytest.mark.parametrize("kind", ["edit", "replace", "replace_same_bytes"])
def test_actual_published_inode_and_bytes_checked_after_link(tmp_path, monkeypatch, timing, kind):
    out = tmp_path / "w.json"
    original = n4.os.link
    attacked = []

    def link(source, destination):
        if timing == "before_link":
            tamper_witness(source, kind)
        original(source, destination)
        if timing == "after_link":
            tamper_witness(destination, kind)
        attacked.append(destination.read_bytes())

    monkeypatch.setattr(n4.os, "link", link)
    with pytest.raises(n4.MembershipCaptureError, match="N4_WITNESS_PUBLICATION_DRIFT"):
        n4.produce_membership_witness(mode="synthetic_fixture", case="ordered_pair", out=out,
                                     code_execution=SimpleNamespace(require_unchanged=lambda: None))
    assert out.read_bytes() == attacked[0]  # refusal preserves published evidence, never deletes it
    assert len(list(tmp_path.glob("w.json.execution/*.partial/capture.json"))) == 1


def test_output_created_during_recheck_is_never_overwritten(tmp_path):
    out = tmp_path / "w.json"
    calls = []

    def unchanged():
        calls.append(True)
        if len(calls) == 2:
            out.write_bytes(b"GENERATED_EXISTING_OUTPUT")

    with pytest.raises(n4.MembershipCaptureError):
        n4.produce_membership_witness(mode="synthetic_fixture", case="ordered_pair", out=out,
                                     code_execution=SimpleNamespace(require_unchanged=unchanged))
    assert out.read_bytes() == b"GENERATED_EXISTING_OUTPUT"
    assert len(list(tmp_path.glob("w.json.execution/*.partial/witness.json"))) == 1


@pytest.mark.parametrize("case", n4.FIXTURE_CASES)
def test_single_cli_generates_local_witness_without_input_file(tmp_path, capsys, case):
    out = tmp_path / "w.json"
    assert cli.main(["S01", "--run-id", "synthetic-n4", "--membership-witness", "synthetic_fixture",
                     "--witness-case", case, "--out", str(out)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "N4_SYNTHETIC_COMPONENT_ONLY"
    assert result["member_count"] == 2
    assert not result["analysis_eligible"] and not result["read_authorized"] and not result["upload_authorized"]
    assert "padchest_gr/" not in json.dumps(result) and str(tmp_path) not in json.dumps(result)
    assert wire.parse_witness(out.read_bytes()).sha256 == result["witness_sha256"]


def test_cli_production_error_is_aggregate_only(capsys):
    assert cli.main(["S01", "--membership-witness", "production", "--out", "PRIVATE_GENERATED_SENTINEL"]) == 4
    output = capsys.readouterr()
    assert n4.PENDING in output.err and "PRIVATE_GENERATED_SENTINEL" not in output.err
    assert not output.out


def test_cli_has_no_capture_file_option():
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(["S01", "--membership-witness", "synthetic_fixture", "--capture", "private"])
    assert error.value.code == 2
