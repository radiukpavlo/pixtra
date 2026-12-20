"""Generated B CLI controls; producer privacy is distinct from argparse errors."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cxr_audit import cli
from cxr_audit.data import padchest_gr as padchest
from cxr_audit.data import release_candidate as facade
from cxr_audit.data.identity_projection import ProjectionError
from cxr_audit.data.membership_capture import MembershipCaptureError
from cxr_audit.data.release_structure import ReleaseStructureError
from cxr_audit.data.source_identity import IdentityError
from cxr_audit.data.zip_header import HeaderError
from cxr_audit.provenance import stage_start


@pytest.mark.parametrize("command", ["S01", "cohort-build"])
def test_parser_has_only_explicit_none_default_generated_B_options(command):
    parser = cli.build_parser()
    default = parser.parse_args([command])
    assert default.inspect_release_contract is default.release_contract_case is None
    args = parser.parse_args([command, "--inspect-release-contract", "synthetic_fixture",
        "--release-contract-case", "complete_three_strata", "--private-out", "/tmp/generated-private",
        "--out", "/tmp/generated-public"])
    assert args.stage_id == "S01" and args.inspect_release_contract == "synthetic_fixture"
    assert args.release_contract_case == "complete_three_strata"


def test_real_unpatched_CLI_uses_current_clean_child_and_prints_only_generated_public_result(tmp_path, capsys):
    # No no-op code check or dispatch stand-in: this is the actual clean child.
    current = stage_start.require_clean_checkout()
    private, public = tmp_path / "private", tmp_path / "public"
    exit_code = cli.main(["cohort-build", "--run-id", "generated-B-real-cli",
        "--inspect-release-contract", "synthetic_fixture", "--release-contract-case", "complete_three_strata",
        "--private-out", str(private), "--out", str(public)])
    assert exit_code == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report == json.loads((public / "report.json").read_text(encoding="utf-8"))
    assert report["code_commit"] == current["commit"]
    assert report["candidate_complete"] is True and report["accepted"] is False
    assert report["source_authenticated"] is report["read_authorized"] is report["upload_authorized"] is False
    assert report["real_input_acceptance"] == "HELD" and report["authorizing_object_count"] == "UNAVAILABLE"
    assert not captured.err
    for token in (str(private), "generated-train-study", "fixture_core", "scoliosis", "INVENTED FIXTURE"):
        assert token not in captured.out
    assert (private / "candidate.json").is_file() and (private / "descriptor.json").is_file()


def valid_options():
    return {"inspect_release_contract": "synthetic_fixture", "release_contract_case": "complete_three_strata",
            "private_out": "/tmp/generated-private", "out": "/tmp/generated-public", "run_id": "generated-B-dispatch"}


@pytest.mark.parametrize("change,reason", [
    ({"inspect_release_contract": "production"}, "B_MODE_REFUSED"),
    ({"inspect_release_contract": False}, "B_MODE_REFUSED"),
    ({"inspect_release_contract": 0}, "B_MODE_REFUSED"),
    ({"inspect_release_contract": ""}, "B_MODE_REFUSED"),
    ({"release_contract_case": None}, "B_CASE_REFUSED"),
    ({"release_contract_case": False}, "B_CASE_REFUSED"),
    ({"release_contract_case": ""}, "B_CASE_REFUSED"),
    ({"release_contract_case": "unknown"}, "B_CASE_REFUSED"),
    ({"private_out": None}, "B_OPTIONS_REFUSED"),
    ({"out": None}, "B_OPTIONS_REFUSED"),
    ({"run_root": "/tmp/generated-run"}, "B_OPTIONS_REFUSED"),
    ({"schema_only": True}, "B_OPTIONS_REFUSED"),
    ({"render_qc": True}, "B_OPTIONS_REFUSED"),
    ({"binding": "/tmp/caller-binding"}, "B_OPTIONS_REFUSED"),
    ({"unit_size": 1}, "B_OPTIONS_REFUSED"),
    ({"unknown_authority": "APPROVED"}, "B_OPTIONS_REFUSED"),
    ({"run_id": False}, "B_CODE_REFUSED"),
    ({"run_id": "../../INVENTED_PATH"}, "B_CODE_REFUSED"),
])
def test_dispatch_refuses_bad_mode_case_or_options_before_code_and_paths(monkeypatch, change, reason):
    def forbidden(*_args, **_kwargs):
        pytest.fail("bad B dispatch reached code or producer access")

    monkeypatch.setattr(padchest, "require_clean_checkout", forbidden)
    monkeypatch.setattr(facade, "inspect_release_candidate", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    options = valid_options()
    options.update(change)
    with pytest.raises(facade.GeneratedReleaseError, match="^" + reason + "$"):
        padchest.cohort_build(**options)


@pytest.mark.parametrize("orphan", [False, 0, "", "complete_three_strata"])
def test_falsey_and_truthy_orphan_new_case_do_not_fall_into_ordinary_cohort(monkeypatch, orphan):
    def forbidden(*_args, **_kwargs):
        pytest.fail("orphan case reached code or a source")

    monkeypatch.setattr(padchest, "require_clean_checkout", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(facade.GeneratedReleaseError, match="^B_MODE_REFUSED$"):
        padchest.cohort_build(release_contract_case=orphan, run_id="generated-orphan")


@pytest.mark.parametrize("legacy,error,reason", [
    ({"membership_witness": "synthetic_fixture", "witness_case": "ordered_pair"},
     MembershipCaptureError, "N4_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"inspect_zip_header": "synthetic_fixture", "header_case": "stored_lf"},
     HeaderError, "HEADER_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"inspect_source_identity": "synthetic_fixture", "identity_case": "repeated_rows"},
     IdentityError, "IDENTITY_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"inspect_release_structure": "header", "source_receipt": "/tmp/receipt", "source_receipt_sha256": "a" * 64,
      "data_root": "/tmp/generated-source"}, ReleaseStructureError, "STRUCTURE_OPTIONS_REFUSED"),
    ({"inspect_identity_projection": "synthetic_fixture", "projection_case": "unbound_repeat"},
     ProjectionError, "PROJECTION_OPTIONS_REFUSED"),
])
def test_earlier_legacy_route_keeps_its_typed_mixed_mode_precedence(monkeypatch, legacy, error, reason):
    def forbidden(*_args, **_kwargs):
        pytest.fail("mixed route reached code or input paths")

    monkeypatch.setattr(padchest, "require_clean_checkout", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    options = valid_options()
    options.update(legacy)
    with pytest.raises(error, match="^" + reason + "$"):
        padchest.cohort_build(**options)


@pytest.mark.parametrize("metadata,reason", [
    ({"source_receipt": "/tmp/generated-receipt"}, "STRUCTURE_MODE_REQUIRED"),
    ({"structure_binding": "/tmp/generated-binding"}, "STRUCTURE_MODE_REQUIRED"),
    ({"identity_case": "repeated_rows"}, "IDENTITY_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"header_case": "stored_lf"}, "HEADER_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"witness_case": "ordered_pair"}, "N4_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"projection_case": "unbound_repeat"}, "PROJECTION_MODE_REFUSED"),
])
def test_old_orphan_metadata_precedence_remains_typed_before_B(monkeypatch, metadata, reason):
    def forbidden(*_args, **_kwargs):
        pytest.fail("old orphan reached B construction/code")

    monkeypatch.setattr(padchest, "require_clean_checkout", forbidden)
    monkeypatch.setattr(facade, "inspect_release_candidate", forbidden)
    options = valid_options()
    options.update(metadata)
    with pytest.raises(PermissionError, match="^" + reason + "$"):
        padchest.cohort_build(**options)


def test_old_private_out_orphan_without_new_selector_stays_projection_mode_error(monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("old orphan reached code")

    monkeypatch.setattr(padchest, "require_clean_checkout", forbidden)
    with pytest.raises(ProjectionError, match="^PROJECTION_MODE_REFUSED$"):
        padchest.cohort_build(private_out="/tmp/generated-private", run_id="generated-old-orphan")


@pytest.mark.parametrize("arguments", [
    ["--inspect-release-contract", "production"],
    ["--inspect-release-contract", "INVENTED_ARGUMENT_CANARY"],
    ["--unknown-B-option", "INVENTED_ARGUMENT_CANARY"],
    ["--release-contract-case", "INVENTED_ARGUMENT_CANARY"],
])
def test_argparse_rejection_is_separate_and_not_claimed_to_redact_user_arguments(arguments, capsys):
    with pytest.raises(SystemExit) as error:
        cli.main(["S01", *arguments])
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert not captured.out and "error:" in captured.err
    assert "S01 cohort-build: refused:" not in captured.err
    if "INVENTED_ARGUMENT_CANARY" in arguments:
        assert "INVENTED_ARGUMENT_CANARY" in captured.err


def test_producer_boundary_uses_existing_fixed_CLI_prefix_plus_literal_code(tmp_path, monkeypatch, capsys):
    def failure(*_args, **_kwargs):
        raise OSError("INVENTED_NATIVE_PRIVATE_CANARY")

    monkeypatch.setattr(facade, "_recipe", failure)
    private, public = tmp_path / "private", tmp_path / "public"
    exit_code = cli.main(["S01", "--run-id", "generated-B-failure", "--inspect-release-contract", "synthetic_fixture",
        "--release-contract-case", "complete_three_strata", "--private-out", str(private), "--out", str(public)])
    assert exit_code == cli.EXIT_REFUSED
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "S01 cohort-build: refused: B_PRIVATE_OPERATION_REFUSED\n"
    assert "INVENTED_NATIVE_PRIVATE_CANARY" not in captured.err and str(private) not in captured.err


def test_print_failure_after_producer_return_is_not_original_native_success(tmp_path, monkeypatch):
    def failure(*_args, **_kwargs):
        raise OSError("INVENTED_STDOUT_FAILURE")

    monkeypatch.setattr(cli, "_print_result", failure)
    public = tmp_path / "public"
    with pytest.raises(OSError, match="INVENTED_STDOUT_FAILURE"):
        cli.main(["S01", "--run-id", "generated-B-stdout-failure", "--inspect-release-contract", "synthetic_fixture",
            "--release-contract-case", "complete_three_strata", "--private-out", str(tmp_path / "private"), "--out", str(public)])
    assert (public / "report.json").exists()  # A file never proves caller/terminal0.
