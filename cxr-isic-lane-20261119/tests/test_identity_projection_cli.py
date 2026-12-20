"""Generated S01 dispatch controls; no original source access or admission."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from cxr_audit import cli
from cxr_audit.data import identity_projection as projection
from cxr_audit.data import padchest_gr as padchest
from cxr_audit.data.membership_capture import MembershipCaptureError
from cxr_audit.data.release_structure import ReleaseStructureError
from cxr_audit.data.source_identity import IdentityError
from cxr_audit.data.zip_header import HeaderError
from cxr_audit.provenance.stage_start import CodeExecution


@pytest.mark.parametrize("command", ["S01", "cohort-build"])
@pytest.mark.parametrize("mode", projection.MODES)
def test_single_cli_selects_explicit_private_capture_with_exact_options(command, mode):
    parser = cli.build_parser()
    defaults = parser.parse_args([command])
    assert defaults.inspect_identity_projection is defaults.projection_case is defaults.private_out is None
    args = parser.parse_args([command, "--inspect-identity-projection", mode,
                             "--projection-case", "unbound_repeat", "--private-out", "/tmp/generated-private",
                             "--out", "/tmp/generated-public"])
    assert args.stage_id == "S01" and args.inspect_identity_projection == mode
    assert args.projection_case == "unbound_repeat" and args.private_out == "/tmp/generated-private"


@pytest.mark.parametrize("mode", projection.MODES)
def test_dispatch_passes_only_the_isolated_contract_to_producer(monkeypatch, mode):
    seen = []
    monkeypatch.setattr(padchest, "require_clean_checkout", lambda: {"commit": "a" * 40})
    monkeypatch.setattr(projection, "inspect_identity_projection", lambda **options: seen.append(options) or {"accepted": False})
    options = {"inspect_identity_projection": mode, "private_out": "/tmp/generated-private",
               "out": "/tmp/generated-public", "run_id": "generated-dispatch"}
    if mode == "synthetic_fixture":
        options["projection_case"] = "unbound_repeat"
    else:
        options.update(source_receipt="/tmp/generated-receipt.json", source_receipt_sha256=projection.ACTUAL_RECEIPT_PIN,
                       data_root="/tmp/generated-source")
    assert padchest.cohort_build(**options) == {"accepted": False}
    assert len(seen) == 1
    forwarded = seen[0]
    assert forwarded["mode"] == mode and forwarded["private_out"] == options["private_out"]
    assert forwarded["out"] == options["out"] and set(forwarded) == {
        "mode", "case", "private_out", "out", "source_receipt", "source_receipt_sha256", "data_root", "code_execution"}
    assert isinstance(forwarded["code_execution"], CodeExecution)
    assert forwarded["code_execution"].code_commit == "a" * 40
    assert forwarded["code_execution"].run_id == "generated-dispatch"


@pytest.mark.parametrize("change,reason", [
    ({"inspect_identity_projection": "production"}, "MODE_REFUSED"),
    ({"inspect_identity_projection": False}, "MODE_REFUSED"),
    ({"private_out": None}, "OPTIONS_REFUSED"),
    ({"projection_case": None}, "OPTIONS_REFUSED"),
    ({"out": None}, "OPTIONS_REFUSED"),
    ({"run_root": "/tmp/generated-run"}, "OPTIONS_REFUSED"),
    ({"schema_only": True}, "OPTIONS_REFUSED"),
    ({"render_qc": True}, "OPTIONS_REFUSED"),
    ({"binding": "/tmp/generated-binding"}, "OPTIONS_REFUSED"),
    ({"unit_size": 1}, "OPTIONS_REFUSED"),
    ({"unknown_authority": "APPROVED"}, "OPTIONS_REFUSED"),
    ({"source_receipt": "/tmp/generated-receipt"}, "OPTIONS_REFUSED"),
    ({"data_root": "/tmp/generated-source"}, "OPTIONS_REFUSED"),
    ({"run_id": "../../PRIVATE_PATH"}, "CODE_REFUSED"),
])
def test_invalid_dispatch_options_refuse_before_any_code_or_path_access(monkeypatch, change, reason):
    def forbidden(*args, **kwargs):
        pytest.fail("Invalid options reached code, source or publication")

    monkeypatch.setattr(padchest, "require_clean_checkout", forbidden)
    monkeypatch.setattr(projection, "inspect_identity_projection", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    options = {"inspect_identity_projection": "synthetic_fixture", "projection_case": "unbound_repeat",
               "private_out": "/tmp/generated-private", "out": "/tmp/generated-public", "run_id": "generated-dispatch"}
    options.update(change)
    with pytest.raises(projection.ProjectionError, match="^PROJECTION_" + reason + "$"):
        padchest.cohort_build(**options)


@pytest.mark.parametrize("orphan", ["private_out", "projection_case"])
def test_orphan_capture_options_cannot_fall_into_ordinary_cohort(monkeypatch, orphan):
    def forbidden(*args, **kwargs):
        pytest.fail("Orphan projection option reached code or paths")

    monkeypatch.setattr(padchest, "require_clean_checkout", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(projection.ProjectionError, match="^PROJECTION_MODE_REFUSED$"):
        padchest.cohort_build(**{orphan: "generated-only"}, run_id="generated-orphan")


@pytest.mark.parametrize("legacy,error,reason", [
    ({"membership_witness": "synthetic_fixture", "witness_case": "ordered_pair"},
     MembershipCaptureError, "N4_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"inspect_zip_header": "synthetic_fixture", "header_case": "stored_lf"},
     HeaderError, "HEADER_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"inspect_source_identity": "synthetic_fixture", "identity_case": "repeated_rows"},
     IdentityError, "IDENTITY_GENERATED_ONLY_OPTIONS_REQUIRED"),
    ({"inspect_release_structure": "header", "source_receipt": "/tmp/receipt", "source_receipt_sha256": "b" * 64,
      "data_root": "/tmp/generated-source"}, ReleaseStructureError, "STRUCTURE_OPTIONS_REFUSED"),
])
def test_legacy_isolated_routes_keep_their_typed_mixed_mode_refusals(monkeypatch, legacy, error, reason):
    def forbidden(*args, **kwargs):
        pytest.fail("Mixed legacy route reached code or paths")

    monkeypatch.setattr(padchest, "require_clean_checkout", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(error, match="^" + reason + "$"):
        padchest.cohort_build(**legacy, inspect_identity_projection="synthetic_fixture", projection_case="unbound_repeat",
                             private_out="/tmp/generated-private", out="/tmp/generated-public", run_id="generated-mixed")


def test_actual_receipt_pin_refuses_before_code_lookup_or_any_input_open(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Caller repin reached code or original data")

    monkeypatch.setattr(padchest, "require_clean_checkout", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    with pytest.raises(projection.ProjectionError, match="^PROJECTION_PROFILE_REFUSED$"):
        padchest.cohort_build(inspect_identity_projection="local_metadata", source_receipt="/tmp/untrusted-receipt",
                             source_receipt_sha256="a" * 64, data_root="/tmp/generated-source", private_out="/tmp/private",
                             out="/tmp/public", run_id="generated-repin")


def test_generated_cli_emits_only_the_fixed_public_view(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(padchest, "require_clean_checkout", lambda: {"commit": "a" * 40})
    monkeypatch.setattr(CodeExecution, "require_unchanged", lambda self: None)
    private, public = tmp_path / "private", tmp_path / "public"
    assert cli.main(["S01", "--run-id", "generated-private-cli", "--inspect-identity-projection", "synthetic_fixture",
                     "--projection-case", "opaque_text", "--private-out", str(private), "--out", str(public)]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report == json.loads((public / "report.json").read_text(encoding="utf-8"))
    assert report["semantic_domains"] == "UNBOUND" and report["accepted"] is False
    assert report["totals"]["logical_records"] == 3 and report["authorizing_object_count"] == "UNAVAILABLE"
    assert str(private) not in captured.out and "../" not in captured.out and not captured.err
    assert (private / "rows.jsonl").is_file() and (private / "descriptor.json").is_file()
