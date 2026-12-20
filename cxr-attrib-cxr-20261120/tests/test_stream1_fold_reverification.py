"""Synthetic comparison receipt recomputation; no outcome or real source access."""
import json
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from test_stream1_fold_verification import fixture, update_receipt, write_json

from cxr_audit import cli
from cxr_audit.data import fold_verification as fv
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import sha256_file


@pytest.fixture(autouse=True)
def synthetic_clean_code(monkeypatch):
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})


def prepared(tmp_path):
    args, _, saved, _, reference = fixture(tmp_path)
    previous = fv.compare_saved_folds(**args)
    verify = {**args, "comparison_receipt": args["out"], "out": tmp_path / "verified/recomputed.json"}
    return verify, previous, saved, reference


def test_recomputation_reads_only_allocation_metadata_and_never_promotes(tmp_path):
    args, previous, _, _ = prepared(tmp_path)
    original = args["comparison_receipt"].read_bytes()
    real_read = pq.ParquetFile.read
    calls = []
    def observe(self, *a, **kw):
        calls.append(kw["columns"])
        assert kw["use_pandas_metadata"] is False
        return real_read(self, *a, **kw)
    with patch.object(pq.ParquetFile, "read", observe):
        result = fv.reverify_saved_fold_receipt(**args)
    assert calls == [list(fv.COLUMNS), list(fv.REFERENCE_COLUMNS)]
    assert result["status"] == "RECOMPUTED_MATCH"
    assert result["comparison_receipt_sha256"] == sha256_file(args["comparison_receipt"])
    assert result["recomputed_comparison"]["candidate_fold_sha256"] == previous["candidate_fold_sha256"]
    assert result["analysis_eligible"] is result["upload_authorized"] is False
    assert result["full_stage_provenance_verified"] is result["original_code_identity_authenticated"] is False
    assert "historical_reference_provenance_acceptance" in result["remaining_requirements"]
    assert args["comparison_receipt"].read_bytes() == original
    printed = json.dumps(result)
    assert "padchest_gr/p" not in printed and "SYNTHETIC_SECRET" not in printed


def test_handwritten_match_with_current_hashes_cannot_hide_changed_allocations(tmp_path):
    args, previous, saved, reference = prepared(tmp_path)
    rows = saved.to_pylist()
    for row in rows[:2]:
        row["outer_fold"] = 4
    pq.write_table(pa.Table.from_pylist(rows, schema=saved.schema), args["reference_root"] / "cohort.parquet")
    update_receipt(args, reference)
    # A dishonest status writer can update all external byte hashes; actual
    # assignments and their difference counts must still be recomputed.
    previous["reference_receipt_sha256"] = sha256_file(args["reference_receipt"])
    previous["reference_allocation_sha256"] = reference["source"]["sha256"]
    write_json(args["comparison_receipt"], previous)
    original = args["comparison_receipt"].read_bytes()
    with pytest.raises(BindingError, match="differs from recomputed"):
        fv.reverify_saved_fold_receipt(**args)
    result = json.loads(args["out"].read_text())
    assert result["status"] == "FAILED" and not result["analysis_eligible"]
    assert result["recomputed_comparison"]["differences"]["patient_fold_mismatches"] == 1
    assert args["comparison_receipt"].read_bytes() == original


@pytest.mark.parametrize("field,value", [
    ("candidate_manifest_sha256", "0" * 64), ("candidate_rows", 21),
    ("candidate_patients", 10.0), ("allocation_files_modified", 0),
    ("remaining_requirements", []), ("extra_acceptance_claim", True),
])
def test_claimed_component_fields_must_equal_typed_recomputed_values(tmp_path, field, value):
    args, previous, _, _ = prepared(tmp_path)
    previous[field] = value
    write_json(args["comparison_receipt"], previous)
    with pytest.raises(BindingError, match="differs from recomputed"):
        fv.reverify_saved_fold_receipt(**args)
    assert json.loads(args["out"].read_text())["status"] == "FAILED"


@pytest.mark.parametrize("field,value", [
    ("schema", "cxr_audit.acceptance/1"), ("stage", "S03"), ("status", "ACCEPTED"),
    ("analysis_eligible", True), ("full_stage_provenance_verified", True),
])
def test_promoted_or_wrong_receipt_refuses_before_allocation_read(tmp_path, field, value):
    args, previous, _, _ = prepared(tmp_path)
    previous[field] = value
    write_json(args["comparison_receipt"], previous)
    with (patch.object(pq, "ParquetFile", side_effect=AssertionError("payload opened")),
          pytest.raises(BindingError, match="unpromoted")):
        fv.reverify_saved_fold_receipt(**args)
    assert not args["out"].exists()


@pytest.mark.parametrize("field,value", [
    ("code_commit", "unknown"), ("dirty", 0), ("stage", "S03"),
    ("recorded_utc", "2000-01-01T00:00:00Z"), ("started_utc", "2026-10-19T00:00:00"),
    ("scope", "full_provenance"), ("run_id", "../private"),
])
def test_malformed_original_code_record_refuses_before_payloads(tmp_path, field, value):
    args, previous, _, _ = prepared(tmp_path)
    previous["code_execution"][field] = value
    write_json(args["comparison_receipt"], previous)
    with (patch.object(pq, "ParquetFile", side_effect=AssertionError("payload opened")),
          pytest.raises(BindingError, match="identity")):
        fv.reverify_saved_fold_receipt(**args)
    assert not args["out"].exists()


def test_duplicate_receipt_fields_are_not_silently_discarded(tmp_path):
    args, _, _, _ = prepared(tmp_path)
    raw = args["comparison_receipt"].read_text()
    args["comparison_receipt"].write_text('{"status":"FAILED",' + raw[1:])
    with (patch.object(pq, "ParquetFile", side_effect=AssertionError("payload opened")),
          pytest.raises(BindingError)):
        fv.reverify_saved_fold_receipt(**args)
    assert not args["out"].exists()


@pytest.mark.parametrize("target", ["comparison", "candidate", "reference", "allocation"])
def test_input_drift_during_recomputation_refuses_publication(tmp_path, monkeypatch, target):
    args, _, _, _ = prepared(tmp_path)
    original = fv._read_allocations
    count = 0
    def mutate(path, **kw):
        nonlocal count
        result = original(path, **kw)
        count += 1
        if count == 2:
            changed = (args["comparison_receipt"] if target == "comparison"
                       else args["candidate_manifest"] if target == "candidate"
                       else args["reference_receipt"] if target == "reference"
                       else args["candidate_manifest"].parent / "train_allocations.parquet")
            changed.write_bytes(changed.read_bytes() + b" ")
        return result
    monkeypatch.setattr(fv, "_read_allocations", mutate)
    with pytest.raises(BindingError, match="changed"):
        fv.reverify_saved_fold_receipt(**args)
    assert not args["out"].exists()


@pytest.mark.parametrize("dirty", [True, False])
def test_verifier_code_drift_after_decode_refuses_publication(tmp_path, monkeypatch, dirty):
    args, _, _, _ = prepared(tmp_path)
    original = fv._read_allocations
    def drift(path, **kw):
        result = original(path, **kw)
        monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "b" * 40, "dirty": dirty})
        return result
    monkeypatch.setattr(fv, "_read_allocations", drift)
    with pytest.raises(PermissionError, match="SOP-05"):
        fv.reverify_saved_fold_receipt(**args)
    assert not args["out"].exists()


def test_single_cli_recomputes_existing_receipt_and_refuses_overwrite(tmp_path, capsys):
    args, _, _, _ = prepared(tmp_path)
    command = ["S01", "--run-id", "synthetic-reverification", "--verify-folds",
               "--candidate-manifest", str(args["candidate_manifest"]),
               "--comparison-receipt", str(args["comparison_receipt"]),
               "--saved-folds-receipt", str(args["reference_receipt"]),
               "--data-root", str(args["reference_root"]), "--out", str(args["out"])]
    assert cli.main(command) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "RECOMPUTED_MATCH"
    original = args["out"].read_bytes()
    assert cli.main(command) == cli.EXIT_REFUSED
    assert args["out"].read_bytes() == original
    assert "padchest_gr/p" not in capsys.readouterr().err


def test_receipt_flag_requires_comparison_mode_before_any_source(tmp_path):
    args, _, _, _ = prepared(tmp_path)
    with patch.object(pq, "ParquetFile", side_effect=AssertionError("payload opened")):
        assert cli.main(["S01", "--run-id", "synthetic-reverification", "--comparison-receipt",
                         str(args["comparison_receipt"]), "--out", str(args["out"])]) == cli.EXIT_REFUSED
    assert not args["out"].exists()

@pytest.mark.parametrize("state", [{"commit": "a" * 40, "dirty": True}, {"commit": "unknown", "dirty": False}])
def test_verifier_code_gate_precedes_receipt_and_allocation_reads(tmp_path, monkeypatch, state):
    args, _, _, _ = prepared(tmp_path)
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: state)
    with (patch.object(type(args["comparison_receipt"]), "read_bytes", side_effect=AssertionError("input opened")),
          pytest.raises(PermissionError, match="SOP-05")):
        fv.reverify_saved_fold_receipt(**args)
    assert not args["out"].exists()


def test_last_receipt_read_cannot_hide_later_allocation_drift(tmp_path, monkeypatch):
    args, _, _, _ = prepared(tmp_path)
    original = type(args["comparison_receipt"]).read_bytes
    count = 0
    def mutate(path):
        nonlocal count
        result = original(path)
        if path == args["comparison_receipt"]:
            count += 1
            if count == 2:
                allocation = args["candidate_manifest"].parent / "train_allocations.parquet"
                allocation.write_bytes(original(allocation) + b" ")
        return result
    monkeypatch.setattr(type(args["comparison_receipt"]), "read_bytes", mutate)
    with pytest.raises(BindingError, match="changed before publication"):
        fv.reverify_saved_fold_receipt(**args)
    assert not args["out"].exists()


def test_existing_interrupted_receipt_is_preserved(tmp_path):
    args, _, _, _ = prepared(tmp_path)
    pending = args["out"].with_name(f".{args['out'].name}.tmp")
    pending.parent.mkdir(parents=True)
    pending.write_bytes(b"preserved interrupted synthetic evidence")
    with pytest.raises(BindingError, match="incomplete"):
        fv.reverify_saved_fold_receipt(**args)
    assert pending.read_bytes() == b"preserved interrupted synthetic evidence"
    assert not args["out"].exists()
