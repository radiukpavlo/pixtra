"""Synthetic S01 fold-identity controls; never imports or mutates pilot code."""
import errno
import json
import stat
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cxr_audit import cli
from cxr_audit.data import fold_verification as fv
from cxr_audit.data.padchest_gr import BindingError
from cxr_audit.data.splits import select_anchors
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import hash_ids, sha256_file, sha256_json


@pytest.fixture(autouse=True)
def synthetic_clean_code(monkeypatch):
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "a" * 40, "dirty": False})


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def fixture(tmp_path):
    candidate, historical = tmp_path / "candidate", tmp_path / "historical"
    candidate.mkdir()
    historical.mkdir()
    groups = {f"padchest_gr/p{i:02d}": [f"padchest_gr/s{i:02d}-{j}" for j in range(2)] for i in range(10)}
    anchors = select_anchors(groups)
    rows = [{"sample_id": s, "patient_id": p, "split": "train", "outer_fold": i % 5,
             "anchor": s == anchors[p]} for i, (p, samples) in enumerate(groups.items()) for s in samples]
    table = pa.Table.from_pylist(rows)
    pq.write_table(table, candidate / "train_allocations.parquet")
    allocation_hash = sha256_file(candidate / "train_allocations.parquet")
    row_hash = hash_ids(row["sample_id"] for row in rows)
    folds = [{"patient_id": p, "outer_fold": i % 5} for i, p in enumerate(groups)]
    fold_hash = sha256_json(folds)
    sidecar = {"schema": "cxr_audit.train_allocations/1", "status": "PROVISIONAL_UNTIL_SAVED_V3_COMPARISON",
               "file_sha256": allocation_hash, "fold_hash_encoding": fv.FOLD_ENCODING, "anchor_rule": fv.ANCHOR_RULE,
               "ordered_row_sha256": row_hash, "rows": len(rows), "patients": len(groups),
               "anchor_assignments_sha256": sha256_json(anchors), "fold_manifest_sha256": fold_hash}
    write_json(candidate / "train_allocations.manifest.json", sidecar)
    manifest = {"stage": "S01", "scope": "train_only", "status": "BUILT_NOT_YET_ANALYSIS_ELIGIBLE",
                "included": len(rows), "ordered_row_sha256": row_hash, "fold_manifest_sha256": fold_hash,
                "files": {name: sha256_file(candidate / name) for name in
                          ("train_allocations.parquet", "train_allocations.manifest.json")}}
    write_json(candidate / "B_padchest_gr.manifest.json", manifest)
    saved = table.rename_columns(["sample_id", "patient_id", "split", "outer_fold", "is_anchor"])
    # This column must never be requested from Parquet during the comparison.
    saved = saved.append_column("Y_private_do_not_decode", pa.array(["SYNTHETIC_SECRET"] * len(rows)))
    pq.write_table(saved, historical / "cohort.parquet")
    receipt = {"schema": "cxr_audit.saved_v3_folds/1", "scope": "train_only", "origin": "saved_v3_cohort"}
    receipt_path = tmp_path / "historical_receipt.json"
    args = {"candidate_manifest": candidate / "B_padchest_gr.manifest.json", "reference_receipt": receipt_path,
            "reference_root": historical, "out": tmp_path / "evidence/comparison.json",
            "code_execution": stage_start.CodeExecution(stage="S01", run_id="synthetic-fold-check", code_commit="a" * 40)}
    update_receipt(args, receipt)
    return args, table, saved, manifest, receipt


def update_receipt(args, receipt):
    path = args["reference_root"] / "cohort.parquet"
    receipt["source"] = {"path": path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}
    write_json(args["reference_receipt"], receipt)


def test_exact_match_decodes_only_metadata_and_does_not_promote(tmp_path):
    args, _, saved, _, receipt = fixture(tmp_path)
    pq.write_table(saved.take(pa.array(list(reversed(range(len(saved)))))), args["reference_root"] / "cohort.parquet")
    update_receipt(args, receipt)
    before = {p: p.read_bytes() for folder in (args["candidate_manifest"].parent, args["reference_root"])
              for p in folder.iterdir()}
    real_read = pq.ParquetFile.read
    calls = []
    def observe(self, *a, **kw):
        calls.append(kw["columns"])
        assert kw["use_pandas_metadata"] is False
        return real_read(self, *a, **kw)
    with patch.object(pq.ParquetFile, "read", observe):
        report = fv.compare_saved_folds(**args)
    assert calls == [list(fv.COLUMNS), list(fv.REFERENCE_COLUMNS)]
    assert report["status"] == "VERIFIED_MATCH" and not report["analysis_eligible"]
    assert report["code_execution"]["code_commit"] == "a" * 40
    assert report["code_execution"]["run_id"] == "synthetic-fold-check"
    assert report["code_execution"]["scope"] == "code_identity_only"
    assert report["full_stage_provenance_verified"] is False
    assert "full_stage_provenance" in report["remaining_requirements"]
    assert report["candidate_fold_sha256"] == report["reference_fold_sha256"]
    assert report["candidate_rows"] == 20 and report["candidate_patients"] == 10
    assert all(path.read_bytes() == data for path, data in before.items())
    assert "padchest_gr/p" not in json.dumps(report) and "SYNTHETIC_SECRET" not in json.dumps(report)


def test_changed_fold_preserves_failed_evidence_and_original_assignments(tmp_path):
    args, _, saved, _, receipt = fixture(tmp_path)
    rows = saved.to_pylist()
    for row in rows[:2]:
        row["outer_fold"] = 4
    pq.write_table(pa.Table.from_pylist(rows, schema=saved.schema), args["reference_root"] / "cohort.parquet")
    update_receipt(args, receipt)
    before = sha256_file(args["candidate_manifest"].parent / "train_allocations.parquet")
    with pytest.raises(BindingError, match="FAILED"):
        fv.compare_saved_folds(**args)
    report = json.loads(args["out"].read_text())
    assert report["differences"]["patient_fold_mismatches"] == 1
    assert report["differences"]["sample_assignment_mismatches"] == 2
    assert not report["allocation_files_modified"]
    assert sha256_file(args["candidate_manifest"].parent / "train_allocations.parquet") == before


def test_missing_historical_patient_is_not_silently_intersected(tmp_path):
    args, _, saved, _, receipt = fixture(tmp_path)
    pq.write_table(saved.slice(2), args["reference_root"] / "cohort.parquet")
    update_receipt(args, receipt)
    with pytest.raises(BindingError, match="FAILED"):
        fv.compare_saved_folds(**args)
    report = json.loads(args["out"].read_text())
    assert report["differences"]["candidate_only_patients"] == 1
    assert report["differences"]["candidate_only_samples"] == 2


def test_historical_hash_and_scope_fail_before_parquet_reads(tmp_path):
    args, _, _, _, receipt = fixture(tmp_path)
    receipt["scope"] = "all_partitions"
    write_json(args["reference_receipt"], receipt)
    with patch.object(pq, "ParquetFile", side_effect=AssertionError("payload opened")), pytest.raises(BindingError, match="scope"):
        fv.compare_saved_folds(**args)
    receipt["scope"] = "train_only"
    receipt["source"]["sha256"] = "0" * 64
    write_json(args["reference_receipt"], receipt)
    with patch.object(pq, "ParquetFile", side_effect=AssertionError("payload opened")), pytest.raises(BindingError, match="SHA-256"):
        fv.compare_saved_folds(**args)


@pytest.mark.parametrize("field,value", [("outer_fold", 1.5), ("outer_fold", None), ("split", "test"), ("sample_id", "plain")])
def test_malformed_allocation_is_refused(tmp_path, field, value):
    args, _, saved, _, receipt = fixture(tmp_path)
    rows = saved.to_pylist()
    rows[0][field] = value
    pq.write_table(pa.Table.from_pylist(rows), args["reference_root"] / "cohort.parquet")
    update_receipt(args, receipt)
    with pytest.raises(BindingError):
        fv.compare_saved_folds(**args)


def test_cli_mode_returns_only_aggregate_comparison(tmp_path, capsys, monkeypatch):
    args, _, _, _, _ = fixture(tmp_path)
    code = cli.main(["S01", "--run-id", "synthetic-fold-check", "--verify-folds",
                     "--candidate-manifest", str(args["candidate_manifest"]),
                     "--saved-folds-receipt", str(args["reference_receipt"]),
                     "--data-root", str(args["reference_root"]), "--out", str(args["out"])])
    assert code == 0
    printed = capsys.readouterr().out
    assert json.loads(printed)["status"] == "VERIFIED_MATCH"
    assert "padchest_gr/p" not in printed and "SYNTHETIC_SECRET" not in printed
    with pytest.raises(BindingError, match="evidence exists"):
        fv.compare_saved_folds(**args)


@pytest.mark.parametrize("changed", ["candidate", "reference", "allocation"])
def test_comparison_refuses_input_drift_after_decoding(tmp_path, monkeypatch, changed):
    args, _, _, _, _ = fixture(tmp_path)
    original = fv._read_allocations
    calls = 0
    def mutate(path, **kw):
        nonlocal calls
        result = original(path, **kw)
        calls += 1
        if calls == 2:
            target = (args["candidate_manifest"] if changed == "candidate"
                      else args["reference_receipt"] if changed == "reference"
                      else args["candidate_manifest"].parent / "train_allocations.parquet")
            target.write_bytes(target.read_bytes() + b" ")
        return result
    monkeypatch.setattr(fv, "_read_allocations", mutate)
    with pytest.raises(BindingError, match="changed during inspection"):
        fv.compare_saved_folds(**args)
    assert not args["out"].exists()


def test_comparison_refuses_linked_output_parent(tmp_path):
    args, _, _, _, _ = fixture(tmp_path)
    real = tmp_path / "real-evidence"
    real.mkdir()
    alias = tmp_path / "evidence"
    alias.symlink_to(real, target_is_directory=True)
    with pytest.raises(PermissionError, match="linked"):
        fv.compare_saved_folds(**args)
    assert not list(real.iterdir())


@pytest.mark.parametrize("state", [
    {"commit": "a" * 40, "dirty": True},
    {"commit": "unknown", "dirty": False},
    {"commit": "b" * 40, "dirty": False},
])
def test_library_comparison_code_gate_precedes_all_input_reads(tmp_path, monkeypatch, state):
    args, _, _, _, _ = fixture(tmp_path)
    monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: state)
    with (patch.object(type(args["candidate_manifest"]), "read_bytes", side_effect=AssertionError("input opened")),
          pytest.raises(PermissionError, match="SOP-05")):
        fv.compare_saved_folds(**args)
    assert not args["out"].exists()


@pytest.mark.parametrize("dirty", [False, True])
def test_comparison_code_drift_after_decode_refuses_receipt(tmp_path, monkeypatch, dirty):
    args, _, _, _, _ = fixture(tmp_path)
    original = fv._read_allocations
    def drift(path, **kw):
        result = original(path, **kw)
        monkeypatch.setattr(stage_start, "git_state",
                            lambda *a, **kw: {"commit": "b" * 40, "dirty": dirty})
        return result
    monkeypatch.setattr(fv, "_read_allocations", drift)
    with pytest.raises(PermissionError, match="SOP-05"):
        fv.compare_saved_folds(**args)
    assert not args["out"].exists()


def test_comparison_refuses_another_stage_identity(tmp_path):
    args, _, _, _, _ = fixture(tmp_path)
    args["code_execution"] = stage_start.CodeExecution(stage="S03", run_id="synthetic", code_commit="a" * 40)
    with (patch.object(type(args["candidate_manifest"]), "read_bytes", side_effect=AssertionError("input opened")),
          pytest.raises(BindingError, match="S01 code execution")):
        fv.compare_saved_folds(**args)
    assert not args["out"].exists()


def _fold_operation(tmp_path, mode):
    args, _, _, _, _ = fixture(tmp_path)
    if mode == "comparison":
        return args, fv.compare_saved_folds
    fv.compare_saved_folds(**args)
    return {**args, "comparison_receipt": args["out"], "out": tmp_path / "verified/recomputed.json"}, fv.reverify_saved_fold_receipt


def _fold_input_bytes(args):
    paths = [*args["candidate_manifest"].parent.iterdir(), *args["reference_root"].iterdir(), args["reference_receipt"]]
    if "comparison_receipt" in args:
        paths.append(args["comparison_receipt"])
    return {path: path.read_bytes() for path in paths}


@pytest.mark.parametrize("mode", ["comparison", "reverification"])
@pytest.mark.parametrize("target", ["candidate", "reference", "sidecar"])
@pytest.mark.parametrize("invalid", ["duplicate", "NaN", "Infinity", "-Infinity", "1e999", "-1e999"])
def test_all_fold_json_inputs_refuse_ambiguous_values_before_payload_access(tmp_path, mode, target, invalid):
    args, operation = _fold_operation(tmp_path, mode)
    path = (args["candidate_manifest"] if target == "candidate" else args["reference_receipt"] if target == "reference"
            else args["candidate_manifest"].parent / "train_allocations.manifest.json")
    raw = path.read_text(encoding="utf-8")
    if invalid == "duplicate":
        field = next(iter(json.loads(raw)))
        prefix = json.dumps(field) + ':"UNTRUSTED_PRIVATE_VALUE",'
    else:
        prefix = '"untrusted":{"number":' + invalid + '},'
    path.write_text("{" + prefix + raw[1:], encoding="utf-8")
    if target == "sidecar":
        manifest = json.loads(args["candidate_manifest"].read_text(encoding="utf-8"))
        manifest["files"][path.name] = sha256_file(path)
        write_json(args["candidate_manifest"], manifest)
    before = _fold_input_bytes(args)
    real_hash = fv.sha256_file
    def no_table_hash(path):
        assert path.suffix != ".parquet", "allocation bytes hashed before JSON refusal"
        return real_hash(path)
    with (patch.object(fv, "sha256_file", no_table_hash),
          patch.object(fv, "verify_source", side_effect=AssertionError("historical source accessed")),
          patch.object(pq, "ParquetFile", side_effect=AssertionError("allocation opened")),
          pytest.raises(BindingError, match="JSON") as refused):
        operation(**args)
    assert "UNTRUSTED_PRIVATE_VALUE" not in str(refused.value)
    assert not args["out"].exists()
    assert not args["out"].with_name(f".{args['out'].name}.tmp").exists()
    assert _fold_input_bytes(args) == before


@pytest.mark.parametrize("mode", ["comparison", "reverification"])
def test_successful_fold_publication_links_fsynced_bytes_then_removes_its_temp(tmp_path, monkeypatch, mode):
    args, operation = _fold_operation(tmp_path, mode)
    before = _fold_input_bytes(args)
    pending = args["out"].with_name(f".{args['out'].name}.tmp")
    real_fsync, real_link = fv.os.fsync, fv.os.link
    synced, linked = [], []
    def sync(fd):
        real_fsync(fd)
        if not stat.S_ISDIR(fv.os.fstat(fd).st_mode):
            synced.append(True)
    def link(source, destination):
        assert synced and source == pending and destination == args["out"]
        assert not destination.exists() and json.loads(source.read_bytes())["analysis_eligible"] is False
        real_link(source, destination)
        assert source.samefile(destination)
        linked.append(True)
    monkeypatch.setattr(fv.os, "fsync", sync)
    monkeypatch.setattr(fv.os, "link", link)
    result = operation(**args)
    assert linked == [True] and json.loads(args["out"].read_bytes()) == result
    assert not pending.exists() and _fold_input_bytes(args) == before


@pytest.mark.parametrize("mode", ["comparison", "reverification"])
def test_last_moment_fold_destination_preserves_both_writers_evidence(tmp_path, monkeypatch, mode):
    args, operation = _fold_operation(tmp_path, mode)
    before = _fold_input_bytes(args)
    pending = args["out"].with_name(f".{args['out'].name}.tmp")
    real_link = fv.os.link
    def collide(source, destination):
        destination.write_bytes(b"preserved concurrent synthetic evidence")
        return real_link(source, destination)
    monkeypatch.setattr(fv.os, "link", collide)
    with pytest.raises(BindingError, match="appeared during publication"):
        operation(**args)
    assert args["out"].read_bytes() == b"preserved concurrent synthetic evidence"
    report = json.loads(pending.read_bytes())
    assert report["status"] == ("VERIFIED_MATCH" if mode == "comparison" else "RECOMPUTED_MATCH")
    assert report["analysis_eligible"] is False and _fold_input_bytes(args) == before
    temporary = pending.read_bytes()
    with pytest.raises(BindingError, match="evidence exists"):
        operation(**args)
    assert pending.read_bytes() == temporary and args["out"].read_bytes() == b"preserved concurrent synthetic evidence"


@pytest.mark.parametrize("mode", ["comparison", "reverification"])
@pytest.mark.parametrize("changed", ["allocation", "code"])
def test_fold_publication_rechecks_after_temp_fsync_and_retains_failed_temp(tmp_path, monkeypatch, mode, changed):
    args, operation = _fold_operation(tmp_path, mode)
    before = _fold_input_bytes(args)
    pending = args["out"].with_name(f".{args['out'].name}.tmp")
    real_fsync = fv.os.fsync
    mutated = []
    allocation = args["candidate_manifest"].parent / "train_allocations.parquet"
    def drift(fd):
        real_fsync(fd)
        if not mutated and not stat.S_ISDIR(fv.os.fstat(fd).st_mode):
            mutated.append(True)
            if changed == "allocation":
                allocation.write_bytes(before[allocation] + b" ")
            else:
                monkeypatch.setattr(stage_start, "git_state", lambda *a, **kw: {"commit": "b" * 40, "dirty": False})
    monkeypatch.setattr(fv.os, "fsync", drift)
    error, message = (BindingError, "changed before publication") if changed == "allocation" else (PermissionError, "SOP-05")
    with (patch.object(fv.os, "link", side_effect=AssertionError("publication attempted after drift")),
          pytest.raises(error, match=message)):
        operation(**args)
    assert mutated == [True] and not args["out"].exists()
    assert json.loads(pending.read_bytes())["analysis_eligible"] is False
    expected = {**before, allocation: before[allocation] + b" "} if changed == "allocation" else before
    assert _fold_input_bytes(args) == expected


@pytest.mark.parametrize("mode", ["comparison", "reverification"])
@pytest.mark.parametrize("phase", ["prelink", "postlink"])
@pytest.mark.parametrize("failure", ["open", "fsync"])
@pytest.mark.parametrize("number", [errno.EIO, errno.ENOSPC])
def test_directory_barrier_failures_refuse_and_preserve_fold_evidence(tmp_path, monkeypatch, mode, phase, failure, number):
    args, operation = _fold_operation(tmp_path, mode)
    args["out"].parent.mkdir(parents=True)
    before = _fold_input_bytes(args)
    pending = args["out"].with_name(f".{args['out'].name}.tmp")
    real_open, real_fsync = fv.os.open, fv.os.fsync
    opened, barriers = {}, []
    fail_at = 1 if phase == "prelink" else 2
    def open_directory(path, flags, *a, **kw):
        if failure == "open" and flags & fv.os.O_DIRECTORY and path == args["out"].parent:
            barriers.append(True)
            if len(barriers) == fail_at:
                raise OSError(number, "injected directory barrier failure")
        fd = real_open(path, flags, *a, **kw)
        if flags & fv.os.O_DIRECTORY:
            opened[fd] = path
        return fd
    def sync(fd):
        if failure == "fsync" and stat.S_ISDIR(fv.os.fstat(fd).st_mode) and opened[fd] == args["out"].parent:
            barriers.append(True)
            if len(barriers) == fail_at:
                raise OSError(number, "injected directory barrier failure")
        return real_fsync(fd)
    monkeypatch.setattr(fv.os, "open", open_directory)
    monkeypatch.setattr(fv.os, "fsync", sync)
    with pytest.raises(OSError, match="injected directory barrier failure") as refused:
        operation(**args)
    assert refused.value.errno == number and len(barriers) == fail_at
    temporary = pending.read_bytes()
    report = json.loads(temporary)
    assert report["status"] == ("VERIFIED_MATCH" if mode == "comparison" else "RECOMPUTED_MATCH")
    assert report["analysis_eligible"] is False and _fold_input_bytes(args) == before
    if phase == "postlink":
        assert args["out"].read_bytes() == temporary and args["out"].samefile(pending)
        with pytest.raises(BindingError, match="evidence exists"):
            operation(**args)
        assert args["out"].read_bytes() == temporary
    else:
        assert not args["out"].exists()
        with pytest.raises(BindingError, match="incomplete"):
            operation(**args)
        assert not args["out"].exists()
    assert pending.read_bytes() == temporary and _fold_input_bytes(args) == before


def test_windows_directory_sync_limitation_is_explicit_before_directory_open(tmp_path):
    with (patch.object(fv.os, "name", "nt"),
          patch.object(fv.os, "open", side_effect=AssertionError("unsupported directory opened")),
          pytest.raises(BindingError, match="Windows CRT directories are unsupported")):
        fv._sync_directory(tmp_path)


@pytest.mark.parametrize("mode", ["comparison", "reverification"])
def test_new_output_ancestors_are_synced_in_order_before_publication(tmp_path, monkeypatch, mode):
    args, operation = _fold_operation(tmp_path, mode)
    directories = [tmp_path / "new-evidence", tmp_path / "new-evidence/nested", tmp_path / "new-evidence/nested/leaf"]
    args["out"] = directories[-1] / "fold.json"
    pending = args["out"].with_name(f".{args['out'].name}.tmp")
    before = _fold_input_bytes(args)
    expected = [directory.parent for directory in directories]
    real_barrier, real_link = fv._sync_directory, fv.os.link
    barriers = []
    def sync(directory):
        tracked = directory in expected or directory == directories[-1]
        if tracked and len(barriers) < len(directories):
            assert directory == expected[len(barriers)] and directories[len(barriers)].is_dir()
            assert not pending.exists() and not args["out"].exists()
        real_barrier(directory)
        if tracked:
            barriers.append(directory)
    def link(source, destination):
        assert barriers == [*expected, directories[-1]]
        return real_link(source, destination)
    monkeypatch.setattr(fv, "_sync_directory", sync)
    monkeypatch.setattr(fv.os, "link", link)
    result = operation(**args)
    assert barriers == [*expected, directories[-1], directories[-1], directories[-1]]
    assert json.loads(args["out"].read_bytes()) == result and not pending.exists()
    assert _fold_input_bytes(args) == before


@pytest.mark.parametrize("mode", ["comparison", "reverification"])
@pytest.mark.parametrize("fail_at", [1, 2, 3])
def test_new_ancestor_entry_sync_failure_preserves_directories_without_publication(tmp_path, monkeypatch, mode, fail_at):
    args, operation = _fold_operation(tmp_path, mode)
    directories = [tmp_path / "new-evidence", tmp_path / "new-evidence/nested", tmp_path / "new-evidence/nested/leaf"]
    args["out"] = directories[-1] / "fold.json"
    pending = args["out"].with_name(f".{args['out'].name}.tmp")
    before = _fold_input_bytes(args)
    real_open, real_fsync = fv.os.open, fv.os.fsync
    opened, barriers = {}, []
    def open_directory(path, flags, *a, **kw):
        fd = real_open(path, flags, *a, **kw)
        if flags & fv.os.O_DIRECTORY:
            opened[fd] = path
        return fd
    def sync(fd):
        if stat.S_ISDIR(fv.os.fstat(fd).st_mode) and opened[fd] in {directory.parent for directory in directories}:
            barriers.append(opened[fd])
            if len(barriers) == fail_at:
                raise OSError(errno.EIO, "injected new ancestor entry barrier failure")
        return real_fsync(fd)
    monkeypatch.setattr(fv.os, "open", open_directory)
    monkeypatch.setattr(fv.os, "fsync", sync)
    with (patch.object(fv.os, "link", side_effect=AssertionError("publication attempted before ancestor durability")),
          pytest.raises(OSError, match="new ancestor entry barrier failure") as refused):
        operation(**args)
    assert refused.value.errno == errno.EIO
    assert barriers == [directory.parent for directory in directories[:fail_at]]
    assert all(directory.is_dir() for directory in directories[:fail_at])
    assert not any(directory.exists() for directory in directories[fail_at:])
    assert not args["out"].exists() and not pending.exists()
    assert _fold_input_bytes(args) == before


@pytest.mark.parametrize("mode", ["comparison", "reverification"])
@pytest.mark.parametrize("failed_entry", [0, 1, 2])
def test_retry_reestablishes_retained_ancestor_barrier_before_publication(tmp_path, monkeypatch, mode, failed_entry):
    args, operation = _fold_operation(tmp_path, mode)
    directories = [tmp_path / "new-evidence", tmp_path / "new-evidence/nested", tmp_path / "new-evidence/nested/leaf"]
    args["out"] = directories[-1] / "fold.json"
    pending = args["out"].with_name(f".{args['out'].name}.tmp")
    before = _fold_input_bytes(args)
    target = directories[failed_entry]
    real_open, real_fsync, real_link = fv.os.open, fv.os.fsync, fv.os.link
    opened, attempted, successful, linked = {}, [], [], []
    def open_directory(path, flags, *a, **kw):
        fd = real_open(path, flags, *a, **kw)
        if flags & fv.os.O_DIRECTORY:
            opened[fd] = path
        return fd
    def sync(fd):
        if stat.S_ISDIR(fv.os.fstat(fd).st_mode) and opened[fd] == target.parent:
            attempted.append(True)
            assert target.is_dir() and not pending.exists() and not args["out"].exists()
            if len(attempted) <= 2:
                raise OSError(errno.EIO, "injected retained ancestor barrier failure")
            real_fsync(fd)
            successful.append(True)
            return None
        return real_fsync(fd)
    def link(source, destination):
        assert len(attempted) == 3 and successful == [True]
        linked.append(True)
        return real_link(source, destination)
    monkeypatch.setattr(fv.os, "open", open_directory)
    monkeypatch.setattr(fv.os, "fsync", sync)
    monkeypatch.setattr(fv.os, "link", link)
    for attempt in (1, 2):
        with pytest.raises(OSError, match="retained ancestor barrier failure"):
            operation(**args)
        assert len(attempted) == attempt and not successful and not linked
        assert all(directory.is_dir() for directory in directories[:failed_entry + 1])
        assert not any(directory.exists() for directory in directories[failed_entry + 1:])
        assert not args["out"].exists() and not pending.exists()
        assert _fold_input_bytes(args) == before
    result = operation(**args)
    assert len(attempted) == 3 and successful == linked == [True]
    assert json.loads(args["out"].read_bytes()) == result and not pending.exists()
    assert _fold_input_bytes(args) == before


@pytest.mark.parametrize("mode", ["comparison", "reverification"])
@pytest.mark.parametrize("target", ["candidate", "reference", "sidecar"])
@pytest.mark.parametrize("value", [["UNTRUSTED_PRIVATE_VALUE"], "UNTRUSTED_PRIVATE_VALUE", None], ids=["list", "scalar", "null"])
def test_nonobject_fold_json_is_a_cli_refusal_before_any_allocation_access(tmp_path, capsys, mode, target, value):
    args, _ = _fold_operation(tmp_path, mode)
    path = (args["candidate_manifest"] if target == "candidate" else args["reference_receipt"] if target == "reference"
            else args["candidate_manifest"].parent / "train_allocations.manifest.json")
    write_json(path, value)
    if target == "sidecar":
        manifest = json.loads(args["candidate_manifest"].read_bytes())
        manifest["files"][path.name] = sha256_file(path)
        write_json(args["candidate_manifest"], manifest)
    before = _fold_input_bytes(args)
    command = ["S01", "--run-id", "synthetic-nonobject", "--verify-folds",
               "--candidate-manifest", str(args["candidate_manifest"]),
               "--saved-folds-receipt", str(args["reference_receipt"]),
               "--data-root", str(args["reference_root"]), "--out", str(args["out"])]
    if mode == "reverification":
        command.extend(["--comparison-receipt", str(args["comparison_receipt"])])
    original_hash = fv.sha256_file
    def metadata_hash(path):
        assert path.suffix != ".parquet", "allocation hashed before nonobject JSON refusal"
        return original_hash(path)
    with (patch.object(fv, "sha256_file", metadata_hash),
          patch.object(fv, "verify_source", side_effect=AssertionError("historical source accessed")),
          patch.object(pq, "ParquetFile", side_effect=AssertionError("allocation opened"))):
        assert cli.main(command) == cli.EXIT_REFUSED
    printed = capsys.readouterr()
    assert "JSON object" in printed.err
    assert "Traceback" not in printed.err and "UNTRUSTED_PRIVATE_VALUE" not in printed.err
    assert not printed.out and not args["out"].exists()
    assert not args["out"].with_name(f".{args['out'].name}.tmp").exists()
    assert _fold_input_bytes(args) == before
