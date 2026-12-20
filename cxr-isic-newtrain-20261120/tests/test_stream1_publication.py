"""Synthetic S01 publication failures preserve evidence and never expose a final tree."""
import json
from pathlib import Path

import pytest
from test_stream1_padchest_adapter import release_fixture as source_release

from cxr_audit.data import padchest_tables
from cxr_audit.data.padchest_gr import BindingError, load_release
from cxr_audit.provenance import stage_start
from cxr_audit.provenance.hashing import sha256_file

release_fixture = source_release


def inventory(root):
    return {p.relative_to(root).as_posix(): sha256_file(p)
            for p in root.rglob("*") if p.is_file() and not p.is_symlink()}


@pytest.mark.parametrize("mutation", ["payload", "deleted", "extra", "symlink", "manifest", "partition_hash", "destination"])
def test_publication_refuses_changed_inventory(release_fixture, tmp_path, monkeypatch, mutation):
    root, config, _ = release_fixture
    out = tmp_path / "candidate"
    pending = tmp_path / "candidate.pending"
    original = padchest_tables.write_json_atomic
    snapshot = {}

    def change(path, record):
        if path.name != "B_padchest_gr.manifest.json":
            return original(path, record)
        if mutation == "partition_hash":
            record["partition_files"]["train"]["B_padchest_gr.parquet"]["sha256"] = "0" * 64
        original(path, record)
        if mutation == "payload":
            target = pending / "train/B_padchest_gr.parquet"
            payload = target.read_bytes()
            target.write_bytes(b"X" + payload[1:])
        elif mutation == "deleted":
            (pending / "train/Y_padchest_gr.parquet").unlink()
        elif mutation == "extra":
            (pending / ".uncommitted.tmp").write_bytes(b"synthetic interrupted write")
        elif mutation == "symlink":
            target = pending / "train/B_padchest_gr.parquet"
            external = tmp_path / "external.parquet"
            external.write_bytes(target.read_bytes())
            target.unlink()
            target.symlink_to(external)
        elif mutation == "manifest":
            changed = dict(record, status="completed")
            original(path, changed)
        elif mutation == "destination":
            out.mkdir()
        snapshot.update(inventory(pending))

    monkeypatch.setattr(padchest_tables, "write_json_atomic", change)
    with pytest.raises(BindingError, match="S01 candidate publication"):
        padchest_tables.build_training_tables(load_release(config, root=root), out)
    assert inventory(pending) == snapshot
    assert not out.exists() if mutation != "destination" else list(out.iterdir()) == []
    if mutation == "symlink":
        assert (pending / "train/B_padchest_gr.parquet").is_symlink()


@pytest.mark.parametrize("stage", ["B", "Y", "manifest", "rename"])
def test_interrupted_publication_preserves_pending_and_refuses_retry(release_fixture, tmp_path, monkeypatch, stage):
    root, config, _ = release_fixture
    release = load_release(config, root=root)
    out = tmp_path / "candidate"
    pending = tmp_path / "candidate.pending"

    def wrap_writer(original, name):
        def stop(*args, **kwargs):
            result = original(*args, **kwargs)
            if any(isinstance(arg, Path) and arg.name == name for arg in args):
                raise OSError("synthetic interrupted write")
            return result
        return stop

    if stage == "B":
        monkeypatch.setattr(padchest_tables, "write_typed_b", wrap_writer(padchest_tables.write_typed_b, "B_padchest_gr.parquet"))
    elif stage == "Y":
        monkeypatch.setattr(padchest_tables, "_table", wrap_writer(padchest_tables._table, "Y_padchest_gr.parquet"))
    elif stage == "manifest":
        monkeypatch.setattr(padchest_tables, "write_json_atomic", wrap_writer(padchest_tables.write_json_atomic, "B_padchest_gr.manifest.json"))
    else:
        original = Path.rename

        def stop_rename(path, target):
            if path == pending:
                raise OSError("synthetic interrupted rename")
            return original(path, target)

        monkeypatch.setattr(Path, "rename", stop_rename)
    with pytest.raises(OSError, match="synthetic interrupted"):
        padchest_tables.build_training_tables(release, out)
    assert not out.exists() and pending.is_dir()
    saved = inventory(pending)
    assert saved
    with pytest.raises(BindingError, match="already exists"):
        padchest_tables.build_training_tables(release, out)
    assert inventory(pending) == saved and not out.exists()
    manifest = pending / "B_padchest_gr.manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_text())["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"


def test_candidate_flushes_payloads_before_rename(release_fixture, tmp_path, monkeypatch):
    import os

    root, config, _ = release_fixture
    out = tmp_path / "candidate"
    pending = tmp_path / "candidate.pending"
    flushed = set()
    original_sync, original_rename = os.fsync, Path.rename

    def sync(fd):
        flushed.add(os.readlink(f"/proc/self/fd/{fd}"))
        return original_sync(fd)

    def rename(path, target):
        if path == pending:
            report = json.loads((path / "B_padchest_gr.manifest.json").read_text())
            assert {str(path / name) for name in report["files"]} <= flushed
            assert str(path / "B_padchest_gr.manifest.json") in flushed
            assert str(path) in flushed and str(path / "train") in flushed
        return original_rename(path, target)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(Path, "rename", rename)
    report = padchest_tables.build_training_tables(load_release(config, root=root), out)
    assert not pending.exists() and str(out.parent) in flushed
    assert report["status"] == "BUILT_NOT_YET_ANALYSIS_ELIGIBLE"
    assert "resume_acceptance" in report["pending_checks"]
    assert all(sha256_file(out / name) == digest for name, digest in report["files"].items())


def test_file_flush_failure_refuses_cli_without_disclosing_path(release_fixture, tmp_path, monkeypatch):
    import os

    from cxr_audit.data import padchest_gr

    root, config, _ = release_fixture
    out = tmp_path / "candidate"
    pending = tmp_path / "candidate.pending"
    original = os.fsync
    snapshot = {}

    def fail(fd):
        if os.readlink(f"/proc/self/fd/{fd}") == str(pending / "train/B_padchest_gr.parquet"):
            snapshot.update(inventory(pending))
            raise OSError("PRIVATE_SYNTHETIC_DISK_PATH")
        return original(fd)

    monkeypatch.setattr(os, "fsync", fail)
    monkeypatch.setattr(stage_start, "git_state", lambda *args: {"commit": "a" * 40, "dirty": False})
    with pytest.raises(BindingError, match="S01 source validation/build failed") as error:
        padchest_gr.cohort_build(run_id="synthetic-publication", binding=config, data_root=root, out=out)
    assert "PRIVATE_SYNTHETIC_DISK_PATH" not in str(error.value)
    assert not out.exists() and inventory(pending) == snapshot
    assert snapshot
