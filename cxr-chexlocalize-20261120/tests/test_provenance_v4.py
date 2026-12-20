"""Hashing, row alignment, run manifests, fit records and the blocked-artifact protocol (SPECIFICATION.md §14)."""
from __future__ import annotations

import hashlib
import json

import pytest
from conftest import require_module

hashing = require_module("cxr_audit.provenance.hashing")
manifest = require_module("cxr_audit.provenance.manifest")
fit_record = require_module("cxr_audit.provenance.fit_record")
status = require_module("cxr_audit.provenance.status")
provenance = require_module("cxr_audit.provenance")


def test_hashes(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"abc")
    assert hashing.sha256_file(f) == hashlib.sha256(b"abc").hexdigest()
    assert hashing.hash_ids(["a", "b"]) == hashlib.sha256(b"a\nb").hexdigest()
    assert hashing.canonical_json({"b": 1, "a": [1.5, "x"]}) == '{"a":[1.5,"x"],"b":1}'
    with pytest.raises(ValueError):
        hashing.canonical_json({"a": float("nan")})
    with pytest.raises(TypeError):
        hashing.canonical_json({"a": object()})
    assert hashing.is_sha256("a" * 64) and not hashing.is_sha256("A" * 64)


def test_row_alignment_is_strict():
    ids = ["p:1", "p:2", "p:3"]
    assert provenance.assert_aligned(ids, list(ids)) == hashing.hash_ids(ids)
    for other in (list(reversed(ids)), ids[:-1], ids[:-1] + ["p:1"]):
        with pytest.raises(provenance.AlignmentError):
            provenance.assert_aligned(ids, other)


def test_git_state_outside_a_repository_is_unknown(tmp_path):
    state = manifest.git_state(tmp_path)
    assert state == {"commit": "unknown", "dirty": "unknown", "branch": "unknown"}
    assert manifest.git_state(tmp_path / "absent")["dirty"] == "unknown"


def test_manifest_lists_artifacts_and_reportability(tmp_path):
    a = tmp_path / "a.json"
    a.write_text("{}", encoding="utf-8")
    m = manifest.build_manifest(run_id="r1", stage="S12", artifacts={"a": a}, root=tmp_path, command=["x"])
    assert m["artifacts"]["a"] == {"path": "a.json", "bytes": 2, "sha256": hashing.sha256_file(a)}
    manifest.write_manifest(tmp_path / "manifest.json", m)
    assert json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))["stage"] == "S12"
    assert not manifest.reportable({"git": {"commit": "unknown", "dirty": "unknown"}})
    assert manifest.reportable({"git": {"commit": "c" * 40, "dirty": False}})
    assert not manifest.reportable({"git": {"commit": "c" * 40, "dirty": True}})


def test_fit_record_round_trip(tmp_path):
    fid = fit_record.fit_id("S08", "cnxt_grid", 17, fold=3)
    assert fid == "S08-cnxt_grid-s17-f3"
    assert fit_record.fit_id("S06", "rn50_gap", 17, learning_rate=3.0e-5) == "S06-rn50_gap-s17-lr3e-05"
    rec = fit_record.FitRecord(fit_id=fid, stage="S08", role="crossfit", backend="modal", seed=17, cell_id="cnxt_grid",
                               fold=3, inputs={"init": "a" * 64})
    path = rec.finish("completed").write(tmp_path / "fit_record.json")
    back = fit_record.read_fit_record(path)
    assert back == rec and back.status == "completed"
    with pytest.raises(ValueError):
        fit_record.FitRecord(fit_id="x", stage="S07", role="full", backend="aws", seed=17)
    with pytest.raises(ValueError):
        fit_record.FitRecord(fit_id="x", stage="S07", role="full", backend="modal", seed=17, outputs={"ckpt": "bad"})


def test_blocked_protocol(tmp_path):
    path = status.write_blocked(tmp_path, "BLOCKED_COMPUTE", ["modal"], markers=["T/T_cnxt_grid.npz"])
    assert path.name == "artifact_status.json"
    rec = status.read_status(tmp_path)
    assert rec["status"] == "BLOCKED_COMPUTE" and rec["markers"] == ["T/T_cnxt_grid.npz.BLOCKED"]
    assert (tmp_path / "T" / "T_cnxt_grid.npz.BLOCKED").stat().st_size == 0
    with pytest.raises(ValueError):
        status.write_blocked(tmp_path, "FINE", ["x"])
    with pytest.raises(ValueError):
        status.write_blocked(tmp_path, "BLOCKED_COMPUTE", [])
    with pytest.raises(ValueError):
        status.write_blocked(tmp_path, "BLOCKED_COMPUTE", ["x"], markers=["../escape"])
