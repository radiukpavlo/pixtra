"""Synthetic lock records: no approval, measurement or freeze is created in the real repository."""
import json
import shutil
from pathlib import Path

import pytest
import yaml

from cxr_audit.config import load_v4
from cxr_audit.provenance.hashing import sha256_file
from cxr_audit.train import recipe_lock as locks


@pytest.fixture
def locked(tmp_path, repo_root, monkeypatch):
    for name in (*locks.S05_CODE, "configs/v4/pretraining.yaml", "configs/v4/models.yaml", "uv.lock", "Dockerfile"):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo_root / name, target)
    cfg = load_v4("pretraining", tmp_path)
    cfg["batch_size"]["microbatch"] = {"resnet50": 4, "convnext_tiny": 4}
    cfg["batch_size"]["accumulation"] = {"resnet50": 16, "convnext_tiny": 16}
    (tmp_path / "configs/v4/pretraining.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    report = {"purpose": "S05_pretraining_probe", "passed": True,
              "model_inputs_sha256": locks.model_inputs_sha256(tmp_path),
              "git": {"dirty": False, "commit": "a" * 40},
              "recipe_sha256": locks.probe_recipe_sha256(cfg),
              "code_sha256": {p: sha256_file(tmp_path / p) for p in locks.PROBE_CODE},
              "backbones": {b: {"selected": {"microbatch": 4, "accumulation": 16}}
                            for b in ("resnet50", "convnext_tiny")}}
    (tmp_path / "synthetic_probe.json").write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(locks, "git_state", lambda root: {"dirty": False, "commit": "a" * 40})
    cache_dir = tmp_path / "synthetic_cache"
    cache_dir.mkdir()
    (cache_dir / "manifest.json").write_text("{}", encoding="utf-8")
    (cache_dir / "exclusions.csv").write_text("row_id,split,key,reason\n", encoding="utf-8")
    monkeypatch.setattr(locks, "cache_lock_record", lambda cfg, root: {
        "path": str(cache_dir), "manifest_sha256": sha256_file(cache_dir / "manifest.json"),
        "exclusions_sha256": sha256_file(cache_dir / "exclusions.csv")})
    result = locks.create_recipe_lock(report="synthetic_probe.json", approval_text="SYNTHETIC TEST APPROVAL",
                                      approval_date="2026-10-17", root=tmp_path)
    (tmp_path / "protocol/amendments.md").write_text(
        f"| 2026-10-17 | {locks.MARKER} | {result['sha256']} | none | no | protocol-v4.0.0 (pending) |\n",
        encoding="utf-8")
    return tmp_path


def test_complete_lock_verifies_and_does_not_create_any_partition_freeze(locked):
    result = locks.require_recipe_lock(locked)
    assert result["pi_approval"]["text"] == "SYNTHETIC TEST APPROVAL"
    assert not list(locked.rglob("PROTOCOL_TAG.json"))


def test_changed_probe_report_refuses(locked):
    (locked / "synthetic_probe.json").write_text("{}", encoding="utf-8")
    with pytest.raises(PermissionError, match="S04 report hash"):
        locks.require_recipe_lock(locked)


def test_changed_eligibility_ledger_refuses(locked):
    (locked / "synthetic_cache/exclusions.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(PermissionError, match="exclusion ledger hash"):
        locks.require_recipe_lock(locked)


@pytest.mark.parametrize("changed", ["src/cxr_audit/train/pretrain_loop.py", "src/cxr_audit/train/checkpoint.py",
                                     "configs/v4/pretraining.yaml", "uv.lock"])
def test_changed_locked_file_refuses(locked, changed):
    with (locked / changed).open("a", encoding="utf-8") as fh:
        fh.write("\n# synthetic changed bytes\n")
    with pytest.raises(PermissionError, match="hash differs"):
        locks.require_recipe_lock(locked)


def test_omitted_code_hash_and_missing_amendment_refuse(locked):
    marker = locked / locks.MARKER
    original = marker.read_bytes()
    lock = json.loads(original)
    lock["code_sha256"].pop("src/cxr_audit/train/pretrain.py")
    marker.write_text(json.dumps(lock), encoding="utf-8")
    with pytest.raises(PermissionError):
        locks.require_recipe_lock(locked)
    marker.write_bytes(original)
    (locked / "protocol/amendments.md").write_text("", encoding="utf-8")
    with pytest.raises(PermissionError, match="amendment"):
        locks.require_recipe_lock(locked)


def test_changed_model_input_refuses_but_output_hashes_are_not_recipe_inputs(locked):
    path = locked / "configs/v4/models.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["chexpert_pretrained_init"]["resnet50_seed17"]["sha256"] = "b" * 64
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    locks.require_recipe_lock(locked)
    cfg["input"]["mean"][0] = .1
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(PermissionError):
        locks.require_recipe_lock(locked)


def test_missing_lock_refuses_before_cuda_or_data_access(tmp_path, monkeypatch):
    from cxr_audit.train import pretrain
    monkeypatch.setattr(pretrain, "require_recipe_lock", lambda: locks.require_recipe_lock(tmp_path))

    def forbidden(*args, **kwargs):
        pytest.fail("data or CUDA accessed before the recipe lock")

    monkeypatch.setattr(pretrain, "CanvasCache", forbidden)
    monkeypatch.setattr(pretrain, "numeric_environment", forbidden)
    for resume in (False, True):
        with pytest.raises(PermissionError, match="recipe lock refused"):
            pretrain.pretrain_chexpert(resume=resume)


def test_measured_batch_requires_integral_divisor_of_effective_batch(repo_root):
    from cxr_audit.train.pretrain_core import measured_batch
    cfg = load_v4("pretraining", Path(repo_root))
    cfg["batch_size"]["microbatch"] = {"resnet50": 3}
    cfg["batch_size"]["accumulation"] = {"resnet50": 21}
    with pytest.raises(PermissionError):
        measured_batch(cfg, "resnet50")


def test_probe_identity_ignores_only_measurement_outputs(repo_root):
    cfg = load_v4("pretraining", Path(repo_root))
    before = locks.probe_recipe_sha256(cfg)
    cfg["workstation"]["estimated_gpu_hours_total"] = "synthetic measured projection"
    cfg["batch_size"]["s04_report"] = "synthetic.json"
    assert locks.probe_recipe_sha256(cfg) == before
    cfg["epochs"] += 1
    assert locks.probe_recipe_sha256(cfg) != before


def test_s04_refuses_dirty_tree_before_cuda(tmp_path, monkeypatch):
    from cxr_audit.train import pretrain_probe
    monkeypatch.setattr(pretrain_probe, "git_state", lambda root: {"dirty": True})
    with pytest.raises(PermissionError, match="clean start"):
        pretrain_probe.run_pretraining_probe(out=str(tmp_path / "probe.json"))
    assert not (tmp_path / "probe.json").exists()


def test_s02_refuses_dirty_tree_before_data_access(monkeypatch):
    from cxr_audit.data import chexpert_cache
    from cxr_audit.provenance import manifest
    monkeypatch.setattr(manifest, "git_state", lambda: {"dirty": True})
    with pytest.raises(PermissionError, match="clean start"):
        chexpert_cache.chexpert_canvas_cache()
