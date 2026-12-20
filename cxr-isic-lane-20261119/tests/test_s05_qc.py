"""Synthetic end-to-end eligibility sealing and training-input refusal checks; no study data."""
from __future__ import annotations

import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from cxr_audit.config import load_v4
from cxr_audit.data.chexpert import Row
from cxr_audit.data.chexpert_cache import _build_shard, _seal, plan_shards
from cxr_audit.data.chexpert_qc import POLICY, confirm_failures
from cxr_audit.provenance.hashing import sha256_file, sha256_json
from cxr_audit.train.pretrain_data import CanvasCache, CanvasDataset


@pytest.fixture
def synthetic_cache(tmp_path, repo_root):
    cfg = load_v4("pretraining", repo_root)
    cfg["source"]["expected_counts"] = {"train_frontal_ap_pa": 20, "valid_frontal_ap_pa": 1,
                                        "train_frontal_ap_pa_patients": 20}
    cfg["data"]["qc_eligibility"] = POLICY
    rows, out = [], tmp_path / "cache"
    out.mkdir()
    with zipfile.ZipFile(tmp_path / "synthetic.zip", "w") as archive:
        for i in range(21):
            row = Row("valid" if i == 20 else "train", f"synthetic{i}/image.jpg", "synthetic.zip",
                      f"image{i}.jpg", i, (1.,) * 14)
            pixels = np.zeros((32, 32), np.uint8) if i == 3 else np.arange(1024, dtype=np.uint8).reshape(32, 32)
            buf = io.BytesIO()
            Image.fromarray(pixels).save(buf, format="JPEG")
            archive.writestr(row.member, buf.getvalue())
            rows.append(row)
    shards = plan_shards(rows, 512)
    _build_shard({"out": str(out), "id": shards[0]["id"], "zip_name": "synthetic.zip",
                  "zip_path": str(tmp_path / "synthetic.zip"), "size": 384,
                  "members": [(i, row.member) for i, row in enumerate(rows)]})
    manifest = _seal(rows, shards, out, tmp_path, 384, cfg, {}, {}, run_git={"dirty": False, "commit": "a" * 40})
    # The production config_record points at the repository; this fixture has deliberately smaller raw counts.
    manifest["config"]["sections"]["source"] = sha256_json(cfg["source"])
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return out, cfg


def test_confirmed_zero_span_excluded_without_changing_raw_counts(synthetic_cache):
    path, cfg = synthetic_cache
    cache = CanvasCache(path, cfg)
    assert cache.manifest["rows"]["train"] == 20
    assert cache.manifest["eligibility"]["eligible"] == {"train": 19, "valid": 1}
    assert cache.manifest["eligibility"]["reasons"] == {"zero_percentile_span": 1}
    assert 3 not in cache.train_ids and cache.valid_ids.tolist() == [20]
    dataset = CanvasDataset(cache, np.array([3]), seed=17, epoch=0, augmentation=None,
                            mean=[.5] * 3, std=[.2] * 3)
    with pytest.raises(PermissionError, match="placeholder"):
        dataset[0]
    cfg["data"].pop("qc_eligibility")
    with pytest.raises(PermissionError, match="approved"):
        CanvasCache(path, cfg)


def test_tampered_ledger_and_index_refuse(synthetic_cache):
    path, cfg = synthetic_cache
    ledger = path / "exclusions.csv"
    ledger.write_text(ledger.read_text().replace("zero_percentile_span", "unexplained"), encoding="utf-8")
    with pytest.raises(PermissionError):
        CanvasCache(path, cfg)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["eligibility"]["sha256"] = sha256_file(ledger)
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(PermissionError, match="unknown"):
        CanvasCache(path, cfg)


def test_cache_from_a_different_label_recipe_refuses(synthetic_cache):
    path, cfg = synthetic_cache
    cfg["data"]["blank"] = "synthetic_changed_label_policy"
    with pytest.raises(PermissionError, match="label or input recipe"):
        CanvasCache(path, cfg)


def test_nonreproducible_cache_failure_stops_instead_of_being_excluded(synthetic_cache):
    path, _ = synthetic_cache
    rows = [Row("train", "synthetic/image.jpg", "synthetic.zip", "image0.jpg", 0, (1.,) * 14)]
    with pytest.raises(RuntimeError, match="did not reproduce"):
        confirm_failures(rows, np.array([True]), path.parent, path, 384)


def test_undefined_monitoring_auroc_stops_immediately(synthetic_cache, monkeypatch):
    import torch

    from cxr_audit.train import pretrain
    path, cfg = synthetic_cache
    cache = CanvasCache(path, cfg)
    batch = (torch.ones(1, 14), torch.ones(1, 14), torch.ones(1, 14, dtype=torch.bool))
    monkeypatch.setattr(pretrain, "_loader", lambda *args, **kwargs: [batch])
    with pytest.raises(PermissionError, match="undefined"):
        pretrain.monitor_validation(torch.nn.Identity(), cache, {"input": {"mean": [.5]*3, "std": [.2]*3}},
                                    1, torch.device("cpu"))
